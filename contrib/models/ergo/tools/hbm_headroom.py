#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Headroom check after warm-up: do the largest shapes still fit in HBM?

Run it against a server that is ready (``/health`` answers), from any machine that can reach it. The memory
reader must run on the server box (sysfs) or read a neuron-monitor report from there.

It reads device memory once, then sends the shapes that grow memory most, reading it again after each:

1. ``long``: one request with the longest prompt the context allows;
2. ``full-batch``: as many short requests at once as the largest ``num_seqs`` bucket;
3. ``mixed``: ``batch - 1`` long-running decodes and, at the same time, one long-context request. That is the
   step that failed on 2026-12-12 (9 running requests with one context above 262,144 tokens: the first
   decode of the batch-16 / 524,288 graph allocated its output buffer on a core with nothing left).

It prints the used and free bytes of the fullest logical core (two physical cores share one 24 GiB HBM) and
exits 1 when the free bytes fall below ``--min-headroom-gib``, when a request fails, or when the server log
shows an allocation error. Past failures happened with 0.43 to 0.46 GiB nominally free, so the default
minimum is 0.5 GiB.

    python hbm_headroom.py --url http://localhost:8000 --model ergo --max-model-len 524288 --batch 32 \
        --log /nvme/logs/day/leg/server.log
    python hbm_headroom.py ... --monitor-json /tmp/neuron-monitor.json     # instead of sysfs
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

GIB = 2**30
MIN_PLAUSIBLE = 0.1  # a loaded server holds more than this share of a core's HBM
SYSFS_ROOT = "/sys/devices/virtual/neuron_device"
ALLOC_ERROR = re.compile(r"Failed to allocate DEVICE memory|nrt_tensor_allocate|Failed to allocate aligned")


# --------------------------------------------------------------------------------------- memory readers


def _counter(device_mem: str, name: str) -> int:
    """Bytes of one physical core: ``total`` (allocated now) or ``peak`` (most since the driver was loaded).

    ``<device_mem>/<name>`` is the sum the driver keeps; without it the categories below are added up. The
    third file of every counter, ``present``, is only the size of the latest change (8 KiB on a core that
    holds 21 GiB), so it must not be used for either.
    """
    paths = [os.path.join(device_mem, name)]
    if not os.path.exists(paths[0]):
        paths = glob.glob(os.path.join(device_mem, "*", name))
    out = 0
    for p in paths:
        with open(p) as f:
            out += int(f.read().split()[0])
    return out


def read_sysfs(root: str = SYSFS_ROOT, lnc: int = 2, name: str = "total") -> dict[str, int]:
    """Bytes per logical core from the driver's counters: ``{"nd0:lc0": bytes, ...}``."""
    used: dict[str, int] = {}
    pat = os.path.join(root, "neuron*", "neuron_core*", "stats", "memory_usage", "device_mem")
    for d in sorted(glob.glob(pat)):
        m = re.search(r"neuron(\d+)[/\\]neuron_core(\d+)", d)
        if not m:
            continue
        nd, core = int(m.group(1)), int(m.group(2))
        key = f"nd{nd}:lc{core // lnc}"
        used[key] = used.get(key, 0) + _counter(d, name)
    return used


def parse_neuron_monitor(doc: dict, lnc: int = 2) -> dict[str, int]:
    """Used bytes per logical core from one neuron-monitor report (``neuroncore_memory_usage`` per core).

    Core ids in the report are global. They are logical ids already when the report says so in
    ``neuron_hardware_info.logical_neuroncore_config`` (64 ids on a trn2.48xlarge), else physical ids, two
    per logical core. Processes that share a core add up.
    """
    if (doc.get("neuron_hardware_info") or {}).get("logical_neuroncore_config") == lnc:
        lnc = 1
    used: dict[str, int] = {}
    for rt in doc.get("neuron_runtime_data") or []:
        mem = ((rt.get("report") or {}).get("memory_used") or {}).get("neuron_runtime_used_bytes") or {}
        per_core = (mem.get("usage_breakdown") or {}).get("neuroncore_memory_usage") or {}
        for core, cats in per_core.items():
            lc = int(core) // lnc
            used[f"lc{lc}"] = used.get(f"lc{lc}", 0) + sum(int(v) for v in cats.values())
    return used


def read_monitor_json(path: str, lnc: int = 2) -> dict[str, int]:
    """Last complete JSON object of a file that neuron-monitor appends to (one report per line)."""
    last = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                try:
                    last = json.loads(line)
                except json.JSONDecodeError:
                    continue
    if last is None:
        raise RuntimeError(f"no neuron-monitor report in {path}")
    return parse_neuron_monitor(last, lnc)


def read_monitor_cmd(cmd: list[str], lnc: int = 2, timeout: float = 30.0) -> dict[str, int]:
    """First report printed by a command such as ``neuron-monitor``."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = p.stdout.readline()
            if not line:
                break
            if line.lstrip().startswith("{"):
                return parse_neuron_monitor(json.loads(line), lnc)
        raise RuntimeError(f"{cmd[0]} printed no report within {timeout:.0f} s")
    finally:
        p.kill()


def summarize_used(used: dict[str, int], hbm_gib: float) -> dict:
    """Fullest logical core and its free bytes."""
    if not used:
        raise RuntimeError("no device memory counters found (wrong box, or the runtime is not up)")
    core, top = max(used.items(), key=lambda kv: kv[1])
    if top < MIN_PLAUSIBLE * hbm_gib * GIB or top > 1.2 * hbm_gib * GIB:
        raise RuntimeError(f"implausible reading: the fullest core shows {top / GIB:.3f} of {hbm_gib:.0f} GiB; "
                           "no served model is that small or that large, so the counter is wrong or no server is up")
    return {"cores": len(used), "fullest": core, "used_bytes": top, "free_bytes": int(hbm_gib * GIB) - top,
            "used_gib": round(top / GIB, 3), "free_gib": round(hbm_gib - top / GIB, 3)}


# --------------------------------------------------------------------------------------- requests


def build_prompt(n_tokens: int, seed: int) -> list[int]:
    """``n_tokens`` ordinary token ids that differ between seeds (so the prefix cache cannot answer)."""
    return [1000 + (seed * 131 + i * 7919) % 50000 for i in range(n_tokens)]


def completion(url: str, model: str, prompt: list[int], max_tokens: int, timeout: float) -> dict:
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
                       "ignore_eos": True}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_parallel(jobs: list, timeout: float) -> list[dict]:
    """Run ``jobs`` (callables) at the same time; each result is ``{"ok": bool, "error": str | None}``."""
    results: list[dict] = [{} for _ in jobs]
    go = threading.Event()

    def work(i, fn):
        go.wait()
        try:
            fn()
            results[i] = {"ok": True, "error": None}
        except (urllib.error.URLError, OSError, ValueError, RuntimeError) as e:
            results[i] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    threads = [threading.Thread(target=work, args=(i, fn), daemon=True) for i, fn in enumerate(jobs)]
    for t in threads:
        t.start()
    go.set()
    for t in threads:
        t.join(timeout)
    for i, t in enumerate(threads):
        if t.is_alive():
            results[i] = {"ok": False, "error": "timeout"}
    return results


def plan_steps(a: argparse.Namespace) -> list[dict]:
    """The three steps as data: name, and the (prompt tokens, max tokens) of every request."""
    long_tokens = a.long_tokens or (a.max_model_len - a.max_tokens - 64)
    if long_tokens <= 0:
        raise ValueError("--max-model-len leaves no room for a long prompt")
    short = (a.short_tokens, a.max_tokens)
    return [
        {"name": "long", "requests": [(long_tokens, a.max_tokens)]},
        {"name": "full-batch", "requests": [short] * a.batch},
        {"name": "mixed", "requests": [(a.short_tokens, a.mixed_decode_tokens)] * (a.batch - 1)
         + [(long_tokens, a.max_tokens)]},
    ]


def scan_log(path: str | None, offset: int) -> tuple[list[str], int]:
    """Allocation errors written to the server log after ``offset``; returns (lines, new offset)."""
    if not path or not os.path.exists(path):
        return [], offset
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    hits = [ln for ln in data.decode("utf8", "replace").splitlines() if ALLOC_ERROR.search(ln)]
    return hits[:5], offset + len(data)


# --------------------------------------------------------------------------------------- run


def evaluate(snapshots: list[dict], steps: list[dict], min_headroom_gib: float) -> dict:
    worst = min(s["free_gib"] for s in snapshots)
    problems = []
    if worst < min_headroom_gib:
        problems.append(f"free memory fell to {worst:.3f} GiB, under the {min_headroom_gib} GiB minimum")
    for st in steps:
        failed = [r["error"] for r in st["results"] if not r["ok"]]
        if failed:
            problems.append(f"step {st['name']}: {len(failed)} request(s) failed, first: {failed[0]}")
        if st["alloc_errors"]:
            problems.append(f"step {st['name']}: allocation error in the server log: {st['alloc_errors'][0][:160]}")
    return {"min_free_gib": worst, "min_headroom_gib": min_headroom_gib, "problems": problems,
            "pass": not problems}


def make_reader(a: argparse.Namespace):
    if a.monitor_json:
        return lambda: read_monitor_json(a.monitor_json, a.lnc)
    if a.monitor_cmd:
        return lambda: read_monitor_cmd(a.monitor_cmd.split(), a.lnc)
    return lambda: read_sysfs(a.sysfs_root, a.lnc)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="ergo")
    p.add_argument("--max-model-len", type=int, default=524288)
    p.add_argument("--long-tokens", type=int, help="prompt length of the long request (default: the context less the output)")
    p.add_argument("--short-tokens", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--mixed-decode-tokens", type=int, default=2048, help="output length of the decodes kept running in step 3")
    p.add_argument("--batch", type=int, default=32, help="the largest num_seqs bucket")
    p.add_argument("--timeout", type=float, default=7200.0, help="seconds per step")
    p.add_argument("--hbm-gib", type=float, default=24.0)
    p.add_argument("--min-headroom-gib", type=float, default=0.5)
    p.add_argument("--lnc", type=int, default=2)
    p.add_argument("--sysfs-root", default=SYSFS_ROOT)
    p.add_argument("--monitor-json", help="file that neuron-monitor writes (last report is used)")
    p.add_argument("--monitor-cmd", help="command that prints a neuron-monitor report, e.g. 'neuron-monitor -c conf.json'")
    p.add_argument("--log", help="server log to scan for allocation errors")
    p.add_argument("--out", help="write the JSON report here")
    a = p.parse_args(argv)

    read = make_reader(a)
    steps_plan = plan_steps(a)
    log_off = os.path.getsize(a.log) if a.log and os.path.exists(a.log) else 0
    snapshots = [{"at": "ready", **summarize_used(read(), a.hbm_gib)}]
    print(f"ready: fullest core {snapshots[0]['fullest']} used {snapshots[0]['used_gib']} GiB, "
          f"free {snapshots[0]['free_gib']} GiB", flush=True)
    steps = []
    seed = int(time.time()) % 100000
    for plan in steps_plan:
        jobs = []
        for k, (n_prompt, n_out) in enumerate(plan["requests"]):
            seed += 1
            prompt = build_prompt(n_prompt, seed)
            jobs.append(lambda prompt=prompt, n_out=n_out: completion(a.url, a.model, prompt, n_out, a.timeout))
        t0 = time.time()
        results = run_parallel(jobs, a.timeout)
        snap = {"at": plan["name"], **summarize_used(read(), a.hbm_gib)}
        errs, log_off = scan_log(a.log, log_off)
        snapshots.append(snap)
        steps.append({"name": plan["name"], "requests": len(jobs), "seconds": round(time.time() - t0, 1),
                      "results": results, "alloc_errors": errs})
        print(f"{plan['name']}: {len(jobs)} requests in {steps[-1]['seconds']} s, fullest core {snap['fullest']} "
              f"used {snap['used_gib']} GiB, free {snap['free_gib']} GiB", flush=True)
        if errs or any(not r["ok"] for r in results):
            break
    verdict = evaluate(snapshots, steps, a.min_headroom_gib)
    report = {"snapshots": snapshots, "steps": steps, "verdict": verdict}
    if not (a.monitor_json or a.monitor_cmd):
        # The snapshots are taken between the steps. The driver's peak also holds what came and went inside one,
        # but it counts from the loading of the driver, so an earlier server may have set it: recorded, no verdict.
        report["peak_since_driver_load"] = summarize_used(read_sysfs(a.sysfs_root, a.lnc, "peak"), a.hbm_gib)
        print(f"peak since the driver was loaded: {report['peak_since_driver_load']['used_gib']} GiB on "
              f"{report['peak_since_driver_load']['fullest']} (recorded only)")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)
    print(("PASS" if verdict["pass"] else "FAIL") + f": lowest free {verdict['min_free_gib']:.3f} GiB "
          f"(minimum {a.min_headroom_gib})")
    for msg in verdict["problems"]:
        print("  " + msg)
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

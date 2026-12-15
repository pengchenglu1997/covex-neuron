# SPDX-License-Identifier: Apache-2.0
"""tools/hbm_headroom.py: memory readers, request plan, verdict, and one run against a fake server."""

import importlib.util
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools")
spec = importlib.util.spec_from_file_location("hbm_headroom", os.path.join(TOOLS, "hbm_headroom.py"))
hh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hh)
GIB = 2**30


def _write_core(root, nd, core, **cats):
    d = root / f"neuron{nd}" / f"neuron_core{core}" / "stats" / "memory_usage" / "device_mem"
    d.mkdir(parents=True, exist_ok=True)
    for cat, val in cats.items():
        (d / cat).mkdir(parents=True, exist_ok=True)
        (d / cat / "total").write_text(f"{val}\n")
        (d / cat / "present").write_text("4096\n")  # the latest change, not a size
        (d / cat / "peak").write_text(f"{val + GIB}\n")


# ------------------------------------------------------------------ readers


def test_sysfs_pairs_physical_cores_into_one_logical_core(tmp_path):
    _write_core(tmp_path, 0, 0, tensors=20 * GIB, model_code=GIB)
    _write_core(tmp_path, 0, 1, model_code=GIB, scratchpad=GIB // 2)
    _write_core(tmp_path, 0, 2, tensors=10 * GIB)
    _write_core(tmp_path, 0, 3)
    used = hh.read_sysfs(str(tmp_path), lnc=2)
    assert used == {"nd0:lc0": 22 * GIB + GIB // 2, "nd0:lc1": 10 * GIB}
    s = hh.summarize_used(used, 24.0)
    assert s["fullest"] == "nd0:lc0" and s["free_gib"] == 1.5


def test_sysfs_reads_the_drivers_own_sum_as_seen_on_a_trn2(tmp_path):
    """Values read on a trn2.48xlarge with a loaded server: the sum is a file next to the categories."""
    seen = {0: dict(total=22939037696, peak=23033810944, present=8192), 1: dict(total=647630848, peak=647659520, present=28672)}
    for core, files in seen.items():
        _write_core(tmp_path, 1, core, tensors=5 * GIB)  # the categories must not be added on top
        d = tmp_path / "neuron1" / f"neuron_core{core}" / "stats" / "memory_usage" / "device_mem"
        for name, val in files.items():
            (d / name).write_text(f"{val}\n")
    used = hh.read_sysfs(str(tmp_path), lnc=2)
    assert used == {"nd1:lc0": 22939037696 + 647630848}
    assert 2.0 < hh.summarize_used(used, 24.0)["free_gib"] < 2.1
    assert hh.read_sysfs(str(tmp_path), lnc=2, name="peak") == {"nd1:lc0": 23033810944 + 647659520}


@pytest.mark.parametrize("gib", [0.067, 44.0])
def test_a_reading_no_loaded_server_can_have_is_an_error(gib):
    with pytest.raises(RuntimeError, match="implausible"):
        hh.summarize_used({"nd0:lc0": int(gib * GIB)}, 24.0)


def test_empty_sysfs_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="no device memory counters"):
        hh.summarize_used(hh.read_sysfs(str(tmp_path)), 24.0)


MONITOR = {"neuron_runtime_data": [
    {"pid": 1, "report": {"memory_used": {"neuron_runtime_used_bytes": {"neuron_device": 1, "usage_breakdown": {
        "neuroncore_memory_usage": {
            "0": {"constants": 1, "model_code": GIB, "model_shared_scratchpad": 0, "runtime_memory": 0,
                  "tensors": 19 * GIB},
            "1": {"constants": 0, "model_code": GIB, "model_shared_scratchpad": 0, "runtime_memory": 5,
                  "tensors": 0},
            "2": {"constants": 0, "model_code": 2 * GIB, "model_shared_scratchpad": 0, "runtime_memory": 0,
                  "tensors": 0}}}}}}},
    {"pid": 2, "report": {"memory_used": {"neuron_runtime_used_bytes": {"usage_breakdown": {
        "neuroncore_memory_usage": {"2": {"tensors": GIB}}}}}}},
]}


def test_neuron_monitor_report_is_summed_per_logical_core():
    used = hh.parse_neuron_monitor(MONITOR, lnc=2)
    assert used == {"lc0": 21 * GIB + 6, "lc1": 3 * GIB}


def test_neuron_monitor_logical_core_ids_are_not_folded_again():
    doc = dict(MONITOR, neuron_hardware_info={"logical_neuroncore_config": 2, "neuroncore_per_device_count": 4})
    used = hh.parse_neuron_monitor(doc, lnc=2)
    assert used == {"lc0": 20 * GIB + 1, "lc1": GIB + 5, "lc2": 3 * GIB}


def test_monitor_json_file_uses_the_last_report(tmp_path):
    p = tmp_path / "mon.json"
    old = {"neuron_runtime_data": []}
    p.write_text(json.dumps(old) + "\nnot json\n" + json.dumps(MONITOR) + "\n")
    assert hh.read_monitor_json(str(p), 2)["lc1"] == 3 * GIB
    p.write_text("nothing\n")
    with pytest.raises(RuntimeError):
        hh.read_monitor_json(str(p))


def test_monitor_cmd_reads_the_first_report(tmp_path):
    script = tmp_path / "fake_monitor.py"
    script.write_text("import json,sys\nprint('banner')\nprint(json.dumps(%r))\n" % (MONITOR,))
    used = hh.read_monitor_cmd([sys.executable, str(script)], 2, timeout=20)
    assert used["lc0"] == 21 * GIB + 6


# ------------------------------------------------------------------ plan and verdict


def _args(**kw):
    base = dict(max_model_len=524288, long_tokens=None, short_tokens=1024, max_tokens=32, batch=32,
                mixed_decode_tokens=2048)
    base.update(kw)
    return type("A", (), base)()


def test_plan_has_the_failing_shape():
    long_step, full, mixed = hh.plan_steps(_args())
    assert long_step["requests"] == [(524288 - 32 - 64, 32)]
    assert len(full["requests"]) == 32 and all(r == (1024, 32) for r in full["requests"])
    assert len(mixed["requests"]) == 32
    assert sum(1 for r in mixed["requests"] if r[0] > 262144) == 1  # one context above the middle bucket
    assert sum(1 for r in mixed["requests"] if r[1] == 2048) == 31  # the rest keep decoding


def test_prompts_differ_between_seeds_and_have_the_requested_length():
    a, b = hh.build_prompt(300, 1), hh.build_prompt(300, 2)
    assert len(a) == 300 and a != b and min(a) >= 1000 and max(a) < 51000


def test_verdict_rules():
    snaps = [{"free_gib": 3.0}, {"free_gib": 0.4}]
    steps = [{"name": "long", "results": [{"ok": True, "error": None}], "alloc_errors": []}]
    v = hh.evaluate(snaps, steps, 0.5)
    assert not v["pass"] and "0.400" in v["problems"][0]
    assert hh.evaluate([{"free_gib": 3.0}], steps, 0.5)["pass"]
    bad = [{"name": "mixed", "results": [{"ok": False, "error": "500"}], "alloc_errors": ["Failed to allocate"]}]
    v = hh.evaluate([{"free_gib": 3.0}], bad, 0.5)
    assert len(v["problems"]) == 2


def test_log_scan_reads_only_new_lines(tmp_path):
    p = tmp_path / "server.log"
    p.write_text("fine\n")
    off = p.stat().st_size
    assert hh.scan_log(str(p), off) == ([], off)
    with open(p, "a") as f:
        f.write("ERROR TDRV:dmem_alloc_internal Failed to allocate DEVICE memory (8388608 bytes)\nok\n")
    hits, new = hh.scan_log(str(p), off)
    assert len(hits) == 1 and new == p.stat().st_size
    assert hh.scan_log(None, 0) == ([], 0)


# ------------------------------------------------------------------ whole run against a fake server


class FakeServer:
    """Accepts /v1/completions; each request may raise the fake device's used memory."""

    def __init__(self, sysfs_root, bump_gib=0.0, status=200, log=None):
        outer = self
        self.live = self.peak = 0
        self.lock = threading.Lock()
        self.prompt_lengths = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    outer.live += 1
                    outer.peak = max(outer.peak, outer.live)
                    outer.prompt_lengths.append(len(body["prompt"]))
                try:
                    threading.Event().wait(0.3)
                    if bump_gib and len(body["prompt"]) > 1000:
                        _write_core(sysfs_root, 0, 0, tensors=int((20 + bump_gib) * GIB))
                    if log is not None and bump_gib and status == 200 and bump_gib > 4:
                        with open(log, "a") as f:
                            f.write("TDRV:dmem_alloc_internal Failed to allocate DEVICE memory (8388608 bytes)\n")
                    payload = json.dumps({"choices": [{"text": "x"}]}).encode()
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                finally:
                    with outer.lock:
                        outer.live -= 1

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def _run(tmp_path, **srv):
    root = tmp_path / "sys"
    _write_core(root, 0, 0, tensors=20 * GIB)
    server = FakeServer(root, log=str(tmp_path / "server.log"), **srv)
    (tmp_path / "server.log").write_text("")
    out = tmp_path / "report.json"
    try:
        code = hh.main(["--url", server.url, "--sysfs-root", str(root), "--batch", "4", "--long-tokens", "2000",
                        "--short-tokens", "50", "--max-tokens", "4", "--mixed-decode-tokens", "16",
                        "--log", str(tmp_path / "server.log"), "--out", str(out), "--timeout", "30"])
    finally:
        server.close()
    return code, json.loads(out.read_text()), server


def test_run_passes_with_room(tmp_path):
    code, report, server = _run(tmp_path, bump_gib=1.0)
    assert code == 0 and report["verdict"]["pass"]
    assert [s["name"] for s in report["steps"]] == ["long", "full-batch", "mixed"]
    assert report["snapshots"][-1]["used_gib"] == 21.0
    assert report["peak_since_driver_load"]["used_gib"] == 22.0
    assert server.peak >= 4  # the full batch and the mixed step really ran together
    assert server.prompt_lengths.count(2000) == 2


def test_run_fails_when_the_long_request_leaves_no_room(tmp_path):
    code, report, _ = _run(tmp_path, bump_gib=3.7)
    assert code == 1
    assert report["verdict"]["min_free_gib"] == pytest.approx(0.3)


def test_run_fails_on_a_server_error_and_stops_early(tmp_path):
    code, report, _ = _run(tmp_path, status=500)
    assert code == 1
    assert len(report["steps"]) == 1 and "failed" in report["verdict"]["problems"][0]


def test_run_fails_on_an_allocation_error_in_the_log(tmp_path):
    code, report, _ = _run(tmp_path, bump_gib=4.5)
    assert code == 1
    assert any("allocation error" in p for p in report["verdict"]["problems"])

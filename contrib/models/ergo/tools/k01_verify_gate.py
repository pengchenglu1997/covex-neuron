#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device gate for K01 (VLLM_NEURON_ERGO_VERIFY_ATTN=block vs rows): a minutes-long smoke against a running server.

The switch is read when the decode graph is traced, so rows and block are two server starts. This tool talks to one
server's OpenAI-compatible HTTP API only (stdlib, no model code), so the same file runs on the box and in the local
test (test_k01_verify_gate.py, against a fake server). Two steps:

  1. ``record``: against a server started with the speculative configuration (K = 7 or 3) and one value of the switch,
     send fixed pseudo-random token-id prompts of several context lengths, greedy, at concurrency 1 and 4. Per prompt
     it stores the generated token ids and the top-2 logprob margin at every position, and times the decode: an
     untimed warm-up first (its time is stored, so an on-demand graph compile in the timed region shows as a timed
     request far slower than the warm-up), then ``--repeats`` timed pairs of requests (max_tokens=1 and max_tokens=N;
     per-token time = (t_N - t_1) / (N - 1), so prefill cancels and a repeat hits the prefix cache).
  2. ``compare ROWS.json BLOCK.json``: pass/fail.
       numerics: the block run must produce the rows tokens. The first divergence of a prompt is a flip; a flip where
                 the rows margin is below ``--tie-margin`` is a near-tie (reported, allowed); any other flip fails
                 (exit 1).
       time:     per context length and concurrency, block per-token time against rows. The gate to turn the default
                 to ``block``: block no slower than rows x ``--max-ratio-short`` at the shortest length and no
                 slower than rows x ``--max-ratio-long`` at the longest (exit 3). Mid lengths are reported (a gated
                 option once regressed at mid context and won at long context).
       errors:   a missing field, an HTTP error, records that cover different cells, fewer positions than asked
                 (exit 2).

Run on the box, after the server of each variant is up and warm (served buckets: DCP 8; both ends of the context range):

    VLLM_NEURON_ERGO_VERIFY_ATTN=rows  <server start>  then  python k01_verify_gate.py record --url URL --out rows.json
    VLLM_NEURON_ERGO_VERIFY_ATTN=block <server start>  then  python k01_verify_gate.py record --url URL --out block.json
    python k01_verify_gate.py compare rows.json block.json

Not shown by this tool: that the server really ran the block path (read the server log for the kernel call shapes, or
check the graph count), HBM, and anything about FP8 KV beyond what the server was started with.
Exit codes: 0 pass, 1 numerics fail, 2 error, 3 time gate fail.
"""

import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

FORMAT = "k01-gate-1"


class GateError(Exception):
    """A request failed or a response was malformed. Never a pass."""


def http_json(url, path, body, timeout):
    req = urllib.request.Request(
        url.rstrip("/") + path, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        raise GateError(f"{path}: HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}") from e
    except (urllib.error.URLError, OSError) as e:
        raise GateError(f"{path}: request failed: {e!r}") from e
    try:
        return json.loads(raw)
    except ValueError as e:
        raise GateError(f"{path}: response is not JSON: {raw[:200]!r}") from e


def make_prompt(length, seed, vocab_lo=1000, vocab_hi=30000):
    """A fixed pseudo-random token-id prompt (the same for every run with the same arguments)."""
    rng = random.Random(f"k01-{length}-{seed}")
    return [rng.randrange(vocab_lo, vocab_hi) for _ in range(length)]


def complete(url, prompt, n, timeout):
    """Greedy completion: (generated ids, margins) with margin = top1 - top2 logprob at each position."""
    body = {"prompt": prompt, "max_tokens": n, "temperature": 0, "logprobs": 2, "return_token_ids": True,
            "return_tokens_as_token_ids": True}
    resp = http_json(url, "/v1/completions", body, timeout)
    ch = resp.get("choices") if isinstance(resp, dict) else None
    if not isinstance(ch, list) or len(ch) != 1 or not isinstance(ch[0], dict):
        raise GateError("response has no single choice")
    ch = ch[0]
    ids, lp = ch.get("token_ids"), ch.get("logprobs")
    if not isinstance(ids, list) or not isinstance(lp, dict) or not isinstance(lp.get("top_logprobs"), list):
        raise GateError("response lacks token_ids or logprobs")
    tops = lp["top_logprobs"]
    if len(tops) != len(ids):
        raise GateError(f"{len(tops)} top_logprobs entries for {len(ids)} tokens")
    margins = []
    for i, d in enumerate(tops):
        vals = sorted((float(v) for v in d.values()), reverse=True) if isinstance(d, dict) else []
        if len(vals) < 2:
            raise GateError(f"position {i}: fewer than two candidate tokens, no margin")
        margins.append(vals[0] - vals[1])
    return [int(i) for i in ids], margins


def _timed(url, prompt, n, timeout):
    t0 = time.perf_counter()
    complete(url, prompt, n, timeout)
    return time.perf_counter() - t0


def _run_concurrent(fn, count):
    out, errs = [None] * count, []

    def target(i):
        try:
            out[i] = fn(i)
        except BaseException as e:  # surface thread failures
            errs.append(e)

    ts = [threading.Thread(target=target, args=(i,)) for i in range(count)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    return out


def record(url, lengths, concurrency, new_tokens, repeats, timeout, meta):
    cells = []
    for length in lengths:
        for c in concurrency:
            prompts = [make_prompt(length, i) for i in range(c)]
            t_warm = time.perf_counter()
            warm = _run_concurrent(lambda i: complete(url, prompts[i], new_tokens, timeout), c)  # untimed
            t_warm = time.perf_counter() - t_warm
            for i, w in enumerate(warm):
                if len(w[0]) != new_tokens:
                    raise GateError(f"length {length} c{c} prompt {i}: {len(w[0])} tokens, expected {new_tokens}")
            per_token = []
            for _ in range(repeats):
                t1 = max(_run_concurrent(lambda i: _timed(url, prompts[i], 1, timeout), c))
                tn = max(_run_concurrent(lambda i: _timed(url, prompts[i], new_tokens, timeout), c))
                per_token.append((tn - t1) / (new_tokens - 1))
            cells.append({"length": length, "concurrency": c, "output_ids": [w[0] for w in warm],
                          "margins": [w[1] for w in warm], "warmup_s": t_warm, "per_token_s": per_token,
                          "per_token_median_s": statistics.median(per_token)})
            print(f"length {length} c{c}: {statistics.median(per_token) * 1000:.1f} ms/token "
                  f"(repeats {[round(x * 1000, 1) for x in per_token]}), warm-up {t_warm:.1f} s", flush=True)
    return {"format": FORMAT, "meta": meta, "new_tokens": new_tokens, "cells": cells}


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise GateError(f"{path}: {e!r}") from e
    if d.get("format") != FORMAT or not d.get("cells"):
        raise GateError(f"{path}: not a {FORMAT} record")
    for cell in d["cells"]:
        for k in ("length", "concurrency", "output_ids", "margins", "per_token_median_s"):
            if k not in cell:
                raise GateError(f"{path}: a cell has no {k}")
        if len(cell["output_ids"]) != cell["concurrency"] or any(
                len(o) != len(m) or len(o) != d["new_tokens"] for o, m in zip(cell["output_ids"], cell["margins"])):
            raise GateError(f"{path}: length {cell['length']} c{cell['concurrency']}: wrong number of positions")
    return d


def compare(rows, block, tie_margin, max_ratio_short, max_ratio_long):
    """Returns (exit code, report lines)."""
    lines, code = [], 0
    rc = {(c["length"], c["concurrency"]): c for c in rows["cells"]}
    bc = {(c["length"], c["concurrency"]): c for c in block["cells"]}
    if rc.keys() != bc.keys() or rows["new_tokens"] != block["new_tokens"]:
        raise GateError(f"the two records cover different cells: {sorted(rc)} vs {sorted(bc)}")
    lengths = sorted({k[0] for k in rc})
    flips = []
    for key in sorted(rc):
        r, b = rc[key], bc[key]
        for i, (ro, bo) in enumerate(zip(r["output_ids"], b["output_ids"])):
            first = next((j for j, (x, y) in enumerate(zip(ro, bo)) if x != y), None)
            if first is None:
                continue
            tie = r["margins"][i][first] < tie_margin
            flips.append(tie)
            lines.append(f"length {key[0]} c{key[1]} prompt {i}: first divergence at position {first}, rows margin "
                         f"{r['margins'][i][first]:.3f} -> {'near-tie (allowed)' if tie else 'FLIP'}")
    if not all(flips):
        code = 1
    lines.append(f"numerics: {sum(len(c['output_ids']) for c in rc.values())} prompts, {len(flips)} divergences, "
                 f"{flips.count(False)} outside near-ties")
    slow = []
    for key in sorted(rc):
        ratio = bc[key]["per_token_median_s"] / rc[key]["per_token_median_s"]
        limit = max_ratio_short if key[0] == lengths[0] else max_ratio_long if key[0] == lengths[-1] else None
        lines.append(f"time length {key[0]} c{key[1]}: rows {rc[key]['per_token_median_s'] * 1000:.1f} ms/token, "
                     f"block {bc[key]['per_token_median_s'] * 1000:.1f} ms/token, ratio {ratio:.3f}"
                     + ("" if limit is None else f" (limit {limit})"))
        if limit is not None and ratio > limit:
            slow.append(key)
    if slow and code == 0:
        code = 3
    lines.append("RESULT " + {0: "pass", 1: "numerics fail", 3: "time gate fail"}[code]
                 + (f" (slower than the limit at {slow})" if slow else ""))
    return code, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("record")
    rp.add_argument("--url", required=True)
    rp.add_argument("--out", required=True)
    rp.add_argument("--lengths", type=int, nargs="+", default=[2048, 32768, 131072], help="prompt tokens")
    rp.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    rp.add_argument("--new-tokens", type=int, default=64)
    rp.add_argument("--repeats", type=int, default=3)
    rp.add_argument("--timeout", type=float, default=3600.0)
    rp.add_argument("--meta", nargs="*", default=[], help="key=value (switch value, K, commit) stored in the record")
    cp = sub.add_parser("compare")
    cp.add_argument("rows")
    cp.add_argument("block")
    cp.add_argument("--tie-margin", type=float, default=0.05, help="a rows top1-top2 logprob margin below this is a near-tie")
    cp.add_argument("--max-ratio-short", type=float, default=1.05)
    cp.add_argument("--max-ratio-long", type=float, default=1.0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record":
            if a.new_tokens < 2 or a.repeats < 1:
                raise GateError("--new-tokens must be >= 2 and --repeats >= 1")
            rec = record(a.url, sorted(a.lengths), a.concurrency, a.new_tokens, a.repeats, a.timeout,
                         dict(m.split("=", 1) for m in a.meta))
            with open(a.out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(rec, f)
            return 0
        code, lines = compare(load(a.rows), load(a.block), a.tie_margin, a.max_ratio_short, a.max_ratio_long)
        print("\n".join(lines))
        return code
    except GateError as e:
        print(f"ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

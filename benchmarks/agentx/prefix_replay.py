#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prefix-cache replay of a recorded AgentX run (CPU only, no vLLM import).

Replays the prompt blocks of the requests of a recorded run through an LRU prefix
cache of a given size, optionally with an unbounded second tier behind it, and reports
the hit rate and the tokens evicted while their hash was valid. It answers one
question: how much of the prompt would a cache of size X have served, given the
order in which the recorded server actually ran the requests. It does not model
scheduling, so it says nothing about TTFT (see "Calibration" below).

Inputs
  --corpus   directory with the AgentX corpus (.arrow files); each request has one hash
             id per 64-token block. Ids are local to a source trace, so the trace id is
             part of the block key.
  --run      a run directory laid out as ``artifacts/profile_export.jsonl`` plus,
             optionally, ``metrics_before.txt`` and ``metrics_after.txt`` (server
             metrics scraped around the run; used to print the measured counter hit rate
             next to the replay). May be given several times.
  --pool-tokens  device pool sizes in tokens (default 2332374 3970000). Every size is
             replayed, but only the size the run actually had is compared with the
             counters.
  --run-pool-tokens  the pool size of the recorded runs (default 2332374). The
             reproduce / does-not-reproduce verdict is printed for this size only; other
             sizes are labelled "what-if, no device counter to compare".

Approximation in the request-to-corpus mapping (read this before the numbers)
  The run records do not carry the corpus request they replayed, only its trace id,
  outer entry index and measured input length. Each record is therefore mapped to the
  request of the same trace and outer entry whose corpus input length plus a guessed
  chat-template overhead (``isl_extra = 100`` tokens) is nearest to the recorded input
  length. The 100 is a guess, not a measurement. In a subagent entry, which holds
  several inner requests, a wrong pick gives the record the hash ids of a sibling
  request. This is a likely cause of any gap between the replay and the device counters.

Model (the same rules as the engine's block pool)
  * 64-token blocks. A request's lookup happens when its first token is out
    (``start + time_to_first_token``; the end time if the record has no first token);
    the lookup covers at most ``(isl - 1) // 64`` blocks, and the hit is the longest
    cached prefix rounded down to 256 tokens (decode context parallel).
  * Blocks of a running request are pinned (not evictable) until its end time; the
    blocks for its output tokens are pinned too, as ``ceil(osl / 64)`` private blocks.
  * When a request ends its blocks join the free queue at the most-recently-used end,
    last block first (so a prefix outlives its tail). New blocks take the least recently
    used free blocks; a block taken while it still has a valid hash is an eviction.
  * Tier 2 (``--tier2``): an evicted block moves to an unbounded set; a lookup may
    continue through tier-2 blocks after the device blocks, and those blocks are
    reloaded to the device (no transfer time or copy cost is charged).
  * The pool is empty at the first record; the recorded warmup requests are replayed
    first. If the pinned blocks alone exceed the pool the replay does not fail: the
    overflow is counted (``overflow_events``).

Calibration
  The replay is driven by the recorded run's own timestamps, so the request order is
  the device's order. It is compared with the measured counters
  (``vllm:prefix_cache_hits_total`` / ``..._queries_total``) of the same run. The
  tolerance is fixed here before any run is looked at: a replay "reproduces" the counter
  rate when the absolute difference is at most ``TOLERANCE``. The counter window
  of a run is not recorded, so both windows are printed (all records, and profiling
  records only) and the one whose query count is nearer to the counter's is marked.
  An earlier scheduler replay predicted TTFT 126-163 s where the device gave 1,037 s. Do
  not take a TTFT from this script, and do not take one from any replay that has not
  reproduced the device counters.

Example
  python benchmarks/agentx/prefix_replay.py --corpus DATA_DIR --run RUN_DIR \\
      --pool-tokens 2332374 3970000 --tier2 --json out.json
"""

import argparse
import collections
import glob
import json
import math
import os
import sys

BLOCK = 64
ALIGN_BLOCKS = 4  # 256 tokens: decode context parallel 8 x 32-token granule
TOLERANCE = 0.03
DEFAULT_RUN_POOL = 2_332_374  # pool of the runs whose counters are compared
DEFAULT_POOLS = (DEFAULT_RUN_POOL, 3_970_000)
MAPPING_NOTE = (
    "mapping is approximate: each record is matched to the corpus request of its trace "
    "and outer entry by nearest input length plus a guessed 100 chat-template tokens; "
    "a likely cause of any calibration gap"
)


def _loads(x):
    return json.loads(x) if isinstance(x, str) else x


def load_run(path):
    """Records of ``artifacts/profile_export.jsonl``, sorted by start time."""
    recs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            m, me = r["metadata"], r.get("metrics") or {}

            def val(key):
                return (me.get(key) or {}).get("value")

            isl = val("input_sequence_length") or (me.get("error_isl") or {}).get(
                "value"
            )
            if isl is None:
                continue
            start = m["request_start_ns"] / 1e9
            end = (m.get("request_end_ns") or m["request_start_ns"]) / 1e9
            ttft = val("time_to_first_token")
            first = start + ttft / 1e3 if ttft else end
            recs.append(
                dict(
                    trace=m["source_trace_id"],
                    outer=m["source_outer_idx"],
                    isl=int(isl),
                    osl=int(val("output_sequence_length") or 1),
                    start=start,
                    first=min(max(first, start), end - 1e-6),
                    end=end,
                    phase=m.get("benchmark_phase"),
                )
            )
    recs.sort(key=lambda r: r["start"])
    return recs


def load_corpus(corpus_dir, wanted):
    """{trace id: {outer entry index: [(input tokens, hash ids)]}} for the wanted traces."""
    try:
        import pyarrow as pa
    except ImportError:
        sys.exit("prefix_replay.py needs the pyarrow package to read the corpus: pip install pyarrow")

    out = {}
    for f in sorted(glob.glob(os.path.join(corpus_dir, "**", "*.arrow"), recursive=True)):
        with pa.memory_map(f) as src:
            table = pa.ipc.open_stream(src).read_all()
        for row in table.to_pylist():
            if row["id"] not in wanted:
                continue
            entries = {}
            for ei, q in enumerate(map(_loads, row["requests"])):
                if q.get("type") == "subagent":
                    inner = [_loads(x) for x in q["requests"]]
                else:
                    inner = [q]
                entries[ei] = [
                    (
                        x.get("in") or BLOCK * len(x.get("hash_ids") or []),
                        tuple(x.get("hash_ids") or ()),
                    )
                    for x in inner
                ]
            out[row["id"]] = entries
    return out


def attach_blocks(recs, corpus, isl_extra=100):
    """Give each record the hash ids of the corpus request it replays: the request of
    its outer entry whose input length (plus the chat-template tokens) is nearest to the
    recorded prompt length. Returns the records that could be mapped and the number
    that could not."""
    mapped, missing = [], 0
    for r in recs:
        cand = corpus.get(r["trace"], {}).get(r["outer"])
        if not cand:
            missing += 1
            continue
        _, ids = min(cand, key=lambda c: abs(r["isl"] - c[0] - isl_extra))
        r = dict(r)
        r["ids"] = tuple((r["trace"], h) for h in ids)
        mapped.append(r)
    return mapped, missing


def _pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def replay(reqs, pool_tokens, tier2=False):
    """LRU prefix cache over ``reqs`` (records with ``ids``), pool of ``pool_tokens``.

    Returns per-request results (``hit_tokens`` and ``tier2_tokens``, in the order of
    ``reqs``) and totals.
    """
    pool = pool_tokens // BLOCK
    ref = {}  # block key -> number of running requests holding it
    lru = collections.OrderedDict()  # block key -> time it joined the free queue
    second = set()
    private = 0
    held = {}  # request index -> (held keys, private blocks)
    ev = []
    for i, r in enumerate(reqs):
        ev.append((r["first"], 1, i))
        ev.append((r["end"], 0, i))  # at equal times a request ends before another starts
    ev.sort()
    evicted = 0
    ages = []
    overflow = 0
    results = [None] * len(reqs)
    for t, kind, i in ev:
        r = reqs[i]
        if kind == 0:
            if i not in held:  # end of a request that never started cannot happen; guard
                continue
            keys, priv = held.pop(i)
            for k in reversed(keys):
                c = ref[k] - 1
                if c:
                    ref[k] = c
                else:
                    del ref[k]
                    lru[k] = t
            private -= priv
            continue
        ids = r["ids"]
        limit = min(len(ids), max(0, (r["isl"] - 1) // BLOCK))
        n = 0
        while n < limit and (
            ids[n] in ref or ids[n] in lru or (tier2 and ids[n] in second)
        ):
            n += 1
        keep = n // ALIGN_BLOCKS * ALIGN_BLOCKS
        keys = []
        t2_blocks = 0
        for k in ids[:keep]:
            if k in ref:
                ref[k] += 1
            elif k in lru:
                del lru[k]
                ref[k] = 1
            else:
                second.discard(k)
                t2_blocks += 1
                ref[k] = 0  # filled below, after the free blocks are made
            keys.append(k)
        new = [k for k in ids[keep:]]
        priv = math.ceil(r["osl"] / BLOCK)
        need = sum(1 for k in new if k not in ref and k not in lru) + t2_blocks + priv
        # Free blocks of the pool: pool - pinned - private - cached-free. Evict from
        # the least recently used end until the new blocks fit.
        pinned = sum(1 for k in ref if ref[k] > 0) + private
        while pinned + len(lru) + need > pool and lru:
            k, since = lru.popitem(last=False)
            evicted += 1
            ages.append(t - since)
            if tier2:
                second.add(k)
        if pinned + len(lru) + need > pool:
            overflow += 1
        for k in ids[:keep]:
            if ref[k] == 0:
                ref[k] = 1
        for k in new:
            if k in ref:
                ref[k] += 1
            elif k in lru:
                del lru[k]
                ref[k] = 1
            else:
                ref[k] = 1
            keys.append(k)
        private += priv
        held[i] = (keys, priv)
        results[i] = (keep * BLOCK, t2_blocks * BLOCK)
    return results, dict(
        evicted_blocks=evicted,
        evicted_tokens=evicted * BLOCK,
        evict_age_p50_s=_pct(ages, 0.5),
        evict_age_p90_s=_pct(ages, 0.9),
        overflow_events=overflow,
    )


def summarize(reqs, results, totals, phases=None):
    """Hit rate over the requests of the given phases (None: all)."""
    q = h = t2 = n = 0
    for r, res in zip(reqs, results):
        if res is None or (phases is not None and r["phase"] not in phases):
            continue
        n += 1
        q += r["isl"]
        h += res[0]
        t2 += res[1]
    return dict(
        requests=n,
        queries=q,
        hit_tokens=h,
        hit_rate=h / q if q else None,
        tier2_hit_tokens=t2,
        tier2_hit_share=t2 / q if q else None,
        **totals,
    )


def read_counters(run_dir):
    """(queries, hits) deltas of the prefix cache counters of a run, or None."""
    vals = []
    for name in ("metrics_before.txt", "metrics_after.txt"):
        path = os.path.join(run_dir, name)
        if not os.path.exists(path):
            return None
        got = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                for key in ("queries", "hits"):
                    if line.startswith("vllm:prefix_cache_%s_total" % key):
                        got[key] = float(line.rsplit(None, 1)[1])
        if len(got) != 2:
            return None
        vals.append(got)
    return dict(
        queries=vals[1]["queries"] - vals[0]["queries"],
        hits=vals[1]["hits"] - vals[0]["hits"],
        queries_before=vals[0]["queries"],
    )


def run_one(run_dir, corpus_dir, pools, tier2):
    recs = load_run(os.path.join(run_dir, "artifacts", "profile_export.jsonl"))
    corpus = load_corpus(corpus_dir, {r["trace"] for r in recs})
    reqs, missing = attach_blocks(recs, corpus)
    out = dict(
        run=run_dir,
        records=len(recs),
        mapped=len(reqs),
        unmapped=missing,
        counters=read_counters(run_dir),
        rows=[],
    )
    for pool in pools:
        for with_tier in (False, True) if tier2 else (False,):
            results, totals = replay(reqs, pool, tier2=with_tier)
            for window, phases in (("all", None), ("profiling", {"profiling"})):
                row = summarize(reqs, results, totals, phases)
                row.update(pool_tokens=pool, tier2=with_tier, window=window)
                out["rows"].append(row)
    c = out["counters"]
    if c:
        c["hit_rate"] = c["hits"] / c["queries"] if c["queries"] else None
        base = [r for r in out["rows"] if not r["tier2"]]
        for r in base:
            r["query_gap"] = r["queries"] - c["queries"]
        for r in base:
            r["diff_vs_counter"] = (
                r["hit_rate"] - c["hit_rate"] if r["hit_rate"] is not None else None
            )
    return out


def print_report(res, run_pool=DEFAULT_RUN_POOL):
    c = res["counters"]
    print("\nNote: " + MAPPING_NOTE)
    print("\nrun %s: %d records, %d mapped, %d unmapped" % (
        res["run"], res["records"], res["mapped"], res["unmapped"]))
    if c:
        print("  counters: queries %.0f hits %.0f hit rate %.3f (queries before the run: %.0f)" % (
            c["queries"], c["hits"], c["hit_rate"], c["queries_before"]))
    print("  %-10s %-10s %-5s %9s %12s %8s %8s %12s %9s" % (
        "pool", "window", "tier2", "requests", "queries", "hit", "tier2", "evicted tok", "age p50 s"))
    for r in res["rows"]:
        print("  %-10d %-10s %-5s %9d %12d %8.3f %8.3f %12d %9s" % (
            r["pool_tokens"], r["window"], "yes" if r["tier2"] else "no",
            r["requests"], r["queries"], r["hit_rate"] or 0.0, r["tier2_hit_share"] or 0.0,
            r["evicted_tokens"],
            "-" if r["evict_age_p50_s"] is None else "%.0f" % r["evict_age_p50_s"]))
    if c:
        base = [r for r in res["rows"] if not r["tier2"]]
        for r in base:
            r["window_nearer"] = False
        nearest = min(base, key=lambda r: abs(r["query_gap"]))
        for r in base:
            if r["window"] == nearest["window"]:
                r["window_nearer"] = True
        print("  counter window nearest by query count: %s (gap %+d queries)" % (
            nearest["window"], nearest["query_gap"]))
        for r in base:
            if r["window"] != nearest["window"]:
                continue
            if r["pool_tokens"] != run_pool:
                print("    pool %d: replay %.3f, what-if, no device counter to compare "
                      "(the run had pool %d)" % (r["pool_tokens"], r["hit_rate"], run_pool))
                continue
            verdict = "reproduces" if abs(r["diff_vs_counter"]) <= TOLERANCE else "does not reproduce"
            print("    pool %d: replay %.3f, counter %.3f, diff %+.3f -> %s (tolerance %.2f)" % (
                r["pool_tokens"], r["hit_rate"], c["hit_rate"], r["diff_vs_counter"], verdict, TOLERANCE))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--pool-tokens", type=int, nargs="+", default=list(DEFAULT_POOLS))
    ap.add_argument("--run-pool-tokens", type=int, default=DEFAULT_RUN_POOL,
                    help="pool size of the recorded runs; the only size compared with counters")
    ap.add_argument("--tier2", action="store_true", help="also run with an unbounded second tier")
    ap.add_argument("--json", help="write the results to this file")
    a = ap.parse_args(argv)
    results = [run_one(r, a.corpus, a.pool_tokens, a.tier2) for r in a.run]
    for res in results:
        print_report(res, a.run_pool_tokens)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

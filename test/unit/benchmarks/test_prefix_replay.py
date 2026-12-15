# SPDX-License-Identifier: Apache-2.0
"""Tests for benchmarks/agentx/prefix_replay.py (pure Python, no vLLM, no corpus)."""

import importlib.util
import pathlib

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[3] / "benchmarks/agentx/prefix_replay.py"
spec = importlib.util.spec_from_file_location("prefix_replay", SCRIPT)
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)

B = pr.BLOCK


def req(ids, start, end, osl=1, phase="profiling", trace="t"):
    """A record whose prompt is len(ids) blocks plus one token (so every block can be hit)."""
    return dict(
        trace=trace,
        ids=tuple((trace, h) for h in ids),
        isl=len(ids) * B + 1,
        osl=osl,
        start=start,
        first=start + 0.5,
        end=end,
        phase=phase,
    )


def run(reqs, pool_blocks, tier2=False):
    return pr.replay(reqs, pool_blocks * B, tier2=tier2)


def test_second_request_hits_whole_blocks_rounded_to_256_tokens():
    a = ["a%d" % i for i in range(8)]
    results, totals = run([req(a, 0, 1), req(a, 2, 3)], pool_blocks=64)
    assert results[0] == (0, 0)
    assert results[1] == (8 * B, 0)  # 8 blocks = 512 tokens, a multiple of 256
    assert totals["evicted_tokens"] == 0
    shared6 = a[:6] + ["x", "y"]
    results, _ = run([req(a, 0, 1), req(shared6, 2, 3)], pool_blocks=64)
    assert results[1] == (4 * B, 0)  # 6 matching blocks round down to 4 = 256 tokens


def test_lookup_never_covers_the_last_prompt_token():
    a = ["a%d" % i for i in range(4)]
    r2 = req(a, 2, 3)
    r2["isl"] = 4 * B  # the prompt ends exactly on a block boundary
    results, _ = run([req(a, 0, 1), r2], pool_blocks=64)
    assert results[1] == (0, 0)  # 3 blocks are looked up: rounded down to 0


def test_lru_takes_the_oldest_prefix_and_its_tail_first():
    a = ["a%d" % i for i in range(4)]
    b = ["b%d" % i for i in range(4)]
    c = ["c%d" % i for i in range(4)]
    # 12 blocks; each request holds 4 prompt blocks + 1 output block while it runs.
    reqs = [req(a, 0, 1), req(b, 2, 3), req(c, 4, 5), req(a, 6, 7)]
    # A, B cached (8 free); C needs 5, 13 > 12: one eviction, A's last block.
    _, three = run(reqs[:3], pool_blocks=12)
    assert three["evicted_blocks"] == 1
    assert three["evict_age_p50_s"] == pytest.approx(4.5 - 1)  # A freed at 1, C looked up at 4.5
    results, totals = run(reqs, pool_blocks=12)
    # A's tail block went first, so only 3 of its 4 blocks match: rounded down to 0.
    assert results[3] == (0, 0)
    assert totals["evict_age_p50_s"] is not None


def test_unbounded_second_tier_returns_evicted_blocks():
    a = ["a%d" % i for i in range(4)]
    b = ["b%d" % i for i in range(4)]
    c = ["c%d" % i for i in range(4)]
    reqs = [req(a, 0, 1), req(b, 2, 3), req(c, 4, 5), req(a, 6, 7)]
    results, _ = run(reqs, pool_blocks=12, tier2=True)
    assert results[3] == (4 * B, B)  # all four blocks; the evicted one came from tier 2


def test_running_requests_are_pinned_and_overflow_is_counted():
    a = ["a%d" % i for i in range(4)]
    b = ["b%d" % i for i in range(4)]
    c = ["c%d" % i for i in range(4)]
    reqs = [req(a, 0, 100), req(b, 1, 100), req(c, 2, 100)]
    _, totals = run(reqs, pool_blocks=12)
    assert totals["evicted_blocks"] == 0  # nothing is free to evict
    assert totals["overflow_events"] == 1  # the third request does not fit


def test_blocks_of_two_traces_do_not_collide():
    ids = ["h%d" % i for i in range(4)]
    reqs = [req(ids, 0, 1, trace="t1"), req(ids, 2, 3, trace="t2")]
    results, _ = run(reqs, pool_blocks=64)
    assert results[1] == (0, 0)


def test_summarize_filters_phases():
    a = ["a%d" % i for i in range(8)]
    reqs = [req(a, 0, 1, phase="warmup"), req(a, 2, 3)]
    results, totals = run(reqs, pool_blocks=64)
    everything = pr.summarize(reqs, results, totals)
    profiling = pr.summarize(reqs, results, totals, {"profiling"})
    assert everything["requests"] == 2 and profiling["requests"] == 1
    assert profiling["hit_rate"] == pytest.approx(8 * B / (8 * B + 1))
    assert everything["hit_rate"] == pytest.approx(8 * B / (2 * (8 * B + 1)))


def test_attach_blocks_picks_the_nearest_input_length():
    corpus = {"t": {3: [(1000, ("p", "q")), (5000, ("r", "s", "u"))]}}
    recs = [
        dict(trace="t", outer=3, isl=5100 + 5),
        dict(trace="t", outer=9, isl=10),
        dict(trace="zz", outer=3, isl=10),
    ]
    mapped, missing = pr.attach_blocks(recs, corpus)
    assert missing == 2
    assert mapped[0]["ids"] == (("t", "r"), ("t", "s"), ("t", "u"))


def test_read_counters(tmp_path):
    def metrics(q, h):
        return (
            'vllm:prefix_cache_queries_total{engine="0"} %s\n'
            'vllm:prefix_cache_hits_total{engine="0"} %s\n'
            'vllm:external_prefix_cache_queries_total{engine="0"} 0.0\n' % (q, h)
        )

    (tmp_path / "metrics_before.txt").write_text(metrics("1000.0", "100.0"))
    (tmp_path / "metrics_after.txt").write_text(metrics("3.0e+03", "6.0e+02"))
    c = pr.read_counters(str(tmp_path))
    assert (c["queries"], c["hits"], c["queries_before"]) == (2000.0, 500.0, 1000.0)
    assert pr.read_counters(str(tmp_path / "missing")) is None


def test_missing_pyarrow_exits_with_one_line(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "pyarrow":
            raise ImportError("no pyarrow")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(SystemExit) as e:
        pr.load_corpus("nowhere", {"t"})
    assert "pyarrow" in str(e.value) and "\n" not in str(e.value)


def test_verdict_only_for_the_pool_the_run_had(capsys):
    rows = []
    for pool in (2_332_374, 3_970_000):
        rows.append(dict(pool_tokens=pool, window="all", tier2=False, requests=1,
                         queries=100, hit_rate=0.5, tier2_hit_share=0.0,
                         evicted_tokens=0, evict_age_p50_s=None, query_gap=0,
                         diff_vs_counter=0.0))
    res = dict(run="r", records=1, mapped=1, unmapped=0, rows=rows,
               counters=dict(queries=100, hits=50, hit_rate=0.5, queries_before=0))
    pr.print_report(res)
    out = capsys.readouterr().out
    assert "pool 2332374: replay 0.500, counter 0.500" in out and "reproduces" in out
    assert "pool 3970000: replay 0.500, what-if, no device counter to compare" in out
    assert out.count("reproduces") == 1
    assert "approximate" in out

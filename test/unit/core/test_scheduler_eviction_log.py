# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the eviction / admission log (``VLLM_NEURON_EVICTION_LOG``).

Off (the default): no file, nothing wrapped, and the schedule is the same as with the log on.
On: one ``evict`` line per step that reused cached blocks, with the count and the idle age
of those blocks, and one ``admit`` line per request with the time it waited, whether the
waiting order promoted it for its age, and its uncached tokens.

Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import json

import pytest

pytest.importorskip("vllm")

from test_scheduler_prefill_decode_interleave import (  # same folder (rootdir import)
    run_async_until_idle,
    run_until_idle,
    step,
)
from test_scheduler_ttft_guard import (  # noqa: F401  (model_dir is a fixture)
    LENGTHS,
    MAX_TOKENS,
    aged,
    finish,
    make_request,
    make_scheduler,
    model_dir,
    order,
    queue,
    tokens,
)
from vllm_neuron.vllm.core.eviction_log import EvictionLog

ENV = "VLLM_NEURON_EVICTION_LOG"


@pytest.fixture(autouse=True)
def no_log_by_default(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def of_type(lines, kind):
    return [x for x in lines if x["type"] == kind]


# ---------------------------------------------------------------- off


def test_off_writes_nothing_and_wraps_nothing(model_dir, tmp_path, monkeypatch):
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    s = make_scheduler(model_dir, num_blocks=64)
    assert s._eviction_log is None
    pool = s.kv_cache_manager.block_pool
    assert not hasattr(pool.get_new_blocks, "_eviction_log_owner")
    assert not hasattr(pool.free_blocks, "_eviction_log_owner")
    for i in range(4):
        finish(s, make_request(f"r{i}", tokens(i, 320), 1))
    assert list(work.iterdir()) == []


def trace_of(s, async_scheduling):
    """Run the mixed workload; return what each schedule() call decided."""
    seen = []
    orig = s.schedule

    def recording(*a, **k):
        out = orig(*a, **k)
        seen.append(
            (
                sorted(out.num_scheduled_tokens.items()),
                [(n.req_id, n.num_computed_tokens, n.block_ids) for n in out.scheduled_new_reqs],
                list(out.finished_req_ids),
            )
        )
        return out

    s.schedule = recording
    for i, (pl, mt) in enumerate(zip(LENGTHS, MAX_TOKENS)):
        s.add_request(make_request(f"r{i}", tokens(i // 2, pl), mt))
    if async_scheduling:
        run_async_until_idle(s)
    else:
        run_until_idle(s)
    return seen


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_on_gives_the_same_schedule_as_off(
    model_dir, tmp_path, monkeypatch, async_scheduling
):
    options = dict(
        num_blocks=400,
        async_scheduling=async_scheduling,
        waiting_order="uncached_first",
        waiting_order_age_s=3,
        prefix_refresh_s=0.5,
    )
    off = trace_of(make_scheduler(model_dir, **options), async_scheduling)
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv(ENV, str(log))
    on_sched = make_scheduler(model_dir, **options)
    assert on_sched._eviction_log is not None
    on = trace_of(on_sched, async_scheduling)
    assert on == off
    lines = read(log)
    assert of_type(lines, "evict"), "the workload must force evictions"
    assert len(of_type(lines, "admit")) == len(LENGTHS)


# ---------------------------------------------------------------- evictions


def test_eviction_line_counts_blocks_and_idle_age(model_dir, tmp_path, monkeypatch):
    log = tmp_path / "out" / "log.jsonl"  # the directory is created
    monkeypatch.setenv(ENV, str(log))
    # 64 blocks, one is the null block: A, B and C take 20 blocks each (the one
    # output token needs no block), so 3 blocks were never used.
    s = make_scheduler(model_dir, num_blocks=64)
    for i, rid in enumerate("ABC"):
        s.test_clock[0] = 10.0 * i
        finish(s, make_request(rid, tokens(i + 1, 320), 1))
    assert not log.exists() or not of_type(read(log), "evict")
    # D needs 20 blocks: the 3 never-used ones, then 17 of A's cached blocks.
    s.test_clock[0] = 100.0
    finish(s, make_request("D", tokens(4, 320), 1))
    lines = read(log)
    header = of_type(lines, "header")
    assert header == [{"type": "header", "block_size": 16, "num_blocks": 64}]
    # D's prompt is prefilled in chunks, so the evictions come in more than one step.
    evs = of_type(lines, "evict")
    assert len(evs) >= 2
    assert sum(e["blocks"] for e in evs) == 17
    assert all(e["tokens"] == e["blocks"] * 16 for e in evs)
    assert all(e["age_unknown"] == 0 for e in evs)
    # A finished at clock 0 and D arrived at 100: idle age 100 s for every block.
    for e in evs:
        assert e["age_s"] == {"min": 100.0, "p50": 100.0, "mean": 100.0, "max": 100.0}
        assert e["t"] == 100.0
        assert e["free_blocks"] is not None
    assert [e["step"] for e in evs] == sorted({e["step"] for e in evs})
    # D took A's last 17 blocks (the tail of a prefix goes first), so A keeps its
    # first 3; B is whole (a lookup never hits the last token: 319 // 16 blocks).
    a2 = make_request("A2", tokens(1, 320), 1)
    b2 = make_request("B2", tokens(2, 320), 1)
    hit = lambda r: s.kv_cache_manager.coordinator.find_longest_cache_hit(  # noqa: E731
        r.block_hashes, r.num_tokens - 1
    )[1]
    assert hit(a2) == 3 * 16
    assert hit(b2) == 304


def test_ages_differ_per_block(model_dir, tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv(ENV, str(log))
    s = make_scheduler(model_dir, num_blocks=64)
    for i, rid in enumerate("ABC"):
        s.test_clock[0] = 10.0 * i  # A at 0, B at 10, C at 20
        finish(s, make_request(rid, tokens(i + 1, 320), 1))
    s.test_clock[0] = 100.0
    # E needs 40 blocks: the 3 never-used ones, 20 of A (age 100), 17 of B (age 90).
    finish(s, make_request("E", tokens(5, 640), 1))
    evs = of_type(read(log), "evict")
    assert sum(e["blocks"] for e in evs) == 37
    assert max(e["age_s"]["max"] for e in evs) == 100.0
    assert min(e["age_s"]["min"] for e in evs) == 90.0
    mean = sum(e["blocks"] * e["age_s"]["mean"] for e in evs) / 37
    assert mean == pytest.approx((20 * 100 + 17 * 90) / 37, abs=1e-2)


def test_no_line_without_evictions(model_dir, tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv(ENV, str(log))
    s = make_scheduler(model_dir, num_blocks=4096)
    finish(s, make_request("A", tokens(1, 320), 1))
    lines = read(log)
    assert of_type(lines, "evict") == []
    assert len(of_type(lines, "admit")) == 1


# ---------------------------------------------------------------- admissions


def test_admit_record_waited_hit_and_uncached(model_dir, tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv(ENV, str(log))
    s = make_scheduler(model_dir, max_num_seqs=1, num_seqs_buckets=[1])
    # P is cached first, so Q (P's prompt plus 32 tokens) hits 320 tokens.
    finish(s, make_request("P", tokens(1, 320), 1))
    q = make_request("Q", tokens(1, 320) + [5] * 32, 1)
    s.add_request(q)
    run_until_idle(s)
    admits = {x["req"]: x for x in of_type(read(log), "admit")}
    assert set(admits) == {"P", "Q"}
    assert admits["P"]["prompt_tokens"] == 320
    assert admits["P"]["hit_tokens"] == 0
    assert admits["P"]["uncached_tokens"] == 320
    assert admits["Q"]["prompt_tokens"] == 352
    assert admits["Q"]["hit_tokens"] == 320  # P's 20 full blocks
    assert admits["Q"]["uncached_tokens"] == 32
    assert admits["P"]["aged_promoted"] is False


def test_waited_seconds(model_dir, tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv(ENV, str(log))
    s = make_scheduler(model_dir, max_num_seqs=1, num_seqs_buckets=[1])
    clocks = []
    orig = s.schedule

    def tick(*a, **k):
        s.test_clock[0] += 10.0
        clocks.append(s.test_clock[0])
        return orig(*a, **k)

    s.schedule = tick
    s.add_request(make_request("R", tokens(0, 64), 6))
    step(s)  # R is admitted at the first call
    s.add_request(make_request("W", tokens(3, 64), 1))
    first_call_after_arrival = len(clocks) + 1
    run_until_idle(s)
    admits = {x["req"]: x for x in of_type(read(log), "admit")}
    assert admits["R"]["waited_s"] == 0.0
    # W is first seen waiting at its first schedule() call and admitted when R is done.
    seen_at = clocks[first_call_after_arrival - 1]
    assert admits["W"]["t"] > seen_at
    assert admits["W"]["waited_s"] == pytest.approx(admits["W"]["t"] - seen_at)
    assert admits["W"]["waited_s"] >= 10.0 * 3


@pytest.mark.parametrize(
    "options, want_flags, first",
    [
        ({"waiting_order": "fcfs"}, (False, False), "D"),
        ({"waiting_order": "uncached_first", "waiting_order_age_s": 0}, (None, False), "E"),
        # Both have waited past the cap: both are promoted. They waited the same
        # time, so the queue order of the earlier passes (E ahead of D) is kept.
        # D is admitted last, alone in the queue: no pass covers it, so its flag
        # is unknown (null), not the stale value of an earlier pass.
        ({"waiting_order": "uncached_first", "waiting_order_age_s": 25}, (None, True), "E"),
    ],
)
def test_aged_promoted_under_uncached_first(
    model_dir, tmp_path, monkeypatch, options, want_flags, first
):
    """D (320 uncached tokens) arrives before E (32). R holds the slot while they
    wait. With an age cap of 25 s, both have waited past it and are
    promoted; without it, E goes first."""
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv(ENV, str(log))
    s = make_scheduler(model_dir, max_num_seqs=1, num_seqs_buckets=[1], **options)
    orig = s.schedule

    def tick(*a, **k):
        s.test_clock[0] += 10.0
        return orig(*a, **k)

    s.schedule = tick
    s.add_request(make_request("R", tokens(0, 64), 8))
    step(s)
    s.add_request(make_request("D", tokens(1, 320), 1))
    s.add_request(make_request("E", tokens(2, 32), 1))
    run_until_idle(s)
    admits = of_type(read(log), "admit")
    by_id = {x["req"]: x for x in admits}
    first_after_r = [x["req"] for x in admits if x["req"] != "R"][0]
    assert (by_id["D"]["aged_promoted"], by_id["E"]["aged_promoted"]) == want_flags
    assert first_after_r == first
    assert by_id["D"]["uncached_tokens"] == 320
    assert by_id["E"]["uncached_tokens"] == 32


def flags(s, table):
    """Run one ordering pass with stubbed uncached counts; the log's flags."""
    order(s, table)
    return dict(s._eviction_log._aged)


def test_aged_flags_of_one_ordering_pass_uncached_first(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, str(tmp_path / "log.jsonl"))
    s = make_scheduler(model_dir, waiting_order="uncached_first", waiting_order_age_s=900)
    table = queue(s, [("A", 300_000, 1000), ("B", 10_000, 5), ("C", 50_000, 899)])
    assert flags(s, table) == {"A": True, "B": False, "C": False}


def test_aged_flags_of_one_ordering_pass_aged_cost(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, str(tmp_path / "log.jsonl"))
    s = aged(model_dir, boost=1000.0)
    # The wait credit is 1000 tokens per second. X's 100,000 uncached tokens are
    # covered after 100 s; a request with nothing uncached needs no promotion.
    table = queue(
        s,
        [("X", 100_000, 101), ("Z", 100_000, 99), ("Y", 0, 500), ("W", 5_000, 5)],
    )
    assert flags(s, table) == {"X": True, "Z": False, "Y": False, "W": True}


def test_aged_flag_is_false_under_fcfs(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, str(tmp_path / "log.jsonl"))
    s = make_scheduler(model_dir)
    table = queue(s, [("A", 300_000, 1000), ("B", 10_000, 5)])
    assert flags(s, table) == {}  # no ordering pass under fcfs


def test_aged_flags_do_not_survive_a_skipped_pass(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, str(tmp_path / "log.jsonl"))
    s = make_scheduler(model_dir, waiting_order="uncached_first", waiting_order_age_s=900)
    table = queue(s, [("A", 300_000, 1000), ("B", 10_000, 5)])
    assert flags(s, table) == {"A": True, "B": False}
    s.waiting.remove(s.requests["B"])  # one movable request left: the pass is skipped
    s._order_waiting()
    assert s._eviction_log._aged == {}


def test_aged_promoted_is_unknown_when_no_pass_covered_the_request(
    model_dir, tmp_path, monkeypatch
):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv(ENV, str(log))
    s = make_scheduler(
        model_dir,
        max_num_seqs=1,
        num_seqs_buckets=[1],
        waiting_order="uncached_first",
        waiting_order_age_s=900,
    )
    finish(s, make_request("P", tokens(1, 64), 1))  # alone in the queue: no pass
    admits = {x["req"]: x for x in of_type(read(log), "admit")}
    assert admits["P"]["aged_promoted"] is None


# ---------------------------------------------------------------- guard rails


def test_only_rank_zero_logs(tmp_path):
    clock = lambda: 0.0  # noqa: E731
    path = str(tmp_path / "log.jsonl")
    assert EvictionLog.from_env(path, 1, clock, 16) is None
    assert EvictionLog.from_env(None, 0, clock, 16) is None
    assert EvictionLog.from_env("", 0, clock, 16) is None
    assert EvictionLog.from_env(path, 0, clock, 16) is not None


def test_unwritable_path_does_not_fail_the_engine(model_dir, tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv(ENV, str(blocker / "log.jsonl"))  # a directory cannot be made
    s = make_scheduler(model_dir, num_blocks=64)
    for i in range(5):
        finish(s, make_request(f"r{i}", tokens(i, 320), 1))
    assert "eviction_log" in s._optional_failed
    assert not s.requests

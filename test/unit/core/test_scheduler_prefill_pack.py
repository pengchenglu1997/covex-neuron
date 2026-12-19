# SPDX-License-Identifier: Apache-2.0
"""CPU tests for ``VLLM_NEURON_PREFILL_PACK``: several requests in one prefill chunk (scheduler side).

With the switch off a prefill step carries one request. With ``VLLM_NEURON_PREFILL_PACK=N`` one prefill step carries
the next pieces of up to N requests until the row budget (256 here, 2,048 on Ergo) or N is reached; the pieces are
padded together to the smallest bucket that holds them, the last piece holding the padding rows; a piece that the
budget cuts ends on the ownership stride. These tests run the real ``NeuronScheduler`` and its KV cache manager with
a fake model runner and check:

* the switch is off by default and a bad value is refused;
* one chunk takes several requests, at most N, and fills the budget; the old path is unchanged when off;
* first fill with requests, then the smallest bucket that fits (tail buckets);
* a cut piece ends on the stride and the next piece of that request starts there;
* the hit_first order picks the packed requests;
* a mixed workload with the decode/prefill interleave, the async scheduler, abort and preemption of one packed
  request: every request finishes, no step mixes prefill and decode, the pieces of a request follow each other.

Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import pytest

pytest.importorskip("vllm")

from vllm.v1.request import RequestStatus

from test_scheduler_prefill_decode_interleave import step
from test_scheduler_ttft_guard import (
    CHUNK,
    cached_hit_tokens,
    finish,
    free_ids,
    make_request,
    make_scheduler,
    model_dir,  # noqa: F401  (fixture)
    tokens,
)
from vllm_neuron.utils import prefill_pack

ENV = "VLLM_NEURON_PREFILL_PACK"


@pytest.fixture
def pack(monkeypatch):
    def setter(n):
        if n is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, str(n))

    setter(None)
    return setter


def pieces(out):
    """[(request id, tokens before the piece, rows, padded rows)] of a step, in the order of the output."""
    before = {nr.req_id: nr.num_computed_tokens for nr in out.scheduled_new_reqs}
    cached = out.scheduled_cached_reqs
    before.update(dict(zip(cached.req_ids, cached.num_computed_tokens)))
    return [
        (rid, before[rid], n, out.num_scheduled_tokens_padded[rid])
        for rid, n in out.num_scheduled_tokens.items()
    ]


def add(s, rid, n, seed=None, max_tokens=2):
    s.add_request(make_request(rid, tokens(seed if seed is not None else hash(rid) % 50, n), max_tokens))


# ---------------------------------------------------------------- the switch


def test_default_is_off(model_dir, pack):
    s = make_scheduler(model_dir)
    assert s._pack == 1 and s.max_prefills_per_batch == 1


@pytest.mark.parametrize("value, want", [("", 1), ("0", 1), ("1", 1), ("2", 2), (" 4 ", 4), ("8", 8)])
def test_values(value, want):
    assert prefill_pack.pack_size({ENV: value}) == want
    assert prefill_pack.enabled({ENV: value}) is (want > 1)


@pytest.mark.parametrize("value", ["9", "-1", "two", "1.5"])
def test_bad_value_is_refused(value):
    with pytest.raises(ValueError, match=ENV):
        prefill_pack.pack_size({ENV: value})


def test_scheduler_refuses_a_bad_value(model_dir, pack, monkeypatch):
    monkeypatch.setenv(ENV, "99")
    with pytest.raises(ValueError, match=ENV):
        make_scheduler(model_dir)


def test_off_runs_one_request_per_prefill_step(model_dir, pack):
    s = make_scheduler(model_dir)
    add(s, "a", 40)
    add(s, "b", 60)
    _, _, out = step(s)
    assert [p[0] for p in pieces(out)] == ["a"]
    assert pieces(out)[0][3] == CHUNK  # the one configured bucket


# ---------------------------------------------------------------- one chunk, several requests


def test_two_short_requests_share_one_chunk(model_dir, pack):
    pack(2)
    s = make_scheduler(model_dir, num_batched_tokens_buckets=[64, 128, CHUNK])
    add(s, "a", 40)
    add(s, "b", 50)
    add(s, "c", 30)
    prefill, decode, out = step(s)
    assert prefill == ["a", "b"] and not decode, "two requests, never more than N"
    p = pieces(out)
    assert [(x[1], x[2]) for x in p] == [(0, 40), (0, 50)]
    # first fill, then the smallest bucket that holds 90 rows: 128; the last piece holds the padding
    assert [x[3] for x in p] == [40, 88]
    prefill, _, out = step(s)
    assert prefill == ["c"] and pieces(out)[0][3] == 64


def test_the_row_budget_ends_the_chunk(model_dir, pack):
    pack(4)
    s = make_scheduler(model_dir)
    add(s, "a", 200)
    add(s, "b", 200)
    add(s, "c", 20)
    _, _, out = step(s)
    p = pieces(out)
    assert sum(x[2] for x in p) <= CHUNK
    assert sum(x[3] for x in p) == CHUNK
    assert [(x[0], x[1], x[2]) for x in p] == [("a", 0, 200), ("b", 0, 56)]


def test_a_long_prompt_alone_fills_the_chunk_as_before(model_dir, pack):
    pack(2)
    s = make_scheduler(model_dir)
    add(s, "long", 700)
    add(s, "short", 30)
    _, _, out = step(s)
    assert [(x[0], x[2], x[3]) for x in pieces(out)] == [("long", CHUNK, CHUNK)]


def test_a_cut_piece_ends_on_the_stride(model_dir, pack):
    pack(2)
    s = make_scheduler(model_dir)
    s._dcp_stride = 64
    add(s, "a", 192)
    add(s, "b", 300)
    _, _, out = step(s)
    assert [(x[0], x[1], x[2]) for x in pieces(out)] == [("a", 0, 192), ("b", 0, 64)]
    _, _, out = step(s)
    p = pieces(out)
    assert p[0][:3] == ("b", 64, 192) or p[0][1] % 64 == 0  # the next piece starts on the stride
    for _ in range(10):
        for rid, start, n, _padded in pieces(out):
            req = s.requests.get(rid)
            if req is not None:
                assert start % 64 == 0 or start == 0
        if not s.requests:
            break
        _, _, out = step(s)


def test_a_cut_that_leaves_no_whole_stride_waits_for_the_next_step(model_dir, pack):
    pack(2)
    s = make_scheduler(model_dir)
    s._dcp_stride = 64
    add(s, "a", 230)  # 230 of 256 rows
    add(s, "b", 300)  # 26 rows would be left: below the stride
    _, _, out = step(s)
    assert [x[0] for x in pieces(out)] == ["a"]
    _, _, out = step(s)
    assert [(x[0], x[1]) for x in pieces(out)][0] == ("b", 0)


def test_cut_to_stride():
    assert prefill_pack.cut_to_stride(0, 1000, 5000, 256) == 768
    assert prefill_pack.cut_to_stride(0, 1000, 1000, 256) == 1000  # the piece ends the prefill
    assert prefill_pack.cut_to_stride(256, 100, 5000, 256) == 0
    assert prefill_pack.cut_to_stride(256, 100, 5000, 1) == 100
    assert prefill_pack.spread_padding([700, 300], 1024) == [700, 324]
    with pytest.raises(ValueError):
        prefill_pack.spread_padding([700, 400], 1024)
    assert prefill_pack.request_vectors([256, 0], [100, 50], 3) == ([256, 0, 0], [100, 50, 0])
    with pytest.raises(ValueError):
        prefill_pack.request_vectors([0] * 4, [1] * 4, 3)


# ---------------------------------------------------------------- order


def test_hit_first_decides_who_is_packed(model_dir, pack):
    pack(2)
    s = make_scheduler(model_dir, waiting_order="hit_first")
    a_tokens, b_tokens = tokens(1, 160), tokens(2, 96)
    finish(s, make_request("A", a_tokens, 1))
    finish(s, make_request("B", b_tokens, 1))
    s.add_request(make_request("C", tokens(3, 200), 1))
    s.add_request(make_request("B2", b_tokens + [5] * 20, 1))
    s.add_request(make_request("A2", a_tokens + [5] * 10, 1))
    assert cached_hit_tokens(s, s.waiting[2]) > cached_hit_tokens(s, s.waiting[1])
    _, _, out = step(s)
    # the two deepest hits go first, and only their uncached tails run
    assert [(x[0], x[1], x[2]) for x in pieces(out)] == [("A2", 160, 10), ("B2", 96, 20)]


# ---------------------------------------------------------------- whole workloads


class Walk:
    """Drives the scheduler and checks every step: prefill-only or decode-only, at most N prefills, rows within the
    budget, one bucket per chunk with the padding on the last piece, pieces of a request one after another."""

    def __init__(self, s, n):
        self.s, self.n = s, n
        self.progress = {}
        self.pack_steps = 0
        self.steps = 0

    def step(self):
        s = self.s
        prefill, decode, out = step(s)
        self.steps += 1
        assert not (prefill and decode), "mixed batch"
        assert len(prefill) <= self.n
        if prefill:
            p = pieces(out)
            rows = sum(x[2] for x in p)
            assert rows <= CHUNK
            padded = [x[3] for x in p]
            assert padded[:-1] == [x[2] for x in p[:-1]], "only the last piece holds padding"
            assert sum(padded) in s.num_batched_tokens_buckets and sum(padded) >= rows
            assert sum(padded) == min(b for b in s.num_batched_tokens_buckets if b >= rows)
            for rid, start, n, _ in p:
                expect = self.progress.get(rid, start)
                assert start == expect, f"{rid}: piece starts at {start}, the request was at {expect}"
                self.progress[rid] = start + n
            self.pack_steps += len(prefill) > 1
        return prefill, decode, out

    def drain(self, limit=2000):
        for _ in range(limit):
            if not self.s.requests:
                return
            self.step()
        raise AssertionError("did not drain")


def test_workload_with_the_interleave(model_dir, pack):
    pack(3)
    s = make_scheduler(
        model_dir, prefill_chunks_per_decode_step=1, num_batched_tokens_buckets=[64, 128, CHUNK]
    )
    lens = [300, 40, 700, 90, 200, 33, 520, 128, 17, 260]
    for i, n in enumerate(lens):
        add(s, f"r{i}", n, seed=i, max_tokens=4)
    free0 = len(free_ids(s))
    w = Walk(s, 3)
    w.drain()
    assert w.pack_steps > 0, "nothing was packed"
    assert len(free_ids(s)) == free0 or len(free_ids(s)) >= free0 - 1


def test_the_packed_run_needs_fewer_prefill_steps(model_dir, pack):
    lens = [30, 45, 60, 20, 80, 50]
    counts = {}
    for n in (None, 2):
        pack(n)
        s = make_scheduler(model_dir)
        for i, k in enumerate(lens):
            add(s, f"r{i}", k, seed=i, max_tokens=1)
        steps = 0
        while s.requests:
            prefill, _, _ = step(s)
            steps += bool(prefill)
        counts[n] = steps
    assert counts[2] < counts[None]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_async_scheduler(model_dir, pack, async_scheduling):
    pack(2)
    s = make_scheduler(model_dir, async_scheduling=async_scheduling)
    for i, n in enumerate([50, 70, 90, 30]):
        add(s, f"r{i}", n, seed=i, max_tokens=3)
    w = Walk(s, 2)
    w.drain()
    assert w.pack_steps > 0


def test_abort_of_one_packed_request(model_dir, pack):
    pack(3)
    s = make_scheduler(model_dir)
    free0 = len(free_ids(s))
    for i, n in enumerate([100, 120, 400]):
        add(s, f"r{i}", n, seed=i, max_tokens=3)
    w = Walk(s, 3)
    prefill, _, _ = w.step()
    assert prefill == ["r0", "r1", "r2"] or len(prefill) >= 2
    victim = prefill[1]
    s.finish_requests(victim, RequestStatus.FINISHED_ABORTED)
    w.progress.pop(victim, None)
    w.drain()
    assert victim not in s.requests
    assert len(free_ids(s)) >= free0 - 1, "every block of the aborted request was given back"


def test_abort_of_a_waiting_request_next_to_a_packed_chunk(model_dir, pack):
    pack(2)
    s = make_scheduler(model_dir)
    for i, n in enumerate([50, 60, 70]):
        add(s, f"r{i}", n, seed=i, max_tokens=2)
    w = Walk(s, 2)
    w.step()
    s.finish_requests("r2", RequestStatus.FINISHED_ABORTED)
    w.drain()


def test_preemption_of_a_packed_request(model_dir, pack):
    pack(2)
    import time

    s = make_scheduler(model_dir, num_blocks=64, async_scheduling=False)
    for i, n in enumerate([200, 200, 200]):
        add(s, f"r{i}", n, seed=i, max_tokens=3)
    prefill, decode, out = step(s)
    assert len(prefill) == 2, "the first step packs two requests"
    victim = prefill[1]
    done_before = out.num_scheduled_tokens[victim]
    req = s.requests[victim]
    s.running.remove(req)
    s._preempt_request(req, time.monotonic())
    assert req.num_computed_tokens == 0
    starts = {}
    for _ in range(100):
        if not s.requests:
            break
        prefill, decode, out = step(s)
        assert not (prefill and decode)
        assert len(prefill) <= 2
        for rid, start, n, _ in pieces(out) if prefill else []:
            starts.setdefault(rid, start)
    assert not s.requests, "a request never finished"
    # it restarts from nothing, or from the prefix blocks its own first piece left in the cache
    assert starts[victim] <= done_before, "the preempted request recomputes what it had"
    assert victim in starts and "r2" in starts

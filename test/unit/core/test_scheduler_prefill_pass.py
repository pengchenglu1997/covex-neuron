# SPDX-License-Identifier: Apache-2.0
"""CPU tests for ``prefill_pass_tokens``: a nearly cached request runs between the chunks
of a long prompt.

Every test runs the real ``NeuronScheduler`` and its KV cache manager. Needs vLLM 0.32
(CPU is enough); no Neuron device or compiler.
"""

import random
from unittest.mock import MagicMock

import pytest

pytest.importorskip("vllm")

from test_scheduler_prefill_decode_interleave import (
    ControlFile,
    run_async_until_idle,
    run_until_idle,
    step,
)
from test_scheduler_ttft_guard import (
    CHUNK,
    HostTier,
    finish,
    make_request,
    make_scheduler,
    model_dir,  # noqa: F401  (fixture)
    tokens,
)

LONG = CHUNK * 10
HIT = tokens(1, 800)


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_PREFILL_PASS_TOKENS", raising=False)


def start_long(s, n=LONG, chunks=2):
    """HIT is cached; a cold prompt of n tokens has had ``chunks`` chunks."""
    finish(s, make_request("warm", HIT, 1))
    s.add_request(make_request("long", tokens(9, n), 2))
    for _ in range(chunks):
        assert step(s)[0] == ["long"]


def hit_request(rid, extra=32, max_tokens=1):
    return make_request(rid, HIT + [5] * extra, max_tokens)


def prefills(s, n):
    return [step(s)[0] for _ in range(n)]


def test_off_by_default_the_hit_waits_for_the_whole_prompt(model_dir):
    s = make_scheduler(model_dir)
    assert s.prefill_pass_tokens == 0
    start_long(s)
    s.add_request(hit_request("hit"))
    assert prefills(s, 9) == [["long"]] * 8 + [["hit"]]
    assert s.prefill_passes == 0


def test_hit_runs_next_and_the_long_prompt_goes_on(model_dir):
    s = make_scheduler(model_dir, prefill_pass_tokens=CHUNK)
    start_long(s)
    s.add_request(hit_request("hit"))
    assert prefills(s, 9) == [["hit"]] + [["long"]] * 8
    assert s.prefill_passes == 1
    run_until_idle(s)


def test_long_prompt_gets_a_chunk_for_every_chunk_given_up(model_dir):
    s = make_scheduler(model_dir, prefill_pass_tokens=2 * CHUNK)
    start_long(s)
    s.add_request(hit_request("two", extra=CHUNK + 40))  # two chunks
    s.add_request(hit_request("one", extra=16))
    s.add_request(hit_request("last", extra=17))
    got = [p[0] for p in prefills(s, 12)]
    assert got == ["two"] * 2 + ["long"] * 2 + ["one", "long", "last"] + ["long"] * 5
    run_until_idle(s)


def test_only_nearly_cached_requests_pass_in_arrival_order(model_dir):
    s = make_scheduler(model_dir, prefill_pass_tokens=CHUNK)
    start_long(s)
    s.add_request(make_request("cold", tokens(4, 700), 1))
    s.add_request(hit_request("big", extra=CHUNK + 1))
    s.add_request(hit_request("h1"))
    s.add_request(hit_request("h2", extra=48))
    got = [p[0] for p in prefills(s, 11)]
    assert got[:4] == ["h1", "long", "h2", "long"]
    assert set(got[4:10]) == {"long"}
    run_until_idle(s)


def test_a_short_rest_is_finished_first(model_dir):
    """Nothing passes a prompt that has no more left than the request needs."""
    s = make_scheduler(model_dir, prefill_pass_tokens=CHUNK)
    start_long(s, n=CHUNK * 2 + 20, chunks=2)
    s.add_request(hit_request("hit", extra=32))
    assert prefills(s, 2) == [["long"], ["hit"]]


def test_host_hits_count(model_dir):
    s = make_scheduler(model_dir, prefill_pass_tokens=CHUNK)
    start_long(s)
    req = make_request("host", tokens(6, 800), 1)
    s.add_request(req)
    aside = s._set_long_prefill_aside()
    assert aside is None  # cold
    s.connector = HostTier({"host": 640})
    s.test_clock[0] += 60
    try:
        assert s._pass_candidate(s.running[0]) is req
    finally:
        s.connector = None


def test_decodes_keep_their_turn(model_dir):
    """With one prefill chunk per decode turn, a passing chunk is a chunk: the decodes
    run after it as after any other."""
    s = make_scheduler(
        model_dir, prefill_pass_tokens=CHUNK, prefill_chunks_per_decode_step=1
    )
    finish(s, make_request("warm", HIT, 1))
    s.add_request(make_request("d", tokens(3, 20), 100))
    step(s)
    s.add_request(make_request("long", tokens(9, LONG), 1))
    while step(s)[0] != ["long"]:
        pass
    s.add_request(hit_request("h1"))
    s.add_request(hit_request("h2", extra=48))
    got = []
    for _ in range(8):
        p, d, _ = step(s)
        got.append(p[0] if p else "decode:" + ",".join(sorted(d)))
    assert got == ["decode:d", "h1", "decode:d", "long", "decode:d", "h2", "decode:d", "long"]


def test_no_free_seat_or_blocks_no_pass(model_dir):
    s = make_scheduler(
        model_dir, prefill_pass_tokens=CHUNK, max_num_seqs=1, num_seqs_buckets=[1]
    )
    start_long(s)
    s.add_request(hit_request("hit"))
    assert prefills(s, 8) == [["long"]] * 8

    # 211 blocks are usable. The long prompt holds 32 and needs 128 more; the hit needs
    # its 50 cached blocks (they leave the free queue) and 2 new ones: 180 of 179 free.
    s = make_scheduler(model_dir, prefill_pass_tokens=CHUNK, num_blocks=212)
    start_long(s)
    s.add_request(hit_request("hit"))
    preempted = []
    orig = s._preempt_request
    s._preempt_request = lambda r, *a, **k: (preempted.append(r.request_id), orig(r, *a, **k))
    assert prefills(s, 8) == [["long"]] * 8
    assert not preempted and s.prefill_passes == 0
    # With room for both it passes.
    s = make_scheduler(model_dir, prefill_pass_tokens=CHUNK, num_blocks=232)
    start_long(s)
    s.add_request(hit_request("hit"))
    assert prefills(s, 1) == [["hit"]]


def test_refused_after_all_the_long_prompt_goes_on(model_dir, monkeypatch):
    """If the KV cache refuses the passing request, the next step is the long prompt's."""
    s = make_scheduler(model_dir, prefill_pass_tokens=CHUNK)
    start_long(s)
    s.add_request(hit_request("hit"))
    orig = s.kv_cache_manager.allocate_slots
    monkeypatch.setattr(
        s.kv_cache_manager,
        "allocate_slots",
        lambda r, *a, **k: None if r.request_id == "hit" else orig(r, *a, **k),
    )
    s._tracked_kv_cache_manager = s.kv_cache_manager
    got = prefills(s, 4)
    assert got[0] == [] and got[1] == ["long"], got
    assert [r.request_id for r in s.running] == ["long"]


def test_environment_and_control_file(model_dir, tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        make_scheduler(model_dir, prefill_pass_tokens=-1)
    monkeypatch.setenv("VLLM_NEURON_PREFILL_PASS_TOKENS", "4096")
    assert make_scheduler(model_dir).prefill_pass_tokens == 4096
    monkeypatch.delenv("VLLM_NEURON_PREFILL_PASS_TOKENS")
    ctl = ControlFile(tmp_path / "control")
    monkeypatch.setenv("VLLM_NEURON_SCHEDULER_CONTROL_FILE", str(ctl.path))
    s = make_scheduler(model_dir)
    ctl.write("prefill_pass_tokens=2048\n")
    s.test_clock[0] = 10.0
    s._reload_control_file()
    assert s.prefill_pass_tokens == 2048


@pytest.mark.parametrize("order", ["fcfs", "hit_first"])
@pytest.mark.parametrize("num_blocks", [4096, 300])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("n", [0, 1])
def test_random_workload_drains(model_dir, order, num_blocks, async_scheduling, n):
    """Conversations that come back with a little more text, next to cold prompts, with
    room and with a pool so small that requests are preempted: every request ends with
    its token count, no batch is mixed, and requests pass."""
    s = make_scheduler(
        model_dir,
        prefill_pass_tokens=CHUNK,
        num_blocks=num_blocks,
        async_scheduling=async_scheduling,
        prefill_chunks_per_decode_step=n,
        waiting_order=order,
    )
    rng = random.Random(7)
    size = 3000 if num_blocks > 1000 else 1500
    bases = [tokens(20 + i, rng.randrange(200, 700)) for i in range(4)]
    want, got = {}, {}
    orig_free = s._free_request

    def record(request, *a, **k):
        got[request.request_id] = request.num_output_tokens
        return orig_free(request, *a, **k)

    s._free_request = record
    for round_no in range(6):
        rid = f"cold{round_no}"
        want[rid] = rng.randrange(1, 10)
        s.add_request(make_request(rid, tokens(100 + round_no, size), want[rid]))
        if not async_scheduling:
            for _ in range(2):  # the cold prompt has started when the others arrive
                step(s)
        for i, base in enumerate(bases):
            rid = f"c{round_no}-{i}"
            want[rid] = rng.randrange(1, 30)
            s.add_request(make_request(rid, base + [3 + round_no] * rng.randrange(1, 60), want[rid]))
        s.test_clock[0] += 10
        if async_scheduling:
            run_async_until_idle(s)
        else:
            # A few steps, then more requests arrive in the middle of the work.
            for _ in range(rng.randrange(5, 25)):
                if s.requests:
                    step(s)
    if not async_scheduling:
        run_until_idle(s)
    assert got == want
    assert not s.running and not s.waiting
    if num_blocks > 1000 and not (async_scheduling and order == "hit_first"):
        assert s.prefill_passes > 0


class LoadingHost(MagicMock):
    """A host tier whose hits are loaded asynchronously, as the offloading connector's:
    the base scheduler parks the request until the load is reported finished."""

    def __init__(self, hits=None, deferred=(), **kw):
        super().__init__(**kw)
        self.hits = hits or {}
        self.deferred = set(deferred)
        self.loading = []
        self._connectors = None
        self.has_pending_block_frees.return_value = False
        self.has_pending_push_work.return_value = False
        self.register_finished_partial_tail.return_value = False
        self.request_finished.return_value = (False, None)
        self.request_finished_all_groups.return_value = (False, None)
        self.get_loaded_kv_cache_group_ids.return_value = ()
        self.get_external_cache_hit_sources.return_value = None
        self.get_kv_connector_stats.return_value = None
        self.build_connector_meta.return_value = None
        self.take_events.return_value = ()
        self.peek_host_hit = lambda req, n: max(self.hits.get(req.request_id, 0) - n, 0)
        self.lookup_deferred = lambda rid: rid in self.deferred

        def lookup(req, n):
            if req.request_id in self.deferred:
                return None, False
            hit = self.peek_host_hit(req, n)
            return hit, hit > 0

        def allocated(req, blocks, n):
            if n:
                self.loading.append(req.request_id)

        self.get_num_new_matched_tokens = lookup
        self.update_state_after_alloc = allocated

    def _get_child_mock(self, **kw):
        return MagicMock(**kw)


def host_scheduler(model_dir, host, **options):
    options.setdefault("prefill_pass_tokens", CHUNK)
    s = make_scheduler(model_dir, **options)
    s.connector = host
    s.connector_prefix_cache_stats = None
    return s


def loads_done(s, *rids):
    for rid in rids or list(s.connector.loading):
        s.connector.loading.remove(rid)
        s.finished_recving_kv_req_ids.add(rid)


def test_a_host_hit_is_loaded_and_then_passes(model_dir):
    s = host_scheduler(model_dir, LoadingHost({"host": 640}))
    start_long(s)
    s.add_request(make_request("host", tokens(6, 680), 1))
    assert step(s)[0] == []  # its load starts; nothing to compute
    assert s.connector.loading == ["host"]
    assert prefills(s, 2) == [["long"]] * 2  # the load runs on
    loads_done(s)
    assert prefills(s, 8) == [["host"]] + [["long"]] * 6 + [[]]
    assert s.prefill_passes == 1
    assert not s.kv_holding_waiting and not s.waiting


def test_a_load_in_progress_stops_nobody(model_dir):
    s = host_scheduler(model_dir, LoadingHost({"host": 640}))
    start_long(s)
    s.add_request(make_request("host", tokens(6, 680), 1))
    s.add_request(hit_request("hbm"))
    assert prefills(s, 4) == [[], ["long"], ["hbm"], ["long"]]
    loads_done(s)
    assert prefills(s, 2) == [["host"], ["long"]]


def test_a_long_loaded_request_does_not_take_the_place(model_dir):
    """A finished load with more left than prefill_pass_tokens waits for the long
    prompt; the base scheduler would take it before every waiting request."""
    s = host_scheduler(model_dir, LoadingHost({"big": 640}))
    finish(s, make_request("warm", HIT, 1))
    s.add_request(make_request("big", tokens(6, 640 + 2 * CHUNK), 1))
    assert step(s)[0] == []
    s.add_request(make_request("long", tokens(9, LONG), 2))
    assert prefills(s, 2) == [["long"]] * 2
    loads_done(s)
    s.add_request(hit_request("hbm"))
    assert prefills(s, 10) == [["hbm"]] + [["long"]] * 8 + [["big"]]
    run_until_idle(s)


def test_a_deferred_lookup_is_passed_by_and_comes_back(model_dir):
    s = host_scheduler(model_dir, LoadingHost({"wait": 640}, deferred=["wait"]))
    finish(s, make_request("warm", HIT, 1))
    s.add_request(make_request("wait", tokens(6, 680), 1))
    step(s)
    assert [r.request_id for r in s.deferred_waiting] == ["wait"]
    s.add_request(make_request("long", tokens(9, LONG), 2))
    while step(s)[0] != ["long"]:
        pass
    s.add_request(hit_request("hbm"))
    assert prefills(s, 2) == [["hbm"], ["long"]]
    s.connector.deferred.clear()
    assert prefills(s, 2) == [[], ["long"]]  # the lookup succeeds and the load starts
    loads_done(s)
    assert prefills(s, 1) == [["wait"]]


def test_loads_do_not_take_more_seats_than_there_are(model_dir):
    hits = {f"h{i}": 640 for i in range(4)}
    s = host_scheduler(
        model_dir, LoadingHost(hits), max_num_seqs=3, num_seqs_buckets=[3]
    )
    start_long(s)
    for i in range(4):
        s.add_request(make_request(f"h{i}", tokens(30 + i, 680), 1))
    prefills(s, 6)
    assert sorted(s.connector.loading) == ["h0", "h1"]


@pytest.mark.parametrize("order", ["fcfs", "hit_first"])
@pytest.mark.parametrize("num_blocks", [4096, 300])
@pytest.mark.parametrize("n", [0, 1])
def test_random_workload_with_loads_drains(model_dir, order, num_blocks, n):
    """Cold prompts, HBM hits and host hits whose loads take a few steps."""
    host = LoadingHost()
    s = host_scheduler(
        model_dir,
        host,
        num_blocks=num_blocks,
        prefill_chunks_per_decode_step=n,
        waiting_order=order,
    )
    rng = random.Random(11)
    size = 3000 if num_blocks > 1000 else 1500
    want, got = {}, {}
    orig_free = s._free_request

    def record(request, *a, **k):
        got[request.request_id] = request.num_output_tokens
        return orig_free(request, *a, **k)

    s._free_request = record
    idle = 0

    def one_step():
        nonlocal idle
        s.test_clock[0] += 1
        for rid in list(host.loading):
            if rng.random() < 0.4:
                loads_done(s, rid)
        p, d, _ = step(s)
        assert not (p and d) and len(p) <= 1
        idle = 0 if p or d or host.loading else idle + 1
        assert idle < 60, "the scheduler stands still"

    for k in range(6):
        rid = f"cold{k}"
        want[rid] = rng.randrange(1, 10)
        s.add_request(make_request(rid, tokens(200 + k, size), want[rid]))
        for _ in range(2):
            one_step()
        for i in range(4):
            rid = f"h{k}-{i}"
            host.hits[rid] = 16 * rng.randrange(5, 30)
            want[rid] = rng.randrange(1, 20)
            left = rng.choice([8, 40, 60, CHUNK + 30, 2 * CHUNK])
            s.add_request(make_request(rid, tokens(300 + 10 * k + i, host.hits[rid] + left), want[rid]))
        for _ in range(rng.randrange(5, 25)):
            one_step()
    for _ in range(5000):
        if not s.requests:
            break
        one_step()
    assert got == want
    assert not s.running and not s.waiting and not s.kv_holding_waiting
    if num_blocks > 1000:
        assert s.prefill_passes > 0

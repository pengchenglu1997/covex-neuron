# SPDX-License-Identifier: Apache-2.0
"""CPU tests for ``prefix_refresh_s``, ``ttft_guard_s`` and ``ttft_guard_target_ms``.

prefix_refresh_s: the free cached blocks of the waiting requests' prompt prefixes move to
the most-recently-used end of the free queue, so LRU eviction takes other cached blocks
first. Checked: the queue order, that a waiting request keeps its prefix hit where plain
LRU loses it, that no block is held (the free count is unchanged), and that it is off by
default.

ttft_guard_s / ttft_guard_target_ms: while the oldest waiting request has waited
ttft_guard_s or more, the decode turns use ttft_guard_target_ms in place of
decode_target_ms (0: the floor decode_steps_per_prefill).

Both options also come from VLLM_NEURON_* and the scheduler control file. Mixed workloads
with both on drain with the right token counts (sync and async schedulers).

Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import json

import pytest
import torch

pytest.importorskip("vllm")

from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from test_scheduler_prefill_decode_interleave import (  # same folder (rootdir import)
    ControlFile,
    run_async_until_idle,
    run_until_idle,
    step,
)
from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler, NeuronScheduler

BLOCK = 16
CHUNK = 256
EOS = 0
NEW_KEYS = (
    "VLLM_NEURON_PREFIX_REFRESH_S",
    "VLLM_NEURON_TTFT_GUARD_S",
    "VLLM_NEURON_TTFT_GUARD_TARGET_MS",
)


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    for key in NEW_KEYS + (
        "VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP",
        "VLLM_NEURON_DECODE_STEPS_PER_PREFILL",
        "VLLM_NEURON_DECODE_TARGET_MS",
        "VLLM_NEURON_SCHEDULER_CONTROL_FILE",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 1,
        "vocab_size": 1000,
        "max_position_embeddings": 8192,
        "torch_dtype": "float16",
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


def make_scheduler(
    model_dir,
    num_blocks=4096,
    max_num_seqs=8,
    async_scheduling=False,
    caching=True,
    **options,
):
    model_config = ModelConfig(
        model=model_dir,
        dtype="float16",
        seed=0,
        skip_tokenizer_init=True,
        max_model_len=4096,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=CHUNK,
        max_model_len=4096,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        watermark=0.0,
        async_scheduling=async_scheduling,
    )
    cache_config = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=caching,
    )
    neuron_config = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [CHUNK],
        "num_seqs_buckets": [1, 2, 4, 8],
        "kv_cache_overcommit": True,
        **options,
    }
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        additional_config={"neuron_config": neuron_config},
    )
    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    cls = NeuronAsyncScheduler if async_scheduling else NeuronScheduler
    s = cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    clock = [0.0]
    s._clock = lambda: clock[0]
    s.test_clock = clock
    return s


_hash_ready = False


def make_request(rid, tokens, max_tokens):
    global _hash_ready
    if not _hash_ready:
        init_none_hash(sha256)
        _hash_ready = True
    params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    params.update_from_generation_config({}, EOS)
    return Request(
        request_id=rid,
        prompt_token_ids=list(tokens),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def tokens(seed, n):
    return [(seed * 7919 + i * 31) % 997 + 1 for i in range(n)]


def finish(s, *reqs):
    for r in reqs:
        s.add_request(r)
    run_until_idle(s)


def free_ids(s):
    return [
        b.block_id
        for b in s.kv_cache_manager.block_pool.free_block_queue.get_all_free_blocks()
    ]


def cached_hit_tokens(s, req):
    hit = s.kv_cache_manager.coordinator.find_longest_cache_hit(
        req.block_hashes, req.num_tokens - 1
    )
    return hit[1]


# ---------------------------------------------------------------- options


def test_defaults_off(model_dir):
    s = make_scheduler(model_dir)
    assert (s.prefix_refresh_s, s.ttft_guard_s, s.ttft_guard_target_s) == (0, 0, 0)


@pytest.mark.parametrize(
    "key", ["prefix_refresh_s", "ttft_guard_s", "ttft_guard_target_ms"]
)
def test_negative_rejected(model_dir, key):
    with pytest.raises(ValueError):
        make_scheduler(model_dir, **{key: -1})


def test_env_overrides_neuron_config(model_dir, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_PREFIX_REFRESH_S", "2")
    monkeypatch.setenv("VLLM_NEURON_TTFT_GUARD_S", "300")
    monkeypatch.setenv("VLLM_NEURON_TTFT_GUARD_TARGET_MS", "600")
    s = make_scheduler(model_dir, prefix_refresh_s=5, ttft_guard_s=10)
    assert s.prefix_refresh_s == 2
    assert s.ttft_guard_s == 300
    assert s.ttft_guard_target_s == pytest.approx(0.6)


def test_control_file_sets_and_clears_new_options(model_dir, tmp_path, monkeypatch):
    ctl = ControlFile(tmp_path / "control")
    monkeypatch.setenv("VLLM_NEURON_SCHEDULER_CONTROL_FILE", str(ctl.path))
    s = make_scheduler(model_dir)
    ctl.write("prefix_refresh_s=1\nttft_guard_s=600\nttft_guard_target_ms=400\n")
    s.test_clock[0] = 10.0
    s._reload_control_file()
    assert (s.prefix_refresh_s, s.ttft_guard_s) == (1, 600)
    assert s.ttft_guard_target_s == pytest.approx(0.4)
    ctl.write("")
    s.test_clock[0] = 20.0
    s._reload_control_file()
    assert (s.prefix_refresh_s, s.ttft_guard_s, s.ttft_guard_target_s) == (0, 0, 0)


# ---------------------------------------------------------------- prefix refresh


def two_cached_then_waiting(s):
    """A and B finish (A first, so A's blocks are older); then A's next turn A2
    (A's prompt + 32 tokens) waits. Returns A2."""
    a_tokens = tokens(1, 320)
    finish(s, make_request("A", a_tokens, 1))
    finish(s, make_request("B", tokens(2, 320), 1))
    a2 = make_request("A2", a_tokens + [5] * 32, 1)
    s.add_request(a2)
    return a2


def test_refresh_moves_waiting_prefix_to_mru_end(model_dir):
    s = make_scheduler(model_dir, num_blocks=64, prefix_refresh_s=1)
    a2 = two_cached_then_waiting(s)
    before = free_ids(s)
    a_blocks = [
        b.block_id
        for b in s.kv_cache_manager.coordinator.find_longest_cache_hit(
            a2.block_hashes, a2.num_tokens - 1
        )[0][0]
    ]
    assert len(a_blocks) == 20
    # The schedule() calls in two_cached_then_waiting() refreshed at clock 0.
    s.test_clock[0] = 100.0
    s._refresh_waiting_prefixes()
    after = free_ids(s)
    assert sorted(after) == sorted(before)  # nothing held, nothing lost
    # A's blocks now end the queue, its first block last.
    assert after[-20:] == list(reversed(a_blocks))
    assert s.prefix_refresh_blocks_moved == 20


def test_refresh_is_rate_limited(model_dir):
    s = make_scheduler(model_dir, num_blocks=64, prefix_refresh_s=5)
    two_cached_then_waiting(s)
    s.test_clock[0] = 100.0
    s._refresh_waiting_prefixes()
    moved = s.prefix_refresh_blocks_moved
    assert moved == 20
    s.test_clock[0] = 104.0
    s._refresh_waiting_prefixes()
    assert s.prefix_refresh_blocks_moved == moved
    s.test_clock[0] = 105.0
    s._refresh_waiting_prefixes()
    assert s.prefix_refresh_blocks_moved == 2 * moved


@pytest.mark.parametrize("refresh, want_hit", [(0, 80), (1, 320)])
def test_waiting_request_keeps_its_prefix(model_dir, refresh, want_hit):
    # 64 blocks, one of them vLLM's null block: 63 usable. A and B hold 20 cached
    # blocks each, 23 were never used. C (600 tokens, 38 blocks) is ahead of A2
    # in the queue; its allocation evicts 15 cached blocks. Plain LRU takes them
    # from A (older than B; a request's tail blocks first), so 5 blocks = 80
    # tokens of A's prefix stay. With the refresh, B's blocks go and A2 hits all
    # 320.
    s = make_scheduler(model_dir, num_blocks=64, prefix_refresh_s=refresh)
    a_tokens = tokens(1, 320)
    finish(s, make_request("A", a_tokens, 1))
    finish(s, make_request("B", tokens(2, 320), 1))
    s.add_request(make_request("C", tokens(3, 600), 1))
    a2 = make_request("A2", a_tokens + [5] * 32, 1)
    s.add_request(a2)
    hits = {}

    def record(out):
        for nr in out.scheduled_new_reqs:
            hits[nr.req_id] = nr.num_computed_tokens

    for _ in range(50):
        s.test_clock[0] += 2.0
        step(s, record)
        if "A2" in hits:
            break
    assert hits.get("C") == 0
    assert hits.get("A2") == want_hit, hits


def test_refresh_with_shared_prefix_moves_each_block_once(model_dir):
    # Two waiting requests extend the same cached 320-token prompt (a parent
    # and a sub-agent, or a shared system prompt). Each block is taken off the
    # queue once; the shared blocks end where the request nearest the head
    # puts them, and the queue stays a consistent list of all free blocks.
    s = make_scheduler(model_dir, num_blocks=64, prefix_refresh_s=1)
    shared = tokens(1, 320)
    finish(s, make_request("A", shared, 1))
    finish(s, make_request("B", tokens(2, 320), 1))
    s.add_request(make_request("x", shared + [5] * 32, 1))
    s.add_request(make_request("y", shared + [6] * 32, 1))
    before = free_ids(s)
    s.test_clock[0] = 100.0
    s._refresh_waiting_prefixes()
    after = free_ids(s)
    assert sorted(after) == sorted(before)
    num_free = s.kv_cache_manager.block_pool.get_num_free_blocks()
    assert len(after) == len(set(after)) == num_free
    assert s.prefix_refresh_blocks_moved == 20
    a_blocks = s.kv_cache_manager.coordinator.find_longest_cache_hit(
        s.requests["x"].block_hashes, s.requests["x"].num_tokens - 1
    )[0][0]
    assert after[-20:] == [b.block_id for b in reversed(a_blocks)]
    # A second refresh with the same queue keeps the order.
    s.test_clock[0] = 200.0
    s._refresh_waiting_prefixes()
    assert free_ids(s) == after


def test_refresh_cost_is_logged_once_a_minute(model_dir, caplog):
    s = make_scheduler(model_dir, num_blocks=64, prefix_refresh_s=1)
    two_cached_then_waiting(s)
    for t in (100.0, 130.0, 160.0):
        s.test_clock[0] = t
        with caplog.at_level("INFO", logger="vllm_neuron.vllm.core.scheduler"):
            s._refresh_waiting_prefixes()
    assert s._refresh_calls == 0  # reset by the log at 160 s (60 s after 100)
    assert any("prefix_refresh_s:" in r.getMessage() for r in caplog.records)


def test_refresh_without_prefix_caching_is_a_no_op(model_dir):
    s = make_scheduler(model_dir, num_blocks=64, prefix_refresh_s=1, caching=False)
    finish(s, make_request("A", tokens(1, 320), 1))
    s.add_request(make_request("A2", tokens(1, 352), 1))
    before = free_ids(s)
    s._refresh_waiting_prefixes()
    assert free_ids(s) == before
    assert s.prefix_refresh_blocks_moved == 0


# ---------------------------------------------------------------- TTFT guard


@pytest.mark.parametrize("guard_target_ms, want_on", [(0, 1), (400, 2)])
def test_guard_switches_decode_target(model_dir, guard_target_ms, want_on):
    # (1 x 0.5 + M x 0.1) / M <= 0.2 -> M = 5 off; guard 0 -> floor 1;
    # guard 400: 0.5 / 0.3 -> 2.
    s = make_scheduler(
        model_dir,
        prefill_chunks_per_decode_step=1,
        decode_target_ms=200,
        ttft_guard_s=10,
        ttft_guard_target_ms=guard_target_ms,
    )
    s._step_time_ema = {"prefill": 0.5, "decode": 0.1}
    s.add_request(make_request("w", tokens(1, 64), 4))
    s._update_ttft_guard()
    assert not s._ttft_guard_on
    assert s._decode_steps_this_turn() == 5
    s.test_clock[0] = 9.9
    s._update_ttft_guard()
    assert not s._ttft_guard_on
    s.test_clock[0] = 10.0
    s._update_ttft_guard()
    assert s._ttft_guard_on
    assert s._decode_steps_this_turn() == want_on
    # Once the request has started its prefill it no longer counts.
    step(s)
    # The step measured a 0 s prefill on the frozen clock; restore the averages.
    s._step_time_ema = {"prefill": 0.5, "decode": 0.1}
    s.test_clock[0] = 11.0
    s._update_ttft_guard()
    assert not s._ttft_guard_on
    assert s._decode_steps_this_turn() == 5


def test_guard_off_by_default_keeps_target(model_dir):
    s = make_scheduler(
        model_dir, prefill_chunks_per_decode_step=1, decode_target_ms=200
    )
    s._step_time_ema = {"prefill": 0.5, "decode": 0.1}
    s.add_request(make_request("w", tokens(1, 64), 4))
    s.test_clock[0] = 10_000.0
    s._update_ttft_guard()
    assert not s._ttft_guard_on and s._waiting_seen == {}
    assert s._decode_steps_this_turn() == 5


def test_guard_target_alone_turns_on_step_timing(model_dir):
    s = make_scheduler(
        model_dir,
        prefill_chunks_per_decode_step=1,
        ttft_guard_s=5,
        ttft_guard_target_ms=300,
    )
    assert s._measures_step_times()


# ---------------------------------------------------------------- whole workloads


LENGTHS = [40, 700, 1500, 90, 2600, 300, 1200, 50, 3000, 512, 33, 1800]
MAX_TOKENS = [30, 5, 12, 60, 3, 25, 8, 40, 2, 16, 50, 9]


def drain(s, async_scheduling):
    want, got = {}, {}
    for i, (pl, mt) in enumerate(zip(LENGTHS, MAX_TOKENS)):
        want[f"r{i}"] = mt
        # Pairs of requests share a prefix, so the refresh has blocks to move.
        s.add_request(make_request(f"r{i}", tokens(i // 2, pl), mt))
    orig_free = s._free_request

    def record(request, *a, **k):
        got[request.request_id] = request.num_output_tokens
        return orig_free(request, *a, **k)

    s._free_request = record
    orig_schedule = s.schedule

    def ticking_schedule(*a, **k):
        s.test_clock[0] += 0.3
        return orig_schedule(*a, **k)

    s.schedule = ticking_schedule
    if async_scheduling:
        run_async_until_idle(s)
    else:
        run_until_idle(s)
    return want, got


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("num_blocks", [2048, 400])
def test_mixed_workload_drains_with_both_options(
    model_dir, async_scheduling, num_blocks
):
    s = make_scheduler(
        model_dir,
        num_blocks=num_blocks,
        async_scheduling=async_scheduling,
        prefill_chunks_per_decode_step=1,
        decode_target_ms=200,
        prefix_refresh_s=0.5,
        ttft_guard_s=2,
        ttft_guard_target_ms=0,
    )
    want, got = drain(s, async_scheduling)
    assert got == want
    assert s.kv_cache_manager.block_pool.get_num_free_blocks() == num_blocks - 1


# ---------------------------------------------------------------- waiting order


def first_new_prefills(s, n, max_steps=200):
    """Run steps until n requests have had a first prefill step; ids in order."""
    order = []

    def record(out):
        for nr in out.scheduled_new_reqs:
            order.append(nr.req_id)

    for _ in range(max_steps):
        if len(order) >= n:
            break
        s.test_clock[0] += 1.0
        step(s, record)
    return order


def cached_a_then_queue(s):
    """A (320 tokens) finishes and stays cached; then X (600 new tokens) and A2
    (A + 32 tokens: 32 uncached) wait, X first."""
    a_tokens = tokens(1, 320)
    finish(s, make_request("A", a_tokens, 1))
    s.add_request(make_request("X", tokens(3, 600), 1))
    s.add_request(make_request("A2", a_tokens + [5] * 32, 1))


def test_order_fcfs_by_default(model_dir):
    s = make_scheduler(model_dir)
    assert s.waiting_order == "fcfs"
    cached_a_then_queue(s)
    assert first_new_prefills(s, 2) == ["X", "A2"]


def test_uncached_first_runs_the_cached_turn_first(model_dir):
    s = make_scheduler(model_dir, waiting_order="uncached_first")
    cached_a_then_queue(s)
    assert first_new_prefills(s, 2) == ["A2", "X"]


def test_age_bound_puts_the_old_request_first(model_dir):
    s = make_scheduler(
        model_dir, waiting_order="uncached_first", waiting_order_age_s=10
    )
    a_tokens = tokens(1, 320)
    finish(s, make_request("A", a_tokens, 1))
    s.add_request(make_request("X", tokens(3, 600), 1))
    # X is seen waiting at t=0, A2 arrives 10 s later: X has waited 10 s and goes first.
    s.test_clock[0] = 0.0
    s._update_ttft_guard()
    s.test_clock[0] = 10.0
    s.add_request(make_request("A2", a_tokens + [5] * 32, 1))
    s._update_ttft_guard()
    s._order_waiting()
    assert [r.request_id for r in s.waiting] == ["X", "A2"]
    # Without the bound, A2 (32 uncached tokens) goes first.
    s.waiting_order_age_s = 0.0
    s._order_waiting()
    assert [r.request_id for r in s.waiting] == ["A2", "X"]


def test_order_waits_while_a_prefill_is_in_progress(model_dir):
    s = make_scheduler(model_dir, waiting_order="uncached_first")
    a_tokens = tokens(1, 320)
    finish(s, make_request("A", a_tokens, 1))
    s.add_request(make_request("L", tokens(4, 1024), 1))
    step(s)  # L's first chunk: a prefill is in progress
    s.add_request(make_request("X", tokens(3, 600), 1))
    s.add_request(make_request("A2", a_tokens + [5] * 32, 1))
    s._order_waiting()
    assert [r.request_id for r in s.waiting] == ["X", "A2"]


def test_bad_order_rejected(model_dir):
    with pytest.raises(ValueError):
        make_scheduler(model_dir, waiting_order="lifo")
    with pytest.raises(ValueError):
        make_scheduler(model_dir, waiting_order_age_s=-1)


def test_order_from_env_and_control_file(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_WAITING_ORDER", "uncached_first")
    monkeypatch.setenv("VLLM_NEURON_WAITING_ORDER_AGE_S", "900")
    s = make_scheduler(model_dir)
    assert (s.waiting_order, s.waiting_order_age_s) == ("uncached_first", 900)
    monkeypatch.delenv("VLLM_NEURON_WAITING_ORDER")
    monkeypatch.delenv("VLLM_NEURON_WAITING_ORDER_AGE_S")
    ctl = ControlFile(tmp_path / "control")
    monkeypatch.setenv("VLLM_NEURON_SCHEDULER_CONTROL_FILE", str(ctl.path))
    s = make_scheduler(model_dir)
    ctl.write("waiting_order = uncached_first\nwaiting_order_age_s = 600\n")
    s.test_clock[0] = 10.0
    s._reload_control_file()
    assert (s.waiting_order, s.waiting_order_age_s) == ("uncached_first", 600)
    ctl.write("waiting_order = sideways\n")  # bad: keeps the current options
    s.test_clock[0] = 20.0
    s._reload_control_file()
    assert s.waiting_order == "uncached_first"


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("num_blocks", [2048, 400])
@pytest.mark.parametrize("age_s", [0, 3])
def test_mixed_workload_drains_with_uncached_first(
    model_dir, async_scheduling, num_blocks, age_s
):
    s = make_scheduler(
        model_dir,
        num_blocks=num_blocks,
        async_scheduling=async_scheduling,
        prefill_chunks_per_decode_step=1,
        decode_target_ms=200,
        prefix_refresh_s=0.5,
        waiting_order="uncached_first",
        waiting_order_age_s=age_s,
    )
    want, got = drain(s, async_scheduling)
    assert got == want
    assert s.kv_cache_manager.block_pool.get_num_free_blocks() == num_blocks - 1


# ------------------------------------------------- failures and prefix-cache opt-out


def two_waiting_on_a_shared_prefix(s):
    shared = tokens(1, 320)
    finish(s, make_request("A", shared, 1))
    finish(s, make_request("B", tokens(2, 320), 1))
    s.add_request(make_request("x", shared + [5] * 32, 1))
    s.add_request(make_request("y", shared + [6] * 32, 1))


def fail_second_lookup(s):
    coordinator = s.kv_cache_manager.coordinator
    real = coordinator.find_longest_cache_hit
    calls = [0]

    def flaky(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("injected lookup failure")
        return real(*args, **kwargs)

    coordinator.find_longest_cache_hit = flaky


def test_refresh_lookup_failure_leaves_the_free_queue_intact(model_dir):
    s = make_scheduler(model_dir, num_blocks=64, prefix_refresh_s=1)
    two_waiting_on_a_shared_prefix(s)
    before = free_ids(s)
    fail_second_lookup(s)
    s.test_clock[0] = 100.0
    with pytest.raises(RuntimeError, match="injected"):
        s._refresh_waiting_prefixes()
    assert free_ids(s) == before


def test_schedule_survives_a_failing_optional_feature(model_dir, caplog):
    s = make_scheduler(
        model_dir,
        num_blocks=64,
        prefix_refresh_s=1,
        waiting_order="uncached_first",
    )
    two_waiting_on_a_shared_prefix(s)
    fail_second_lookup(s)
    s.test_clock[0] = 100.0
    with caplog.at_level("ERROR", logger="vllm_neuron.vllm.core.scheduler"):
        s.schedule()  # must not raise
    assert "prefix_refresh_s" in s._optional_failed
    assert any("switched off" in r.getMessage() for r in caplog.records)
    num_free = s.kv_cache_manager.block_pool.get_num_free_blocks()
    assert len(free_ids(s)) == len(set(free_ids(s))) == num_free
    s.test_clock[0] = 200.0
    s.schedule()  # the failed feature stays off; the others keep running
    assert "waiting_order" not in s._optional_failed


def test_refresh_skips_requests_that_do_not_read_the_prefix_cache(model_dir):
    s = make_scheduler(model_dir, num_blocks=64, prefix_refresh_s=1)
    a2 = two_cached_then_waiting(s)
    a2.skip_reading_prefix_cache = True
    before = free_ids(s)
    s.test_clock[0] = 100.0
    s._refresh_waiting_prefixes()
    assert free_ids(s) == before
    assert s.prefix_refresh_blocks_moved == 0

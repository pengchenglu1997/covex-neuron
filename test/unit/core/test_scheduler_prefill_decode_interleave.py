# SPDX-License-Identifier: Apache-2.0
"""CPU tests for ``prefill_chunks_per_decode_step`` in NeuronScheduler.

Neuron cannot run a prefill and decodes in one batch. Without the option, branch 3.1 of
``NeuronScheduler.schedule()`` hides every running decode until the prefill's last chunk is
done. With ``prefill_chunks_per_decode_step = N``, after N prefill-chunk steps the next step
runs the decodes and hides the prefill. These tests drive the scheduler with a fake model
runner (one sampled token per request that reaches the end of its prompt) and check:

* the default keeps the old order (decodes wait for the whole prompt);
* with N, each decode waits at most N chunk steps, and the prefill needs the same chunks;
* no step mixes a prefill chunk with decodes, and no new request is admitted in a decode step;
* a long mixed workload finishes every request with the expected token counts.

Needs vLLM 0.29 (CPU is enough); no Neuron device or compiler.
"""

import json
import os

import pytest
import torch

pytest.importorskip("vllm")

from vllm.config import (
    CacheConfig,
    ModelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_neuron.vllm.core.scheduler import (
    NeuronAsyncScheduler,
    NeuronScheduler,
)

BLOCK = 16
CHUNK = 256  # max_num_batched_tokens: one prefill chunk per step
EOS = 0

_hash_ready = False


@pytest.fixture
def model_dir(tmp_path):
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
    interleave=0,
    max_num_seqs=8,
    num_blocks=4096,
    async_scheduling=False,
    decodes=None,
    target_ms=None,
    spec_tokens=0,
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
        enable_prefix_caching=False,
    )
    neuron_config = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [CHUNK],
        "num_seqs_buckets": [1, 2, 4, 8],
        "kv_cache_overcommit": True,
    }
    if interleave:
        neuron_config["prefill_chunks_per_decode_step"] = interleave
    if decodes is not None:
        neuron_config["decode_steps_per_prefill"] = decodes
    if target_ms is not None:
        neuron_config["decode_target_ms"] = target_ms
    extra = {}
    if spec_tokens:  # the scheduler needs no draft model: an n-gram GPU config (async scheduling accepts it)
        extra["speculative_config"] = SpeculativeConfig(
            method="ngram_gpu",
            num_speculative_tokens=spec_tokens,
            prompt_lookup_max=3,
            prompt_lookup_min=1,
        )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        additional_config={"neuron_config": neuron_config},
        **extra,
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
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def make_request(rid, prompt_len, max_tokens):
    global _hash_ready
    if not _hash_ready:
        init_none_hash(sha256)
        _hash_ready = True
    params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    params.update_from_generation_config({}, EOS)
    return Request(
        request_id=rid,
        prompt_token_ids=[(hash(rid) % 900) + 1] * prompt_len,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def step(scheduler, on_scheduled=None):
    """Run one schedule() + fake model step. Returns (prefill ids, decode ids, tokens).
    on_scheduled(out) runs between the two, e.g. to advance a fake clock."""
    out = scheduler.schedule()
    if on_scheduled is not None:
        on_scheduled(out)
    pre_computed = {}
    for nr in out.scheduled_new_reqs:
        pre_computed[nr.req_id] = nr.num_computed_tokens
    cached = out.scheduled_cached_reqs
    for i, rid in enumerate(cached.req_ids):
        pre_computed[rid] = cached.num_computed_tokens[i]
    prefill, decode, sampled = [], [], []
    req_ids = list(out.num_scheduled_tokens)
    for rid in req_ids:
        req = scheduler.requests[rid]
        n = out.num_scheduled_tokens[rid]
        start = pre_computed[rid]
        if start < req.num_prompt_tokens:
            prefill.append(rid)
            # A token comes out only when this chunk reaches the end of the prompt.
            sampled.append([7] if start + n >= req.num_prompt_tokens else [])
        else:
            decode.append(rid)
            assert n == 1, f"decode {rid} scheduled {n} tokens"
            sampled.append([7])
    mro = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={r: i for i, r in enumerate(req_ids)},
        sampled_token_ids=sampled,
    )
    scheduler.update_from_output(out, mro)
    return prefill, decode, out


def run_until_idle(scheduler, max_steps=10_000):
    """Drain the scheduler. Each trace entry: (prefill ids, decode ids, decodes that were
    ready before the step), where ready = running and past the end of its prompt."""
    trace = []
    for _ in range(max_steps):
        if not scheduler.requests:
            return trace
        ready = [
            r.request_id
            for r in scheduler.running
            if r.num_computed_tokens >= r.num_prompt_tokens
        ]
        prefill, decode, _out = step(scheduler)
        # Neuron: a batch is either one prefill or decodes only.
        assert not (prefill and decode), (
            f"mixed batch: prefill={prefill} decode={decode}"
        )
        assert len(prefill) <= 1, f"more than one prefill in a batch: {prefill}"
        trace.append((prefill, decode, ready))
    raise AssertionError("scheduler did not drain")


def longest_wait(trace):
    """Most prefill steps in a row during which some decode was ready and got nothing."""
    worst = run = 0
    for prefill, _, ready in trace:
        if prefill and ready:
            run += 1
            worst = max(worst, run)
        else:
            run = 0
    return worst


def setup_decodes_then_long_prefill(scheduler, n_decodes=3, long_len=CHUNK * 6):
    """Start n short requests and bring them into decode, then add one long prompt."""
    for i in range(n_decodes):
        scheduler.add_request(make_request(f"d{i}", 32, 200))
    # Short prompts prefill one per step (decode steps may come between them), until all
    # of them decode.
    for _ in range(50):
        prefill, decode, _ = step(scheduler)
        if not prefill and len(decode) == n_decodes:
            break
    else:
        raise AssertionError("short requests did not reach decode")
    scheduler.add_request(make_request("long", long_len, 4))


def test_default_holds_decodes_for_the_whole_prompt(model_dir):
    s = make_scheduler(model_dir)
    setup_decodes_then_long_prefill(s)
    kinds = []
    for _ in range(12):
        prefill, decode, _ = step(s)
        assert not (prefill and decode)
        kinds.append("P" if prefill else "D" if decode else "-")
    # Six chunks of the long prompt in a row, nothing in between.
    first_p = kinds.index("P")
    assert kinds[first_p : first_p + 6] == ["P"] * 6
    assert s.prefill_chunks_per_decode_step == 0


@pytest.mark.parametrize("n", [1, 2, 3])
def test_decode_step_after_every_n_chunks(model_dir, n):
    s = make_scheduler(model_dir, interleave=n)
    setup_decodes_then_long_prefill(s)
    kinds = []
    long_chunks = 0
    while "long" in s.requests and s.requests["long"].num_output_tokens == 0:
        prefill, decode, _out = step(s)
        assert not (prefill and decode)
        if prefill:
            assert prefill == ["long"]
            long_chunks += 1
            kinds.append("P")
        elif decode:
            assert set(decode) == {"d0", "d1", "d2"}, decode
            kinds.append("D")
    # The prompt still takes its six chunks.
    assert long_chunks == 6
    # No more than n chunk steps in a row once the prefill has started.
    first_p = kinds.index("P")
    run = 0
    for k in kinds[first_p:]:
        run = run + 1 if k == "P" else 0
        assert run <= n, kinds
    # Every decode got a token between consecutive chunk groups.
    expected_decode_steps = (6 - 1) // n
    assert kinds[first_p:].count("D") >= expected_decode_steps, kinds


def test_no_admission_during_interleaved_decode_step(model_dir):
    s = make_scheduler(model_dir, interleave=1)
    setup_decodes_then_long_prefill(s)
    # Two more prompts arrive while the long one prefills.
    step(s)  # first chunk of "long"
    s.add_request(make_request("late0", 64, 4))
    s.add_request(make_request("late1", 64, 4))
    while s.requests["long"].num_output_tokens == 0:
        prefill, _decode, out = step(s)
        assert not out.scheduled_new_reqs or prefill, (
            "new request admitted in a decode step"
        )
        assert "late0" not in prefill and "late1" not in prefill, (
            "a new prefill started before the running one finished"
        )
    trace = run_until_idle(s)
    assert trace


def test_counter_resets_when_no_prefill(model_dir):
    s = make_scheduler(model_dir, interleave=2)
    setup_decodes_then_long_prefill(s, long_len=CHUNK * 2)
    seen = []
    for _ in range(8):
        prefill, _decode, _ = step(s)
        seen.append("P" if prefill else "D")
    # Two chunks fit in N=2: the prompt runs straight through.
    first_p = seen.index("P")
    assert seen[first_p : first_p + 2] == ["P", "P"]
    assert s._prefill_steps_since_decode == 0


@pytest.mark.parametrize("n", [0, 1, 4])
def test_mixed_workload_drains_with_right_token_counts(model_dir, n):
    s = make_scheduler(model_dir, interleave=n, max_num_seqs=8, num_blocks=2048)
    lengths = [40, 700, 1500, 90, 2600, 300, 1200, 50, 3000, 512, 33, 1800]
    max_tokens = [30, 5, 12, 60, 3, 25, 8, 40, 2, 16, 50, 9]
    want = {}
    for i, (pl, mt) in enumerate(zip(lengths, max_tokens)):
        rid = f"r{i}"
        want[rid] = mt
        s.add_request(make_request(rid, pl, mt))
    got = {}
    orig_free = s._free_request

    def record(request, *a, **k):
        got[request.request_id] = request.num_output_tokens
        return orig_free(request, *a, **k)

    s._free_request = record
    trace = run_until_idle(s)
    assert got == want
    wait = longest_wait(trace)
    if n:
        # A ready decode never waits more than n prefill steps in a row.
        assert wait <= n, wait
    else:
        # The default makes decodes wait for whole long prompts (3,000 tokens = 12 chunks).
        assert wait >= 10, wait


def classify(scheduler, out):
    """Split a SchedulerOutput into prefill / decode ids and the fake sampled tokens."""
    pre = {nr.req_id: nr.num_computed_tokens for nr in out.scheduled_new_reqs}
    c = out.scheduled_cached_reqs
    for i, rid in enumerate(c.req_ids):
        pre[rid] = c.num_computed_tokens[i]
    prefill, decode, sampled = [], [], []
    req_ids = list(out.num_scheduled_tokens)
    for rid in req_ids:
        req = scheduler.requests[rid]
        n = out.num_scheduled_tokens[rid]
        if pre[rid] < req.num_prompt_tokens:
            prefill.append(rid)
            sampled.append([7] if pre[rid] + n >= req.num_prompt_tokens else [])
        else:
            decode.append(rid)
            assert n == 1, f"decode {rid} scheduled {n} tokens"
            sampled.append([7])
    return prefill, decode, req_ids, sampled


def run_async_until_idle(scheduler, depth=2, max_steps=20_000):
    """Drive an async scheduler the way the engine's batch queue does: schedule up to
    `depth` steps ahead, then apply the oldest step's output."""
    inflight, trace = [], []
    for _ in range(max_steps):
        if not scheduler.requests and not inflight:
            return trace
        out = None
        if len(inflight) < depth and scheduler.requests:
            ready = [
                r.request_id
                for r in scheduler.running
                if r.num_computed_tokens >= r.num_prompt_tokens
            ]
            out = scheduler.schedule()
            if out.total_num_scheduled_tokens > 0:
                prefill, decode, req_ids, sampled = classify(scheduler, out)
                assert not (prefill and decode), f"mixed batch: {prefill} {decode}"
                assert len(prefill) <= 1
                trace.append((prefill, decode, ready))
                inflight.append((out, req_ids, sampled))
            else:
                out = None
        if out is None or len(inflight) >= depth:
            if not inflight:
                continue
            o, req_ids, sampled = inflight.pop(0)
            scheduler.update_from_output(
                o,
                ModelRunnerOutput(
                    req_ids=req_ids,
                    req_id_to_index={r: i for i, r in enumerate(req_ids)},
                    sampled_token_ids=sampled,
                ),
            )
    raise AssertionError("async scheduler did not drain")


@pytest.mark.parametrize("n", [0, 1, 3])
def test_async_scheduler_mixed_workload(model_dir, n):
    from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler

    s = make_scheduler(model_dir, interleave=n, async_scheduling=True)
    assert isinstance(s, NeuronAsyncScheduler)
    lengths = [40, 700, 1500, 90, 2600, 300, 1200, 50, 3000, 512, 33, 1800]
    max_tokens = [30, 5, 12, 60, 3, 25, 8, 40, 2, 16, 50, 9]
    want, got = {}, {}
    for i, (pl, mt) in enumerate(zip(lengths, max_tokens)):
        want[f"r{i}"] = mt
        s.add_request(make_request(f"r{i}", pl, mt))
    orig_free = s._free_request

    def record(request, *a, **k):
        got[request.request_id] = request.num_output_tokens
        return orig_free(request, *a, **k)

    s._free_request = record
    trace = run_async_until_idle(s)
    assert got == want
    wait = longest_wait(trace)
    if n:
        assert wait <= n, wait
    else:
        assert wait >= 10, wait


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("n", [0, 1])
def test_tight_kv_with_preemption(model_dir, n, async_scheduling):
    """KV pool of 4,800 tokens for 8 requests of up to 1,500-token prompts: preemption
    happens. Every request still finishes with its token count and no batch is mixed."""
    s = make_scheduler(
        model_dir, interleave=n, num_blocks=300, async_scheduling=async_scheduling
    )
    lengths = [900, 1500, 700, 1200, 400, 1100, 800, 1300, 600, 1000]
    max_tokens = [60, 40, 80, 50, 90, 30, 70, 45, 85, 55]
    want, got = {}, {}
    for i, (pl, mt) in enumerate(zip(lengths, max_tokens)):
        want[f"r{i}"] = mt
        s.add_request(make_request(f"r{i}", pl, mt))
    orig_free = s._free_request

    def record(request, *a, **k):
        got[request.request_id] = request.num_output_tokens
        return orig_free(request, *a, **k)

    s._free_request = record
    preempted = []
    orig_preempt = s._preempt_request

    def count_preempt(request, *a, **k):
        preempted.append(request.request_id)
        return orig_preempt(request, *a, **k)

    s._preempt_request = count_preempt
    if async_scheduling:
        run_async_until_idle(s)
    else:
        run_until_idle(s)
    assert got == want
    assert preempted, "the test is meant to preempt"


def test_negative_value_rejected(model_dir):
    with pytest.raises(ValueError):
        make_scheduler(model_dir, interleave=-1)


def long_prompt_pattern(s):
    """P / D kinds from the long prompt's first chunk until its first token."""
    kinds = []
    while "long" in s.requests and s.requests["long"].num_output_tokens == 0:
        prefill, decode, _out = step(s)
        assert not (prefill and decode)
        if prefill:
            assert prefill == ["long"]
            kinds.append("P")
        elif decode:
            kinds.append("D")
    return kinds[kinds.index("P") :]


@pytest.mark.parametrize("n, m", [(1, 2), (1, 3), (2, 2)])
def test_m_decode_steps_after_every_n_chunks(model_dir, n, m):
    s = make_scheduler(model_dir, interleave=n, decodes=m)
    setup_decodes_then_long_prefill(s)
    kinds = long_prompt_pattern(s)
    assert kinds.count("P") == 6  # the prompt's six chunks, none lost
    # Runs alternate: n chunks, then m decode steps, until the prompt's last chunk.
    runs = []
    for k in kinds:
        if runs and runs[-1][0] == k:
            runs[-1][1] += 1
        else:
            runs.append([k, 1])
    for k, length in runs[:-1]:
        assert length == (n if k == "P" else m), kinds
    assert runs[-1][0] == "P" and runs[-1][1] <= n, kinds


def test_one_decode_step_is_the_default(model_dir):
    a = make_scheduler(model_dir, interleave=1)
    b = make_scheduler(model_dir, interleave=1, decodes=1)
    setup_decodes_then_long_prefill(a)
    setup_decodes_then_long_prefill(b)
    assert a.decode_steps_per_prefill == 1
    assert long_prompt_pattern(a) == long_prompt_pattern(b) == ["P", "D"] * 5 + ["P"]


@pytest.mark.parametrize("m", [1, 3])
def test_m_decode_steps_mixed_workload_drains(model_dir, m):
    s = make_scheduler(
        model_dir, interleave=1, decodes=m, max_num_seqs=8, num_blocks=2048
    )
    for i in range(6):
        s.add_request(make_request(f"r{i}", 32 + 300 * i, 20 + 7 * i))
    trace = run_until_idle(s)
    assert longest_wait(trace) <= 1


def test_decode_steps_below_one_rejected(model_dir):
    with pytest.raises(ValueError):
        make_scheduler(model_dir, interleave=1, decodes=0)


class FakeStepTimes:
    """A fake clock for decode_target_ms: a step with a prefill chunk takes
    prefill_s, a decode step decode_s. Pass .advance as step()'s on_scheduled."""

    def __init__(self, scheduler, prefill_s, decode_s):
        self.now = 0.0
        self.prefill_s = prefill_s
        self.decode_s = decode_s
        self.on_long = None
        scheduler._clock = lambda: self.now

    def advance(self, out):
        if self.on_long is not None and "long" in out.num_scheduled_tokens:
            self.prefill_s = self.on_long
        if out.total_num_scheduled_tokens > len(out.num_scheduled_tokens):
            self.now += self.prefill_s
        elif out.total_num_scheduled_tokens:
            self.now += self.decode_s


def decode_runs(s, times, long_len):
    """Set up three decodes and a long prompt; return the lengths of the decode
    runs between its chunks (until its first token)."""
    for i in range(3):
        s.add_request(make_request(f"d{i}", 32, 400))
    for _ in range(50):
        prefill, decode, _ = step(s, times.advance)
        if not prefill and len(decode) == 3:
            break
    s.add_request(make_request("long", long_len, 4))
    kinds = []
    while "long" in s.requests and s.requests["long"].num_output_tokens == 0:
        prefill, decode, _ = step(s, times.advance)
        assert not (prefill and decode)
        kinds.append("P" if prefill else "D" if decode else "-")
    kinds = kinds[kinds.index("P") :]
    assert kinds.count("P") == -(-long_len // CHUNK)
    runs, n = [], 0
    for k in kinds:
        if k == "D":
            n += 1
        elif n:
            runs.append(n)
            n = 0
    return runs


@pytest.mark.parametrize(
    "prefill_s, decode_s, target_ms, floor, want",
    [
        # (1 x 0.5 + M x 0.1) / M <= 0.3 -> M >= 2.5 -> 3
        (0.5, 0.1, 300, 1, 3),
        # target far above: the floor holds
        (0.5, 0.1, 2000, 2, 2),
        # target below a decode step: divisor 0.25 x 0.1, 0.5 / 0.025 = 20 -> cap 16
        (0.5, 0.1, 50, 1, 16),
    ],
)
def test_target_sets_decode_steps_per_turn(
    model_dir, prefill_s, decode_s, target_ms, floor, want
):
    s = make_scheduler(model_dir, interleave=1, decodes=floor, target_ms=target_ms)
    times = FakeStepTimes(s, prefill_s, decode_s)
    runs = decode_runs(s, times, CHUNK * 4)
    assert runs == [want] * 3, runs
    assert s._step_time_ema["prefill"] == pytest.approx(prefill_s)
    assert s._step_time_ema["decode"] == pytest.approx(decode_s)


def test_target_follows_slower_prefill(model_dir):
    # Prefill steps take 0.1 s (M 1 meets 300 ms) until the long prompt's first
    # chunk, then 1.0 s: the decode runs grow towards 1.0 / 0.2 = 5.
    s = make_scheduler(model_dir, interleave=1, target_ms=300)
    times = FakeStepTimes(s, 0.1, 0.1)
    times.on_long = 1.0
    runs = decode_runs(s, times, CHUNK * 12)
    assert runs[0] <= 2, runs
    assert runs[-1] == 5, runs
    assert runs == sorted(runs), runs


def test_target_without_measurements_uses_the_floor(model_dir):
    s = make_scheduler(model_dir, interleave=1, decodes=2, target_ms=300)
    assert s._step_time_ema == {}
    assert s._decode_steps_this_turn() == 2


def test_no_target_no_timing(model_dir):
    s = make_scheduler(model_dir, interleave=1)
    setup_decodes_then_long_prefill(s)
    for _ in range(5):
        step(s)
    assert s._step_time_ema == {} and s._pending_step_kinds == {}


def test_target_with_async_scheduler(model_dir):
    # Ergo serves with the async scheduler: two steps in flight. All requests
    # finish with their token counts, both step kinds get measured, and no
    # scheduled step stays pending.
    s = make_scheduler(model_dir, interleave=1, async_scheduling=True, target_ms=300)
    lengths = [40, 700, 1500, 90, 2600, 300, 1200, 50, 3000, 512, 33, 1800]
    max_tokens = [30, 5, 12, 60, 3, 25, 8, 40, 2, 16, 50, 9]
    want, got = {}, {}
    for i, (pl, mt) in enumerate(zip(lengths, max_tokens)):
        want[f"r{i}"] = mt
        s.add_request(make_request(f"r{i}", pl, mt))
    orig_free = s._free_request

    def record(request, *a, **k):
        got[request.request_id] = request.num_output_tokens
        return orig_free(request, *a, **k)

    s._free_request = record
    run_async_until_idle(s)
    assert got == want
    assert set(s._step_time_ema) == {"prefill", "decode"}
    assert s._pending_step_kinds == {}


def test_negative_target_rejected(model_dir):
    with pytest.raises(ValueError):
        make_scheduler(model_dir, interleave=1, target_ms=-1)


ENV_KEYS = (
    "VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP",
    "VLLM_NEURON_DECODE_STEPS_PER_PREFILL",
    "VLLM_NEURON_DECODE_TARGET_MS",
)


def test_env_sets_options_without_neuron_config(model_dir, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP", "1")
    monkeypatch.setenv("VLLM_NEURON_DECODE_STEPS_PER_PREFILL", "2")
    monkeypatch.setenv("VLLM_NEURON_DECODE_TARGET_MS", "200")
    s = make_scheduler(model_dir)
    assert s.prefill_chunks_per_decode_step == 1
    assert s.decode_steps_per_prefill == 2
    assert s.decode_target_s == pytest.approx(0.2)
    # Same behaviour as the neuron_config route.
    monkeypatch.delenv("VLLM_NEURON_DECODE_TARGET_MS")
    a, b = make_scheduler(model_dir), make_scheduler(model_dir, interleave=1, decodes=2)
    setup_decodes_then_long_prefill(a)
    setup_decodes_then_long_prefill(b)
    assert long_prompt_pattern(a) == long_prompt_pattern(b)


def test_env_overrides_neuron_config(model_dir, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP", "0")
    s = make_scheduler(model_dir, interleave=3)
    assert s.prefill_chunks_per_decode_step == 0


def test_empty_env_falls_back_to_neuron_config(model_dir, monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "")
    s = make_scheduler(model_dir, interleave=2, decodes=3, target_ms=150)
    assert (s.prefill_chunks_per_decode_step, s.decode_steps_per_prefill) == (2, 3)
    assert s.decode_target_s == pytest.approx(0.15)


def test_env_values_are_validated(model_dir, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DECODE_STEPS_PER_PREFILL", "0")
    with pytest.raises(ValueError):
        make_scheduler(model_dir)


# ---- VLLM_NEURON_SCHEDULER_CONTROL_FILE: options changed while the server runs ----


class ControlFile:
    """A control file whose mtime moves forward on every write, so a rewrite in
    the same clock tick is still seen as a change."""

    def __init__(self, path):
        self.path = path
        self.writes = 0

    def write(self, text):
        self.path.write_text(text)
        self.writes += 1
        ns = self.writes * 10**9
        os.utime(self.path, ns=(ns, ns))


def make_controlled(model_dir, tmp_path, monkeypatch, text=None, **kw):
    """A scheduler reading tmp_path/control (written with `text` unless None), with
    a clock that moves 2 s per call so every schedule() may re-read the file."""
    ctl = ControlFile(tmp_path / "control")
    if text is not None:
        ctl.write(text)
    monkeypatch.setenv("VLLM_NEURON_SCHEDULER_CONTROL_FILE", str(ctl.path))
    s = make_scheduler(model_dir, **kw)
    ticks = iter(range(0, 10**9, 2))
    s._clock = lambda: float(next(ticks))
    return s, ctl


def options(s):
    return (
        s.prefill_chunks_per_decode_step,
        s.decode_steps_per_prefill,
        round(s.decode_target_s * 1e3, 6),
    )


@pytest.mark.parametrize("n, m", [(1, 1), (1, 3), (2, 2)])
def test_control_file_turns_interleave_on_in_a_running_server(
    model_dir, tmp_path, monkeypatch, n, m
):
    # Started with the options off; after the file is written the long prompt is
    # scheduled exactly as by a server started with N, M.
    s, ctl = make_controlled(model_dir, tmp_path, monkeypatch)
    setup_decodes_then_long_prefill(s)
    assert options(s) == (0, 1, 0)
    ctl.write(f"prefill_chunks_per_decode_step={n}\ndecode_steps_per_prefill={m}\n")
    got = long_prompt_pattern(s)
    monkeypatch.delenv("VLLM_NEURON_SCHEDULER_CONTROL_FILE")
    ref = make_scheduler(model_dir, interleave=n, decodes=m)
    setup_decodes_then_long_prefill(ref)
    assert got == long_prompt_pattern(ref)
    assert "D" in got


def test_control_file_off_and_back_to_startup_values(model_dir, tmp_path, monkeypatch):
    s, ctl = make_controlled(
        model_dir, tmp_path, monkeypatch, interleave=1, decodes=2, target_ms=150
    )
    setup_decodes_then_long_prefill(s)
    ctl.write("prefill_chunks_per_decode_step = 0  # off\n")
    got = long_prompt_pattern(s)
    assert got == ["P"] * 6, got  # the default: decodes wait for the whole prompt
    # Keys not in the file take their start-up values; an empty file restores all.
    ctl.write("")
    s.schedule()
    assert options(s) == (1, 2, 150)


def test_env_style_keys_accepted(model_dir, tmp_path, monkeypatch):
    s, _ = make_controlled(
        model_dir,
        tmp_path,
        monkeypatch,
        text="VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP=1\n"
        "VLLM_NEURON_DECODE_TARGET_MS=200\n",
    )
    s.schedule()
    assert options(s) == (1, 1, 200)


@pytest.mark.parametrize(
    "bad",
    [
        "decode_steps_per_prefill=0",
        "prefill_chunks_per_decode_step=-1",
        "decode_target_ms=-5",
        "decode_target_ms=nan",
        "decode_target_ms=abc",
        "max_num_seqs=64",
        "prefill_chunks_per_decode_step 1",
        # one bad line spoils the file: nothing in it is applied
        "prefill_chunks_per_decode_step=3\ndecode_steps_per_prefill=0",
    ],
)
def test_bad_control_file_keeps_current_options(model_dir, tmp_path, monkeypatch, bad):
    s, ctl = make_controlled(model_dir, tmp_path, monkeypatch, interleave=1)
    ctl.write("prefill_chunks_per_decode_step=2\ndecode_steps_per_prefill=2\n")
    s.schedule()
    assert options(s) == (2, 2, 0)
    ctl.write(bad)
    s.schedule()  # no exception: a running server keeps serving
    assert options(s) == (2, 2, 0)


def test_missing_control_file_keeps_startup_values(model_dir, tmp_path, monkeypatch):
    s, _ = make_controlled(model_dir, tmp_path, monkeypatch, interleave=1, decodes=3)
    setup_decodes_then_long_prefill(s)
    assert options(s) == (1, 3, 0)
    assert long_prompt_pattern(s).count("D") > 0


def test_control_file_read_at_most_once_a_second(model_dir, tmp_path, monkeypatch):
    s, ctl = make_controlled(model_dir, tmp_path, monkeypatch)
    now = [100.0]
    s._clock = lambda: now[0]
    ctl.write("prefill_chunks_per_decode_step=1")
    s.schedule()
    assert options(s)[0] == 1
    ctl.write("prefill_chunks_per_decode_step=2")
    now[0] += 0.5
    s.schedule()
    assert options(s)[0] == 1
    now[0] += 0.6
    s.schedule()
    assert options(s)[0] == 2


def test_target_set_later_uses_times_measured_before(model_dir, tmp_path, monkeypatch):
    # With a control file the step times are measured while the options are off,
    # so a target written later acts at once: (1 x 0.5 + M x 0.1) / M <= 0.3 -> 3.
    s, ctl = make_controlled(model_dir, tmp_path, monkeypatch)
    times = FakeStepTimes(s, 0.5, 0.1)
    for i in range(3):
        s.add_request(make_request(f"d{i}", 32, 400))
    s.add_request(make_request("long", CHUNK * 8, 4))
    for _ in range(12):
        step(s, times.advance)
    assert set(s._step_time_ema) == {"prefill", "decode"}
    ctl.write("prefill_chunks_per_decode_step=1\ndecode_target_ms=300\n")
    times.now += 5
    step(s, times.advance)
    assert options(s) == (1, 1, 300)
    assert s._decode_steps_this_turn() == 3


def test_no_control_file_no_reads_and_no_timing(model_dir, monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_SCHEDULER_CONTROL_FILE", raising=False)
    s = make_scheduler(model_dir, interleave=1)

    setup_decodes_then_long_prefill(s)
    for _ in range(5):
        step(s)
    assert s._control_checked_at is None  # returned before any clock or stat
    assert s._step_time_ema == {} and s._pending_step_kinds == {}


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_switching_mid_run_finishes_every_request(
    model_dir, tmp_path, monkeypatch, async_scheduling
):
    # Options rewritten every 7 schedule() calls, in the middle of prompts and of
    # decode turns: every request still gets its token count, no batch mixes a
    # prefill with decodes, and no scheduled step stays pending.
    s, ctl = make_controlled(
        model_dir, tmp_path, monkeypatch, async_scheduling=async_scheduling
    )
    settings = [
        "prefill_chunks_per_decode_step=1",
        "prefill_chunks_per_decode_step=2\ndecode_steps_per_prefill=3",
        "",
        "prefill_chunks_per_decode_step=1\ndecode_target_ms=50",
        "prefill_chunks_per_decode_step=0",
    ]
    calls = [0]
    orig_schedule = s.schedule

    def schedule(*a, **k):
        calls[0] += 1
        if calls[0] % 7 == 0:
            ctl.write(settings[(calls[0] // 7) % len(settings)])
        return orig_schedule(*a, **k)

    s.schedule = schedule
    lengths = [40, 700, 1500, 90, 2600, 300, 1200, 50, 3000, 512, 33, 1800]
    max_tokens = [30, 5, 12, 60, 3, 25, 8, 40, 2, 16, 50, 9]
    want, got = {}, {}
    for i, (pl, mt) in enumerate(zip(lengths, max_tokens)):
        want[f"r{i}"] = mt
        s.add_request(make_request(f"r{i}", pl, mt))
    orig_free = s._free_request

    def record(request, *a, **k):
        got[request.request_id] = request.num_output_tokens
        return orig_free(request, *a, **k)

    s._free_request = record
    if async_scheduling:
        run_async_until_idle(s)
    else:
        run_until_idle(s)
    assert got == want
    assert ctl.writes >= 10
    assert s._pending_step_kinds == {}

# SPDX-License-Identifier: Apache-2.0
"""CPU tests: with DCP, every prefill chunk starts on the ownership stride, also with DSpark.

DCP prefill reads the cached part of the prompt from the KV cache rank by rank. The model runner
(``_build_attention_metadata``) therefore needs the largest computed-token count of a prefill step
(``cached_seq_len``) to be a multiple of ``decode_context_parallel_size * block_size`` (here
8 * 32 = 256) and raises otherwise. The count grows by the chunk size, so every chunk but the last
must end on the stride.

The base scheduler cuts a chunk to ``min(max_num_scheduled_tokens, max_num_batched_tokens -
drafting_slots)``. DSpark takes K - 1 drafting slots off that (K = 7: 2048 - 6 = 2042), so the
first chunk of a prompt longer than 2042 tokens ends at 2042 and the next step raised
"DCP prefill requires cached_seq_len to be divisible by 256; got 2042". It does not need a
prefix-cache hit (hits land on the stride: the scheduler block size is ``block_size * dcp``), and
it does not need a decode row in the step (the scheduler keeps them apart); these tests show
both.

The tests drive a NeuronScheduler with the real KVCacheManager (prefix caching on, DCP 8, KV block
32, a real DSpark speculative config) and a fake device that applies the runner's rule to every
step: ``is_decode = max_query_len <= 1 + max_num_draft_tokens``; for a step that is not decode,
``cached_seq_len`` = the largest computed count among the scheduled rows (the runner drops the
unscheduled rows from its batch). Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import json

import pytest
import torch

pytest.importorskip("vllm")

from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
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
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_neuron.vllm.core.scheduler import NeuronScheduler
from vllm_neuron.vllm.model_runner_v2_policy import patch_vllm_config_for_neuron

DCP = 8
BLOCK = 32
STRIDE = DCP * BLOCK  # 256: the ownership stride, and the scheduler block size
BUDGET = 2048  # max_num_batched_tokens
K = 7  # num_speculative_tokens of the DSpark run: 6 drafting slots

TARGET = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 16,
    "num_hidden_layers": 2,
    "vocab_size": 1024,
    "max_position_embeddings": 16384,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1e6,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
}
# The Ergo DSpark checkpoint's config.json, scaled down (as in test_dspark_v1_policy).
DRAFT = {
    "architectures": ["DSparkDraftModel"],
    "model_type": "qwen3",
    "block_size": 8,
    "dflash_config": {
        "markov_rank": 16,
        "mask_token_id": 4,
        "projector_type": "dspark",
        "target_layer_ids": [0, 1],
    },
    "draft_vocab_size": 1024,
    "vocab_size": 1024,
    "hidden_size": 128,
    "head_dim": 16,
    "intermediate_size": 256,
    "num_attention_heads": 64,
    "num_hidden_layers": 2,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000,
    "sliding_window": 32768,
    "max_position_embeddings": 16384,
    "torch_dtype": "bfloat16",
}


@pytest.fixture(autouse=True)
def _dcp_row_verify(monkeypatch):
    """The served target (contrib Ergo) verifies as one-token rows, so DSpark may run with DCP;
    the tiny Qwen3 target of this test is not registered as such, so allow it here."""
    from vllm_neuron.vllm.platform import NeuronPlatform

    monkeypatch.setattr(NeuronPlatform, "_dcp_spec_allowed", classmethod(lambda c, v: True))


@pytest.fixture
def model_dirs(tmp_path):
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (target / "config.json").write_text(json.dumps(TARGET))
    (draft / "config.json").write_text(json.dumps(DRAFT))
    return str(target), str(draft)


def make_scheduler(model_dirs, dspark=True, interleave=1):
    patch_vllm_config_for_neuron()
    target_dir, draft_dir = model_dirs
    parallel_config = ParallelConfig(
        tensor_parallel_size=64, decode_context_parallel_size=DCP
    )
    model_config = ModelConfig(
        model=target_dir,
        dtype="bfloat16",
        seed=0,
        skip_tokenizer_init=True,
        max_model_len=16384,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=BUDGET,
        max_model_len=16384,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        watermark=0.0,
        async_scheduling=False,
    )
    cache_config = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    neuron_config = {
        "num_batched_tokens_buckets": [BUDGET],
        "kv_segment_size_buckets": [BUDGET],
        "num_seqs_buckets": [1, 2, 4, 8],
        "kv_cache_overcommit": True,
    }
    if interleave:
        neuron_config["prefill_chunks_per_decode_step"] = interleave
    extra = {}
    if dspark:
        extra["speculative_config"] = SpeculativeConfig(
            method="dspark",
            model=draft_dir,
            num_speculative_tokens=K,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=parallel_config,
        additional_config={"neuron_config": neuron_config},
        **extra,
    )
    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    num_blocks = 4096
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    return NeuronScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=STRIDE,  # what the engine passes: block_size * dcp
        hash_block_size=STRIDE,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


_hash_ready = False


def make_request(rid, tokens, max_tokens):
    global _hash_ready
    if not _hash_ready:
        init_none_hash(sha256)
        _hash_ready = True
    params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    params.update_from_generation_config({}, 0)
    return Request(
        request_id=rid,
        prompt_token_ids=list(tokens),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(STRIDE, sha256),
    )


def prompt(seed, n):
    return [(seed * 7919 + i * 31) % 900 + 1 for i in range(n)]


class RunnerRule:
    """Executes SchedulerOutputs like the Neuron runner's input checks, with a trivial model.

    Every sampled token is 7 and every draft is wrong, so a decode row advances one token and the
    scheduler still sends 1 + K rows. Records, per step, what the runner's DCP rule sees.
    """

    def __init__(self, scheduler, spec):
        self.s = scheduler
        self.spec = spec
        self.violations = []  # (cached_seq_len, {rid: (computed, scheduled)})
        self.chunk_starts = {}  # rid -> [computed count at each prefill chunk]
        self.hits = {}  # rid -> computed tokens at its first step
        self.mixed_steps = 0  # steps with a prefill chunk and a decode row
        self.max_chunk = 0
        self.out_tokens = {}

    def step(self):
        out = self.s.schedule()
        if out.total_num_scheduled_tokens == 0:
            return False
        computed = {nr.req_id: nr.num_computed_tokens for nr in out.scheduled_new_reqs}
        cached = out.scheduled_cached_reqs
        for rid, n in zip(cached.req_ids, cached.num_computed_tokens):
            computed[rid] = n
        padded = out.num_scheduled_tokens_padded or out.num_scheduled_tokens
        max_query_len = max(
            padded.get(rid, n) for rid, n in out.num_scheduled_tokens.items()
        )
        drafts = out.scheduled_spec_decode_tokens or {}
        max_draft = max([len(drafts.get(rid, ())) for rid in computed] or [0])
        is_decode = max_query_len <= 1 + max_draft
        cached_seq_len = max(computed.values())
        if not is_decode and cached_seq_len % STRIDE:
            self.violations.append(
                (
                    cached_seq_len,
                    {r: (computed[r], out.num_scheduled_tokens[r]) for r in computed},
                )
            )
        sampled, req_ids = [], list(out.num_scheduled_tokens)
        kinds = set()
        for rid in req_ids:
            req = self.s.requests[rid]
            n = out.num_scheduled_tokens[rid]
            start = computed[rid]
            self.hits.setdefault(rid, start)
            if start < req.num_prompt_tokens:
                kinds.add("prefill")
                self.chunk_starts.setdefault(rid, []).append(start)
                self.max_chunk = max(self.max_chunk, n)
                sampled.append([7] if start + n >= req.num_prompt_tokens else [])
            else:
                kinds.add("decode")
                sampled.append([7])
        if len(kinds) > 1:
            self.mixed_steps += 1
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
        )
        engine_outputs = self.s.update_from_output(out, mro)
        for eco in engine_outputs.values():
            for o in eco.outputs:
                self.out_tokens.setdefault(o.request_id, []).extend(o.new_token_ids)
        if self.spec:
            live = [r for r in req_ids if r in self.s.requests]
            self.s.update_draft_token_ids(
                DraftTokenIds(live, [[1 + i for i in range(K)] for _ in live])
            )
        return True

    def run_until(self, done, max_steps=20_000):
        for _ in range(max_steps):
            if done():
                return
            self.step()
        raise AssertionError("did not finish")

    def finished(self, *rids):
        return lambda: all(r not in self.s.requests for r in rids)

    def add(self, rid, tokens, max_tokens):
        self.s.add_request(make_request(rid, tokens, max_tokens))


def test_dspark_drafting_slots_are_what_shortens_the_base_chunk(model_dirs):
    """The 2042 of the device failure: 2048 less the K - 1 drafting slots of DSpark (K = 7)."""
    s = make_scheduler(model_dirs)
    assert s._drafting_slots() == K - 1
    assert BUDGET - (K - 1) == 2042
    assert make_scheduler(model_dirs, dspark=False)._drafting_slots() == 0


def test_a_long_prompt_starts_every_chunk_on_the_stride(model_dirs):
    """No prefix-cache hit involved: a 5000-token prompt alone on an empty server."""
    s = make_scheduler(model_dirs)
    run = RunnerRule(s, spec=True)
    run.add("r", prompt(1, 5000), 4)
    run.run_until(run.finished("r"))
    assert run.hits["r"] == 0
    assert run.chunk_starts["r"] == [0, 2048, 4096]
    assert all(c % STRIDE == 0 for c in run.chunk_starts["r"]), run.chunk_starts
    assert run.violations == []
    assert len(run.out_tokens["r"]) == 4  # every token still comes out


def test_the_same_prompt_without_speculation_runs_the_full_chunk(model_dirs):
    """Control: with no drafting slots the budget is 2048, on the stride, and stays 2048."""
    s = make_scheduler(model_dirs, dspark=False)
    run = RunnerRule(s, spec=False)
    run.add("r", prompt(1, 5000), 4)
    run.run_until(run.finished("r"))
    assert run.chunk_starts["r"] == [0, 2048, 4096]
    assert run.violations == []


@pytest.mark.parametrize(
    "n, starts",
    [
        (100, [0]),  # shorter than the stride: one chunk, no stall
        (255, [0]),
        (2042, [0]),
        (2043, [0]),  # the base scheduler cut this at 2042 and left one token
        (2048, [0]),  # was 2042 + 6
        (2049, [0, 2048]),
    ],
)
def test_a_final_chunk_is_never_shortened(model_dirs, n, starts):
    s = make_scheduler(model_dirs)
    run = RunnerRule(s, spec=True)
    run.add("r", prompt(3, n), 3)
    run.run_until(run.finished("r"))
    assert run.chunk_starts["r"] == starts
    assert run.violations == []
    assert len(run.out_tokens["r"]) == 3


@pytest.mark.parametrize("extra", [100, 3000])
def test_a_second_turn_hit_lands_on_the_stride_and_so_do_its_chunks(
    model_dirs, extra
):
    """Turn 2 extends turn 1 and hits its cached prefix while three other requests decode."""
    s = make_scheduler(model_dirs)
    run = RunnerRule(s, spec=True)
    t1 = prompt(1, 3000)
    run.add("t1", t1, 20)
    run.run_until(run.finished("t1"))
    for i in range(3):
        run.add(f"bg{i}", prompt(10 + i, 300 + i), 3000)
    run.run_until(
        lambda: all(len(run.out_tokens.get(f"bg{i}", ())) > 8 for i in range(3))
    )
    t2 = t1 + run.out_tokens["t1"] + prompt(2, extra)
    run.add("t2", t2, 8)
    run.run_until(run.finished("t2"))
    # The hit is on the stride (so a prefix hit alone does not break the rule) and real.
    assert run.hits["t2"] > 0 and run.hits["t2"] % STRIDE == 0
    # A prefill step holds no decode row (a decode row sits at an arbitrary position).
    assert run.mixed_steps == 0
    assert all(c % STRIDE == 0 for c in run.chunk_starts["t2"]), run.chunk_starts
    assert run.violations == []


@pytest.mark.parametrize("interleave", [0, 1, 3])
def test_a_long_prompt_arriving_while_requests_decode(model_dirs, interleave):
    """Decode rows sit at arbitrary positions; the prompt's chunks do not, and never share a step."""
    s = make_scheduler(model_dirs, interleave=interleave)
    run = RunnerRule(s, spec=True)
    for i in range(3):
        run.add(f"bg{i}", prompt(10 + i, 300 + i), 3000)
    run.run_until(
        lambda: all(len(run.out_tokens.get(f"bg{i}", ())) > 8 for i in range(3))
    )
    assert run.violations == []
    run.add("long", prompt(5, 5000), 6)
    run.run_until(run.finished("long"))
    assert run.chunk_starts["long"] == [0, 2048, 4096]
    assert run.mixed_steps == 0
    assert run.violations == []
    assert len(run.out_tokens["long"]) == 6


def test_decode_steps_keep_the_base_budget(model_dirs):
    """Only a prefill-only step lifts the slots: 8 requests verify 8 * 8 rows, and the config
    is whole again after every step."""
    s = make_scheduler(model_dirs)
    run = RunnerRule(s, spec=True)
    seen = []
    base = s._call_base_schedule

    def spy(*args, **kwargs):
        seen.append(s.scheduler_config.max_num_batched_tokens)
        return base(*args, **kwargs)

    s._call_base_schedule = spy
    for i in range(8):
        run.add(f"d{i}", prompt(20 + i, 100), 12)
    run.run_until(run.finished(*[f"d{i}" for i in range(8)]))
    assert run.violations == []
    assert BUDGET in seen  # decode steps ran at the base budget
    assert BUDGET + K - 1 in seen  # prefill steps ran with the slots lifted
    assert s.scheduler_config.max_num_batched_tokens == BUDGET


def test_the_budget_is_restored_when_the_base_scheduler_raises(model_dirs):
    s = make_scheduler(model_dirs)
    s.add_request(make_request("r", prompt(1, 3000), 4))

    def boom(*args, **kwargs):
        raise RuntimeError("base scheduler failed")

    s._call_base_schedule = boom
    with pytest.raises(RuntimeError):
        s.schedule()
    assert s.scheduler_config.max_num_batched_tokens == BUDGET

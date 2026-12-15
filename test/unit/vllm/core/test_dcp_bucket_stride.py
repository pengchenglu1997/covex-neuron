# SPDX-License-Identifier: Apache-2.0
"""The scheduler's DCP bucket stride must match the runner's when KV groups have different block sizes.

Before it builds the scheduler, the engine core sets cache_config.block_size to the smallest group block size.
With FP8 global layers at block 32 and BF16 sliding layers at block 16 that is 16, while the worker runner
aligns its prefill buckets to DCP x 32. The scheduler takes the block size from the DCP-sharded groups.

    pytest test/unit/vllm/core/test_dcp_bucket_stride.py
"""

import json
from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kci

from vllm_neuron.utils.bucket_utils import resolve_num_batched_tokens_buckets
from vllm_neuron.vllm.core import scheduler as scheduler_module
from vllm_neuron.vllm.core.scheduler import _dcp_bucket_stride

DCP, WORKER_BLOCK, ENGINE_BLOCK = 8, 32, 16


def kv_cache_config(with_global=True):
    groups = []
    if with_global:
        groups.append(
            kci.KVCacheGroupSpec(
                ["layers.3.self_attn"],
                kci.FullAttentionSpec(
                    block_size=WORKER_BLOCK,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.float8_e4m3fn,
                ),
            )
        )
    for i in range(3):
        groups.append(
            kci.KVCacheGroupSpec(
                [f"layers.{i}.self_attn"],
                kci.SlidingWindowSpec(
                    block_size=ENGINE_BLOCK,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.bfloat16,
                    sliding_window=512,
                    dcp_sharded=False,
                ),
            )
        )
    return kci.KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)


def engine_config(dcp=DCP):
    # cache_config.block_size as the engine core leaves it: the smallest group block size.
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=ENGINE_BLOCK),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


def test_stride_comes_from_the_dcp_sharded_group():
    assert _dcp_bucket_stride(engine_config(), kv_cache_config()) == DCP * WORKER_BLOCK


def test_without_dcp_the_stride_is_1():
    assert _dcp_bucket_stride(engine_config(dcp=1), kv_cache_config()) == 1


def test_without_a_sharded_group_the_cache_block_size_is_used():
    stride = _dcp_bucket_stride(engine_config(), kv_cache_config(with_global=False))
    assert stride == DCP * ENGINE_BLOCK


@pytest.mark.parametrize("auto_buckets", [None, [2048]])
def test_scheduler_buckets_match_the_runner(auto_buckets):
    def buckets(stride):
        return resolve_num_batched_tokens_buckets(
            2048, auto_buckets=auto_buckets, dcp_stride=stride
        )

    # NeuronModelRunner.__init__: DCP x the worker's cache_config.block_size.
    runner = buckets(DCP * WORKER_BLOCK)
    assert buckets(_dcp_bucket_stride(engine_config(), kv_cache_config())) == runner
    if auto_buckets is None:
        # The stride from the engine's block size would keep a 128-token bucket the runner never compiles.
        assert buckets(DCP * ENGINE_BLOCK) != runner


# -- the call site in NeuronScheduler.__init__ ----------------------------------------

# A tiny local model config, so the test needs no network: the scheduler never runs the model.
TINY_OPT = {
    "architectures": ["OPTForCausalLM"],
    "model_type": "opt",
    "hidden_size": 16,
    "ffn_dim": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "vocab_size": 50272,
    "max_position_embeddings": 4096,
    "word_embed_proj_dim": 16,
}
MAX_BATCHED_TOKENS, MAX_LEN = 2048, 4096


def build_scheduler(tmp_path):
    """A real NeuronScheduler on CPU; its KV config is the one the engine core passes in."""
    from vllm.config import (
        CacheConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.structured_output import StructuredOutputManager

    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    (tmp_path / "config.json").write_text(json.dumps(TINY_OPT))
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=MAX_BATCHED_TOKENS,
            max_model_len=MAX_LEN,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="float16",
            seed=42,
            max_model_len=MAX_LEN,
            skip_tokenizer_init=True,
        ),
        cache_config=CacheConfig(
            block_size=ENGINE_BLOCK,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        # User-set KV segment buckets: the Q buckets then follow the DCP stride.
        additional_config={"neuron_config": {"kv_segment_size_buckets": [2048]}},
    )
    spec = kci.FullAttentionSpec(
        block_size=ENGINE_BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_config = kci.KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[kci.KVCacheGroupSpec(["layer"], spec)],
    )
    config.cache_config.num_gpu_blocks = 64
    register_all_kvcache_specs(config)
    scheduler = NeuronScheduler(
        vllm_config=config,
        kv_cache_config=kv_config,
        block_size=ENGINE_BLOCK,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(config),
    )
    return scheduler, config, kv_config


def test_scheduler_init_takes_the_stride_from_its_kv_cache_config(tmp_path, monkeypatch):
    calls = []

    def spy(vllm_config, kv_cache_config):
        calls.append((vllm_config, kv_cache_config))
        return DCP * WORKER_BLOCK

    monkeypatch.setattr(scheduler_module, "_dcp_bucket_stride", spy)
    scheduler, config, kv_config = build_scheduler(tmp_path)
    assert len(calls) == 1
    assert calls[0][0] is config and calls[0][1] is kv_config

    def buckets(stride):
        return resolve_num_batched_tokens_buckets(
            MAX_BATCHED_TOKENS, auto_buckets=None, dcp_stride=stride
        )

    assert scheduler.num_batched_tokens_buckets == buckets(DCP * WORKER_BLOCK)
    # The engine block size (16) would give a different list: the stride matters here.
    assert buckets(DCP * WORKER_BLOCK) != buckets(DCP * ENGINE_BLOCK)

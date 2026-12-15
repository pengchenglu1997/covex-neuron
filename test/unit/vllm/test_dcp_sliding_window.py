# SPDX-License-Identifier: Apache-2.0
"""DCP next to sliding-window KV groups on vLLM 0.32: only full-attention KV is sharded.

vLLM 0.32 handles this itself through ``AttentionSpec.dcp_sharded``; the runner
builds sliding-window specs with ``dcp_sharded=False``. These checks replace the
tests of the 0.29-only ``dcp_sliding_window_patch``.

    pytest test/unit/vllm/test_dcp_sliding_window.py
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kci
from vllm.v1.core import kv_cache_utils as kcu
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.kv_cache_layout import KVCacheLayout

BLOCK = 32
DCP = 8


def full_spec():
    return kci.FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def sliding_spec(window=512):
    # As NeuronModelRunner.get_kv_cache_spec builds it.
    return kci.SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=window,
        dcp_sharded=False,
    )


def vllm_config(dcp, max_model_len=524288):
    return SimpleNamespace(
        max_in_flight_tokens=2048,
        model_config=SimpleNamespace(max_model_len=max_model_len),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


def hybrid_coordinator(specs, dcp):
    groups = [kci.KVCacheGroupSpec([f"layers.{i}"], s) for i, s in enumerate(specs)]
    return HybridKVCacheCoordinator(
        kci.KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=4096,
        max_in_flight_tokens=2048,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=dcp,
        pcp_world_size=1,
        scheduler_block_size=BLOCK * dcp,
        hash_block_size=BLOCK,
    )


def runner_class():
    # The runner needs the Neuron packages (libtorch_neuronx_lite, torch_xla): on a host without them
    # the runner tests are skipped; they run on a Neuron instance.
    pytest.importorskip("torch_xla")
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    return NeuronModelRunner


def test_full_attention_block_scales_with_dcp():
    assert kcu.resolve_dcp_kv_block_size(full_spec(), DCP) == BLOCK * DCP


def test_sliding_window_block_is_not_scaled():
    assert kcu.resolve_dcp_kv_block_size(sliding_spec(), DCP) == BLOCK


def test_sliding_window_memory_does_not_depend_on_dcp():
    spec = sliding_spec()
    assert spec.max_memory_usage_bytes(vllm_config(DCP)) == spec.max_memory_usage_bytes(
        vllm_config(1)
    )


def test_hybrid_coordinator_accepts_replicated_sliding_window_groups_with_dcp():
    coordinator = hybrid_coordinator([full_spec(), sliding_spec()], DCP)
    assert [m.block_size for m in coordinator.single_type_managers] == [BLOCK * DCP, BLOCK]


def test_hybrid_coordinator_refuses_sharded_sliding_window_groups_with_dcp():
    sharded = kci.SlidingWindowSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, sliding_window=512
    )
    with pytest.raises(AssertionError):
        hybrid_coordinator([full_spec(), sharded], DCP)


@pytest.mark.parametrize(
    "spec, sharded", [(full_spec(), True), (sliding_spec(), False)]
)
def test_runner_group_cp(spec, sharded):
    NeuronModelRunner = runner_class()
    runner = SimpleNamespace(cp_world_size=DCP, cp_rank=3)
    runner._spec_is_dcp_sharded = NeuronModelRunner._spec_is_dcp_sharded
    got = NeuronModelRunner._group_cp(runner, spec)
    assert got == ((DCP, 3) if sharded else (1, 0))


def test_runner_refuses_dcp_without_sharded_kv():
    NeuronModelRunner = runner_class()
    runner = SimpleNamespace(cp_world_size=DCP)
    runner._spec_is_dcp_sharded = NeuronModelRunner._spec_is_dcp_sharded
    with pytest.raises(ValueError, match="decode-context-parallel-size"):
        NeuronModelRunner._check_dcp_shards_some_kv(runner, [sliding_spec()])
    NeuronModelRunner._check_dcp_shards_some_kv(runner, [full_spec(), sliding_spec()])


# --kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window on Ergo, per rank: the runner builds
# the 16 global layers FP8 at block 32 and the 48 sliding-window layers BF16 at block 16. Both pages are 8,192 B.
ERGO_LAYERS = 64
PAGE = 8192


def ergo_mixed_specs():
    specs = {}
    for i in range(ERGO_LAYERS):
        name = f"layers.{i}.self_attn"
        if i % 4 == 3:
            specs[name] = kci.FullAttentionSpec(
                block_size=32, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn
            )
        else:
            specs[name] = kci.SlidingWindowSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                sliding_window=512,
                dcp_sharded=False,
            )
    return specs


def engine_config(block_size=32, interleave=1):
    """The engine-side fields the KV sizing and block-size checks read."""
    cache_config = SimpleNamespace(
        block_size=block_size,
        num_gpu_blocks_override=None,
        enable_prefix_caching=True,
        prefix_match_unit=None,
        mamba_cache_mode="none",
        prefix_cache_retention_interval=0,
        # Layer-outermost, as the Neuron runner requires.
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
    )
    return SimpleNamespace(
        cache_config=cache_config,
        model_config=SimpleNamespace(max_model_len=524288, original_max_model_len=524288),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=64,
            decode_context_parallel_size=DCP,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=interleave,
        ),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=2048
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
        speculative_config=None,
        num_prefill_lookahead_tokens=0,
        max_in_flight_tokens=4096,
        max_concurrent_batches=2,
    )


def ergo_mixed_kv_cache_config(budget):
    (config,) = kcu.get_kv_cache_configs(engine_config(), [ergo_mixed_specs()], [budget])
    return config


def test_fp8_global_bf16_sliding_groups_keep_their_block_sizes():
    budget = 22092 * 16 * PAGE + 1000
    config = ergo_mixed_kv_cache_config(budget)
    groups = config.kv_cache_groups
    assert [len(g.layer_names) for g in groups] == [16, 16, 16, 16]
    # vLLM's page unification has nothing to do: no block doubling, no padding.
    by_type = sorted((type(g.kv_cache_spec).__name__, g.kv_cache_spec.block_size) for g in groups)
    assert by_type == [("FullAttentionSpec", 32)] + [("SlidingWindowSpec", 16)] * 3
    assert {g.kv_cache_spec.page_size_bytes for g in groups} == {PAGE}
    assert all(g.kv_cache_spec.page_size_padded is None for g in groups)
    assert config.num_blocks == budget // (16 * PAGE) == 22092


def test_fp8_global_bf16_sliding_scheduler_and_hash_block_sizes():
    config = ergo_mixed_kv_cache_config(22092 * 16 * PAGE)
    # Scheduler grain: the DCP-sharded global group (32 x 8); hashing: the 16-token sliding blocks.
    assert kcu.resolve_kv_cache_block_sizes(config, engine_config()) == (BLOCK * DCP, 16)


def test_fp8_global_bf16_sliding_hybrid_coordinator_constructs():
    config = ergo_mixed_kv_cache_config(22092 * 16 * PAGE)
    coordinator = HybridKVCacheCoordinator(
        config,
        max_model_len=524288,
        max_in_flight_tokens=4096,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=DCP,
        pcp_world_size=1,
        scheduler_block_size=BLOCK * DCP,
        hash_block_size=16,
    )
    sizes = sorted(m.block_size for m in coordinator.single_type_managers)
    assert sizes == [16, 16, 16, BLOCK * DCP]


def test_engine_block_size_16_needs_the_engine_interleave_default():
    """The engine core lowers cache_config.block_size to the smallest group block size (16).

    Under the mp executor the engine keeps the interleave default (1) and passes. If the engine shared the worker's
    config (interleave = worker block 32), validate_block_size would fail: why the platform refuses 'uni' with DCP.
    """
    from vllm.config import VllmConfig

    VllmConfig.validate_block_size(engine_config(block_size=16, interleave=1))
    with pytest.raises(AssertionError, match="cp_kv_cache_interleave_size"):
        VllmConfig.validate_block_size(engine_config(block_size=16, interleave=BLOCK))

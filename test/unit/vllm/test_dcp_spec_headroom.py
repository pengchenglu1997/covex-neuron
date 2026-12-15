"""DCP decode near a ctx-bucket boundary, and the scheduling order for speculation with DCP (CPU).

Under DCP the active token's K/V goes into each rank's last local slot. Rank r's local frame is full up to
(dcp - 1 - r) blocks before the bucket boundary, so the bucket must leave that margin (plus a verify block).
"""

import inspect
import types

import pytest

from vllm_neuron.vllm.platform import NeuronPlatform
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

BUCKETS = [65536, 262144]


def _runner(dcp, block=32, dflash=True):
    return types.SimpleNamespace(
        neuron_config=types.SimpleNamespace(decode_context_length_buckets=BUCKETS),
        is_dflash_spec=dflash,
        _dcp_size=dcp,
        vllm_config=types.SimpleNamespace(
            cache_config=types.SimpleNamespace(block_size=block)
        ),
        max_model_len=524288,
    )


def _bucket(runner, n, k):
    return NeuronModelRunner._decode_ctx_bucket_from_max_decode_ctx_len(runner, n, k)


@pytest.mark.parametrize("k", [0, 7])
def test_dcp_picks_the_next_bucket_before_any_rank_frame_fills(k):
    r = _runner(dcp=8)
    margin = 7 * 32 + k + 1  # (dcp - 1) blocks + the verify block
    spec = 2 * k + (2 if k else 0)
    edge = 65536 - max(1, spec) - margin
    assert _bucket(r, edge, k) == 65536
    assert _bucket(r, edge + 1, k) == 262144
    # Rank 0's frame fills (dcp - 1) blocks before the boundary: such a length must not stay in the bucket.
    assert _bucket(r, 65536 - 7 * 32, k) == 262144


def test_without_dcp_the_bucket_choice_is_unchanged():
    r = _runner(dcp=1)
    assert _bucket(r, 65536 - 16, 7) == 65536
    assert _bucket(r, 65536 - 15, 7) == 262144


def test_speculation_with_dcp_turns_async_off_before_the_structured_output_decision():
    cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=8),
        speculative_config=types.SimpleNamespace(method="dspark"),
        scheduler_config=types.SimpleNamespace(async_scheduling=True),
    )
    NeuronPlatform._dcp_spec_sync_scheduling(cfg)
    assert cfg.scheduler_config.async_scheduling is False
    # check_and_update_config must make that change before it reads async_scheduling for structured outputs.
    src = inspect.getsource(NeuronPlatform.check_and_update_config)
    assert src.index("_dcp_spec_sync_scheduling(") < src.index("so_async = ")
    no_dcp = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=types.SimpleNamespace(method="dspark"),
        scheduler_config=types.SimpleNamespace(async_scheduling=True),
    )
    NeuronPlatform._dcp_spec_sync_scheduling(no_dcp)
    assert no_dcp.scheduler_config.async_scheduling is True

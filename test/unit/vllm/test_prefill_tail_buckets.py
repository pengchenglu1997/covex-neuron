# SPDX-License-Identifier: Apache-2.0
"""Prefill token buckets [512, 1024, 2048] next to DCP, the tail of a prompt, and the KV pool size.

These checks run on CPU. They pin what the code already does for a smaller-bucket setup, and leave the defaults
alone (a single [2048] bucket is still what the Ergo config asks for). Whether the extra prefill graphs fit in device
memory, and whether the logits of a 512-token chunk match those of a 2048-token chunk, need a Trainium device.

    pytest test/unit/vllm/test_prefill_tail_buckets.py
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kci
from vllm.v1.core import kv_cache_utils as kcu

from vllm_neuron.utils.bucket_utils import (
    get_bucket_for_count,
    get_default_num_batched_tokens_buckets,
    resolve_num_batched_tokens_buckets,
)

TAIL_BUCKETS = [512, 1024, 2048]
CHUNK = 2048
DCP = 8


def resolve(stride, buckets=TAIL_BUCKETS):
    return resolve_num_batched_tokens_buckets(
        CHUNK,
        configured_buckets=buckets,
        use_configured_buckets=True,
        dcp_stride=stride,
    )


# --- divisibility by the DCP stride --------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_tail_buckets_are_divisible_by_the_dcp_stride(block_size):
    stride = DCP * block_size
    assert all(b % stride == 0 for b in TAIL_BUCKETS)
    assert resolve(stride) == TAIL_BUCKETS


def test_stride_that_does_not_divide_a_small_bucket_drops_it_and_keeps_the_rest():
    # dcp 8 x block 128 = 1024: 512 is not a whole number of strides.
    assert resolve(1024) == [1024, 2048]


def test_stride_that_divides_no_bucket_is_refused():
    with pytest.raises(ValueError, match="No prefill buckets are divisible"):
        resolve(4096)


def test_stride_that_does_not_divide_the_largest_bucket_is_refused():
    with pytest.raises(ValueError, match="largest prefill bucket"):
        resolve(768, buckets=[768, 1536, 2048])


def test_no_dcp_keeps_every_bucket():
    assert resolve(1) == TAIL_BUCKETS


def test_the_last_bucket_must_be_the_chunk_size():
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        resolve(256, buckets=[512, 1024])


# --- the smallest bucket that holds the tail -----------------------------------------------------------------


@pytest.mark.parametrize(
    "tail, expected",
    [(1, 512), (511, 512), (512, 512), (513, 1024), (1024, 1024), (1025, 2048), (2047, 2048), (2048, 2048)],
)
def test_the_smallest_bucket_at_least_the_tail_is_selected(tail, expected):
    assert get_bucket_for_count(tail, TAIL_BUCKETS) == expected


def test_every_tail_gets_the_smallest_sufficient_bucket():
    for tail in range(1, CHUNK + 1):
        chosen = get_bucket_for_count(tail, TAIL_BUCKETS)
        assert chosen >= tail
        assert all(b < tail for b in TAIL_BUCKETS if b < chosen)


def test_padding_of_a_tail_shrinks_with_more_buckets():
    single = [CHUNK]
    for tail in (1, 100, 600, 1500, 2000):
        assert get_bucket_for_count(tail, TAIL_BUCKETS) - tail <= get_bucket_for_count(tail, single) - tail
    # A 300-token tail: 1748 padded rows in one bucket, 212 with 512.
    assert get_bucket_for_count(300, single) - 300 == 1748
    assert get_bucket_for_count(300, TAIL_BUCKETS) - 300 == 212


def test_a_full_chunk_never_uses_a_smaller_bucket():
    assert get_bucket_for_count(CHUNK, TAIL_BUCKETS) == CHUNK


def test_scheduler_pads_a_tail_to_the_smallest_bucket():
    from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler

    fake = SimpleNamespace(num_batched_tokens_buckets=TAIL_BUCKETS)
    pad = NeuronAsyncScheduler._calculate_padded_count
    assert [pad(fake, t) for t in (1, 512, 513, 1500, 2048)] == [512, 512, 1024, 2048, 2048]


def test_defaults_are_unchanged():
    # Without configuration the buckets are the powers of two up to the chunk; nothing here turns the tail buckets on.
    assert get_default_num_batched_tokens_buckets(CHUNK) == [128, 256, 512, 1024, 2048]
    assert resolve_num_batched_tokens_buckets(CHUNK, dcp_stride=DCP * 32) == [256, 512, 1024, 2048]


# --- the KV pool holds the largest prompt --------------------------------------------------------------------
# vLLM refuses to start when the pool cannot hold one request of max_model_len tokens (get_kv_cache_configs calls
# _check_enough_kv_cache_memory). The scheduler also warns when the pool is smaller than max_num_seqs requests of
# that length. A prompt longer than max_model_len is rejected by the frontend, so max_model_len bounds the largest
# prompt the pool must hold.

BLOCK = 32
MAX_MODEL_LEN = 524288


def full_spec():
    return kci.FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)


def vllm_config(max_model_len=MAX_MODEL_LEN, dcp=DCP):
    return SimpleNamespace(
        max_in_flight_tokens=CHUNK,
        model_config=SimpleNamespace(max_model_len=max_model_len),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


def check_pool(pool_bytes, max_model_len=MAX_MODEL_LEN):
    cfg = vllm_config(max_model_len)
    spec = full_spec()
    needed = spec.max_memory_usage_bytes(cfg)
    kcu._check_enough_kv_cache_memory(pool_bytes, lambda: needed, max_model_len, lambda available: 0)
    return needed


def test_pool_for_exactly_one_max_length_prompt_starts():
    needed = full_spec().max_memory_usage_bytes(vllm_config())
    check_pool(needed)


def test_pool_one_block_short_of_the_largest_prompt_is_refused():
    cfg = vllm_config()
    needed = full_spec().max_memory_usage_bytes(cfg)
    block_bytes = full_spec().page_size_bytes
    with pytest.raises(ValueError, match="524288"):
        check_pool(needed - block_bytes)


def test_an_empty_pool_is_refused():
    with pytest.raises(ValueError, match="No available memory"):
        check_pool(0)


def test_pool_need_grows_with_the_longest_prompt():
    short = full_spec().max_memory_usage_bytes(vllm_config(max_model_len=262144))
    long = full_spec().max_memory_usage_bytes(vllm_config(max_model_len=MAX_MODEL_LEN))
    assert long > short


# --- compile targets: one prefill graph per bucket ------------------------------------------------------------


def worker_targets(q_buckets, kv_buckets):
    pytest.importorskip("torch_xla")
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    fake = SimpleNamespace(_prefill_buckets=lambda: (q_buckets, kv_buckets))
    return NeuronWorker._prefill_compile_targets(fake)


def test_tail_buckets_with_kv_segment_2048_compile_three_prefill_graphs():
    assert worker_targets(TAIL_BUCKETS, [2048]) == [(512, 2048), (1024, 2048), (2048, 2048)]


def test_single_bucket_compiles_one_prefill_graph():
    assert worker_targets([2048], [2048]) == [(2048, 2048)]

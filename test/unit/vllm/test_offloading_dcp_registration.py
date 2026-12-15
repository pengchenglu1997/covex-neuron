# SPDX-License-Identifier: Apache-2.0
"""Registration and host sizing of the Neuron offloading connector for an Ergo-like KV layout.

The KV cache config is the one vLLM builds (``get_kv_cache_config_from_groups``) for a
DCP-sharded global group and three replicated sliding groups, in BF16 and in the
FP8-global plus BF16-sliding layout, where the FP8 layers are bound as BF16 carriers.

    pytest test/unit/vllm/test_offloading_dcp_registration.py
"""

import dataclasses

import pytest
import torch
from offloading_dcp_utils import (  # noqa: F401  (no_device_sync is an autouse fixture)
    Geometry,
    make_device_caches,
    make_kv_cache_config,
    make_ranks,
    make_vllm_config,
    no_device_sync,
)
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
    NeuronOffloadingConnector,
)

NUM_BLOCKS = 128

LAYOUTS = [pytest.param(False, id="bf16"), pytest.param(True, id="fp8-carrier")]


@pytest.fixture(params=LAYOUTS)
def geometry(request):
    return Geometry(fp8=request.param)


def worker_connector(geometry, kv_cache_config, **kwargs):
    vllm_config = make_vllm_config(geometry, **kwargs)
    return vllm_config, NeuronOffloadingConnector(
        vllm_config, KVConnectorRole.WORKER, kv_cache_config
    )


def test_ergo_layout_registers_one_region_per_buffer_and_slab(geometry):
    """16 buffers x K/V = 32 regions on Ergo; the global and sliding layers of a buffer share them."""
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    (rank,) = make_ranks(geometry, kv_cache_config, count=1)
    worker = rank.worker
    assert len(worker._device_tensors) == geometry.num_regions
    assert all(
        tensor.shape == (NUM_BLOCKS, geometry.slab_page_bytes)
        for tensor in worker._device_tensors
    )
    refs = worker._refs_per_group
    assert len(refs) == geometry.num_groups
    for group_refs in refs:
        # Every group has a layer in every buffer: all regions, K and V of each.
        assert sorted(ref.tensor_idx for ref in group_refs) == list(
            range(geometry.num_regions)
        )
        assert {ref.page_size_bytes for ref in group_refs} == {geometry.slab_page_bytes}
    assert all(ref.mapping is None for group_refs in refs for ref in group_refs)


def test_a_chunk_is_the_bytes_vllm_sizes_for_one_block(geometry):
    """vLLM's ``worker_kv_bytes_per_block`` equals the bytes the worker copies for one chunk."""
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    vllm_config, connector = worker_connector(geometry, kv_cache_config)
    connector.register_kv_caches(make_device_caches(geometry, kv_cache_config).caches)
    spec = connector.connector_worker.spec
    worker = connector.connector_worker.worker
    registered = sum(region.shape[1] for region in worker._device_tensors)
    assert spec.config.worker_kv_bytes_per_block == registered == geometry.chunk_bytes
    # The host page of every region has one row per chunk.
    host = connector.connector_worker.worker._host_tensors
    assert [tuple(t.shape) for t in host] == [
        (spec.num_chunks, geometry.slab_page_bytes)
    ] * geometry.num_regions


def test_num_chunks_follow_the_budget_less_staging(geometry):
    """``cpu_bytes_to_use`` less the staging of every rank, over the bytes of one chunk on every rank."""
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    world_size = 8
    budget = 1 << 20
    staging = 1 << 10
    _, connector = worker_connector(
        geometry, kv_cache_config, world_size=world_size, cpu_bytes_to_use=budget
    )
    connector.register_kv_caches(make_device_caches(geometry, kv_cache_config).caches)
    spec = connector.connector_worker.spec
    chunk_over_ranks = geometry.chunk_bytes * world_size
    aligned = -(-chunk_over_ranks // spec.BLOCK_SIZE_ALIGNMENT) * spec.BLOCK_SIZE_ALIGNMENT
    assert spec.num_chunks == (budget - staging * world_size) // aligned


def test_a_tier_larger_than_the_budget_is_refused(geometry):
    """``_check_budget`` raises when the registered pages and staging exceed ``cpu_bytes_to_use``."""
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    _, connector = worker_connector(geometry, kv_cache_config)
    spec = connector.connector_worker.spec
    page = geometry.chunk_bytes
    spec._check_budget(allocated_bytes=page * 10, staging_bytes=0, page_bytes=page)
    budget = int(spec.extra_config["cpu_bytes_to_use"])
    with pytest.raises(ValueError, match="more than cpu_bytes_to_use"):
        spec._check_budget(allocated_bytes=budget, staging_bytes=1, page_bytes=page)


def test_registration_refuses_a_cache_that_is_not_two_slabs(geometry):
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    _, connector = worker_connector(geometry, kv_cache_config)
    caches = make_device_caches(geometry, kv_cache_config).caches
    name = geometry.layer_name(0, 0)
    caches[name] = caches[name].reshape(NUM_BLOCKS, 2, 1, -1, geometry.head)
    with pytest.raises(ValueError, match=r"\(2, num_blocks"):
        connector.register_kv_caches(caches)


def test_registration_refuses_a_slab_with_a_wrong_block_stride(geometry):
    """A slab whose block stride is not half a page cannot be copied as a (num_blocks, page) region."""
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    _, connector = worker_connector(geometry, kv_cache_config)
    caches = make_device_caches(geometry, kv_cache_config).caches
    name = geometry.layer_name(1, 2)
    # Twice the bytes per block: every block is followed by padding.
    padded = torch.zeros((2, NUM_BLOCKS, 2 * geometry.slab_page_bytes), dtype=torch.uint8)
    view = padded.view(torch.bfloat16)
    block = geometry.sliding_block
    caches[name] = view.view(2, NUM_BLOCKS, 1, 2 * block, geometry.head)[:, :, :, :block]
    with pytest.raises(ValueError, match="contiguous|half page"):
        connector.register_kv_caches(caches)


def test_registration_refuses_a_padded_page(geometry):
    # Every group is padded alike, so vLLM can lay the groups over one buffer.
    specs = [
        dataclasses.replace(spec, page_size_padded=spec.page_size_bytes + 64)
        for spec in geometry.specs()
    ]
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS, specs=specs)
    _, connector = worker_connector(geometry, kv_cache_config)
    caches = make_device_caches(geometry, kv_cache_config).caches
    with pytest.raises(NotImplementedError, match="padded page"):
        connector.register_kv_caches(caches)


def test_registration_refuses_a_dcp_sharded_sliding_group(geometry):
    """A sliding window spread over the DCP ranks is not a case the connector stores or looks up."""
    specs = geometry.specs()
    specs[2] = dataclasses.replace(specs[2], dcp_sharded=True)
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS, specs=specs)
    _, connector = worker_connector(geometry, kv_cache_config)
    caches = make_device_caches(geometry, kv_cache_config).caches
    with pytest.raises(NotImplementedError, match="group 2 .*sharded"):
        connector.register_kv_caches(caches)


def test_registration_checks_each_group_span_against_the_dcp_layout(geometry):
    """The spec chunks a sharded group by block x dcp tokens and an unsharded one by its block."""
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    _, connector = worker_connector(geometry, kv_cache_config)
    spec = connector.connector_worker.spec
    groups = list(spec.config.groups)
    groups[0] = dataclasses.replace(groups[0], tokens_per_block=geometry.block)
    spec.config = dataclasses.replace(spec.config, groups=tuple(groups))
    caches = make_device_caches(geometry, kv_cache_config).caches
    with pytest.raises(ValueError, match=r"KV cache group 0: .* spans 32"):
        connector.register_kv_caches(caches)


def test_registration_without_dcp_checks_nothing_about_spans():
    geometry = Geometry(dcp=1)
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    (rank,) = make_ranks(geometry, kv_cache_config, count=1)
    assert len(rank.worker._device_tensors) == geometry.num_regions


def test_host_tier_warning_counts_tokens_of_the_full_attention_group(geometry):
    """Group 0 may be a sliding group; the tier is sized in tokens of the group that spans the most."""
    specs = geometry.specs()
    kv_cache_config = make_kv_cache_config(
        geometry, NUM_BLOCKS, specs=[specs[1], specs[0], specs[2], specs[3]]
    )
    _, connector = worker_connector(geometry, kv_cache_config)
    spec = connector.connector_worker.spec
    assert spec.config.groups[0].tokens_per_block == geometry.sliding_block
    assert spec.full_attention_tokens_per_block == geometry.global_block

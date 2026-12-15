# SPDX-License-Identifier: Apache-2.0
"""Spill and fill of DCP-sharded and replicated KV through the Neuron offloading worker.

Eight workers stand for the eight DCP ranks of Ergo. Each has its own fake device
KV, and the DCP layout puts different tokens on each rank for the global group and
the same tokens on every rank for a sliding group. The tests store blocks, clear the
device, load into other block ids and compare bytes. They need no change in the
worker: the copy is by block id and rank-local.

    pytest test/unit/vllm/test_offloading_dcp_worker.py
"""

import pytest
import torch
from offloading_dcp_utils import (  # noqa: F401  (no_device_sync is an autouse fixture)
    Geometry,
    make_kv_cache_config,
    make_ranks,
    no_device_sync,
    token_bytes,
)
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, GPULoadStoreSpec

NUM_BLOCKS = 128
NUM_GROUPS = 4

LAYOUTS = [pytest.param(False, id="bf16"), pytest.param(True, id="fp8-carrier")]


@pytest.fixture(params=LAYOUTS)
def geometry(request):
    return Geometry(fp8=request.param)


def gpu_spec(groups: list[list[int]]) -> GPULoadStoreSpec:
    """The device side of a job: block ids per group, in group order."""
    return GPULoadStoreSpec(
        [block for group in groups for block in group],
        group_sizes=[len(group) for group in groups],
        block_indices=[0] * len(groups),
    )


def store(rank, job: int, groups, host_ids) -> None:
    assert rank.worker.submit_store(
        job, gpu_spec(groups), BlockIDsLoadStoreSpec(list(host_ids))
    )


def load(rank, job: int, groups, host_ids) -> None:
    assert rank.worker.submit_load(
        job, BlockIDsLoadStoreSpec(list(host_ids)), gpu_spec(groups)
    )


def finished_ok(rank, job: int) -> None:
    results = rank.worker.get_finished()
    assert [(r.job_id, r.success) for r in results] == [(job, True)]


@pytest.mark.parametrize(
    "src_ids, dst_ids, host_ids",
    [
        pytest.param([10, 11, 12, 13, 14, 15], [40, 41, 42, 43, 44, 45], range(6), id="contiguous"),
        pytest.param([30, 7, 22, 3, 41, 18], [50, 9, 33, 12, 2, 26], range(6), id="scrambled-device"),
        pytest.param([10, 11, 12, 13, 14, 15], [40, 41, 42, 43, 44, 45], [5, 2, 9, 0, 7, 3], id="scrambled-host"),
        pytest.param([4, 5, 6, 20, 21, 9], [30, 31, 32, 2, 3, 8], [6, 7, 8, 1, 2, 0], id="mixed-runs"),
    ],
)
def test_global_blocks_survive_spill_and_fill_on_every_rank(geometry, src_ids, dst_ids, host_ids):
    """Each rank spills its own stripe of a 256-token block and gets it back, wherever the block lands."""
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    ranks = make_ranks(geometry, kv_cache_config)
    for rank in ranks:
        for logical, block in enumerate(src_ids):
            rank.write_global_block(block, logical)
    expected = [{b: rank.page(b).clone() for b in src_ids} for rank in ranks]
    untouched = {b: [rank.page(b).clone() for rank in ranks] for b in range(NUM_BLOCKS)}

    for rank in ranks:
        store(rank, 1, [src_ids, [], [], []], host_ids)
        finished_ok(rank, 1)
    for rank in ranks:
        for block in src_ids:
            rank.clear_block(block)
        load(rank, 2, [dst_ids, [], [], []], host_ids)
        finished_ok(rank, 2)

    for rank in ranks:
        for src, dst in zip(src_ids, dst_ids):
            assert torch.equal(rank.page(dst), expected[rank.index][src])

    # The eight stripes of a loaded logical block are the 32 tokens of the block in
    # order, whatever block id each rank loaded them into.
    g = geometry
    for logical, dst in enumerate(dst_ids):
        for layer in range(g.layers):
            for kv in range(2):
                per_token = g.slab_page_bytes // g.block
                joined = torch.cat([rank.device.buffers[layer][kv][dst] for rank in ranks])
                tokens = torch.cat(
                    [
                        token_bytes(g.global_block * logical + k, layer, kv, per_token)
                        for k in range(g.global_block)
                    ]
                )
                assert torch.equal(joined, tokens)

    # Blocks that are neither a source nor a destination are unchanged.
    moved = set(src_ids) | set(dst_ids)
    for rank in ranks:
        for block in set(range(NUM_BLOCKS)) - moved:
            assert torch.equal(rank.page(block), untouched[block][rank.index])


def test_global_stripes_differ_across_ranks_and_sliding_blocks_are_equal(geometry):
    """A global block is a different stripe on each rank. A sliding block is the same bytes on every rank."""
    kv_cache_config = make_kv_cache_config(geometry, NUM_BLOCKS)
    ranks = make_ranks(geometry, kv_cache_config)
    g = geometry
    for rank in ranks:
        rank.write_global_block(5, logical_block=3)
        rank.write_sliding_block(6, first_token=g.sliding_block * 7)
        store(rank, 1, [[5], [6], [], []], [0, 1])
        finished_ok(rank, 1)

    global_host = [rank.host_page(0) for rank in ranks]
    sliding_host = [rank.host_page(1) for rank in ranks]
    assert len({bytes(page.numpy()) for page in global_host}) == len(ranks)
    assert len({bytes(page.numpy()) for page in sliding_host}) == 1


def test_sliding_window_blocks_survive_spill_and_fill(geometry):
    """The window of a sliding group (16 or 32 blocks) round-trips on every rank, for each of the three groups."""
    g = geometry
    kv_cache_config = make_kv_cache_config(g, NUM_BLOCKS)
    ranks = make_ranks(g, kv_cache_config)
    window = g.window_chunks
    per_group = [
        list(range(1 + 40 * (group - 1), 1 + 40 * (group - 1) + window)) for group in range(1, 4)
    ]
    # The blocks of the three groups hold different tokens: a group owns its block ids.
    for rank in ranks:
        for group, blocks in enumerate(per_group, start=1):
            for position, block in enumerate(blocks):
                rank.write_sliding_block(block, g.sliding_block * (100 * group + position))
    expected = [
        {b: rank.page(b).clone() for blocks in per_group for b in blocks}
        for rank in ranks
    ]
    host_ids = list(range(3 * window))
    for rank in ranks:
        store(rank, 7, [[], *per_group], host_ids)
        finished_ok(rank, 7)
    for rank in ranks:
        for blocks in per_group:
            for block in blocks:
                rank.clear_block(block)
    for rank in ranks:
        # Load into the same ids in the opposite order: host chunk i goes to the
        # block that sat at the mirrored position.
        dst = [list(reversed(blocks)) for blocks in per_group]
        load(rank, 8, [[], *dst], host_ids)
        finished_ok(rank, 8)
        for blocks, reversed_blocks in zip(per_group, dst):
            for src, new in zip(blocks, reversed_blocks):
                # Host chunk i held source block blocks[i]; it lands on reversed[i].
                assert torch.equal(rank.page(new), expected[rank.index][src])


def test_mixed_job_copies_every_group_to_its_own_blocks(geometry):
    """One job with blocks of all four groups: sizes and offsets split the id list per group."""
    g = geometry
    kv_cache_config = make_kv_cache_config(g, NUM_BLOCKS)
    ranks = make_ranks(g, kv_cache_config)
    groups = [[3, 9], [20, 21, 22], [30], [40, 41]]
    flat = [b for group in groups for b in group]
    host_ids = [8, 1, 6, 0, 2, 3, 4, 7]
    for rank in ranks:
        for logical, block in enumerate(groups[0]):
            rank.write_global_block(block, logical + 2)
        for group in groups[1:]:
            for block in group:
                rank.write_sliding_block(block, g.sliding_block * block)
    expected = [{b: rank.page(b).clone() for b in flat} for rank in ranks]
    for rank in ranks:
        store(rank, 3, groups, host_ids)
        finished_ok(rank, 3)
        for block in flat:
            rank.clear_block(block)
        load(rank, 4, groups, host_ids)
        finished_ok(rank, 4)
        for block in flat:
            assert torch.equal(rank.page(block), expected[rank.index][block])


def test_no_rank_host_page_changes_when_another_rank_stores(geometry):
    """A rank copies only its own pages: host tiers of ranks never alias."""
    g = geometry
    kv_cache_config = make_kv_cache_config(g, NUM_BLOCKS)
    ranks = make_ranks(g, kv_cache_config)
    for rank in ranks:
        rank.write_global_block(5, logical_block=1)
    store(ranks[3], 1, [[5], [], [], []], [4])
    finished_ok(ranks[3], 1)
    for rank in ranks:
        if rank is ranks[3]:
            assert torch.equal(rank.host_page(4), rank.page(5))
        else:
            assert not any(
                tensor.to(torch.int64).abs().sum() for tensor in rank.worker._host_tensors
            )


def test_verify_counters_see_a_correct_spill_and_fill(geometry):
    """With ``verify`` and ``verify_host_hash`` on, every block is checked and none differs."""
    g = geometry
    kv_cache_config = make_kv_cache_config(g, NUM_BLOCKS)
    ranks = make_ranks(
        g, kv_cache_config, count=2, extra={"verify": True, "verify_host_hash": True}
    )
    for rank in ranks:
        for logical, block in enumerate([2, 3, 7]):
            rank.write_global_block(block, logical)
        store(rank, 1, [[2, 3, 7], [], [], []], [0, 1, 2])
        finished_ok(rank, 1)
        for block in (2, 3, 7):
            rank.clear_block(block)
        load(rank, 2, [[12, 13, 17], [], [], []], [0, 1, 2])
        finished_ok(rank, 2)
        assert rank.worker.verify_counts == {
            "store_blocks": 3,
            "store_differ": 0,
            "load_blocks": 3,
            "load_differ": 0,
        }
        assert rank.worker.host_hash_counts == {
            "stored": 3,
            "checked": 3,
            "differ": 0,
            "missing": 0,
        }


def test_host_hash_counts_a_flipped_host_byte(geometry):
    """A host byte that changes between the store and the load is counted, on that block only."""
    g = geometry
    kv_cache_config = make_kv_cache_config(g, NUM_BLOCKS)
    (rank,) = make_ranks(
        g, kv_cache_config, count=1, extra={"verify_host_hash": True}
    )
    for logical, block in enumerate([2, 3]):
        rank.write_global_block(block, logical)
    store(rank, 1, [[2, 3], [], [], []], [0, 1])
    finished_ok(rank, 1)
    rank.worker._host_tensors[0][1, 0] ^= 0x55
    load(rank, 2, [[12, 13], [], [], []], [0, 1])
    finished_ok(rank, 2)
    assert rank.worker.host_hash_counts["checked"] == 2
    assert rank.worker.host_hash_counts["differ"] == 1

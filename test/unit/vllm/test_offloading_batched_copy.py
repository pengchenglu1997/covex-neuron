# SPDX-License-Identifier: Apache-2.0
"""Batched sync copies: one transfer-op call per job instead of one ``copy_`` per run of blocks.

``batched_copy`` in ``kv_connector_extra_config`` makes the sync-mode worker submit a whole job
(all KV cache groups, all regions) with ``async_tensor_transfer_offload`` / ``..._prefetch`` and wait
for it, with the plan of the async mode: pairs sorted by device block, a host-side staging gather or
scatter for long device runs whose host blocks are not consecutive. The ops here are the CPU stand-in of
``cpu_transfer_ops`` (a copy with the library's argument layout and its merge rule, not the library).

    pytest test/unit/vllm/test_offloading_batched_copy.py
"""

import pytest
import torch
from offloading_async_utils import (  # noqa: F401
    Geometry,
    gpu_spec,
    make_kv_cache_config,
    make_ranks,
    no_device_sync,
    stand_in,
)
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec

NUM_BLOCKS = 256
BATCHED = {"batched_copy": True, "async_staging_bytes": 64 << 10}

PATTERNS = [
    pytest.param(list(range(10, 16)), list(range(40, 46)), list(range(6)), id="contiguous"),
    pytest.param([30, 7, 22, 3, 41, 18], [50, 9, 33, 12, 2, 26], list(range(6)), id="scrambled-device"),
    pytest.param(list(range(10, 16)), list(range(40, 46)), [5, 2, 9, 0, 7, 3], id="scrambled-host"),
    pytest.param([4, 5, 6, 20, 21, 9], [30, 31, 32, 2, 3, 8], [6, 7, 8, 1, 2, 0], id="mixed-runs"),
    # A device run of 8 whose host blocks are not consecutive: staged (>= 4 blocks).
    pytest.param(
        list(range(100, 108)) + [20, 50],
        list(range(150, 158)) + [21, 51],
        [9, 1, 5, 2, 8, 3, 7, 4, 0, 6],
        id="staged-run",
    ),
]


@pytest.fixture(params=[pytest.param(False, id="bf16"), pytest.param(True, id="fp8-carrier")])
def geometry(request):
    return Geometry(fp8=request.param)


def rank_pair(geometry, extra=None):
    """A default-path rank and a batched rank on identical device contents."""
    config = make_kv_cache_config(geometry, NUM_BLOCKS)
    (default,) = make_ranks(geometry, config, count=1)
    (batched,) = make_ranks(geometry, config, count=1, extra={**BATCHED, **(extra or {})})
    assert not default.worker.batched and batched.worker.batched
    return default, batched


def spec_store(rank, job, groups, hosts):
    assert rank.worker.submit_store(job, gpu_spec(groups), BlockIDsLoadStoreSpec(list(hosts)))


def spec_load(rank, job, groups, hosts):
    assert rank.worker.submit_load(job, BlockIDsLoadStoreSpec(list(hosts)), gpu_spec(groups))


def done_ok(rank, job):
    results = rank.worker.get_finished()
    assert [(r.job_id, r.success) for r in results] == [(job, True)]


def host_tier(rank):
    return [tensor.clone() for tensor in rank.worker._host_tensors]


def device_pages(rank, blocks):
    return {b: rank.page(b).clone() for b in blocks}


@pytest.mark.parametrize("src, dst, hosts", PATTERNS)
def test_batched_store_and_load_equal_the_copy_path_byte_for_byte(geometry, stand_in, src, dst, hosts):
    default, batched = rank_pair(geometry)
    for rank in (default, batched):
        for logical, block in enumerate(src):
            rank.write_global_block(block, logical)
        spec_store(rank, 1, [src, [], [], []], hosts)
        done_ok(rank, 1)
    assert stand_in.submits, "the batched worker did not use the transfer op"
    # The host tiers hold the same bytes in the same chunks.
    used = sorted(hosts)
    for a, b in zip(host_tier(default), host_tier(batched)):
        assert torch.equal(a[used], b[used])
    expected = device_pages(default, src)
    for rank in (default, batched):
        for block in src:
            rank.clear_block(block)
        spec_load(rank, 2, [dst, [], [], []], hosts)
        done_ok(rank, 2)
    for a, b in zip(src, dst):
        assert torch.equal(default.page(b), expected[a])
        assert torch.equal(batched.page(b), expected[a])
    # Nothing else on the device moved.
    touched = set(src) | set(dst)
    for block in set(range(NUM_BLOCKS)) - touched:
        assert torch.equal(default.page(block), batched.page(block))


def test_sliding_groups_and_a_mixed_job_round_trip(geometry, stand_in):
    default, batched = rank_pair(geometry)
    g = geometry
    global_src, global_dst = [3, 4, 5, 30], [60, 61, 62, 90]
    sliding_src = [[10, 11, 12], [20, 21, 22], [70, 71]]
    sliding_dst = [[110, 111, 112], [120, 121, 122], [170, 171]]
    hosts = list(range(len(global_src) + sum(map(len, sliding_src))))
    for rank in (default, batched):
        for logical, block in enumerate(global_src):
            rank.write_global_block(block, logical)
        for group, blocks in enumerate(sliding_src, start=1):
            for position, block in enumerate(blocks):
                rank.write_sliding_block(block, g.sliding_block * (100 * group + position))
        spec_store(rank, 1, [global_src, *sliding_src], hosts)
        done_ok(rank, 1)
    expected = device_pages(default, [b for blocks in [global_src, *sliding_src] for b in blocks])
    for rank in (default, batched):
        spec_load(rank, 2, [global_dst, *sliding_dst], hosts)
        done_ok(rank, 2)
    pairs = list(zip(global_src, global_dst))
    for src, dst in zip(sliding_src, sliding_dst):
        pairs += list(zip(src, dst))
    for a, b in pairs:
        assert torch.equal(default.page(b), expected[a])
        assert torch.equal(batched.page(b), expected[a])


def test_a_job_is_one_call_however_many_blocks_it_has(geometry, stand_in):
    """The 125K-hit shape: many blocks on device ids that are not consecutive, host blocks consecutive."""
    default, batched = rank_pair(geometry)
    count = 100
    src = [2 * i + 1 for i in range(count)]  # no two device blocks adjacent
    hosts = list(range(count))
    regions = len(batched.worker._refs_per_group[0])
    for rank in (default, batched):
        for logical, block in enumerate(src):
            rank.write_global_block(block, logical)
        spec_store(rank, 1, [src, [], [], []], hosts)
        done_ok(rank, 1)
    _, default_store = default.worker.xfer_stats.take()
    _, batched_store = batched.worker.xfer_stats.take()
    assert default_store.calls == count * regions  # one copy_ per block per region
    assert batched_store.calls == 1
    assert batched_store.blocks == default_store.blocks == count
    assert batched_store.num_bytes == default_store.num_bytes
    # The library cannot merge blocks that are not adjacent on the device: the DMAs stay.
    assert batched_store.dmas == count * regions
    assert len(stand_in.submits) == 1


def test_device_runs_with_scattered_hosts_are_staged_into_one_dma_per_run(geometry, stand_in):
    default, batched = rank_pair(geometry)
    runs = [list(range(10 * k, 10 * k + 8)) for k in range(1, 6)]  # five device runs of 8
    src = [b for run in runs for b in run]
    hosts = list(torch.randperm(len(src)).tolist())  # host blocks scattered
    regions = len(batched.worker._refs_per_group[0])
    for rank in (default, batched):
        for logical, block in enumerate(src):
            rank.write_global_block(block, logical)
        spec_store(rank, 1, [src, [], [], []], hosts)
        done_ok(rank, 1)
    _, default_store = default.worker.xfer_stats.take()
    _, batched_store = batched.worker.xfer_stats.take()
    # copy_ path: one call per device run per region, plus a host-side scatter each.
    assert default_store.calls == len(runs) * regions
    assert batched_store.calls == 1
    # Staged: the staging rows are consecutive, so a run is one DMA per region.
    assert batched_store.dmas == len(runs) * regions
    used = sorted(hosts)
    for a, b in zip(host_tier(default), host_tier(batched)):
        assert torch.equal(a[used], b[used])


def test_the_switch_is_off_by_default(geometry, stand_in):
    config = make_kv_cache_config(geometry, NUM_BLOCKS)
    (rank,) = make_ranks(geometry, config, count=1)
    rank.write_global_block(5, 0)
    spec_store(rank, 1, [[5], [], [], []], [0])
    done_ok(rank, 1)
    assert not rank.worker.batched
    assert not hasattr(rank.worker, "_nrta_regions")
    assert stand_in.submits == []


def test_both_directions_wait_for_the_kv_writers_before_the_dmas(geometry, stand_in, monkeypatch):
    """A transfer-op DMA does not wait for the graph that writes the KV storages; a ``copy_`` store does."""
    default, batched = rank_pair(geometry)
    order = []
    original = batched.worker._await_kv_writers
    batched.worker._await_kv_writers = lambda: (order.append("fence"), original())[1]
    stand_in.on_dma = lambda transfer, to_host, index: order.append("dma")
    batched.write_global_block(5, 0)
    spec_store(batched, 1, [[5], [], [], []], [0])
    done_ok(batched, 1)
    assert order[0] == "fence" and "dma" in order
    order.clear()
    spec_load(batched, 2, [[6], [], [], []], [0])
    done_ok(batched, 2)
    assert order[0] == "fence" and "dma" in order
    # The default path fences loads only.
    fences = []
    original = default.worker._await_kv_writers
    default.worker._await_kv_writers = lambda: (fences.append(1), original())[1]
    default.write_global_block(5, 0)
    spec_store(default, 1, [[5], [], [], []], [0])
    done_ok(default, 1)
    assert fences == []


def test_a_failed_batch_is_redone_with_copy_and_is_byte_identical(geometry, stand_in, caplog):
    default, batched = rank_pair(geometry)
    src = [10, 11, 12, 20]
    for rank in (default, batched):
        for logical, block in enumerate(src):
            rank.write_global_block(block, logical)
    spec_store(default, 1, [src, [], [], []], range(4))
    done_ok(default, 1)
    stand_in.fail_dma = 2  # the third DMA of the transfer fails
    spec_store(batched, 1, [src, [], [], []], range(4))
    done_ok(batched, 1)  # reported done: the copy_ path redid it
    stand_in.fail_dma = None
    for a, b in zip(host_tier(default), host_tier(batched)):
        assert torch.equal(a[:4], b[:4])
    assert "copying it with copy_" in caplog.text


def test_a_submit_that_raises_falls_back_to_copy(geometry, stand_in, monkeypatch):
    _, batched = rank_pair(geometry)

    def broken(*args):
        raise RuntimeError("bad arguments")

    monkeypatch.setitem(batched.worker._nrta_submit_ops, True, broken)
    batched.write_global_block(5, 0)
    expected = batched.page(5).clone()
    spec_store(batched, 1, [[5], [], [], []], [3])
    done_ok(batched, 1)
    host = torch.cat([t[3].to(torch.uint8) for t in batched.worker._host_tensors])
    assert torch.equal(host, expected)
    assert batched.worker._staging_pool._used == {}, "the staging range was not given back"


def test_a_transfer_whose_end_cannot_be_observed_stops_the_worker(geometry, stand_in):
    _, batched = rank_pair(geometry)
    stand_in.unobservable = True
    batched.write_global_block(5, 0)
    with pytest.raises(RuntimeError, match="cannot be observed"):
        spec_store(batched, 1, [[5], [], [], []], [0])


def test_a_transfer_that_does_not_end_in_time_stops_the_worker(geometry, stand_in):
    default, batched = rank_pair(geometry, extra=None)
    batched.worker._batched_timeout_s = 0.2
    stand_in.hold.set()
    batched.write_global_block(5, 0)
    with pytest.raises(RuntimeError, match="has not ended"):
        spec_store(batched, 1, [[5], [], [], []], [0])
    stand_in.hold.clear()


def test_the_planner_check_can_fail(geometry, stand_in, monkeypatch):
    """Control: with the stand-in dropping one region's DMAs, the byte comparison of these tests fails."""
    from vllm_neuron.vllm.kv_connector import cpu_transfer_ops

    default, batched = rank_pair(geometry)
    src = [10, 11, 12]
    for rank in (default, batched):
        for logical, block in enumerate(src):
            rank.write_global_block(block, logical)
    spec_store(default, 1, [src, [], [], []], range(3))
    done_ok(default, 1)
    original = cpu_transfer_ops._advance

    def lossy(transfer, budget):
        transfer.dmas = [d for d in transfer.dmas if d.tensor_index != 1]
        transfer.total_dmas = len(transfer.dmas)
        return original(transfer, budget)

    monkeypatch.setattr(cpu_transfer_ops, "_advance", lossy)
    spec_store(batched, 1, [src, [], [], []], range(3))
    done_ok(batched, 1)
    with pytest.raises(AssertionError):
        for a, b in zip(host_tier(default), host_tier(batched)):
            assert torch.equal(a[:3], b[:3])

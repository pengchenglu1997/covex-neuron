# SPDX-License-Identifier: Apache-2.0
"""CPU KV offloading with the split KV pool (VLLM_NEURON_KV_SPLIT_POOL=1): an FP8 global pool and a BF16 sliding
pool, both numbering their blocks from 0.

The scheduler side of the connector names a sliding block by ``id + G`` (``G`` = block ids of the global pool) and
a global block by its id, so the offloading scheduler, which keys its tables by block id, never sees one id
twice. The worker turns the ids back per group. The tests run

  * the worker on its own: byte-exact store and load of both pools, ids equal in both pools, refused ids;
  * the real vLLM scheduler over real workers on every DCP rank and a byte oracle (``offloading_async_rig``):
    a prompt served from the host tier, reset, eviction, a failed load;
  * the connector's checks (which combinations are covered).

A test that guards something has a control that plants the fault and must fail.

    VLLM_NEURON_CPU_MODE=1 pytest test/unit/vllm/test_offloading_split_pool.py
"""

from __future__ import annotations

import pytest
import torch
from offloading_async_rig import Cluster
from offloading_async_utils import (  # noqa: F401
    collect,
    gpu_spec,
    stand_in,
    test_deadline,
)
from offloading_dcp_utils import Geometry, Rank, make_vllm_config, no_device_sync  # noqa: F401
from offloading_split_utils import (  # noqa: F401
    make_split_config,
    make_split_device_caches,
    split_patch,
)
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec

from vllm_neuron.vllm.patches import split_kv_pool_patch as sp

# Block ids in all, and the sliding pool S; the global pool is G = 100. A 64-token prompt takes 8 global blocks
# and 96 sliding blocks (3 sliding groups of 2-token blocks), so two prompts fit the sliding pool together.
TOTAL, SLIDING = 360, 260
G = TOTAL - SLIDING


@pytest.fixture
def geometry():
    return Geometry(fp8=True, dcp=2, window=16, layers=2)


@pytest.fixture
def config(geometry):
    return make_split_config(geometry, TOTAL, SLIDING)


# ── the worker alone ────────────────────────────────────────────────────────────────────────────


class SplitRank(Rank):
    """A rank of the split cache: ``page(pool, block)`` is block ``block`` of one pool over every buffer."""

    def pool_buffers(self, pool: int):
        return self.device.sliding_buffers if pool else self.device.buffers

    def page(self, pool: int, block: int) -> torch.Tensor:
        return torch.cat(
            [self.pool_buffers(pool)[layer][kv][block] for layer in range(self.geometry.layers) for kv in range(2)]
        )

    def fill(self, pool: int, block: int, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        for layer in range(self.geometry.layers):
            for kv in range(2):
                self.pool_buffers(pool)[layer][kv][block] = torch.randint(
                    0, 256, (self.geometry.slab_page_bytes,), generator=generator, dtype=torch.uint8
                )

    def host_chunk(self, pool: int, host_id: int) -> torch.Tensor:
        """Host chunk ``host_id`` read through the regions of one pool."""
        regions = 2 * self.geometry.layers
        tensors = self.worker._host_tensors[pool * regions : (pool + 1) * regions]
        return torch.cat([tensor[host_id].to(torch.uint8) for tensor in tensors])


def split_ranks(geometry, config, *, count: int = 2, extra=None, fill: bool = True) -> list[SplitRank]:
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

    from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import NeuronOffloadingConnector

    vllm_config = make_vllm_config(geometry, extra=extra)
    ranks = []
    for index in range(count):
        connector = NeuronOffloadingConnector(vllm_config, KVConnectorRole.WORKER, config)
        device = make_split_device_caches(geometry, config, fill=index + 1 if fill else None)
        connector.register_kv_caches(device.caches)
        ranks.append(SplitRank(index, geometry, device, connector, connector.connector_worker.worker))
    return ranks


MODES = [
    pytest.param({}, id="sync"),
    pytest.param({"batched_copy": True, "async_staging_bytes": 64 << 10}, id="batched"),
]


@pytest.fixture(params=MODES)
def mode_extra(request, stand_in):
    return request.param


def unique(config, group: int, block: int) -> int:
    return sp.unique_block_id(sp.group_pool_offsets(config)[group], block)


def run_job(rank, job, *, store: bool, groups, host_ids) -> None:
    spec = BlockIDsLoadStoreSpec(list(host_ids))
    if store:
        assert rank.worker.submit_store(job, gpu_spec(groups), spec)
    else:
        assert rank.worker.submit_load(job, spec, gpu_spec(groups))
    assert collect(rank, [job]) == {job: True}


def test_both_pools_have_a_host_chunk_of_the_same_size(geometry, config, mode_extra):
    (rank,) = split_ranks(geometry, config, count=1, extra=mode_extra)
    worker = rank.worker
    regions = 2 * geometry.layers
    # 16 layers x 8 KiB in Ergo: the K and V regions of both pools, one host tensor for each pair of regions
    assert len(worker._host_tensors) == 2 * regions
    for index in range(regions):
        assert worker._host_tensors[index] is worker._host_tensors[index + regions]
    assert len({id(t) for t in worker._host_tensors}) == regions
    assert worker.host_bytes == worker._host_tensors[0].shape[0] * geometry.chunk_bytes
    # The chunk size is one global block over the global buffers: the first tensor of the config is a global one.
    first = config.kv_cache_tensors[0]
    assert first.size // config.num_blocks == geometry.chunk_bytes
    assert config.sliding_num_blocks != config.num_blocks  # a sliding tensor first would give another size


def test_a_chunk_of_each_pool_comes_back_byte_exact(geometry, config, mode_extra):
    """Store a global and a sliding block, wipe the device, load into other blocks: the same bytes, on every rank."""
    ranks = split_ranks(geometry, config, extra=mode_extra)
    for rank in ranks:
        for pool, block in ((0, 3), (0, 11), (1, 3), (1, 9)):
            rank.fill(pool, block, seed=1000 * rank.index + 10 * pool + block)
    expected = [
        {(pool, block): rank.page(pool, block).clone() for pool, block in ((0, 3), (0, 11), (1, 3), (1, 9))}
        for rank in ranks
    ]
    # job: global blocks 3 and 11, sliding groups 1 and 3 blocks 3 and 9; host chunk ids 5, 2, 7, 0
    for rank in ranks:
        groups = [
            [unique(config, 0, 3), unique(config, 0, 11)],
            [unique(config, 1, 3)],
            [],
            [unique(config, 3, 9)],
        ]
        run_job(rank, 1, store=True, groups=groups, host_ids=[5, 2, 7, 0])
        # Each chunk holds its own block's bytes (the host side is shared by the two pools).
        assert torch.equal(rank.host_chunk(0, 5), expected[rank.index][(0, 3)])
        assert torch.equal(rank.host_chunk(0, 2), expected[rank.index][(0, 11)])
        assert torch.equal(rank.host_chunk(1, 7), expected[rank.index][(1, 3)])
        assert torch.equal(rank.host_chunk(1, 0), expected[rank.index][(1, 9)])
        for pool, block in ((0, 3), (0, 11), (1, 3), (1, 9)):
            for layer in range(geometry.layers):
                for kv in range(2):
                    rank.pool_buffers(pool)[layer][kv][block] = 0
        # load into other blocks of each pool, the host chunks in the same order
        groups = [
            [unique(config, 0, 20), unique(config, 0, 21)],
            [unique(config, 1, 30)],
            [],
            [unique(config, 3, 31)],
        ]
        run_job(rank, 2, store=False, groups=groups, host_ids=[5, 2, 7, 0])
        for (pool, src), (_, dst) in zip(((0, 3), (0, 11), (1, 3), (1, 9)), ((0, 20), (0, 21), (1, 30), (1, 31))):
            assert torch.equal(rank.page(pool, dst), expected[rank.index][(pool, src)]), (pool, src, dst)


def test_a_block_id_that_both_pools_have_stays_in_its_own_pool(geometry, config, mode_extra):
    """Block 5 of the global pool and block 5 of the sliding pool hold different bytes; each comes back as itself."""
    (rank,) = split_ranks(geometry, config, count=1, extra=mode_extra)
    rank.fill(0, 5, seed=1)
    rank.fill(1, 5, seed=2)
    global_five, sliding_five = rank.page(0, 5).clone(), rank.page(1, 5).clone()
    assert not torch.equal(global_five, sliding_five)
    # the sliding one is the unique id 5 + G
    groups = [[5], [5 + G], [], []]
    run_job(rank, 1, store=True, groups=groups, host_ids=[1, 2])
    assert torch.equal(rank.host_chunk(0, 1), global_five)
    assert torch.equal(rank.host_chunk(1, 2), sliding_five)
    rank.fill(0, 5, seed=3)
    rank.fill(1, 5, seed=4)
    run_job(rank, 2, store=False, groups=groups, host_ids=[1, 2])
    assert torch.equal(rank.page(0, 5), global_five)
    assert torch.equal(rank.page(1, 5), sliding_five)


def test_control_without_the_unique_ids_the_sliding_chunk_is_read_from_the_global_pool(
    geometry, config, mode_extra
):
    """The fault: a worker that takes the ids of the scheduler as they are (no offsets) reads and writes the
    wrong pool. The test above must fail on it."""
    (rank,) = split_ranks(geometry, config, count=1, extra=mode_extra)
    rank.worker._group_offsets = None  # planted: ids are used as they come
    rank.fill(0, 5, seed=1)
    rank.fill(1, 5, seed=2)
    sliding_five = rank.page(1, 5).clone()
    # The scheduler names the sliding block 5 by 5 + G; used raw, that is a block of no pool of this size
    # or, with the global pool large enough, a block of the global pool.
    with pytest.raises((IndexError, RuntimeError, AssertionError)):
        run_job(rank, 1, store=True, groups=[[], [5 + G], [], []], host_ids=[2])
        assert torch.equal(rank.host_chunk(1, 2), sliding_five)


def test_a_sliding_group_handed_a_block_id_of_the_global_pool_is_refused(geometry, config, mode_extra):
    """Fail closed: an id below G cannot be a sliding unique id, so it is not copied from some block."""
    (rank,) = split_ranks(geometry, config, count=1, extra=mode_extra)
    with pytest.raises(ValueError, match="not a unique id"):
        rank.worker.submit_store(1, gpu_spec([[], [5], [], []]), BlockIDsLoadStoreSpec([2]))
    with pytest.raises(ValueError, match="not a unique id"):
        rank.worker.submit_load(2, BlockIDsLoadStoreSpec([2]), gpu_spec([[], [], [G - 1], []]))


def test_the_null_block_keeps_id_zero_in_both_pools(config):
    for group in range(4):
        assert unique(config, group, 0) == 0
        assert sp.raw_block_id(sp.group_pool_offsets(config)[group], 0) == 0
    assert sp.pool_of_unique_id(config, G - 1) == (0, G - 1)
    assert sp.pool_of_unique_id(config, G) == (1, 0)
    assert sp.pool_of_unique_id(config, G + 7) == (1, 7)


def test_host_slots_pair_the_regions_of_the_two_pools():
    from types import SimpleNamespace

    from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import host_slots

    def region(page):
        return SimpleNamespace(page_size_bytes=page)

    tensors = [region(32)] * 4 + [region(32)] * 4
    one_pool = SimpleNamespace(tensors=tensors)
    assert host_slots(one_pool) == (list(range(8)), [32] * 8)  # no pools: a slot of its own for each
    two_pools = SimpleNamespace(tensors=tensors, region_pools=[0] * 4 + [1] * 4)
    assert host_slots(two_pools) == ([0, 1, 2, 3, 0, 1, 2, 3], [32] * 4)
    # a region of the other pool with another page size gets a slot of its own
    odd = SimpleNamespace(tensors=[region(32)] * 2 + [region(16)] * 2, region_pools=[0, 0, 1, 1])
    assert host_slots(odd) == ([0, 1, 2, 3], [32, 32, 16, 16])


# ── the scheduler over real workers ─────────────────────────────────────────────────────────────


def prompt(seed: int, length: int = 64) -> list[int]:
    return [seed * 1000 + i for i in range(length)]


@pytest.fixture(params=["sync", "batched", "async"])
def mode(request):
    return request.param


@pytest.fixture
def make_cluster(stand_in, geometry, config, split_patch):
    made = []

    def make(mode, **kwargs):
        cluster = Cluster(
            geometry,
            mode=mode,
            kv_cache_config=config,
            device_factory=make_split_device_caches,
            **kwargs,
        )
        made.append(cluster)
        return cluster

    yield make
    for cluster in made:
        cluster.close()


def primed(cluster, tokens):
    cluster.serve(tokens)
    cluster.run()
    cluster.evict_hbm()


def test_a_prompt_served_from_the_host_tier_has_the_stored_bytes_in_both_pools(make_cluster, mode, geometry):
    cluster = make_cluster(mode)
    cold = cluster.serve(prompt(1))
    cluster.run()
    stored = cluster.rig.stored_by_group(cold)
    assert stored[0] and all(stored[group] for group in (1, 2, 3)), stored  # both pools reached the host tier
    cluster.evict_hbm()
    again = cluster.serve(prompt(1))
    hit = cluster.host_hit(again)
    assert hit >= geometry.global_block and hit % geometry.global_block == 0, hit
    assert cluster.rig.load_jobs, "no load job: the prefix was not served from the host tier"
    # The oracle read the loaded global blocks and the loaded sliding window as context of the later steps.
    assert any(n0 >= hit for req, n0, _ in cluster.executed if req == again.request_id)


def test_the_jobs_carry_unique_ids_and_the_scheduler_sees_each_id_once(make_cluster, mode, config):
    cluster = make_cluster(mode)
    cluster.serve(prompt(1))
    cluster.serve(prompt(2))
    cluster.run()
    assert cluster.rig.stored_jobs
    sizes_with_sliding = 0
    for job in cluster.rig.stored_jobs:
        spec = job.src_spec
        position = 0
        for group, size in enumerate(spec.group_sizes):
            ids = list(spec.block_ids[position : position + size])
            position += size
            if group == 0:
                assert all(0 < block < G for block in ids), ids
            else:
                assert all(block >= G + 1 for block in ids), ids  # sliding: id + G, never the null block
                sizes_with_sliding += len(ids)
    assert sizes_with_sliding


def ids_of_both_pools_are_told_apart(cluster) -> None:
    """Serve two prompts and check that no block id of the stored jobs names a global and a sliding block."""
    cluster.serve(prompt(1))
    cluster.serve(prompt(2, 48))
    cluster.run()
    assert cluster.rig.stored_jobs
    seen: dict[int, int] = {}
    for job in cluster.rig.stored_jobs:
        spec = job.src_spec
        position = 0
        for group, size in enumerate(spec.group_sizes):
            for block in spec.block_ids[position : position + size]:
                assert seen.setdefault(int(block), group > 0) == (group > 0), f"id {block} names both pools"
            position += size


def test_the_unique_ids_of_the_two_pools_are_all_different(make_cluster, mode):
    """The offloading scheduler keys its tables by block id: no id may stand for two blocks."""
    ids_of_both_pools_are_told_apart(make_cluster(mode))


def test_control_with_the_raw_ids_one_id_names_a_global_and_a_sliding_block(make_cluster, mode, monkeypatch):
    """The fault: the scheduler side passes the raw ids of the two pools. The test above must fail on it."""
    from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
        NeuronCPUOffloadingWorker,
        NeuronOffloadingConnector,
    )

    original_init = NeuronOffloadingConnector.__init__

    def raw_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._pool_offsets = None  # the connector believes there is one pool: ids are used as they are

    monkeypatch.setattr(NeuronOffloadingConnector, "__init__", raw_init)
    monkeypatch.setattr(NeuronCPUOffloadingWorker, "_pool_ids", lambda self, spec: spec)
    # Either the check sees an id of both pools, or the offloading scheduler, whose tables the ids share,
    # loses a pending job (KeyError): both are the mixing.
    with pytest.raises((AssertionError, KeyError)):
        ids_of_both_pools_are_told_apart(make_cluster(mode))


def sliding_chunks_stored(cluster, request) -> int:
    stored = cluster.rig.stored_by_group(request)
    return sum(len(stored[group]) for group in (1, 2, 3))


def two_overlapping_requests(cluster):
    """A and B in flight together, so the ids of the two pools overlap while stores are pending."""
    first = cluster.new_request(prompt(1))
    second = cluster.new_request(prompt(2))
    cluster.run()
    return first, second


def test_stores_of_a_sliding_block_are_not_dropped_for_a_global_block_with_the_same_id(make_cluster, mode):
    """The offloading scheduler zeroes a pending sliding store whose block id was allocated again in this step.
    With one id space a *global* block of the same id would do it; with unique ids it cannot."""
    cluster = make_cluster(mode)
    first, second = two_overlapping_requests(cluster)
    counts = (sliding_chunks_stored(cluster, first), sliding_chunks_stored(cluster, second))
    assert all(counts), counts


def test_reset_cache_forgets_the_host_tier_and_the_next_prompt_is_computed(make_cluster, mode, geometry):
    cluster = make_cluster(mode)
    primed(cluster, prompt(1))
    cluster.rig.connector.reset_cache()
    again = cluster.serve(prompt(1))
    assert cluster.host_hit(again) == 0
    cluster.run()
    # the host tier fills again and serves
    cluster.evict_hbm()
    third = cluster.serve(prompt(1))
    assert cluster.host_hit(third) >= geometry.global_block


def test_control_without_reset_the_prompt_is_a_host_hit(make_cluster, mode, geometry):
    cluster = make_cluster(mode)
    primed(cluster, prompt(1))
    again = cluster.serve(prompt(1))
    assert cluster.host_hit(again) >= geometry.global_block


def cached_ids(pool) -> set[int]:
    return {block.block_id for block in pool.blocks if block.block_hash is not None}


def test_evict_blocks_takes_a_block_out_of_its_own_pool_only(make_cluster, mode, config):
    cluster = make_cluster(mode)
    for seed in (1, 2, 3):
        cluster.serve(prompt(seed))
    manager = cluster.rig.scheduler.kv_cache_manager
    main, sliding = manager.block_pool, manager.coordinator.sliding_pool
    both = sorted(cached_ids(main) & cached_ids(sliding))
    assert both, (
        "no block id is cached in both pools: the test has nothing to tell apart "
        f"(global {sorted(cached_ids(main))}, sliding {sorted(cached_ids(sliding))})"
    )
    block = both[0]
    manager.evict_blocks({block})  # the global block
    assert block not in cached_ids(main) and block in cached_ids(sliding)
    manager.evict_blocks({block + G})  # the sliding block of the same id
    assert block not in cached_ids(sliding)


def test_control_the_unpatched_evict_blocks_cannot_take_a_sliding_unique_id(make_cluster, mode):
    cluster = make_cluster(mode)
    cluster.serve(prompt(1))
    cluster.run()
    manager = cluster.rig.scheduler.kv_cache_manager
    sliding = manager.coordinator.sliding_pool
    block = sorted(cached_ids(sliding))[0]
    original = sp._ORIGINALS["evict"]
    # The stock method indexes the global pool with a sliding unique id, past its end. It must raise;
    # if it did not, this control would show the patched method is not needed.
    with pytest.raises((IndexError, KeyError, AssertionError)):
        original(manager, {block + G})


def test_a_quarantined_block_is_held_in_its_own_pool(make_cluster, mode):
    cluster = make_cluster(mode)
    cluster.serve(prompt(1))
    cluster.run()
    connector = cluster.rig.connector
    manager = cluster.rig.scheduler.kv_cache_manager
    main, sliding = manager.block_pool, manager.coordinator.sliding_pool
    block = 5
    before = (main.blocks[block].ref_cnt, sliding.blocks[block].ref_cnt)
    connector._quarantine({block + G})  # the sliding block 5
    assert (main.blocks[block].ref_cnt, sliding.blocks[block].ref_cnt) == (before[0], before[1] + 1)
    connector._quarantine({block})  # the global block 5
    assert (main.blocks[block].ref_cnt, sliding.blocks[block].ref_cnt) == (before[0] + 1, before[1] + 1)


def fail_jobs(cluster, rank_index: int, *, loads: bool):
    """Make the jobs of one direction on one rank end as failed.

    A sync copy never reports a failure itself (it raises), so the copy runs and its result is turned into a
    failure: what the connector and the scheduler do with a failed job is what is under test. Returns a function
    that undoes it.
    """
    import dataclasses

    worker = cluster.ranks[rank_index].connector.connector_worker.worker
    name = "submit_load" if loads else "submit_store"
    original_submit = getattr(worker, name)
    original_finished = worker.get_finished
    fail_ids: set[int] = set()

    def failing_submit(job_id, *args):
        fail_ids.add(job_id)
        return original_submit(job_id, *args)

    def failing_finished():
        return [
            dataclasses.replace(r, success=False) if r.job_id in fail_ids else r
            for r in original_finished()
        ]

    setattr(worker, name, failing_submit)
    worker.get_finished = failing_finished

    def undo():
        setattr(worker, name, original_submit)
        worker.get_finished = original_finished

    return undo


def test_a_load_that_fails_is_computed_instead_and_the_oracle_agrees(make_cluster, mode, geometry):
    cluster = make_cluster(mode)
    primed(cluster, prompt(1))
    fail_jobs(cluster, 1, loads=True)
    again = cluster.new_request(prompt(1))
    cluster.run()
    assert again.is_finished()
    assert cluster.rig.load_jobs, "no load job: nothing failed"
    steps = [(n0, n1) for rid, n0, n1 in cluster.executed if rid == again.request_id]
    # The host tokens were not trusted: the prompt is computed again from its start, and the oracle read right bytes.
    assert steps[-1][1] >= 64 and any(n0 == 0 for n0, _ in steps)


def test_control_a_load_that_succeeds_is_not_computed_again(make_cluster, mode, geometry):
    cluster = make_cluster(mode)
    primed(cluster, prompt(1))
    again = cluster.new_request(prompt(1))
    cluster.run()
    steps = [(n0, n1) for rid, n0, n1 in cluster.executed if rid == again.request_id]
    assert steps and all(n0 > 0 for n0, _ in steps), steps


def test_a_store_that_fails_is_dropped_and_a_later_prompt_is_still_right(make_cluster, mode, geometry):
    cluster = make_cluster(mode)
    undo = fail_jobs(cluster, 1, loads=False)
    cluster.serve(prompt(1))
    cluster.run()
    undo()
    cluster.evict_hbm()
    again = cluster.serve(prompt(1))
    assert cluster.rig.offloading._jobs == {}
    assert again.is_finished()


def test_a_small_pool_forces_reuse_and_the_bytes_stay_right(make_cluster, mode, geometry):
    """Many prompts through pools that cannot hold them: blocks are reused, stores are flushed first."""
    cluster = make_cluster(mode)
    for seed in range(1, 7):
        cluster.serve(prompt(seed))
    cluster.run()
    cluster.evict_hbm()
    again = cluster.serve(prompt(6))
    assert cluster.host_hit(again) >= geometry.global_block


# ── which combinations are covered ───────────────────────────────────────────────────────────────


def cfg(geometry, **extra):
    config = make_vllm_config(geometry, extra=extra)
    # The platform renames the connector of a server; do the same here.
    config.kv_transfer_config.kv_connector = "NeuronOffloadingConnector"
    return config


def test_the_covered_combination_is_accepted(geometry):
    assert sp.split_pool_connector_problem(cfg(geometry)) is None
    assert sp.split_pool_connector_problem(cfg(geometry, batched_copy=True)) is None
    assert sp.split_pool_connector_problem(cfg(geometry, xfer_mode="sync")) is None
    assert sp.split_pool_connector_problem(cfg(geometry, xfer_mode="async")) is None


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"blocks_per_chunk": 2}, "one KV block per chunk"),
        ({"canonical_layout": True}, "canonical_layout"),
    ],
)
def test_the_rest_is_refused(geometry, extra, match):
    problem = sp.split_pool_connector_problem(cfg(geometry, **extra))
    assert problem is not None and match in problem, problem


def test_async_is_refused_with_speculative_or_whole_pool_kv_write(geometry, monkeypatch):
    config = cfg(geometry, xfer_mode="async")
    config.speculative_config = object()
    assert "sync copy mode" in sp.split_pool_connector_problem(config)
    from types import SimpleNamespace

    config.speculative_config = SimpleNamespace(method="dspark")
    assert sp.split_pool_connector_problem(config) is None
    config = cfg(geometry, xfer_mode="async")
    monkeypatch.setenv("VLLM_NEURON_ERGO_KV_WRITE_KERNEL", "0")
    assert "in-place KV writes" in sp.split_pool_connector_problem(config)


def test_dcp_1_and_another_connector_are_refused(geometry):
    config = cfg(geometry)
    config.parallel_config.decode_context_parallel_size = 1
    assert "decode context parallelism" in sp.split_pool_connector_problem(config)
    config = cfg(geometry)
    config.kv_transfer_config.kv_connector = "NixlConnector"
    assert "CPU offloading connector" in sp.split_pool_connector_problem(config)
    config.kv_transfer_config = None
    assert sp.split_pool_connector_problem(config) is None


def test_the_platform_check_accepts_sync_and_async_and_refuses_async_with_spec(
    geometry, monkeypatch
):
    # The stand-in model may be given either runner; the split pool is for V1, which serves Ergo.
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    config = cfg(geometry)
    config.cache_config.cache_dtype = "fp8_e4m3"
    config.cache_config.kv_cache_dtype_skip_layers = ["sliding_window"]
    sp.validate_split_pool_config(config)
    config.kv_transfer_config.kv_connector_extra_config["xfer_mode"] = "async"
    sp.validate_split_pool_config(config)
    config.speculative_config = object()
    with pytest.raises(ValueError, match="sync copy mode"):
        sp.validate_split_pool_config(config)

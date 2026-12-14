# SPDX-License-Identifier: Apache-2.0
"""The offloading scheduler over real workers on every DCP rank, in sync, batched sync and async modes.

See ``offloading_async_rig`` for the rig and its byte oracle. A test that makes a copy land late, read a reused
block or finish on one rank only must make the oracle raise; each such guard has a control that removes it.

    pytest test/unit/vllm/test_offloading_async_cluster.py
"""

import time

import pytest
from offloading_async_rig import Cluster, OracleError
from offloading_async_utils import Geometry, no_device_sync, stand_in, test_deadline  # noqa: F401

MODES = ["sync", "batched", "async"]


def prompt(seed: int, length: int = 64) -> list[int]:
    return [seed * 1000 + i for i in range(length)]


@pytest.fixture(params=MODES)
def mode(request):
    return request.param


@pytest.fixture(params=[False, True], ids=["bf16", "fp8-carrier"])
def geometry(request):
    return Geometry(fp8=request.param, dcp=2, window=16, layers=2)


@pytest.fixture
def make_cluster(stand_in, geometry):
    made = []

    def make(mode, **kwargs):
        cluster = Cluster(geometry, mode=mode, **kwargs)
        made.append(cluster)
        return cluster

    yield make
    stand_in.hold.clear()
    stand_in.can_progress = None
    for cluster in made:
        cluster.close()


def tight_blocks(geometry) -> int:
    """A pool that holds one 32-token request and not two (a request takes 28 blocks in the bf16 layout,
    52 in the FP8 layout, whose sliding blocks are half as long)."""
    return 60 if geometry.fp8 else 40


def primed(cluster, tokens):
    """Serve ``tokens``, let its stores land, and forget the HBM prefix cache."""
    cluster.serve(tokens)
    cluster.run()
    cluster.evict_hbm()


def first_step_at_or_past(cluster, req_id, n):
    for index, (rid, n0, _) in enumerate(cluster.executed):
        if rid == req_id and n0 >= n:
            return index
    return None


def test_a_host_hit_serves_the_prefix_with_the_bytes_that_were_stored(make_cluster, mode, geometry):
    cluster = make_cluster(mode, num_blocks=128)
    cluster.serve(prompt(1))
    cluster.run()  # the stores of the finished request land
    cluster.evict_hbm()
    again = cluster.serve(prompt(1))
    hit = cluster.host_hit(again)
    assert hit >= geometry.global_block and hit % geometry.global_block == 0, hit
    assert cluster.rig.load_jobs, "no load job: the prefix was not served from the host tier"
    # The oracle checked the loaded blocks as context of the steps after the load.
    assert any(n0 >= hit for req, n0, _ in cluster.executed if req == again.request_id)


# -- load before read, and the decode step -------------------------------------------------------------


def test_a_slow_load_does_not_block_the_decode_steps_in_async_mode_and_does_in_batched_sync(
    make_cluster, stand_in, geometry
):
    """The step that starts a load takes the whole copy in sync mode and almost nothing in async mode.

    Batched sync mode stands for sync mode here: its copies go through the stand-in ops, which can be slowed.
    """
    results = {}
    for mode in ("batched", "async"):
        cluster = make_cluster(mode, num_blocks=128)
        primed(cluster, prompt(1))
        stand_in.dma_delay_s = 0.002
        decoder = cluster.new_request(prompt(9, 16), max_tokens=80)
        cluster.step_until(lambda: decoder.num_computed_tokens >= 17)
        loader = cluster.new_request(prompt(1))
        durations = []
        decode_steps = 0
        while not loader.is_finished():
            started = time.monotonic()
            cluster.step()
            durations.append(time.monotonic() - started)
            if cluster.executed and cluster.executed[-1][0] == decoder.request_id:
                decode_steps += 1
        stand_in.dma_delay_s = 0.0
        cluster.run()
        results[mode] = (max(durations), decode_steps)
        assert cluster.host_hit(loader) >= geometry.global_block
    assert results["batched"][0] > 0.1, results  # the step that copied held the engine thread
    assert results["batched"][1] <= 2, results  # ... so the decode got no step meanwhile
    assert results["async"][1] >= 10, results  # async: the decode kept stepping through the copy


def test_the_request_waits_for_its_load_and_the_oracle_sees_the_bytes(make_cluster, stand_in, geometry):
    cluster = make_cluster("async", num_blocks=128)
    primed(cluster, prompt(1))
    stand_in.dma_delay_s = 0.003
    again = cluster.new_request(prompt(1))
    cluster.run()
    hit = cluster.host_hit(again)
    assert hit >= geometry.global_block
    assert first_step_at_or_past(cluster, again.request_id, hit) is not None


def test_control_a_load_reported_early_is_read_before_it_lands(make_cluster, stand_in, geometry):
    cluster = make_cluster("async", num_blocks=128)
    primed(cluster, prompt(1))
    stand_in.dma_delay_s = 0.003
    cluster.lie_about_loads = True
    cluster.new_request(prompt(1))
    with pytest.raises(OracleError):
        cluster.run()


def hold_rank(cluster, rank, only_stores=False, only_loads=False):
    """``can_progress`` that keeps one rank's transfers (of one direction, or both) from running."""

    def can_progress(transfer):
        if cluster.rank_of(transfer) != rank:
            return True
        if only_stores:
            return not transfer.to_host
        if only_loads:
            return transfer.to_host
        return False

    return can_progress


def test_a_load_done_on_one_rank_does_not_resume_the_request(make_cluster, stand_in, geometry):
    cluster = make_cluster("async", num_blocks=128)
    primed(cluster, prompt(1))
    stand_in.can_progress = hold_rank(cluster, 1, only_loads=True)
    decoder = cluster.new_request(prompt(9, 16), max_tokens=60)
    again = cluster.new_request(prompt(1))
    for _ in range(40):
        cluster.step()
        time.sleep(0.003)
    hit = cluster.host_hit(again)
    assert hit >= geometry.global_block
    assert first_step_at_or_past(cluster, again.request_id, hit) is None, "resumed before rank 1 finished"
    assert any(rid == decoder.request_id for rid, _, _ in cluster.executed[-10:]), "the decode stopped"
    stand_in.can_progress = None
    cluster.run()
    assert first_step_at_or_past(cluster, again.request_id, hit) is not None


def test_control_one_rank_finishing_a_load_resumes_the_request_too_early(make_cluster, stand_in, geometry):
    cluster = make_cluster("async", num_blocks=128)
    primed(cluster, prompt(1))
    stand_in.can_progress = hold_rank(cluster, 1, only_loads=True)
    cluster.finish_on_rank0_only = True
    cluster.new_request(prompt(1))
    with pytest.raises(OracleError):
        for _ in range(80):
            cluster.step()
            time.sleep(0.003)


def test_a_store_done_on_one_rank_is_not_a_hit_yet(make_cluster, stand_in, geometry):
    cluster = make_cluster("async", num_blocks=128)
    stand_in.can_progress = hold_rank(cluster, 1, only_stores=True)
    first = cluster.new_request(prompt(1))
    cluster.step_until(first.is_finished)
    for _ in range(10):
        cluster.step()
        time.sleep(0.003)
    assert cluster.rig.offloading._jobs, "the store retired with one rank missing"
    cluster.evict_hbm()
    again = cluster.new_request(prompt(1))
    for _ in range(10):
        cluster.step()
        time.sleep(0.003)
    assert cluster.host_hit(again) == 0  # the keys are not stored until every rank has copied
    stand_in.can_progress = None
    cluster.run()  # the oracle checks whatever the request then loads or computes


def test_control_a_store_counted_done_on_one_rank_gives_a_hit_on_unwritten_host_blocks(
    make_cluster, stand_in, geometry
):
    cluster = make_cluster("async", num_blocks=128)
    stand_in.can_progress = hold_rank(cluster, 1, only_stores=True)
    cluster.finish_on_rank0_only = True
    first = cluster.new_request(prompt(1))
    cluster.step_until(first.is_finished)
    for _ in range(10):
        cluster.step()
        time.sleep(0.003)
    cluster.evict_hbm()
    cluster.new_request(prompt(1))
    with pytest.raises(OracleError):
        for _ in range(80):
            cluster.step()
            time.sleep(0.003)


# -- stores against block reuse, abort and preemption -------------------------------------------------------


def reuse_scenario(cluster, stand_in):
    """A finishes with its stores in flight; B takes A's blocks; A is sent again."""
    flushes = []
    cluster.after_schedule = lambda c, out: flushes.append(sorted(out.kv_connector_metadata.jobs_to_flush or ()))
    stand_in.dma_delay_s = 0.004
    first = cluster.new_request(prompt(1, 32))
    cluster.step_until(first.is_finished)
    cluster.new_request(prompt(2, 32))
    cluster.run()
    stand_in.dma_delay_s = 0.0
    cluster.evict_hbm()
    again = cluster.new_request(prompt(1, 32))
    cluster.run()
    return flushes, again


def test_blocks_reused_while_their_store_is_in_flight_are_flushed_first(make_cluster, stand_in, geometry):
    cluster = make_cluster("async", num_blocks=tight_blocks(geometry))
    flushes, again = reuse_scenario(cluster, stand_in)
    assert any(flushes), "the scheduler asked for no flush: the pool did not force a reuse"
    assert cluster.host_hit(again) >= geometry.global_block  # and what it loaded was checked


def test_control_without_the_flush_wait_the_store_copies_reused_blocks(
    make_cluster, stand_in, geometry, monkeypatch
):
    from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import NeuronCPUOffloadingWorker

    monkeypatch.setattr(NeuronCPUOffloadingWorker, "wait", lambda self, job_ids: None)
    cluster = make_cluster("async", num_blocks=tight_blocks(geometry))
    with pytest.raises(OracleError):
        flushes, again = reuse_scenario(cluster, stand_in)
        assert cluster.host_hit(again) >= geometry.global_block


def test_a_request_aborted_during_its_load_keeps_its_blocks_until_the_copy_ends(
    make_cluster, stand_in, geometry
):
    from vllm.v1.request import RequestStatus

    cluster = make_cluster("async", num_blocks=tight_blocks(geometry))
    primed(cluster, prompt(1, 32))
    stand_in.dma_delay_s = 0.004
    victim = cluster.new_request(prompt(1, 32))
    cluster.step_until(lambda: bool(cluster.rig.load_jobs))
    assert victim.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    cluster.rig.scheduler.finish_requests(victim.request_id, RequestStatus.FINISHED_ABORTED)
    other = cluster.new_request(prompt(3, 32), max_tokens=12)
    cluster.run()
    stand_in.dma_delay_s = 0.0
    assert other.is_finished()


def test_control_blocks_freed_at_once_by_an_abort_are_written_by_the_late_copy(
    make_cluster, stand_in, geometry, monkeypatch
):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    original = Scheduler._free_request

    def free_at_once(self, request, delay_free_blocks=False):
        return original(self, request, delay_free_blocks=False)

    cluster = make_cluster("async", num_blocks=tight_blocks(geometry))
    primed(cluster, prompt(1, 32))
    stand_in.dma_delay_s = 0.004
    victim = cluster.new_request(prompt(1, 32))
    cluster.step_until(lambda: bool(cluster.rig.load_jobs))
    monkeypatch.setattr(Scheduler, "_free_request", free_at_once)
    cluster.rig.scheduler.finish_requests(victim.request_id, RequestStatus.FINISHED_ABORTED)
    cluster.new_request(prompt(3, 32), max_tokens=12)
    with pytest.raises(OracleError):
        cluster.run()


def test_a_preempted_request_with_stores_in_flight_comes_back_with_the_right_bytes(
    make_cluster, stand_in, geometry
):
    if geometry.fp8:
        pytest.skip("the pool size that forces a preemption was tuned for the bf16 layout only")
    # Chunks of 16 tokens: a preempted request is prefilled again from its longer context, which does not fit
    # the pool in one step.
    cluster = make_cluster("async", num_blocks=56, max_num_batched_tokens=16)
    stand_in.dma_delay_s = 0.002
    first = cluster.new_request(prompt(1, 32), max_tokens=100)
    second = cluster.new_request(prompt(2, 32), max_tokens=100)
    cluster.run(timeout=120)
    stand_in.dma_delay_s = 0.0
    assert first.is_finished() and second.is_finished()
    assert first.num_preemptions + second.num_preemptions > 0, "the pool did not force a preemption"


# -- failures ---------------------------------------------------------------------------------------------------


def test_a_load_that_fails_on_one_rank_is_computed_instead_on_all(make_cluster, stand_in, geometry):
    cluster = make_cluster("async", num_blocks=128)
    primed(cluster, prompt(1))
    stand_in.fail_if = lambda t: (not t.to_host) and cluster.rank_of(t) == 1
    again = cluster.new_request(prompt(1))
    cluster.run()
    assert again.is_finished()
    # Computed again from its start after the failed receive.
    steps = [(n0, n1) for rid, n0, n1 in cluster.executed if rid == again.request_id]
    assert steps[-1][1] >= 64 and any(n0 == 0 for n0, _ in steps)


def test_a_store_that_fails_on_one_rank_is_dropped_and_a_later_hit_is_still_right(
    make_cluster, stand_in, geometry
):
    cluster = make_cluster("async", num_blocks=128)
    stand_in.fail_if = lambda t: t.to_host and cluster.rank_of(t) == 1
    cluster.serve(prompt(1))
    cluster.run()
    stand_in.fail_if = None
    cluster.evict_hbm()
    again = cluster.serve(prompt(1))
    assert cluster.rig.offloading._jobs == {}
    assert again.is_finished()


def test_a_load_whose_end_cannot_be_observed_quarantines_its_blocks_and_the_request_is_computed(
    make_cluster, stand_in, geometry
):
    # Quarantined blocks stay out of the pool for good, so the pool must hold the recomputed prompt as well.
    cluster = make_cluster("async", num_blocks=256)
    primed(cluster, prompt(1))
    stand_in.unobservable_if = lambda t: (not t.to_host) and cluster.rank_of(t) == 1
    again = cluster.new_request(prompt(1))
    cluster.run()
    assert again.is_finished()
    assert cluster.rig.connector._quarantined_blocks, "no block was taken out of use"

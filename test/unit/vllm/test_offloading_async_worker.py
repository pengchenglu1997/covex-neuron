# SPDX-License-Identifier: Apache-2.0
"""The async copy mode of ``NeuronCPUOffloadingWorker`` against the CPU stand-in transfer ops.

The stand-in (``cpu_transfer_ops``) copies with ``Tensor.copy_`` inside op calls, like the library
(DMAs advance only while a call runs), and the tests slow it, hold it and make it fail. Each ordering
test has a control that breaks the guard it checks and must make the same check fail: a test that cannot
fail shows nothing.

    pytest test/unit/vllm/test_offloading_async_worker.py
"""

import threading
import time

import pytest
import torch
from offloading_async_utils import (  # noqa: F401
    Geometry,
    async_ranks,
    collect,
    finished_now,
    load,
    no_device_sync,
    shutdown,
    snapshot,
    stand_in,
    store,
    test_deadline,
    write_blocks,
)

FP8 = [pytest.param(False, id="bf16"), pytest.param(True, id="fp8-carrier")]

PATTERNS = [
    pytest.param(list(range(10, 16)), list(range(40, 46)), list(range(6)), id="contiguous"),
    pytest.param([30, 7, 22, 3, 41, 18], [50, 9, 33, 12, 2, 26], list(range(6)), id="scrambled-device"),
    pytest.param(list(range(10, 16)), list(range(40, 46)), [5, 2, 9, 0, 7, 3], id="scrambled-host"),
    pytest.param([4, 5, 6, 20, 21, 9], [30, 31, 32, 2, 3, 8], [6, 7, 8, 1, 2, 0], id="mixed-runs"),
    pytest.param(
        list(range(100, 108)) + [20, 50],
        list(range(150, 158)) + [21, 51],
        [9, 1, 5, 2, 8, 3, 7, 4, 0, 6],
        id="staged-run",
    ),
]


@pytest.fixture(params=FP8)
def geometry(request):
    return Geometry(fp8=request.param)


@pytest.fixture
def ranks(geometry, stand_in):
    made = async_ranks(geometry)
    yield made
    stand_in.hold.clear()
    shutdown(made)


def host_page(rank, host_id):
    return rank.host_page(host_id).clone()


# -- byte identity on every DCP rank --------------------------------------------------------------


@pytest.mark.parametrize("src, dst, hosts", PATTERNS)
def test_every_rank_gets_its_own_stripe_back(ranks, stand_in, src, dst, hosts):
    for rank in ranks:
        for logical, block in enumerate(src):
            rank.write_global_block(block, logical)
    expected = [snapshot(rank, src) for rank in ranks]
    for rank in ranks:
        store(rank, 1, [src, [], [], []], hosts)
    for rank in ranks:
        assert collect(rank, [1]) == {1: True}
    for rank in ranks:
        for block in src:
            rank.clear_block(block)
        load(rank, 2, [dst, [], [], []], hosts)
    for rank in ranks:
        assert collect(rank, [2]) == {2: True}
        for a, b in zip(src, dst):
            assert torch.equal(rank.page(b), expected[rank.index][a])
    # The stripes of one logical block differ across ranks (the test would pass with one copy of the bytes
    # only if the ranks were interchangeable).
    pages = {bytes(rank.page(dst[0]).numpy()) for rank in ranks}
    assert len(pages) == len(ranks)


def test_sliding_groups_round_trip(geometry, ranks, stand_in):
    g = geometry
    sliding_src = [[10, 11, 12], [20, 21, 22], [70, 71]]
    sliding_dst = [[110, 111, 112], [120, 121, 122], [170, 171]]
    hosts = list(range(len(sliding_src[0]) + len(sliding_src[1]) + len(sliding_src[2])))
    for rank in ranks:
        for group, blocks in enumerate(sliding_src, start=1):
            for position, block in enumerate(blocks):
                rank.write_sliding_block(block, g.sliding_block * (100 * group + position))
        store(rank, 1, [[], *sliding_src], hosts)
    expected = snapshot(ranks[0], [b for blocks in sliding_src for b in blocks])
    for rank in ranks:
        assert collect(rank, [1]) == {1: True}
        load(rank, 2, [[], *sliding_dst], hosts)
    for rank in ranks:
        assert collect(rank, [2]) == {2: True}
        for src, dst in zip(sliding_src, sliding_dst):
            for a, b in zip(src, dst):
                assert torch.equal(rank.page(b), expected[a])  # replicated: equal on every rank


def test_a_job_is_one_submit_and_dmas_are_counted(ranks, stand_in):
    rank = ranks[0]
    src = [2 * i + 1 for i in range(40)]  # no adjacent device blocks
    write_blocks(rank, src)
    store(rank, 1, [src, [], [], []], range(40))
    collect(rank, [1])
    _, stats = rank.worker.xfer_stats.take()
    regions = len(rank.worker._refs_per_group[0])
    assert len(stand_in.submits) == 1
    assert stats.calls == 1 and stats.dmas == 40 * regions and stats.blocks == 40


# -- load before read: a job waits for the graphs submitted before it ----------------------------


def hold_assertion(rank, stand_in, settle=0.15):
    """The job's DMAs have not started: nothing was submitted and nothing finished."""
    time.sleep(settle)
    assert stand_in.submits == [], "the transfer was submitted while the readback gate was closed"
    assert finished_now(rank) == {}


def test_a_load_waits_for_the_readback_of_the_output_created_before_it(ranks, stand_in):
    rank = ranks[0]
    gate = rank.worker._gate
    write_blocks(rank, [5])
    store(rank, 1, [[5], [], [], []], [0])
    collect(rank, [1])
    stand_in.submits.clear()
    gate.note_graph_submit()  # a graph that may write blocks, in flight
    seq = gate.note_created()
    load(rank, 2, [[9], [], [], []], [0])
    hold_assertion(rank, stand_in)
    gate.note_readback(seq)
    assert collect(rank, [2]) == {2: True}
    assert len(stand_in.submits) == 1


def test_gate_control_a_gate_that_always_opens_fails_the_same_check(ranks, stand_in, monkeypatch):
    rank = ranks[0]
    gate = rank.worker._gate
    monkeypatch.setattr(rank.worker, "_gate_open", lambda job: True)
    write_blocks(rank, [5])
    store(rank, 1, [[5], [], [], []], [0])
    collect(rank, [1])
    stand_in.submits.clear()
    gate.note_graph_submit()
    gate.note_created()
    load(rank, 2, [[9], [], [], []], [0])
    with pytest.raises(AssertionError, match="gate was closed"):
        hold_assertion(rank, stand_in)


def test_a_load_also_waits_for_a_graph_whose_output_is_created_after_the_load(ranks, stand_in):
    """A graph submitted before the load but not yet given an output: an older readback does not cover it."""
    rank = ranks[0]
    gate = rank.worker._gate
    write_blocks(rank, [5])
    store(rank, 1, [[5], [], [], []], [0])
    collect(rank, [1])
    stand_in.submits.clear()
    gate.note_graph_submit()
    seq0 = gate.note_created()
    gate.note_readback(seq0)  # graph 0 is done
    gate.note_graph_submit()  # graph 1 runs, its output not created yet
    load(rank, 2, [[9], [], [], []], [0])
    hold_assertion(rank, stand_in)  # the job's output index is covered, its graph count is not
    seq1 = gate.note_created()
    gate.note_readback(seq1)
    assert collect(rank, [2]) == {2: True}


def test_graph_count_control_ignoring_it_fails_the_same_check(ranks, stand_in, monkeypatch):
    rank = ranks[0]
    gate = rank.worker._gate
    monkeypatch.setattr(
        rank.worker, "_gate_open", lambda job: job.gate <= gate.done_prefix
    )  # only the output index, not the graph count
    write_blocks(rank, [5])
    store(rank, 1, [[5], [], [], []], [0])
    collect(rank, [1])
    stand_in.submits.clear()
    gate.note_graph_submit()
    seq0 = gate.note_created()
    gate.note_readback(seq0)
    gate.note_graph_submit()
    load(rank, 2, [[9], [], [], []], [0])
    with pytest.raises(AssertionError, match="gate was closed"):
        hold_assertion(rank, stand_in)


def test_jobs_are_submitted_in_queue_order(ranks, stand_in):
    rank = ranks[0]
    gate = rank.worker._gate
    write_blocks(rank, [5, 6])
    gate.note_graph_submit()
    seq = gate.note_created()
    store(rank, 1, [[5], [], [], []], [0])
    store(rank, 2, [[6], [], [], []], [1])
    time.sleep(0.1)
    assert stand_in.submits == []
    gate.note_readback(seq)
    assert collect(rank, [1, 2]) == {1: True, 2: True}
    assert [s[0] for s in stand_in.submits] == sorted(s[0] for s in stand_in.submits)


# -- store against block reuse: the flush ----------------------------------------------------------


def flush_then_reuse(rank, stand_in, wait):
    """A store is in flight; the scheduler frees the block, so the worker is asked to flush, and the
    block is rewritten at once. Returns (host bytes the store left, the original device bytes)."""
    write_blocks(rank, [5])
    original = rank.page(5).clone()
    stand_in.hold.set()
    store(rank, 1, [[5], [], [], []], [0])
    time.sleep(0.05)  # the DMAs are held, so the store is in flight
    timer = threading.Timer(0.3, stand_in.hold.clear)
    timer.start()
    wait({1})
    rank.write_global_block(5, 77)  # the allocator hands the block to another request
    timer.join()
    collect(rank, [1])
    return rank.host_page(0).clone(), original


def test_a_flush_holds_the_step_until_the_store_has_read_its_blocks(ranks, stand_in):
    rank = ranks[0]
    host, original = flush_then_reuse(rank, stand_in, rank.worker.wait)
    assert torch.equal(host, original)


def test_flush_control_without_the_wait_the_store_copies_the_reused_block(ranks, stand_in):
    rank = ranks[0]
    host, original = flush_then_reuse(rank, stand_in, lambda job_ids: None)
    assert not torch.equal(host, original), "the store read the block before it was rewritten: no race to catch"


def test_wait_returns_at_once_when_the_flushed_jobs_are_already_done(ranks, stand_in):
    rank = ranks[0]
    write_blocks(rank, [5])
    store(rank, 1, [[5], [], [], []], [0])
    collect(rank, [1])
    start = time.monotonic()
    rank.worker.wait({1})
    assert time.monotonic() - start < 0.5


def test_a_flush_that_sees_no_progress_gives_up_a_load_it_waits_on_and_quarantines_its_blocks(
    ranks, stand_in, monkeypatch
):
    from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as module

    monkeypatch.setattr(module, "_NRTA_DRAIN_TIMEOUT_MS", 50)
    rank = ranks[0]
    rank.worker._flush_timeout_s = 0.2
    write_blocks(rank, [5])
    store(rank, 1, [[5], [], [], []], [0])
    collect(rank, [1])
    stand_in.hold.set()
    load(rank, 2, [[9], [], [], []], [0])
    time.sleep(0.05)
    rank.worker.wait({2})
    results = {r.job_id: r.success for r in rank.worker.get_finished()}
    assert results == {2: False}
    assert rank.worker.pop_quarantined(2) is True  # a DMA may still write block 9
    assert rank.worker.pop_quarantined(2) is False


def test_a_store_that_cannot_be_drained_after_a_give_up_stops_the_worker(ranks, stand_in, monkeypatch):
    from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as module

    monkeypatch.setattr(module, "_NRTA_DRAIN_TIMEOUT_MS", 50)
    rank = ranks[0]
    rank.worker._flush_timeout_s = 0.2
    write_blocks(rank, [5])
    stand_in.hold.set()
    store(rank, 1, [[5], [], [], []], [0])
    time.sleep(0.05)
    with pytest.raises(RuntimeError, match="still in flight"):
        rank.worker.wait({1})
    with pytest.raises(RuntimeError):
        rank.worker.get_finished()  # a store's DMAs may still write the host tier: the worker stays stopped


# -- failures and deadlines ---------------------------------------------------------------------------


def test_a_dma_failure_reports_the_job_failed_and_nothing_else(ranks, stand_in):
    rank = ranks[0]
    write_blocks(rank, [5, 6])
    store(rank, 1, [[5, 6], [], [], []], [0, 1])
    collect(rank, [1])
    stand_in.fail_dma = 1
    load(rank, 2, [[9, 10], [], [], []], [0, 1])
    assert collect(rank, [2]) == {2: False}
    assert rank.worker.pop_quarantined(2) is False  # every DMA it issued has ended
    stand_in.fail_dma = None
    load(rank, 3, [[9, 10], [], [], []], [0, 1])
    assert collect(rank, [3]) == {3: True}  # the worker went on


def test_a_failed_store_is_reported_failed(ranks, stand_in):
    rank = ranks[0]
    write_blocks(rank, [5])
    stand_in.fail_dma = 0
    store(rank, 1, [[5], [], [], []], [0])
    assert collect(rank, [1]) == {1: False}


def test_a_load_whose_end_cannot_be_observed_is_quarantined(ranks, stand_in):
    rank = ranks[0]
    write_blocks(rank, [5])
    store(rank, 1, [[5], [], [], []], [0])
    collect(rank, [1])
    stand_in.unobservable = True
    load(rank, 2, [[9], [], [], []], [0])
    assert collect(rank, [2]) == {2: False}
    assert rank.worker.pop_quarantined(2) is True


def test_a_store_whose_end_cannot_be_observed_stops_the_worker(ranks, stand_in):
    rank = ranks[0]
    write_blocks(rank, [5])
    stand_in.unobservable = True
    store(rank, 1, [[5], [], [], []], [0])
    deadline = time.monotonic() + 3
    with pytest.raises(RuntimeError, match="cannot be observed"):
        while time.monotonic() < deadline:
            rank.worker.get_finished()
            time.sleep(0.005)


def test_a_load_that_misses_its_deadline_before_submit_is_failed_without_quarantine(ranks, stand_in):
    rank = ranks[0]
    rank.worker._job_timeout_s[False] = 0.1
    gate = rank.worker._gate
    gate.note_graph_submit()
    gate.note_created()  # never read back: the gate stays closed
    load(rank, 2, [[9], [], [], []], [0])
    assert collect(rank, [2]) == {2: False}
    assert stand_in.submits == []
    assert rank.worker.pop_quarantined(2) is False  # no DMA was issued


# -- debug checks -------------------------------------------------------------------------------------


def test_verify_checks_landed_jobs_and_reports_them_after_the_check(geometry, stand_in, caplog):
    ranks = async_ranks(geometry, count=1, extra={"verify": True, "verify_host_hash": True})
    try:
        rank = ranks[0]
        write_blocks(rank, [5, 6, 7])
        store(rank, 1, [[5, 6, 7], [], [], []], [2, 0, 1])
        time.sleep(0.1)
        assert rank.worker.get_finished() == []  # held for the check
        rank.worker.verify_landed()
        assert {r.job_id: r.success for r in rank.worker.get_finished()} == {1: True}
        assert rank.worker.verify_counts["store_blocks"] == 3 and rank.worker.verify_counts["store_differ"] == 0
    finally:
        shutdown(ranks)


def test_verify_catches_a_dma_that_lands_wrong_bytes(geometry, stand_in, caplog, monkeypatch):
    from vllm_neuron.vllm.kv_connector import cpu_transfer_ops

    ranks = async_ranks(geometry, count=1, extra={"verify": True})
    try:
        rank = ranks[0]
        write_blocks(rank, [5, 6])
        original = cpu_transfer_ops._advance

        def corrupting(transfer, budget):
            original(transfer, budget)
            for dma in transfer.dmas[: transfer.done]:
                if transfer.to_host:
                    dma.host[dma.host_row].view(torch.uint8).bitwise_xor_(1)
            return None

        monkeypatch.setattr(cpu_transfer_ops, "_advance", corrupting)
        store(rank, 1, [[5, 6], [], [], []], [0, 1])
        time.sleep(0.2)
        rank.worker.verify_landed()
        assert rank.worker.verify_counts["store_differ"] > 0
        assert "offload verify mismatch" in caplog.text
    finally:
        shutdown(ranks)

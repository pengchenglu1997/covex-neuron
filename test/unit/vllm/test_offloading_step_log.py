# SPDX-License-Identifier: Apache-2.0
"""The info-level copy log of the offloading connector: calls, bytes, ms and decode stall per step.

The device bandwidth probe (design doc, "Device checklist" step 3) reads the cost of a
host-to-device and a device-to-host copy from these lines, so the numbers in them must
add up: the worker counts what its copies moved, the connector worker writes one line
per step with copies, the scheduler side stamps the step's row counts on the metadata,
and a stalled step is told apart from a step without decode rows.

    pytest test/unit/vllm/test_offloading_step_log.py
"""

import logging
import re

import pytest
from offloading_dcp_utils import (  # noqa: F401  (no_device_sync is an autouse fixture)
    Geometry,
    SchedulerRig,
    make_kv_cache_config,
    make_ranks,
    no_device_sync,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, GPULoadStoreSpec

LOGGER = "vllm_neuron.vllm.kv_connector.neuron_offloading_connector"


@pytest.fixture(params=[False, True], ids=["bf16", "fp8-carrier"])
def geometry(request):
    return Geometry(fp8=request.param)


def gpu_spec(groups):
    return GPULoadStoreSpec(
        [block for group in groups for block in group],
        group_sizes=[len(group) for group in groups],
        block_indices=[0] * len(groups),
    )


def fields(line: str, direction: str) -> dict[str, float]:
    """``key=value`` pairs after ``load:`` or ``store:`` up to the next direction word."""
    body = line.split(f"{direction}: ", 1)[1]
    body = re.split(r" (?:load|store): |drain_ms", body)[0]
    return {k: float(v) for k, v in re.findall(r"(\w+)=([-\d.]+)", body)}


def step_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("kv-offload step=")]


def make_rank(geometry):
    config = make_kv_cache_config(geometry, 64)
    (rank,) = make_ranks(geometry, config, count=1)
    # As the runner does: there is no in-flight async output to read back here.
    rank.connector.set_async_output_drain(lambda: None)
    return rank


def expected(rank, group_blocks):
    """(calls, bytes) of copying ``group_blocks`` ({group: [device ids]}) when each group is one contiguous run."""
    calls = num_bytes = 0
    for group, blocks in group_blocks.items():
        refs = rank.worker._refs_per_group[group]
        calls += len(refs)
        num_bytes += len(blocks) * sum(ref.page_size_bytes for ref in refs)
    return calls, num_bytes


def test_worker_counts_what_its_copies_moved(geometry):
    rank = make_rank(geometry)
    worker = rank.worker
    groups = [[10, 11, 12, 13], [20, 21], [], []]
    for block in (10, 11, 12, 13, 20, 21):
        rank.write_block(block, 0, geometry.sliding_block)
    worker.submit_store(1, gpu_spec(groups), BlockIDsLoadStoreSpec([0, 1, 2, 3, 4, 5]))
    worker.submit_load(2, BlockIDsLoadStoreSpec([0, 1, 2, 3, 4, 5]), gpu_spec(groups))
    load, store = worker.xfer_stats.take()
    calls, num_bytes = expected(rank, {0: groups[0], 1: groups[1]})
    for direction in (load, store):
        assert direction.jobs == 1
        assert direction.blocks == 6
        assert direction.calls == calls
        assert direction.num_bytes == num_bytes
        assert direction.seconds > 0
    # Taking resets the counters.
    load, store = worker.xfer_stats.take()
    assert load.jobs == store.jobs == 0 and load.num_bytes == store.num_bytes == 0


def test_scattered_blocks_cost_one_call_per_run_and_region(geometry):
    rank = make_rank(geometry)
    groups = [[3, 9, 10, 30], [], [], []]  # runs: 3 | 9-10 | 30
    rank.worker.submit_store(1, gpu_spec(groups), BlockIDsLoadStoreSpec([0, 1, 2, 3]))
    _, store = rank.worker.xfer_stats.take()
    regions = len(rank.worker._refs_per_group[0])
    assert store.calls == 3 * regions
    assert store.blocks == 4


def run_step(rank, store_blocks, *, decode_rows, num_rows=2):
    metadata = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={
            7: TransferJob(
                req_id="r",
                src_spec=gpu_spec([store_blocks, [], [], []]),
                dst_spec=BlockIDsLoadStoreSpec(list(range(len(store_blocks)))),
            )
        },
    )
    metadata.num_rows = num_rows
    metadata.decode_rows = decode_rows
    connector = rank.connector.connector_worker
    connector.prepare_store_kv(metadata)
    # The deferred store runs at the start of the next step.
    connector.handle_preemptions(metadata)
    connector.start_kv_transfers(metadata)
    return metadata


def test_step_line_has_calls_bytes_ms_and_stall(geometry, caplog):
    rank = make_rank(geometry)
    caplog.set_level(logging.INFO, logger=LOGGER)
    run_step(rank, [4, 5, 6], decode_rows=2)
    (line,) = step_lines(caplog)
    store = fields(line, "store")
    load = fields(line, "load")
    calls, num_bytes = expected(rank, {0: [4, 5, 6]})
    assert store["jobs"] == 1 and store["blocks"] == 3 and store["calls"] == calls
    assert store["MiB"] == pytest.approx(num_bytes / (1 << 20), abs=0.005)
    assert store["ms"] >= 0 and store["MiB_s"] >= 0 and store["ms_block"] >= 0
    assert load["jobs"] == 0 and load["MiB"] == 0
    assert "rows=2 decode_rows=2" in line
    stall = float(re.search(r"decode_stall_ms=([\d.]+)", line).group(1))
    hook = float(re.search(r"hook_ms=([\d.]+)", line).group(1))
    assert stall == hook > 0  # the copies ran inside the hooks, in a step with decode rows


def test_a_step_without_decode_rows_reports_no_decode_stall(geometry, caplog):
    rank = make_rank(geometry)
    caplog.set_level(logging.INFO, logger=LOGGER)
    run_step(rank, [4, 5], decode_rows=0, num_rows=1)
    (line,) = step_lines(caplog)
    assert "decode_stall_ms=0.0" in line
    assert float(re.search(r"hook_ms=([\d.]+)", line).group(1)) > 0


def test_metadata_without_row_counts_is_logged_with_question_marks(geometry, caplog):
    rank = make_rank(geometry)
    caplog.set_level(logging.INFO, logger=LOGGER)
    metadata = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={
            1: TransferJob(
                "r", gpu_spec([[2], [], [], []]), BlockIDsLoadStoreSpec([0])
            )
        },
    )
    connector = rank.connector.connector_worker
    connector.prepare_store_kv(metadata)
    connector.start_kv_transfers(metadata)
    (line,) = step_lines(caplog)
    assert "rows=? decode_rows=?" in line and "decode_stall_ms=0.0" in line


def test_steps_without_copies_log_nothing(geometry, caplog):
    rank = make_rank(geometry)
    caplog.set_level(logging.INFO, logger=LOGGER)
    metadata = OffloadingConnectorMetadata(load_jobs={}, store_jobs={})
    metadata.num_rows, metadata.decode_rows = 3, 3
    connector = rank.connector.connector_worker
    connector.handle_preemptions(metadata)
    connector.start_kv_transfers(metadata)
    assert step_lines(caplog) == []
    assert connector._step_no == 1


def test_totals_line_comes_once_a_minute_and_only_with_copies(geometry, caplog):
    from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
        _StepTotals,
        _XferDirection,
    )

    caplog.set_level(logging.INFO, logger=LOGGER)
    now = [0.0]
    totals = _StepTotals(clock=lambda: now[0])
    idle, busy = _XferDirection(), _XferDirection()
    busy.jobs, busy.blocks, busy.calls, busy.num_bytes, busy.seconds = 2, 8, 64, 8 << 20, 0.5
    totals.add(idle, idle, 0.001, 0.0)
    totals.maybe_log(1)
    now[0] = 61.0
    totals.maybe_log(2)
    assert not [r for r in caplog.records if "totals" in r.getMessage()]  # no copies yet
    totals.add(idle, busy, 0.5, 0.5)
    totals.maybe_log(3)
    lines = [r.getMessage() for r in caplog.records if "kv-offload totals" in r.getMessage()]
    assert len(lines) == 1
    assert "after 3 steps (1 with copies)" in lines[0]
    store = fields(lines[0], "store")
    assert store["MiB"] == 8.0 and store["MiB_s"] == 16.0 and store["ms_block"] == pytest.approx(62.5)
    now[0] = 90.0
    totals.maybe_log(4)
    assert len([r for r in caplog.records if "kv-offload totals" in r.getMessage()]) == 1


def test_scheduler_side_stamps_the_rows_of_each_step(geometry):
    rig = SchedulerRig(geometry)
    seen = []
    original = rig.connector.build_connector_meta

    def recording(scheduler_output):
        meta = original(scheduler_output)
        seen.append((meta.num_rows, meta.decode_rows))
        return meta

    rig.connector.build_connector_meta = recording
    rig.serve(list(range(5000, 5100)), max_tokens=4)
    assert seen[0] == (1, 0)  # the prompt: one prefill row
    assert any(rows == (1, 1) for rows in seen[1:])  # decode steps
    first = rig.new_request(list(range(6000, 6100)), max_tokens=3)
    rig.step()  # prefill of `first`
    second = rig.new_request(list(range(7000, 7100)), max_tokens=3)
    rig.run()
    assert (2, 1) in seen, seen  # one decode row next to one prefill row
    del first, second

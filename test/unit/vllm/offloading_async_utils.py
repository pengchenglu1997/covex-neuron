# SPDX-License-Identifier: Apache-2.0
"""Helpers for the async and batched copy tests (``test_offloading_async_*.py``).

They run ``NeuronCPUOffloadingWorker`` in its ``async`` mode against the CPU stand-in
of the library's transfer ops (``cpu_transfer_ops``). Each test gets a fresh readback
gate and fresh stand-in controls, so a test can hold the DMAs, slow them, fail them
or keep the gate closed, and see what the worker does.
"""

from __future__ import annotations

import time

import pytest
import torch
from offloading_dcp_utils import (  # noqa: F401
    Geometry,
    make_kv_cache_config,
    make_ranks,
    no_device_sync,
)
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, GPULoadStoreSpec

ASYNC_EXTRA = {
    "xfer_mode": "async",
    "async_staging_bytes": 64 << 10,
    "async_flush_timeout_s": 2.0,
    "async_load_timeout_s": 5.0,
    "async_store_timeout_s": 5.0,
}


@pytest.fixture
def stand_in():
    """The registered CPU transfer ops with default controls, and a fresh readback gate."""
    from vllm_neuron.vllm.kv_connector import cpu_transfer_ops, neuron_offloading_connector

    assert cpu_transfer_ops.register()
    cpu_transfer_ops.CONTROL.reset()
    gate = neuron_offloading_connector._ReadbackGate()
    original = neuron_offloading_connector.READBACK_GATE
    neuron_offloading_connector.READBACK_GATE = gate
    yield cpu_transfer_ops.CONTROL
    cpu_transfer_ops.CONTROL.hold.clear()
    cpu_transfer_ops.CONTROL.reset()
    neuron_offloading_connector.READBACK_GATE = original


def async_ranks(geometry, num_blocks: int = 256, *, count: int | None = None, extra=None):
    """Workers in async mode, one fake device each (``count`` defaults to the DCP size)."""
    config = make_kv_cache_config(geometry, num_blocks)
    ranks = make_ranks(geometry, config, count=count, extra={**ASYNC_EXTRA, **(extra or {})}, backend="mp")
    for rank in ranks:
        assert rank.worker.xfer_mode == "async"
    return ranks


def shutdown(ranks) -> None:
    for rank in ranks:
        rank.worker.shutdown()


def gpu_spec(groups: list[list[int]]) -> GPULoadStoreSpec:
    return GPULoadStoreSpec(
        [block for group in groups for block in group],
        group_sizes=[len(group) for group in groups],
        block_indices=[0] * len(groups),
    )


def store(rank, job: int, groups, host_ids) -> None:
    assert rank.worker.submit_store(job, gpu_spec(groups), BlockIDsLoadStoreSpec(list(host_ids)))


def load(rank, job: int, groups, host_ids) -> None:
    assert rank.worker.submit_load(job, BlockIDsLoadStoreSpec(list(host_ids)), gpu_spec(groups))


def collect(rank, job_ids, timeout: float = 5.0) -> dict:
    """Poll ``get_finished`` until every job in ``job_ids`` was reported; job id -> success."""
    wanted = set(job_ids)
    got: dict[int, bool] = {}
    deadline = time.monotonic() + timeout
    while wanted - set(got):
        for result in rank.worker.get_finished():
            got[result.job_id] = result.success
        if time.monotonic() > deadline:
            raise AssertionError(f"jobs {sorted(wanted - set(got))} not finished in {timeout} s; got {got}")
        time.sleep(0.001)
    return got


def finished_now(rank) -> dict:
    return {result.job_id: result.success for result in rank.worker.get_finished()}


def write_blocks(rank, blocks, base: int = 0) -> None:
    """Distinct, token-determined bytes in each of ``blocks`` (group-independent)."""
    for logical, block in enumerate(blocks):
        rank.write_global_block(block, base + logical)


def snapshot(rank, blocks) -> dict[int, torch.Tensor]:
    return {block: rank.page(block).clone() for block in blocks}


@pytest.fixture(autouse=True)
def test_deadline():
    """Fail a test that hangs (a worker thread that never finishes) instead of waiting for it."""
    import signal

    def expired(signum, frame):
        raise TimeoutError("the test did not finish in 60 s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 60)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)

# SPDX-License-Identifier: Apache-2.0
"""The offloading worker's info-level transfer totals: calls, bytes, copy time, stall, per-block and per-MiB cost.

    pytest test/unit/vllm/test_offloading_transfer_stats.py
"""

import logging

import pytest
from offloading_dcp_utils import (  # noqa: F401  (no_device_sync is an autouse fixture)
    Geometry,
    make_kv_cache_config,
    make_ranks,
    no_device_sync,
)
from test_offloading_dcp_worker import NUM_BLOCKS, load, store  # noqa: F401
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec  # noqa: F401

from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as connector


def test_note_adds_per_direction_and_the_line_has_the_costs():
    s = connector._TransferStats(interval_s=1e9)
    s.note(True, blocks=4, calls=8, num_bytes=4 << 20, seconds=0.002)
    s.note(True, blocks=2, calls=4, num_bytes=2 << 20, seconds=0.004)
    s.note(False, blocks=3, calls=6, num_bytes=3 << 20, seconds=0.003, stall_s=0.001)
    st, ld = s.total["store"], s.total["load"]
    assert (st["jobs"], st["blocks"], st["calls"], st["bytes"]) == (2, 6, 12, 6 << 20)
    assert st["seconds"] == pytest.approx(0.006) and st["max_job_s"] == pytest.approx(0.004)
    assert (ld["jobs"], ld["stall_seconds"]) == (1, pytest.approx(0.001))
    line = connector._TransferStats.line("store", st)
    assert "jobs=2 blocks=6 calls=12 6.0 MiB" in line and "us/block" in line and "ms/MiB" in line
    assert "1.00 ms/MiB" in line and "1000.0 us/block" in line  # 6 ms over 6 MiB and 6 blocks


def test_a_direction_without_jobs_logs_nothing(caplog):
    s = connector._TransferStats(interval_s=0.0)
    s.note(True, 1, 1, 1 << 20, 0.001)
    with caplog.at_level(logging.INFO):
        s.maybe_log("neuron:0", force=True)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "store:" in text and "load:" not in text


def test_the_interval_log_covers_only_the_window_and_the_final_line_the_totals(caplog):
    s = connector._TransferStats(interval_s=0.0)
    s.note(True, 2, 2, 2 << 20, 0.002)
    s.maybe_log("d")
    s.note(True, 3, 3, 3 << 20, 0.003)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        s.maybe_log("d")
        s.maybe_log("d", force=True, final=True)
    msgs = [r.getMessage() for r in caplog.records]
    assert "last interval" in msgs[0] and "jobs=1 blocks=3" in msgs[0]
    assert "totals" in msgs[1] and "jobs=2 blocks=5" in msgs[1]


def test_a_real_store_and_load_are_counted_by_the_worker(caplog):
    geometry = Geometry(fp8=False)
    ranks = make_ranks(geometry, make_kv_cache_config(geometry, NUM_BLOCKS), count=1)
    rank = ranks[0]
    groups = [[10, 11], [], [], []]
    store(rank, 1, groups, [0, 1])
    rank.worker.get_finished()
    load(rank, 2, groups, [0, 1])
    rank.worker.get_finished()
    st, ld = rank.worker.stats.total["store"], rank.worker.stats.total["load"]
    assert st["jobs"] == 1 and st["blocks"] == 2 and st["bytes"] > 0 and st["calls"] >= 1
    assert ld["jobs"] == 1 and ld["blocks"] == 2 and ld["bytes"] == st["bytes"]
    assert ld["stall_seconds"] >= 0.0 and st["stall_seconds"] == 0.0  # only a load waits for the KV writers
    with caplog.at_level(logging.INFO):
        rank.worker.shutdown()
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "CPU offload totals" in text and "store: jobs=1" in text and "load: jobs=1" in text

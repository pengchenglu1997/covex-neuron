# SPDX-License-Identifier: Apache-2.0
"""CPU test for the two diagnostic logs on together.

``VLLM_NEURON_EVICTION_LOG`` and ``VLLM_NEURON_STEP_TRACE`` both set: each file gets its
records, and the schedule is the same as with both off (sync and async scheduling).

Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import json

import pytest

pytest.importorskip("vllm")

from test_scheduler_eviction_log import trace_of  # same folder (rootdir import)
from test_scheduler_ttft_guard import (  # noqa: F401  (model_dir is a fixture)
    LENGTHS,
    make_scheduler,
    model_dir,
)

EVICTION = "VLLM_NEURON_EVICTION_LOG"
STEP = "VLLM_NEURON_STEP_TRACE"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_both_logs_on_give_the_same_schedule_as_both_off(
    model_dir, tmp_path, monkeypatch, async_scheduling
):
    options = dict(
        num_blocks=400,
        async_scheduling=async_scheduling,
        waiting_order="uncached_first",
        waiting_order_age_s=3,
        prefix_refresh_s=0.5,
    )
    monkeypatch.delenv(EVICTION, raising=False)
    monkeypatch.delenv(STEP, raising=False)
    off_sched = make_scheduler(model_dir, **options)
    assert off_sched._eviction_log is None and off_sched._step_trace is None
    off = trace_of(off_sched, async_scheduling)

    evict_path = tmp_path / "evict.jsonl"
    step_path = tmp_path / "step.jsonl"
    monkeypatch.setenv(EVICTION, str(evict_path))
    monkeypatch.setenv(STEP, str(step_path))
    on_sched = make_scheduler(model_dir, **options)
    assert on_sched._eviction_log is not None
    assert on_sched._step_trace is not None
    on = trace_of(on_sched, async_scheduling)

    assert on == off
    assert len(off) > 20

    evict_lines = read(evict_path)
    assert [x for x in evict_lines if x["type"] == "evict"], "the workload must force evictions"
    assert len([x for x in evict_lines if x["type"] == "admit"]) == len(LENGTHS)

    step_lines = read(step_path)
    assert step_lines
    assert [r["step"] for r in step_lines] == list(range(len(step_lines)))
    assert {r["kind"] for r in step_lines} <= {"prefill", "decode", "mixed"}

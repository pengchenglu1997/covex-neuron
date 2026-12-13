# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the per-step trace (``VLLM_NEURON_STEP_TRACE``).

Checked: the trace is off by default (no file, no environment read while stepping, the scheduler
outputs of a run are the same with it on or off); a fake runner with known sleeps gives
``gap_ms`` and ``run_ms`` that match the injected idle and run times (at least 90% within 1 ms,
median error under 0.2 ms); ``prev_empty`` marks a gap that began with no request in the engine,
and the reader leaves such gaps out by default; the record
fields (kind, rows, tokens, order_waiting_ms) mean what step_trace.py says; a failing trace turns
itself off and the run goes on; the reader script's percentiles.

Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import gc
import importlib.util
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from vllm.v1.outputs import ModelRunnerOutput

from test_scheduler_prefill_decode_interleave import (  # same folder (rootdir import)
    run_async_until_idle,
    run_until_idle,
    step,
)
from test_scheduler_ttft_guard import (  # same folder (rootdir import)
    make_request,
    make_scheduler,
    model_dir,  # noqa: F401  (fixture)
    tokens,
)
from vllm_neuron import envs
from vllm_neuron.vllm.core import step_trace as step_trace_module
from vllm_neuron.vllm.core.step_trace import StepTrace, step_kind


def read(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def workload(s):
    """A mixed workload: long prompts chunked into prefill steps, short ones decoding."""
    for i, (n, out) in enumerate([(40, 12), (700, 5), (1500, 9), (90, 20), (300, 6)]):
        s.add_request(make_request(f"r{i}", tokens(i + 1, n), out))


def traced(model_dir, tmp_path, monkeypatch, **options):
    path = tmp_path / "trace.jsonl"
    monkeypatch.setenv("VLLM_NEURON_STEP_TRACE", str(path))
    s = make_scheduler(model_dir, **options)
    assert s._step_trace is not None
    return s, path


def test_off_by_default_no_file_no_env_read_while_stepping(
    model_dir, tmp_path, monkeypatch
):
    monkeypatch.delenv("VLLM_NEURON_STEP_TRACE", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    s = make_scheduler(model_dir)
    assert s._step_trace is None
    reads = []
    real_getenv = os.getenv
    monkeypatch.setattr(
        os, "getenv", lambda key, *a: (reads.append(key), real_getenv(key, *a))[1]
    )
    workload(s)
    run_until_idle(s)
    assert "VLLM_NEURON_STEP_TRACE" not in reads
    assert list(work.iterdir()) == []


def test_empty_value_is_off(model_dir, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_STEP_TRACE", "")
    assert envs.VLLM_NEURON_STEP_TRACE is None
    assert make_scheduler(model_dir)._step_trace is None


def run_and_dump(s, async_mode=False):
    """Run the workload; return the repr of every scheduler output, in order."""
    dumps = []
    real = s.schedule

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        dumps.append(repr(out))
        return out

    s.schedule = spy
    workload(s)
    (run_async_until_idle if async_mode else run_until_idle)(s)
    return dumps


@pytest.mark.parametrize("async_mode", [False, True])
def test_scheduler_outputs_are_the_same_on_or_off(
    model_dir, tmp_path, monkeypatch, async_mode
):
    monkeypatch.delenv("VLLM_NEURON_STEP_TRACE", raising=False)
    off = run_and_dump(make_scheduler(model_dir, async_scheduling=async_mode), async_mode)
    s, path = traced(model_dir, tmp_path, monkeypatch, async_scheduling=async_mode)
    on = run_and_dump(s, async_mode)
    assert on == off
    assert len(off) > 20
    # Every step that scheduled tokens has one record.
    assert len(read(path)) == sum(1 for d in off if "total_num_scheduled_tokens=0" not in d)


def test_records_kind_rows_tokens(model_dir, tmp_path, monkeypatch):
    s, path = traced(model_dir, tmp_path, monkeypatch)
    sizes = []
    real = s.schedule

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        if out.total_num_scheduled_tokens:
            sizes.append((len(out.num_scheduled_tokens), out.total_num_scheduled_tokens))
        return out

    s.schedule = spy
    workload(s)
    run_until_idle(s)
    records = read(path)
    assert [(r["rows"], r["tokens"]) for r in records] == sizes
    assert {r["kind"] for r in records} == {"prefill", "decode"}
    for r in records:
        # Neuron batches are prefill-only or decode-only: a decode row is one token.
        if r["kind"] == "decode":
            assert r["tokens"] == r["rows"]
        else:
            assert r["tokens"] > r["rows"] or r["rows"] == 1
        assert r["sched_ms"] > 0 and r["run_ms"] >= 0 and r["update_ms"] >= 0
        assert 0 <= r["order_waiting_ms"] <= r["sched_ms"]
    assert [r["step"] for r in records] == list(range(len(records)))
    assert records[0]["gap_ms"] is None and records[0]["idle_ms"] is None
    assert all(r["gap_ms"] is not None for r in records[1:])
    assert records[0]["prev_empty"] is None
    assert all(isinstance(r["prev_empty"], bool) for r in records[1:])


def test_prev_empty_marks_a_gap_that_began_with_no_work(model_dir, tmp_path, monkeypatch):
    s, path = traced(model_dir, tmp_path, monkeypatch)
    s.add_request(make_request("a", tokens(1, 20), 3))
    run_until_idle(s)  # the engine ends with no request
    s.add_request(make_request("b", tokens(2, 20), 3))  # arrives after a pause
    run_until_idle(s)
    records = read(path)
    empties = [i for i, r in enumerate(records) if r["prev_empty"]]
    # Exactly one step began with an empty engine: the first step of request b.
    assert len(empties) == 1
    assert records[empties[0]]["kind"] == "prefill"
    assert not any(r["prev_empty"] for r in records[1 : empties[0]])
    assert not any(r["prev_empty"] for r in records[empties[0] + 1 :])


def test_step_kind_mixed():
    reqs = {
        "a": SimpleNamespace(),
        "b": SimpleNamespace(),
        "c": SimpleNamespace(),
    }
    sched = SimpleNamespace(requests=reqs, _prefill_end=lambda r: 10)
    out = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="a", num_computed_tokens=0)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["b", "c"], num_computed_tokens=[10, 12]),
    )
    assert step_kind(sched, out) == "mixed"
    out.scheduled_new_reqs = []
    assert step_kind(sched, out) == "decode"
    out.scheduled_cached_reqs.num_computed_tokens = [3, 12]
    assert step_kind(sched, out) == "mixed"
    out.scheduled_cached_reqs.num_computed_tokens = [3, 4]
    assert step_kind(sched, out) == "prefill"


def spin(seconds):
    """Wait exactly this long. time.sleep overshoots by a millisecond or more here, and that
    belongs to the machine, not to the trace."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def fake_step(s, run_s, idle_s):
    """schedule(), a fake device step that takes run_s, update_from_output(), then idle_s of host
    idle. Returns the time the idle really took, measured outside the trace."""
    out = s.schedule()
    spin(run_s)
    ids = list(out.num_scheduled_tokens)
    s.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={r: i for i, r in enumerate(ids)},
            sampled_token_ids=[[7] for _ in ids],
        ),
    )
    t0 = time.perf_counter()
    spin(idle_s)
    return (time.perf_counter() - t0) * 1e3


def test_gap_equals_injected_idle_within_1ms(model_dir, tmp_path, monkeypatch):
    s, path = traced(model_dir, tmp_path, monkeypatch)
    for i in range(4):
        s.add_request(make_request(f"d{i}", tokens(i + 1, 32), 400))
    # Bring them all to decode first (prefill steps), then time decode steps.
    for _ in range(12):
        step(s)
    steady = len(read(path))
    idles = [0.0, 0.0005, 0.002, 0.005, 0.010, 0.020, 0.035, 0.050] * 6
    runs = [0.001, 0.003, 0.010, 0.002, 0.020, 0.004, 0.006, 0.0] * 6
    gc.disable()  # a collection inside an idle is the process's pause, not the trace's error
    try:
        measured_idle = [fake_step(s, r, i) for r, i in zip(runs, idles)]
        step(s)  # one more schedule() closes the last gap
    finally:
        gc.enable()
    records = read(path)[steady:]
    assert len(records) == len(idles) + 1
    # records[k].gap_ms is the idle injected after step k-1 (record 0 has the idle of the
    # unmeasured step() before it, so it is skipped).
    errors = [records[k]["gap_ms"] - idles[k - 1] * 1e3 for k in range(1, len(records))]
    against_clock = [
        records[k]["gap_ms"] - measured_idle[k - 1] for k in range(1, len(records))
    ]
    # The gap never reads less than the idle (the spin ends at its deadline), and it is within
    # 1 ms of it. The machine can stall a thread for a few ms now and then (other processes on
    # the same CPUs), so a few outliers are allowed; the typical error is tens of microseconds.
    assert min(errors) > -0.05
    assert sum(abs(e) < 1.0 for e in errors) >= 0.9 * len(errors), sorted(errors)[-6:]
    assert sorted(abs(e) for e in errors)[len(errors) // 2] < 0.2
    assert sorted(abs(e) for e in against_clock)[len(errors) // 2] < 0.2
    run_errors = [records[k]["run_ms"] - runs[k] * 1e3 for k in range(len(runs))]
    assert min(run_errors) > -0.05
    assert sum(abs(e) < 1.0 for e in run_errors) >= 0.9 * len(run_errors)


def test_async_overlap_gives_negative_gap_and_idle(model_dir, tmp_path, monkeypatch):
    s, path = traced(model_dir, tmp_path, monkeypatch, async_scheduling=True)
    workload(s)
    run_async_until_idle(s, depth=2)
    records = read(path)
    # With two steps in flight, step i+1 is scheduled before step i's output is back.
    assert any(r["idle_ms"] is not None and r["idle_ms"] < 0 for r in records)
    assert any(r["gap_ms"] is not None and r["gap_ms"] < 0 for r in records)


def test_order_waiting_ms_counts_the_waiting_order_step(model_dir, tmp_path, monkeypatch):
    s, path = traced(model_dir, tmp_path, monkeypatch, waiting_order="uncached_first")
    real = s._order_waiting

    def slow():
        time.sleep(0.015)
        real()

    s._order_waiting = slow
    for i in range(3):
        s.add_request(make_request(f"w{i}", tokens(i + 1, 300), 2))
    step(s)
    first = read(path)[0]
    assert 15.0 <= first["order_waiting_ms"] <= first["sched_ms"]
    assert first["sched_ms"] < first["order_waiting_ms"] + 5.0


def test_fcfs_order_waiting_ms_is_small(model_dir, tmp_path, monkeypatch):
    s, path = traced(model_dir, tmp_path, monkeypatch)
    for i in range(3):
        s.add_request(make_request(f"w{i}", tokens(i + 1, 300), 2))
    step(s)
    assert read(path)[0]["order_waiting_ms"] < 1.0


def test_a_failing_trace_turns_off_and_the_run_goes_on(model_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_STEP_TRACE", raising=False)
    off = run_and_dump(make_scheduler(model_dir))
    s, path = traced(model_dir, tmp_path, monkeypatch)

    class Broken:
        def write(self, _):
            raise OSError("disk full")

        def close(self):
            pass

    s._step_trace._file = Broken()
    on = run_and_dump(s)
    assert on == off
    assert s._step_trace._dead


def test_unwritable_path_means_no_trace(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_STEP_TRACE", str(tmp_path / "no" / "such" / "dir" / "t.jsonl"))
    s = make_scheduler(model_dir)
    assert s._step_trace is None
    workload(s)
    run_until_idle(s)


def test_unfinished_steps_do_not_pile_up(tmp_path):
    trace = StepTrace(str(tmp_path / "t.jsonl"))
    for _ in range(step_trace_module._MAX_PENDING * 3):
        out = SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={"a": 1})
        trace.begin_schedule()
        trace.end_schedule(out, "decode", 0, 1)
    assert len(trace._pending) <= step_trace_module._MAX_PENDING


def load_report():
    path = Path(__file__).resolve().parents[3] / "benchmarks" / "agentx" / "step_trace_report.py"
    spec = importlib.util.spec_from_file_location("step_trace_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_percentiles_by_kind(tmp_path):
    report = load_report()
    rows = []
    for g in range(1, 11):
        rows.append({"kind": "decode", "gap_ms": float(g), "sched_ms": 1.0, "order_waiting_ms": 0.0,
                     "run_ms": 10.0, "update_ms": 0.5})
    rows.append({"kind": "prefill", "gap_ms": 4.0, "sched_ms": 3.0, "order_waiting_ms": 2.0,
                 "run_ms": 200.0, "update_ms": 0.5})
    rows.insert(0, {"kind": "decode", "gap_ms": None, "sched_ms": 1.0, "order_waiting_ms": 0.0,
                    "run_ms": 10.0, "update_ms": 0.5})
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n{torn")
    summary = report.summarise(report.load(str(path)))
    assert summary["decode"]["steps"] == 11
    assert summary["decode"]["gap_ms"]["n"] == 10
    assert summary["decode"]["gap_ms"]["p50"] == pytest.approx(5.5)
    assert summary["decode"]["gap_ms"]["p90"] == pytest.approx(9.1)
    assert summary["prefill"]["gap_ms"]["p50"] == 4.0
    assert summary["all"]["steps"] == 12
    assert summary["decode"]["gap_le_zero_share"] == 0.0


def test_report_leaves_out_gaps_that_began_with_no_work():
    report = load_report()
    rows = [
        {"kind": "decode", "gap_ms": 2.0, "prev_empty": False, "sched_ms": 1.0, "run_ms": 5.0},
        {"kind": "decode", "gap_ms": 4.0, "prev_empty": False, "sched_ms": 1.0, "run_ms": 5.0},
        {"kind": "prefill", "gap_ms": 30000.0, "prev_empty": True, "sched_ms": 2.0, "run_ms": 9.0},
    ]
    default = report.summarise(rows)
    assert default["all"]["gap_ms"]["n"] == 2
    assert default["all"]["gap_ms"]["p90"] == pytest.approx(3.8)
    assert default["all"]["gap_idle_excluded"] == 1
    assert "gap_ms" not in default["prefill"] and default["prefill"]["steps"] == 1
    assert default["prefill"]["sched_ms"]["p50"] == 2.0  # other fields keep every step
    included = report.summarise(rows, include_idle_gaps=True)
    assert included["all"]["gap_ms"]["n"] == 3
    assert included["all"]["gap_idle_excluded"] == 0
    assert included["prefill"]["gap_ms"]["p50"] == 30000.0


def test_close_closes_the_file_and_drops_in_flight_steps(tmp_path):
    trace = StepTrace(str(tmp_path / "t.jsonl"))
    out = SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={"a": 1})
    trace.begin_schedule()
    trace.end_schedule(out, "decode", 0, 1)
    assert trace._pending
    trace.close()
    assert trace._file.closed
    assert trace._dead
    assert not trace._pending
    # Later calls do nothing and raise nothing, also when called twice.
    trace.begin_schedule()
    trace.end_schedule(out, "decode", 0, 1)
    assert trace.begin_update(out) is None
    trace.end_update(out, 0.0)
    trace.close()
    assert not trace._pending
    assert (tmp_path / "t.jsonl").read_text() == ""

# SPDX-License-Identifier: Apache-2.0
"""The worker-side host trace (VLLM_NEURON_HOST_TRACE): off by default, and a pure observer when on."""

import json
import os
import types

from vllm_neuron.vllm.worker import host_step_trace


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance_ms(self, ms):
        self.t += ms / 1e3


class _Runner:
    """The methods the trace wraps, each spending a fixed fake time."""

    def __init__(self, clock, sync=False):
        self.clock = clock
        self.sync = sync

    def _materialize_pending_async_output(self, why):
        self.clock.advance_ms(3)

    def _update_states(self, out):
        self.clock.advance_ms(5)

    def _prepare_model_input(self, out):
        self.clock.advance_ms(7)
        return "inputs"

    def _execute_model_forward(self, inputs):
        self.clock.advance_ms(11)
        return "logits"

    def execute_model(self, out):
        if out.total_num_scheduled_tokens == 0:
            return "empty"
        self._materialize_pending_async_output("composition")
        self._update_states(out)
        self._prepare_model_input(out)
        self.clock.advance_ms(2)  # the rest of execute_model
        self._execute_model_forward("inputs")
        return "done" if self.sync else None

    def sample_tokens(self, grammar_output):
        self.clock.advance_ms(4)
        return "sampled"


def _output(tokens_by_req):
    return types.SimpleNamespace(
        num_scheduled_tokens=tokens_by_req,
        total_num_scheduled_tokens=sum(tokens_by_req.values()),
        scheduled_spec_decode_tokens={},
    )


def _lines(prefix):
    with open(f"{prefix}.{os.getpid()}.jsonl") as f:
        return [json.loads(line) for line in f]


def test_off_without_the_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_NEURON_HOST_TRACE", raising=False)
    runner = _Runner(_Clock())
    before = dict(vars(runner))
    assert host_step_trace.install(runner) is None
    assert vars(runner) == before  # nothing wrapped, no file
    monkeypatch.setenv("VLLM_NEURON_HOST_TRACE", "")
    assert host_step_trace.install(runner) is None
    assert list(tmp_path.iterdir()) == []


def test_one_line_per_step_with_its_parts(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_NEURON_HOST_TRACE", raising=False)
    clock = _Clock()
    runner = _Runner(clock)
    prefix = str(tmp_path / "ht")
    trace = host_step_trace.install(runner, prefix, clock)
    assert trace is not None
    results = []
    for tokens in ({"a": 2048}, {"a": 1, "b": 1}):
        results.append(runner.execute_model(_output(tokens)))
        results.append(runner.sample_tokens(None))
        clock.advance_ms(9)  # the engine builds the next step
    assert results == [None, "sampled", None, "sampled"]  # the runner's own results pass through
    first, second = _lines(prefix)
    assert (first["step"], first["kind"], first["rows"], first["tokens"]) == (0, "prefill", 1, 2048)
    assert (second["step"], second["kind"], second["rows"], second["tokens"]) == (1, "decode", 2, 2)
    assert first["gap_ms"] is None
    assert second["gap_ms"] == 9.0
    for line in (first, second):
        assert line["materialize_ms"] == 3.0
        assert line["update_ms"] == 5.0
        assert line["prepare_ms"] == 7.0
        assert line["forward_ms"] == 11.0
        assert line["other_ms"] == 2.0
        assert line["sample_ms"] == 4.0
        assert line["total_ms"] == 32.0  # 3 + 5 + 7 + 2 + 11 + 4


def test_synchronous_step_ends_inside_execute_model(monkeypatch, tmp_path):
    clock = _Clock()
    runner = _Runner(clock, sync=True)
    prefix = str(tmp_path / "ht")
    host_step_trace.install(runner, prefix, clock)
    assert runner.execute_model(_output({"a": 1})) == "done"
    (line,) = _lines(prefix)
    assert line["total_ms"] == 28.0


def test_a_step_that_schedules_nothing_has_no_line(monkeypatch, tmp_path):
    clock = _Clock()
    runner = _Runner(clock)
    prefix = str(tmp_path / "ht")
    host_step_trace.install(runner, prefix, clock)
    assert runner.execute_model(_output({})) == "empty"
    assert _lines(prefix) == []


def test_the_trace_does_not_wait_for_the_device(monkeypatch, tmp_path):
    """The trace reads clocks only: no device synchronization."""
    import torch

    calls = []
    monkeypatch.setattr(torch, "neuron", types.SimpleNamespace(synchronize=lambda: calls.append(1)), raising=False)
    clock = _Clock()
    runner = _Runner(clock)
    host_step_trace.install(runner, str(tmp_path / "ht"), clock)
    runner.execute_model(_output({"a": 4}))
    runner.sample_tokens(None)
    assert calls == []

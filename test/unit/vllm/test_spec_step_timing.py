# SPDX-License-Identifier: Apache-2.0
"""The per-step time split (VLLM_NEURON_SPEC_STEP_TIMING): off by default, and a pure observer when on."""

import json
import types

import pytest

from vllm_neuron.vllm.spec_decode import step_timing


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance_ms(self, ms):
        self.t += ms / 1e3


class _Runner:
    """The step methods of the real runner, each spending a fixed fake time."""

    def __init__(self, clock):
        self.clock = clock
        self.calls = []

    def _execute_model_forward(self, x):
        self.clock.advance_ms(30)
        self.calls.append("forward")
        return x + 1

    def _sample(self, x):
        self.clock.advance_ms(2)
        return x * 2

    def _propose_draft_token_ids(self, x):
        self.clock.advance_ms(10)
        with step_timing.span("ring_clear"):
            self.clock.advance_ms(3)
        return x

    def execute_model(self, scheduler_output):
        self.clock.advance_ms(1)  # host work before the forward
        self.out = self._sample(self._execute_model_forward(1))
        return None

    def sample_tokens(self, grammar_output):
        self._propose_draft_token_ids(self.out)
        self.clock.advance_ms(4)  # host work after
        return "output"


@pytest.fixture(autouse=True)
def _reset_active():
    yield
    step_timing._ACTIVE = None


def _install(tmp_path, clock, monkeypatch):
    runner = _Runner(clock)
    # The clock and the sync are injected, so the timer reads fake time.
    real = step_timing.StepTimer
    monkeypatch.setattr(
        step_timing, "StepTimer", lambda path: real(path, clock=clock, sync=lambda: None)
    )
    timer = step_timing.install(runner, path=str(tmp_path / "steps"))
    return runner, timer


def test_timing_is_off_unless_a_path_is_given(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_SPEC_STEP_TIMING", raising=False)
    runner = _Runner(_Clock())
    before = {k: getattr(runner, k) for k in ("execute_model", "sample_tokens", "_sample")}
    assert step_timing.install(runner) is None
    assert all(getattr(runner, k) == v for k, v in before.items())
    assert step_timing._ACTIVE is None
    with step_timing.span("ring_clear"):  # a no-op without a timer
        pass


def test_the_parts_add_up_to_the_step_and_the_gap_is_between_steps(tmp_path, monkeypatch):
    clock = _Clock()
    runner, timer = _install(tmp_path, clock, monkeypatch)
    for _ in range(2):
        clock.advance_ms(7)  # the scheduler, between steps
        runner.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={"r": [1, 2]}))
        assert runner.sample_tokens(None) == "output"
    rows = [json.loads(line) for line in open(timer.path)]
    assert len(rows) == 2
    r = rows[1]
    assert r["kind"] == "verify"
    assert r["verify_ms"] == pytest.approx(30)
    assert r["sample_ms"] == pytest.approx(2)
    assert r["draft_ms"] == pytest.approx(13)
    assert r["ring_clear_ms"] == pytest.approx(3)
    assert r["host_ms"] == pytest.approx(1 + 4)
    assert r["total_ms"] == pytest.approx(30 + 2 + 13 + 1 + 4)
    assert r["total_ms"] == pytest.approx(r["verify_ms"] + r["sample_ms"] + r["draft_ms"] + r["host_ms"])
    assert r["gap_ms"] == pytest.approx(7)
    assert rows[0]["gap_ms"] == 0.0  # no previous step


def test_a_step_without_drafts_is_not_a_verify_step(tmp_path, monkeypatch):
    clock = _Clock()
    runner, timer = _install(tmp_path, clock, monkeypatch)
    runner.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))
    runner.sample_tokens(None)
    assert json.loads(open(timer.path).read())["kind"] == "other"


def test_the_wrapped_runner_returns_what_the_plain_one_returns(tmp_path, monkeypatch):
    plain = _Runner(_Clock())
    plain.execute_model(None)
    want = (plain.out, plain.sample_tokens(None), plain.calls)
    clock = _Clock()
    runner, _ = _install(tmp_path, clock, monkeypatch)
    runner.execute_model(None)
    assert (runner.out, runner.sample_tokens(None), runner.calls) == want


def test_a_synchronous_runner_that_finishes_inside_execute_model_writes_one_line(tmp_path, monkeypatch):
    class _SyncRunner(_Runner):
        def execute_model(self, scheduler_output):
            self.out = self._sample(self._execute_model_forward(1))
            return self.sample_tokens(None)

    clock = _Clock()
    runner = _SyncRunner(clock)
    real = step_timing.StepTimer
    monkeypatch.setattr(step_timing, "StepTimer", lambda path: real(path, clock=clock, sync=lambda: None))
    timer = step_timing.install(runner, path=str(tmp_path / "sync"))
    assert runner.execute_model(None) == "output"
    assert len(open(timer.path).read().splitlines()) == 1

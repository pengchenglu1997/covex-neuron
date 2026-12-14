# SPDX-License-Identifier: Apache-2.0
"""Per-step time split of the Neuron model runner (diagnosis; off by default).

``VLLM_NEURON_SPEC_STEP_TIMING=<path prefix>`` makes every worker append one JSON line per
model step to ``<prefix>.<pid>.jsonl``. Unset or empty (the default), nothing is wrapped and
the runner runs as before. The hook only reads clocks (and, on a Neuron device, waits for the
device queue at the end of each timed span): it changes no tensor, no scheduling decision
and no output.

Fields of a line (all times in milliseconds):

    kind        ``"verify"`` when the step carried draft tokens, ``"other"`` otherwise
                (prompt chunks, plain decode)
    gap_ms      from the end of the previous step to the start of this one: the scheduler,
                the engine core's bookkeeping and the process hand-offs
    verify_ms   the target model call (``_execute_model_forward``). With on-device sampling
                the rejection sampler runs inside this call and is part of it
    sample_ms   ``_sample``: the host side of sampling (the CPU rejection path, logprobs)
    draft_ms    ``_propose_draft_token_ids``: the drafter (context K/V into the ring, the
                block forward, the Markov steps); includes ring_clear_ms
    ring_clear_ms  clearing a reused ring slot (``DSparkQwen3Model.free_slot``, eager)
    host_ms     the rest of the step: ``total_ms`` less verify, sample and draft (input
                preparation, output assembly)
    total_ms    ``execute_model`` start to ``sample_tokens`` end

A span ends with a device synchronization when the device has one, so that time is charged
to the part that spent it. Without synchronization the host clock would only see when work
was queued. Reading the file on a device run (R1 of the DSpark plan): take the lines of one
rank, drop the first steps of each shape (graph load), and compare the means of
``verify_ms``, ``draft_ms``, ``host_ms`` and ``gap_ms`` with ``total_ms + gap_ms``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Callable

logger = logging.getLogger(__name__)

# The timer whose step is open in this process, for spans taken outside the runner
# (the drafter's ring clear). None when timing is off.
_ACTIVE: "StepTimer | None" = None


@contextmanager
def span(name: str):
    """Add the time of the block to ``name`` in the open step; a no-op when timing is off."""
    timer = _ACTIVE
    if timer is None:
        yield
        return
    with timer.span(name):
        yield


def _device_synchronize() -> None:
    try:
        import torch

        if hasattr(torch, "neuron") and hasattr(torch.neuron, "synchronize"):
            torch.neuron.synchronize()
    except Exception:  # a missing or refusing runtime must not stop a step
        pass


class StepTimer:
    """Collects the spans of each step and writes one JSON line per step."""

    def __init__(
        self,
        path: str,
        clock: Callable[[], float] = time.perf_counter,
        sync: Callable[[], None] = _device_synchronize,
    ) -> None:
        self.path = path
        self._clock = clock
        self._sync = sync
        self._spans: dict[str, float] = {}
        self._t_start: float | None = None
        self._t_prev_end: float | None = None
        self._gap_ms = 0.0
        self.kind = "other"
        self.steps = 0

    @contextmanager
    def span(self, name: str):
        t0 = self._clock()
        try:
            yield
        finally:
            self._sync()
            self._spans[name] = self._spans.get(name, 0.0) + (self._clock() - t0) * 1e3

    def begin_step(self) -> None:
        now = self._clock()
        self._gap_ms = 0.0 if self._t_prev_end is None else (now - self._t_prev_end) * 1e3
        self._t_start = now
        self._spans = {}
        self.kind = "other"

    def end_step(self) -> dict[str, Any] | None:
        if self._t_start is None:
            return None
        self._sync()
        end = self._clock()
        total = (end - self._t_start) * 1e3
        s = self._spans
        verify, sample, draft = s.get("verify", 0.0), s.get("sample", 0.0), s.get("draft", 0.0)
        row = {
            "step": self.steps,
            "kind": self.kind,
            "gap_ms": round(self._gap_ms, 3),
            "verify_ms": round(verify, 3),
            "sample_ms": round(sample, 3),
            "draft_ms": round(draft, 3),
            "ring_clear_ms": round(s.get("ring_clear", 0.0), 3),
            "host_ms": round(total - verify - sample - draft, 3),
            "total_ms": round(total, 3),
        }
        self.steps += 1
        self._t_start, self._t_prev_end = None, end
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row


def install(runner: Any, path: str | None = None) -> StepTimer | None:
    """Wrap the runner's step methods with timers when ``VLLM_NEURON_SPEC_STEP_TIMING`` is set.

    Args:
        runner: A ``NeuronModelRunner`` (or any object with the same methods).
        path: Path prefix; defaults to the environment variable. Empty or None: off.

    Returns:
        The timer, or None when timing is off (the runner is then untouched).
    """
    global _ACTIVE
    prefix = os.environ.get("VLLM_NEURON_SPEC_STEP_TIMING", "") if path is None else path
    if not prefix:
        return None
    timer = StepTimer(f"{prefix}.{os.getpid()}.jsonl")
    _ACTIVE = timer

    def timed(name: str, fn: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            with timer.span(name):
                return fn(*args, **kwargs)

        return wrapper

    runner._execute_model_forward = timed("verify", runner._execute_model_forward)
    runner._sample = timed("sample", runner._sample)
    runner._propose_draft_token_ids = timed("draft", runner._propose_draft_token_ids)

    execute, sample_tokens = runner.execute_model, runner.sample_tokens

    def execute_model(scheduler_output, *args, **kwargs):
        timer.begin_step()
        if getattr(scheduler_output, "scheduled_spec_decode_tokens", None):
            timer.kind = "verify"
        out = execute(scheduler_output, *args, **kwargs)
        if out is not None:  # a synchronous runner finished the step inside execute_model
            timer.end_step()
        return out

    def sample_tokens_wrapper(*args, **kwargs):
        out = sample_tokens(*args, **kwargs)
        timer.end_step()
        return out

    runner.execute_model = execute_model
    runner.sample_tokens = sample_tokens_wrapper
    logger.info("Step timing on: one JSON line per step in %s", timer.path)
    return timer

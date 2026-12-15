# SPDX-License-Identifier: Apache-2.0
"""Per-step jsonl trace of the engine loop (``VLLM_NEURON_STEP_TRACE``).

Off unless the variable names a file. ``NeuronScheduler`` reads the variable once, when it
is built, and keeps ``None`` when it is unset, so an untraced run does one attribute test
per step and nothing else. The ``step_trace`` key of the scheduler control file switches it
on (a path) or off (``off``) while the server runs: each switch-on opens the file for
append and counts ``step`` from 0 again. A step scheduled before the switch-on, and the
step whose schedule() call applied it, have no record.

One record per step that scheduled tokens, written when the step's output has been
processed. Fields (``*_ms`` are milliseconds on ``time.perf_counter``):

* ``step``, ``pid``: running count of traced steps, and the process that wrote it.
* ``t``: ``time.monotonic()`` seconds at the end of schedule() (the launch).
* ``kind``: ``decode``, ``prefill`` or ``mixed``, from the scheduled requests' own
  progress before the step (the numbers in the scheduler output).
* ``rows``, ``tokens``: scheduled requests and scheduled tokens (before padding).
* ``waiting``, ``running``: queue lengths when schedule() returned.
* ``sched_ms``: time inside schedule().
* ``order_waiting_ms``: time inside the waiting_order step of schedule(), which is part
  of ``sched_ms`` (0 when waiting_order is fcfs or has nothing to order).
* ``run_ms``: end of schedule() to the start of update_from_output(): the step in
  flight, as the engine sees it, and so including any step queued ahead of it.
* ``update_ms``: time inside update_from_output().
* ``gap_ms``: start of this step's schedule() minus the end of the previous step's
  update_from_output(): engine time between two steps (host gap, unless ``prev_empty``
  is true: see below). Negative means schedule() began
  before the previous output was processed (async scheduling: the steps overlap).
* ``idle_ms``: end of this step's schedule() minus the start of the previous step's
  update_from_output(): how long the engine held no step in flight, if it launches at
  once. Negative means this step was launched while the previous one was still running.
  ``gap_ms`` and ``idle_ms`` are null for the first step.
* ``prev_empty``: true when the previous step's update_from_output() left no waiting and
  no running request, so the engine had no work until a new request arrived. ``gap_ms``
  (and ``idle_ms``) of such a step is the time the engine sat idle with nothing to do (a
  closed-loop client thinking, a pause between runs), not host overhead. Read host gaps
  from the records where ``prev_empty`` is false; step_trace_report.py does this by
  default. Null for the first step.

Where it is measured: only the engine-core process, the one that owns the scheduler, is
instrumented. The worker (rank 0 and the others) is not: nothing is timed inside the model
runner or on the device. So every time here is what the scheduler process sees, and
``run_ms`` is the step as the engine sees it (launch to output processed), not device
time. With async scheduling the engine-core process builds step N+1 while step N is still
running on the worker; ``gap_ms`` and ``idle_ms`` are then negative or near zero, which
says the steps overlapped in the engine, and says nothing about whether the device itself
was idle between them. Gaps on the device need a trace taken in the worker.
"""

import json
import logging
import os
import time

logger = logging.getLogger(__name__)

# Steps scheduled whose output never came back (an aborted run) are forgotten past this.
_MAX_PENDING = 64


class StepTrace:
    """Collects the timestamps of one engine step and writes its record.

    Every method swallows its own errors and turns the trace off: a trace must never fail
    a step.
    """

    def __init__(self, path: str):
        self.path = path
        self._file = open(path, "a", buffering=1, encoding="utf-8")
        self._dead = False
        self._count = 0
        self._pid = os.getpid()
        self._sched_start = 0.0
        self._order_ms = 0.0
        # id(scheduler_output) -> (output, record, schedule start, schedule end), both
        # perf_counter; the output is held so that its id cannot be reused while the
        # entry lives.
        self._pending: dict[int, tuple[object, dict, float, float]] = {}
        self._prev_update_start: float | None = None
        self._prev_update_end: float | None = None
        self._prev_empty: bool | None = None

    def _fail(self, what: str) -> None:
        self._dead = True
        logger.exception("step trace %s failed; the trace is off for this run.", what)
        try:
            self._file.close()
        except Exception:
            pass

    def close(self) -> None:
        """Switch the trace off (control file ``step_trace=off``): later calls do
        nothing, steps still in flight are dropped, the file is closed."""
        self._dead = True
        self._pending.clear()
        try:
            self._file.close()
        except Exception:
            pass

    def begin_schedule(self) -> None:
        self._sched_start = time.perf_counter()
        self._order_ms = 0.0

    def note_order_waiting(self, seconds: float) -> None:
        self._order_ms = seconds * 1e3

    def end_schedule(self, output, kind: str, waiting: int, running: int) -> None:
        if self._dead:
            return
        try:
            end = time.perf_counter()
            tokens = output.total_num_scheduled_tokens
            if tokens <= 0:
                return
            if len(self._pending) >= _MAX_PENDING:
                self._pending.clear()
            rec = {
                "step": self._count,
                "pid": self._pid,
                "t": time.monotonic(),
                "kind": kind,
                "rows": len(output.num_scheduled_tokens),
                "tokens": tokens,
                "waiting": waiting,
                "running": running,
                "sched_ms": (end - self._sched_start) * 1e3,
                "order_waiting_ms": self._order_ms,
            }
            self._count += 1
            self._pending[id(output)] = (output, rec, self._sched_start, end)
        except Exception:
            self._fail("end_schedule")

    def begin_update(self, output) -> float | None:
        """Mark the output of ``output`` as back. Returns a token for end_update."""
        if self._dead:
            return None
        try:
            return time.perf_counter()
        except Exception:
            self._fail("begin_update")
            return None

    def end_update(
        self, output, started: float | None, unfinished: int | None = None
    ) -> None:
        """``unfinished``: waiting + running requests once this output is processed."""
        if self._dead or started is None:
            return
        try:
            end = time.perf_counter()
            entry = self._pending.pop(id(output), None)
            # Outputs come back in launch order, so the previous update is the previous
            # step's. Both values are worked out here, where it is known; at schedule time
            # an overlapped previous step has not been processed yet.
            prev_start = self._prev_update_start
            prev_end = self._prev_update_end
            prev_empty = self._prev_empty
            if entry is not None:
                _, rec, sched_start, launched = entry
                rec["gap_ms"] = (
                    None if prev_end is None else (sched_start - prev_end) * 1e3
                )
                rec["idle_ms"] = (
                    None if prev_start is None else (launched - prev_start) * 1e3
                )
                rec["prev_empty"] = prev_empty
                rec["run_ms"] = (started - launched) * 1e3
                rec["update_ms"] = (end - started) * 1e3
                self._file.write(json.dumps(rec, separators=(",", ":")) + "\n")
            # Taken after the trace's own write, so the write is not counted as host gap.
            self._prev_update_start = started
            self._prev_update_end = time.perf_counter()
            self._prev_empty = None if unfinished is None else unfinished == 0
        except Exception:
            self._fail("end_update")


def step_kind(scheduler, output) -> str:
    """``prefill``, ``decode`` or ``mixed`` for a scheduler output.

    A row is a prefill row when its computed-token count in the output (before this step)
    is below the end of its prefill, as ``NeuronScheduler._update_state`` reads it.
    """
    prefill = 0
    decode = 0
    for new_req in output.scheduled_new_reqs:
        request = scheduler.requests.get(new_req.req_id)
        if request is None:
            continue
        if new_req.num_computed_tokens < scheduler._prefill_end(request):
            prefill += 1
        else:
            decode += 1
    cached = output.scheduled_cached_reqs
    if cached is not None:
        for i, req_id in enumerate(cached.req_ids):
            request = scheduler.requests.get(req_id)
            if request is None:
                continue
            if cached.num_computed_tokens[i] < scheduler._prefill_end(request):
                prefill += 1
            else:
                decode += 1
    if prefill and decode:
        return "mixed"
    return "prefill" if prefill else "decode"

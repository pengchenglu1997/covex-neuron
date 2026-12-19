# SPDX-License-Identifier: Apache-2.0
"""Per-step host time of the Neuron model runner (``VLLM_NEURON_HOST_TRACE``).

``VLLM_NEURON_HOST_TRACE=<path prefix>`` makes the worker append one JSON line per step to
``<prefix>.<pid>.jsonl``. Unset or empty (the default), nothing is wrapped and the runner
runs as before. The trace only reads ``time.perf_counter``: it does not wait for the
device, so it does not change the overlap that async scheduling gives. (The spec-decode
step timing, ``VLLM_NEURON_SPEC_STEP_TIMING``, does wait, and so charges device time to
its spans.) The engine-side counterpart, which times ``schedule()`` and the engine gap, is
``VLLM_NEURON_STEP_TRACE``.

One line per ``execute_model`` / ``sample_tokens`` pair. Times are milliseconds on one
clock:

* ``step``, ``pid``, ``t``: step count, process, and ``time.monotonic()`` seconds when
  ``execute_model`` started (the same clock as ``t`` in the engine trace).
* ``kind``: ``prefill`` when a request schedules more than one token and no draft tokens,
  else ``decode``; ``rows``, ``tokens``: scheduled requests and tokens.
* ``gap_ms``: end of the previous step's ``sample_tokens`` to the start of this step's
  ``execute_model``: the time the worker held no step, waiting for the engine. null for the
  first step.
* ``materialize_ms``: waiting for the previous step's sampled tokens on the host
  (``_materialize_pending_async_output``). This is a device wait, and it is the step the
  async pipeline loses when the batch composition changes.
* ``update_ms``: ``_update_states`` (persistent batch update, including the re-add of
  evicted requests).
* ``prepare_ms``: ``_prepare_model_input`` (input ids, positions, slot mapping, block-table
  upload, attention metadata); a second call after a materialize is added in.
* ``forward_ms``: ``_execute_model_forward``, the launch. Asynchronous on a device.
* ``sample_ms``: ``sample_tokens``.
* ``other_ms``: the rest of ``execute_model`` (async input swap, grammar mask, connector
  hooks).
* ``total_ms``: ``execute_model`` start to ``sample_tokens`` end.

Context accounting, added at the end of each line (``VLLM_NEURON_HOST_TRACE`` only; they say why two steps of
the same graph and request count cost different device time):

* ``graph_rows``, ``padded_reqs``, ``live_rows``: from the DSpark row layout of the step
  (``runner._rows_step``): rows of the verify graph, request slots of its bucket, and ``n + drafts`` rows of the live
  requests. null when the step has no row layout (plain decode, prefill, ROWS off).
* ``n_running``: requests in the persistent batch.
* ``ctx_max_tokens``: the largest ``computed + scheduled`` tokens over the scheduled requests.
* ``local_slots_max``: ``ceil(ctx_max_tokens / dcp_size)``, the KV slots one DCP rank holds for that request.
* ``flash_rounds``: ``ceil(local_slots_max / 16384)``, the flash rounds of the decode kernel (the row-mode loop
  runs only after the first round). null when the runner has no input batch to read.

``sample_tokens`` of an asynchronous step returns when the output future is built, so
``total_ms`` is the host time of the step and not its device time.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Methods of the runner timed as spans, and the field each adds to.
_SPANS = {
    "_materialize_pending_async_output": "materialize_ms",
    "_update_states": "update_ms",
    "_prepare_model_input": "prepare_ms",
    "_execute_model_forward": "forward_ms",
}


# Slots of one flash round of the decode kernel: contrib/models/ergo/src/attention.py ``_FLASH_ROUND_SLOTS`` (the unit
# test reads that file and fails when the two differ). Not imported: the model file needs the device stack.
FLASH_ROUND_SLOTS = 2 * 8192

_NULL_ACCOUNTING = {
    "graph_rows": None,
    "padded_reqs": None,
    "live_rows": None,
    "n_running": None,
    "ctx_max_tokens": None,
    "local_slots_max": None,
    "flash_rounds": None,
}


def flash_rounds(ctx_tokens: int, dcp_size: int) -> int:
    """Flash rounds of a request of ``ctx_tokens`` tokens on a DCP group of ``dcp_size`` ranks.

    Example:
        >>> [flash_rounds(c, 8) for c in (1, 131072, 131073, 524288)]
        [1, 1, 2, 4]
    """
    local = -(-int(ctx_tokens) // max(int(dcp_size), 1))
    return max(-(-local // FLASH_ROUND_SLOTS), 1)


def step_accounting(runner: Any, scheduler_output: Any, tokens: int) -> dict[str, Any]:
    """The row and context fields of one step, read from the runner after ``_prepare_model_input``.

    ``tokens`` is the step's scheduled token count: a row layout that does not hold exactly that many live rows
    is one left over from an earlier step and is ignored.
    """
    out = dict(_NULL_ACCOUNTING)
    layout = getattr(runner, "_rows_step", None)
    if layout is not None and int(layout.live_rows) == tokens:
        out["graph_rows"] = int(layout.graph_rows)
        out["padded_reqs"] = int(layout.padded_reqs)
        out["live_rows"] = int(layout.live_rows)
    batch = getattr(runner, "input_batch", None)
    sched = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
    if batch is None:
        return out
    out["n_running"] = int(batch.num_reqs)
    ctx = 0
    for req_id, n in sched.items():
        idx = batch.req_id_to_index.get(req_id)
        if idx is not None:
            ctx = max(ctx, int(batch.num_computed_tokens_cpu[idx]) + int(n))
    dcp = max(int(getattr(runner, "_dcp_size", 1) or 1), 1)
    out["ctx_max_tokens"] = ctx
    out["local_slots_max"] = -(-ctx // dcp)
    out["flash_rounds"] = flash_rounds(ctx, dcp)
    return out


class HostStepTrace:
    """Collects the spans of one step and appends its line."""

    def __init__(self, path: str, clock: Callable[[], float] = time.perf_counter) -> None:
        self.path = path
        self._clock = clock
        self._file = open(path, "a", buffering=1, encoding="utf-8")
        self._pid = os.getpid()
        self._spans: dict[str, float] = {}
        self._start: float | None = None
        self._mono = 0.0
        self._prev_end: float | None = None
        self._gap: float | None = None
        self._rows = 0
        self._tokens = 0
        self._kind = "decode"
        self._execute_end = 0.0
        self._dead = False
        self._acct: dict[str, Any] = {}
        self.steps = 0

    def begin(self, scheduler_output: Any) -> None:
        now = self._clock()
        self._gap = None if self._prev_end is None else (now - self._prev_end) * 1e3
        self._start = now
        self._mono = time.monotonic()
        self._spans = {}
        self._acct = {}
        sched = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        self._rows = len(sched)
        self._tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
        drafts = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        self._kind = "prefill" if not drafts and any(n > 1 for n in sched.values()) else "decode"

    def add(self, name: str, seconds: float) -> None:
        self._spans[name] = self._spans.get(name, 0.0) + seconds * 1e3

    def observe(self, runner: Any, scheduler_output: Any) -> None:
        """Read the step's row and context fields; the last call of a step wins. Never fails the step."""
        try:
            self._acct = step_accounting(runner, scheduler_output, self._tokens)
        except Exception:
            logger.exception("host step trace accounting failed; the fields are null.")
            self._acct = {}

    def execute_done(self) -> None:
        self._execute_end = self._clock()

    def end(self) -> None:
        if self._start is None or self._dead:
            return
        end = self._clock()
        self._start, start = None, self._start
        if self._tokens <= 0:  # a step that scheduled nothing is not a step
            return
        self._prev_end = end
        s = self._spans
        execute_ms = (self._execute_end - start) * 1e3 if self._execute_end >= start else 0.0
        named = sum(s.get(k, 0.0) for k in _SPANS.values())
        row = {
            "step": self.steps,
            "pid": self._pid,
            "t": round(self._mono, 6),
            "kind": self._kind,
            "rows": self._rows,
            "tokens": self._tokens,
            "gap_ms": None if self._gap is None else round(self._gap, 3),
            "materialize_ms": round(s.get("materialize_ms", 0.0), 3),
            "update_ms": round(s.get("update_ms", 0.0), 3),
            "prepare_ms": round(s.get("prepare_ms", 0.0), 3),
            "forward_ms": round(s.get("forward_ms", 0.0), 3),
            "other_ms": round(max(execute_ms - named, 0.0), 3),
            "sample_ms": round((end - self._execute_end) * 1e3, 3) if execute_ms else 0.0,
            "total_ms": round((end - start) * 1e3, 3),
        }
        row.update(self._acct or _NULL_ACCOUNTING)
        self.steps += 1
        self._execute_end = 0.0
        try:
            self._file.write(json.dumps(row) + "\n")
        except Exception:  # a trace must never fail a step
            logger.exception("host step trace write failed; the trace is off.")
            self._dead = True


def install(
    runner: Any,
    path: str | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> HostStepTrace | None:
    """Wrap the runner's step methods with timers when ``VLLM_NEURON_HOST_TRACE`` is set.

    Args:
        runner: A ``NeuronModelRunner`` (or any object with the same methods).
        path: Path prefix; defaults to the environment variable. Empty or None: off.
        clock: Time source in seconds; a test passes a fake one.

    Returns:
        The trace, or None when it is off (the runner is then untouched).
    """
    prefix = os.environ.get("VLLM_NEURON_HOST_TRACE", "") if path is None else path
    if not prefix:
        return None
    trace = HostStepTrace(f"{prefix}.{os.getpid()}.jsonl", clock)

    def timed(name: str, fn: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            t0 = clock()
            try:
                return fn(*args, **kwargs)
            finally:
                trace.add(name, clock() - t0)

        return wrapper

    def observing(fn: Callable) -> Callable:
        # Outside the timer: reading the accounting is not charged to prepare_ms.
        def wrapper(scheduler_output, *args, **kwargs):
            result = fn(scheduler_output, *args, **kwargs)
            trace.observe(runner, scheduler_output)
            return result

        return wrapper

    for method, field in _SPANS.items():
        if hasattr(runner, method):
            wrapped = timed(field, getattr(runner, method))
            if method == "_prepare_model_input":
                wrapped = observing(wrapped)
            setattr(runner, method, wrapped)

    execute, sample_tokens = runner.execute_model, runner.sample_tokens

    def execute_model(scheduler_output, *args, **kwargs):
        trace.begin(scheduler_output)
        try:
            out = execute(scheduler_output, *args, **kwargs)
        finally:
            trace.execute_done()
        if out is not None:  # the step finished inside execute_model
            trace.end()
        return out

    def sample_tokens_wrapper(*args, **kwargs):
        try:
            return sample_tokens(*args, **kwargs)
        finally:
            trace.end()

    runner.execute_model = execute_model
    runner.sample_tokens = sample_tokens_wrapper
    logger.info("Host step trace on: one JSON line per step in %s", trace.path)
    return trace

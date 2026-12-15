# SPDX-License-Identifier: Apache-2.0
"""Opt-in jsonl log of prefix-cache evictions and request admissions.

Set ``VLLM_NEURON_EVICTION_LOG`` to a file path to switch it on (unset: off, nothing is
wrapped and no file is created). It can also be switched on and off while the server runs,
with the ``eviction_log`` key of the scheduler control file (a path, or ``off``); see
``NeuronScheduler._reload_control_file``. Only the engine of data-parallel rank 0 writes.
Four kinds of lines, one json object each:

``header``: written once per run of the log (so once per switch-on; a file that several
switch-ons append to holds several headers, each followed by its own lines, with ``step``
counting from 1 again). ``block_size`` (tokens per block), ``num_blocks`` (blocks of the
pool). A log switched on while the server was running (control file) adds ``mid_run``
(true), ``t`` (scheduler clock at the switch-on), ``running_at_start`` and
``waiting_at_start`` (request counts then). Such a log did not see anything before ``t``:
blocks released earlier count in ``age_unknown`` when evicted (their idle age is not
known, they are still real evictions), and a request that was already waiting at ``t``
gets ``"pre_start": true`` on its ``admit`` line (its ``waited_s`` is right, it began
before the log). A request already running at ``t`` has no ``admit`` line.

``stop``: written when the log is switched off while running. ``t``, ``steps`` (steps seen).

``evict``: one line per scheduler step in which a cached block was evicted, that is,
reused for new tokens while its hash was still valid (the cached prefix is lost).
``blocks`` is the count, ``tokens`` is ``blocks * block_size``. ``age_s`` is the
idle age of those blocks (min / p50 / mean / max): the seconds from the moment the
last request released the block, which put it in the free queue, until its eviction.
``age_unknown`` counts blocks whose release the log did not see (zero in a run that was
on from the start; a log switched on mid-run counts the blocks that were already free).
``free_blocks`` is the pool's free count after the step.

``admit``: one line per request that gets its first tokens scheduled. ``waited_s``
is the time since the request was first seen waiting. ``aged_promoted`` is true when
the waiting order had moved the request ahead because it waited long: under
``uncached_first`` it had waited ``waiting_order_age_s`` or more; under ``aged_cost``
its wait credit (``waiting_order_boost`` x seconds) covered all of its uncached
tokens (a request with none needs no promotion); under ``fcfs`` it is false. The flag
is read from the ordering pass of the same scheduler step; it is ``null`` (unknown) when
that pass did not run or did not cover the request: a prefill was running, fewer than two
requests could be moved, or the request had started, been preempted or was deferred.
``prompt_tokens``, ``hit_tokens`` (prefix tokens
taken from the cache) and ``uncached_tokens`` (``prompt_tokens - hit_tokens``).

Logging never changes scheduling: the wrappers call the original functions with the same
arguments and return their results. A failure inside the log switches the log off.
"""

import json
import logging
import os
import statistics
from typing import Any, Callable

logger = logging.getLogger(__name__)

_OWNER = "_eviction_log_owner"


class EvictionLog:
    """Collects evictions of a block pool and admissions of a scheduler, and
    writes them as jsonl lines at the end of each scheduler step."""

    def __init__(
        self,
        path: str,
        clock: Callable[[], float],
        block_size: int,
    ) -> None:
        self.path = path
        self._clock = clock
        self.block_size = block_size
        self._file: Any = None
        self._step = 0
        self._release_time: dict[int, float] = {}
        self._allocating = False
        self._ages: list[float] = []
        self._age_unknown = 0
        # request id -> aged_promoted at this step's waiting-order pass (emptied
        # at the start of every pass, so a skipped pass leaves nothing stale).
        self._aged: dict[str, bool] = {}
        self._header_written = False
        self.failed = False
        self._closed = False
        # Set by note_start for a log switched on while the server was running.
        self._start: dict | None = None
        self._pre_start: frozenset = frozenset()
        # (pool, wrapped functions, original functions) of attach().
        self._wrapped: tuple | None = None

    @classmethod
    def from_env(
        cls, path: str | None, rank: int, clock: Callable[[], float], block_size: int
    ) -> "EvictionLog | None":
        """Return a log for the env path, or None (off, or not rank 0)."""
        if not path or rank != 0:
            return None
        return cls(path, clock, block_size)

    # ------------------------------------------------------------ switch on / off

    def note_start(self, scheduler) -> None:
        """Mark this log as switched on while the server was running: the header
        says so, and the requests waiting now are flagged on their admit line."""
        self._start = {
            "mid_run": True,
            "t": round(self._clock(), 3),
            "running_at_start": len(scheduler.running),
            "waiting_at_start": len(scheduler.waiting),
        }
        self._pre_start = frozenset(r.request_id for r in scheduler.waiting)

    def open(self) -> None:
        """Create the directory and open the file now (it is otherwise opened by the
        first write). Raises OSError."""
        if self._file is None:
            parent = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(parent, exist_ok=True)
            self._file = open(self.path, "a", encoding="utf-8")

    def close(self) -> None:
        """Switch the log off: take the wrappers off the pool (or, when something else
        wrapped the pool on top of them, leave them as pass-throughs), write the stop
        line and close the file. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._wrapped is not None:
                pool, mine, original = self._wrapped
                for name, wrapper, orig in zip(
                    ("get_new_blocks", "free_blocks", "_maybe_evict_cached_block"),
                    mine,
                    original,
                ):
                    if getattr(pool, name, None) is wrapper:
                        setattr(pool, name, orig)
                self._wrapped = None
            if self._file is not None and self._header_written and not self.failed:
                self._write(
                    [
                        {
                            "type": "stop",
                            "t": round(self._clock(), 3),
                            "steps": self._step,
                        }
                    ]
                )
        except Exception:
            logger.exception("Eviction log: closing failed.")
        finally:
            try:
                if self._file is not None:
                    self._file.close()
            except Exception:
                pass
            self._file = None
            self._release_time.clear()

    # ------------------------------------------------------------------ pool

    def attach(self, pool) -> None:
        """Wrap the pool functions that allocate, free and evict blocks. A pool
        that this log already wraps is left alone."""
        if pool is None or getattr(pool.get_new_blocks, _OWNER, None) is self:
            return
        get_new_blocks = pool.get_new_blocks
        free_blocks = pool.free_blocks
        evict = pool._maybe_evict_cached_block

        def logged_get_new_blocks(*args, **kwargs):
            if self._closed:
                return get_new_blocks(*args, **kwargs)
            self._allocating = True
            try:
                return get_new_blocks(*args, **kwargs)
            finally:
                self._allocating = False

        def logged_free_blocks(ordered_blocks):
            blocks = list(ordered_blocks)
            if not self._closed:
                self._note_release(blocks)
            return free_blocks(blocks)

        def logged_evict(block):
            evicted = evict(block)
            if evicted and self._allocating and not self._closed:
                self._note_eviction(block.block_id)
            return evicted

        for fn in (logged_get_new_blocks, logged_free_blocks, logged_evict):
            setattr(fn, _OWNER, self)
        pool.get_new_blocks = logged_get_new_blocks
        pool.free_blocks = logged_free_blocks
        pool._maybe_evict_cached_block = logged_evict
        self._num_blocks = getattr(pool, "num_gpu_blocks", None)
        self._wrapped = (
            pool,
            (logged_get_new_blocks, logged_free_blocks, logged_evict),
            (get_new_blocks, free_blocks, evict),
        )

    def _note_release(self, blocks) -> None:
        if self.failed:
            return
        try:
            now = self._clock()
            for block in blocks:
                # A block whose count drops to zero joins the free queue.
                if block.ref_cnt == 1:
                    self._release_time[block.block_id] = now
        except Exception:
            self._fail("release tracking")

    def _note_eviction(self, block_id: int) -> None:
        if self.failed:
            return
        try:
            released = self._release_time.pop(block_id, None)
            if released is None:
                self._age_unknown += 1
            else:
                self._ages.append(max(0.0, self._clock() - released))
        except Exception:
            self._fail("eviction tracking")

    # ----------------------------------------------------------- scheduler

    def note_waiting_order(self, aged: dict[str, bool]) -> None:
        """Remember, per waiting request, whether the last ordering pass had
        moved it ahead because of its wait."""
        self._aged = aged

    def end_step(self, scheduler, scheduler_output, free_blocks: int | None) -> None:
        """Write this step's eviction line and one admit line per new request."""
        self._step += 1
        lines = []
        if not self._header_written:
            lines.append(
                {
                    "type": "header",
                    "block_size": self.block_size,
                    "num_blocks": getattr(self, "_num_blocks", None),
                    **(self._start or {}),
                }
            )
            self._header_written = True
        now = self._clock()
        n = len(self._ages) + self._age_unknown
        if n:
            ages = self._ages
            lines.append(
                {
                    "type": "evict",
                    "t": round(now, 3),
                    "step": self._step,
                    "blocks": n,
                    "tokens": n * self.block_size,
                    "age_s": (
                        {
                            "min": round(min(ages), 3),
                            "p50": round(statistics.median(ages), 3),
                            "mean": round(statistics.fmean(ages), 3),
                            "max": round(max(ages), 3),
                        }
                        if ages
                        else None
                    ),
                    "age_unknown": self._age_unknown,
                    "free_blocks": free_blocks,
                }
            )
        self._ages = []
        self._age_unknown = 0
        seen = scheduler._waiting_seen
        for new in scheduler_output.scheduled_new_reqs:
            rid = new.req_id
            request = scheduler.requests.get(rid)
            if request is None:
                continue
            hit = int(new.num_computed_tokens)
            prompt = int(request.num_prompt_tokens)
            pre_start = {"pre_start": True} if rid in self._pre_start else {}
            lines.append(
                {
                    "type": "admit",
                    "t": round(now, 3),
                    "step": self._step,
                    "req": rid,
                    "waited_s": round(max(0.0, now - seen.get(rid, now)), 3),
                    "aged_promoted": (
                        False
                        if scheduler.waiting_order == "fcfs"
                        else self._aged.get(rid)
                    ),
                    "prompt_tokens": prompt,
                    "hit_tokens": hit,
                    "uncached_tokens": prompt - hit,
                    **pre_start,
                }
            )
            self._aged.pop(rid, None)
        if lines:
            self._write(lines)

    def _write(self, lines: list[dict]) -> None:
        self.open()
        for line in lines:
            self._file.write(json.dumps(line, separators=(",", ":")) + "\n")
        self._file.flush()

    def _fail(self, what: str) -> None:
        if not self.failed:
            self.failed = True
            logger.exception("Eviction log: %s failed; the log is off.", what)

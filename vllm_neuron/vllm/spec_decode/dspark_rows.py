# SPDX-License-Identifier: Apache-2.0
"""DSpark verify steps on a fixed row budget (``VLLM_NEURON_DSPARK_ROWS``).

Without the switch a verify step has ``bucket x (K + 1)`` rows: every request drafts the server's K. With it the
verify graph has a fixed number of rows (one graph per entry of the list, for example ``32,64,128``), and the
scheduler shares those rows among the running requests each step:

* the rows of a step are the live requests' rows, one row for each padding request of the request bucket, and
  padding after them; the graph takes the smallest listed row count that holds them;
* every request gets the same number of drafts while they fit; when they do not, the requests whose last block
  was fully accepted come first, and a request left without drafts decodes plain in the same step;
* when no request would get a draft (more requests than rows), the step is the plain decode step.

This module holds the pure parts: parsing, the sharing rule, the list of graphs a server can reach, and the
index arrays of one step. The scheduler (``vllm_neuron/vllm/core/scheduler.py``) cuts each request's drafts with
:func:`plan_step`; the runner builds the step with :func:`build_layout`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# The decode MoE path serves up to this many rows of one step (32-token chunks of the busy-expert kernel); more
# rows leave it for the prefill kernel.
MAX_ROWS = 128

ENV = "VLLM_NEURON_DSPARK_ROWS"


def parse_rows(text: str) -> tuple[int, ...]:
    """Parse ``"32,64,128"`` (verify row counts, ascending) into a tuple; empty text is off (empty tuple).

    Raises:
        ValueError: An entry is not a positive whole number, the list does not ascend, or an entry is above
            :data:`MAX_ROWS`.

    Example:
        >>> parse_rows("32, 64,128")
        (32, 64, 128)
        >>> parse_rows("")
        ()
    """
    text = (text or "").strip()
    if not text:
        return ()
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item.isdigit() or int(item) < 2:
            raise ValueError(f"{ENV} must be a list of row counts such as '32,64,128', got {text!r}")
        out.append(int(item))
    if any(b <= a for a, b in zip(out, out[1:])):
        raise ValueError(f"{ENV} entries must ascend, got {text!r}")
    if out[-1] > MAX_ROWS:
        raise ValueError(
            f"{ENV} entries must be at most {MAX_ROWS} rows (what the decode MoE path serves), got {text!r}"
        )
    return tuple(out)


def padded_requests(n: int, buckets: Sequence[int]) -> int:
    """The request bucket of ``n`` live requests: the smallest bucket that holds them, else ``n``.

    Example:
        >>> [padded_requests(n, [1, 2, 4, 8, 32]) for n in (1, 3, 8, 9, 33)]
        [1, 4, 8, 32, 33]
    """
    for b in sorted(buckets):
        if b >= n:
            return b
    return n


def graph_rows_for(rows: int, graphs: Sequence[int]) -> int | None:
    """The smallest listed row count that holds ``rows``, or None when none does.

    Example:
        >>> graph_rows_for(20, (32, 64)), graph_rows_for(33, (32, 64)), graph_rows_for(65, (32, 64))
        (32, 64, None)
    """
    for g in graphs:
        if g >= rows:
            return g
    return None


def share_rows(caps: Sequence[int], free: int) -> list[int]:
    """Share ``free`` draft rows among requests, in rank order (best first); ``caps[i]`` is what request i can take.

    Every request gets the same number while they fit (the largest level L with ``sum(min(cap, L)) <= free``);
    the rows left go to the first requests, each up to its cap: a few long blocks and many short ones, the long ones
    for the best ranked.

    Example:
        >>> share_rows([7, 7, 7], 30)  # all fit at 7? 21 <= 30
        [7, 7, 7]
        >>> share_rows([7, 7, 7, 7], 10)  # level 2 uses 8, two rows left go to the first request
        [4, 2, 2, 2]
        >>> share_rows([7, 7, 7], 2)  # fewer rows than requests: the first two get one draft
        [1, 1, 0]
        >>> share_rows([0, 7, 2], 6)
        [0, 4, 2]
    """
    caps = [max(0, int(c)) for c in caps]
    free = max(0, int(free))
    out = [0] * len(caps)
    if not caps or free == 0:
        return out
    level = 0
    while level < max(caps) and sum(min(c, level + 1) for c in caps) <= free:
        level += 1
    out = [min(c, level) for c in caps]
    left = free - sum(out)
    for i, c in enumerate(caps):
        if left <= 0:
            break
        # fewer rows than requests: one draft each for the first ones (the first draft is the likeliest to be accepted)
        give = min(c - out[i], left if level else 1)
        out[i] += give
        left -= give
    return out


@dataclass(frozen=True)
class RowPlan:
    """What one verify step does: the graph's row count, the request bucket, and each request's drafts."""

    graph_rows: int
    padded_reqs: int
    drafts: tuple[int, ...]  # per request, in the order given to plan_step

    @property
    def live_rows(self) -> int:
        return len(self.drafts) + sum(self.drafts)


def plan_step(
    avail: Sequence[int],
    k: int,
    graphs: Sequence[int],
    buckets: Sequence[int],
    rank: Sequence[int] | None = None,
) -> RowPlan | None:
    """Plan a verify step: how many drafts each request takes, and which graph runs it. None = plain decode step.

    ``avail[i]`` is the drafts request i has (0 for a request that has none yet), ``k`` the most one request may
    use, ``graphs`` the listed row counts, ``buckets`` the request buckets, ``rank`` the request indices best first
    (default: in order; the best are the requests whose last block was fully accepted).

    The rows of the step are one per live request plus its drafts, one per padding request of the bucket, and
    padding up to the graph. The graph is the smallest listed row count that holds every wanted draft; when even
    the largest cannot, the requests share the rows of the largest (:func:`share_rows`).

    Example (graphs 32, 64, 128; K = 7; buckets 1, 2, 4, 8, 16, 32):
        >>> g, b = (32, 64, 128), (1, 2, 4, 8, 16, 32)
        >>> p = plan_step([7], 7, g, b)  # one request: 8 rows, the 32-row graph
        >>> (p.graph_rows, p.padded_reqs, p.drafts)
        (32, 1, (7,))
        >>> p = plan_step([7] * 24, 7, g, b)  # 24 requests, 8 padding: 128 rows, drafts of 4 and 5
        >>> (p.graph_rows, p.padded_reqs, sorted(set(p.drafts)), p.live_rows + 8)
        (128, 32, [4], 128)
        >>> plan_step([7] * 40, 7, (64,), (64,)) is None  # 40 requests, 24 padding rows: 64 rows hold no draft
        True
    """
    n = len(avail)
    if n == 0 or not graphs:
        return None
    padded = padded_requests(n, buckets)
    pad_rows = padded - n
    caps = [min(k, max(0, int(a))) for a in avail]
    if sum(caps) == 0:
        return None
    want = n + sum(caps) + pad_rows
    graph = graph_rows_for(want, graphs)
    if graph is not None:
        return RowPlan(graph, padded, tuple(caps))
    graph = graphs[-1]
    free = graph - pad_rows - n
    if free < 1:
        return None
    order = list(rank) if rank is not None else list(range(n))
    given = share_rows([caps[i] for i in order], free)
    drafts = [0] * n
    for i, d in zip(order, given):
        drafts[i] = d
    if sum(drafts) == 0:
        return None
    return RowPlan(graph, padded, tuple(drafts))


def reachable_graphs(k: int, graphs: Sequence[int], buckets: Sequence[int], max_num_seqs: int) -> list[tuple[int, int]]:
    """Every ``(request bucket, graph rows)`` pair a verify step can take: what the warm-up compiles.

    A step with ``n`` live requests has between ``n + 1`` (one draft) and ``min(n * (K + 1), budget)`` rows, plus
    the padding requests' rows; the graphs it can take are the listed row counts from the smallest that holds the
    first to the smallest that holds the last.

    Example:
        >>> reachable_graphs(7, (32, 64, 128), (1, 2, 4, 8, 16, 32), 32)
        [(1, 32), (2, 32), (4, 32), (8, 32), (8, 64), (16, 32), (16, 64), (16, 128), (32, 64), (32, 128)]
    """
    out: set[tuple[int, int]] = set()
    if not graphs:
        return []
    top = graphs[-1]
    for n in range(1, max_num_seqs + 1):
        padded = padded_requests(n, buckets)
        pad_rows = padded - n
        lo = n + 1 + pad_rows
        hi = min(n * (k + 1) + pad_rows, top)
        if lo > hi:
            continue
        first, last = graph_rows_for(lo, graphs), graph_rows_for(hi, graphs)
        if first is None or last is None:
            continue
        out.update((padded, g) for g in graphs if first <= g <= last)
    return sorted(out)


@dataclass
class RowLayout:
    """The index arrays of one verify step on a row graph (numpy, request-major, all of fixed shape per graph).

    ``row_req`` [graph_rows]: the request slot of each row (padding rows name the last slot).
    ``num_draft`` [padded_reqs]: drafts of each slot (0 for padding slots).
    ``cu_draft`` / ``cu_sampled`` [padded_reqs]: running totals of drafts and of ``drafts + 1``.
    ``bonus`` [padded_reqs]: the row of each slot's last sampled token.
    ``target`` [graph_rows - padded_reqs]: the row of each draft's target token (padding entries name row 0).
    ``live_rows``: rows of the live requests; the rest are the padding slots' rows and padding.
    """

    graph_rows: int
    padded_reqs: int
    row_req: np.ndarray
    num_draft: np.ndarray
    cu_draft: np.ndarray
    cu_sampled: np.ndarray
    bonus: np.ndarray
    target: np.ndarray
    live_rows: int

    def draft_source_indices(self, k: int) -> np.ndarray:
        """Flat gather indices ``[graph_rows]`` int64 into a ``[padded_reqs, 1 + k]`` draft tensor.

        Row ``j`` (``0 <= j <= num_draft[i]``) of request slot ``i`` reads ``i * (1 + k) + j``
        (column 0 = anchor/bonus token, columns 1.. = drafts). Trailing padding rows read 0.
        """
        stride = 1 + int(k)
        src = np.zeros(self.graph_rows, dtype=np.int64)
        pos = 0
        for i in range(self.padded_reqs):
            cnt = int(self.num_draft[i]) + 1
            src[pos : pos + cnt] = i * stride + np.arange(cnt, dtype=np.int64)
            pos += cnt
        return src


def build_layout(drafts: Sequence[int], padded_reqs: int, graph_rows: int) -> RowLayout:
    """Index arrays of a step whose live requests hold ``drafts[i]`` drafts each, on a graph of ``graph_rows``.

    Rows run request after request (a request's rows are its anchor and its drafts), then one row for each padding
    slot, then padding rows. Every row is sampled, so the sampler sees ``graph_rows`` rows, and the rejection
    sampler gets one slot per bucket entry.

    Raises:
        ValueError: The rows do not fit the graph.

    Example:
        >>> lay = build_layout([2, 0, 1], 4, 12)
        >>> lay.row_req.tolist()
        [0, 0, 0, 1, 2, 2, 3, 3, 3, 3, 3, 3]
        >>> lay.num_draft.tolist(), lay.cu_draft.tolist(), lay.cu_sampled.tolist()
        ([2, 0, 1, 0], [2, 2, 3, 3], [3, 4, 6, 7])
        >>> lay.bonus.tolist(), lay.target.tolist()
        ([2, 3, 5, 6], [0, 1, 4, 0, 0, 0, 0, 0])
    """
    n = len(drafts)
    if padded_reqs < n:
        raise ValueError(f"{n} requests do not fit {padded_reqs} request slots")
    num_draft = np.zeros(padded_reqs, dtype=np.int64)
    num_draft[:n] = np.asarray(drafts, dtype=np.int64)
    counts = num_draft + 1  # one row for a padding slot too
    total = int(counts.sum())
    if total > graph_rows:
        raise ValueError(f"a step of {total} rows does not fit the {graph_rows}-row graph")
    live = n + int(num_draft.sum())
    row_req = np.full(graph_rows, padded_reqs - 1, dtype=np.int32)
    row_req[:total] = np.repeat(np.arange(padded_reqs, dtype=np.int32), counts)
    cu_draft = np.cumsum(num_draft)
    cu_sampled = np.cumsum(counts)
    bonus = cu_sampled - 1
    target = np.zeros(max(graph_rows - padded_reqs, 0), dtype=np.int64)
    t = 0
    for i in range(n):
        d = int(num_draft[i])
        start = int(cu_sampled[i]) - d - 1
        target[t : t + d] = np.arange(start, start + d)
        t += d
    return RowLayout(graph_rows, padded_reqs, row_req, num_draft, cu_draft, cu_sampled, bonus, target, live)


def validate_config(vllm_config) -> bool:
    """Check the server config against ``VLLM_NEURON_DSPARK_ROWS`` and say whether the switch is on.

    The switch needs DSpark, synchronous scheduling (the drafts of a step are cut on the host, from the drafter's
    last output), and no K table (the table sets K per server; here the rows set the drafts per step) and no synthetic
    acceptance length (it is defined for a fixed number of drafts per step).

    Raises:
        ValueError: The switch is set and one of those does not hold, or the list is malformed.
    """
    from vllm_neuron import envs

    text = envs.VLLM_NEURON_DSPARK_ROWS
    if not parse_rows(text):
        return False
    spec = vllm_config.speculative_config
    if spec is None or getattr(spec, "method", None) != "dspark":
        raise ValueError(f"{ENV} needs speculative decoding with method dspark")
    if envs.VLLM_NEURON_DSPARK_K_TABLE:
        raise ValueError(f"{ENV} replaces VLLM_NEURON_DSPARK_K_TABLE: unset one of them")
    if getattr(spec, "rejection_sample_method", "standard") == "synthetic":
        raise ValueError(f"{ENV} does not combine with rejection_sample_method='synthetic'")
    if getattr(getattr(vllm_config, "parallel_config", None), "data_parallel_size", 1) > 1:
        raise ValueError(f"{ENV} does not combine with data parallelism (an idle rank would run another graph)")
    if vars(vllm_config).get("use_v2_model_runner") is True:
        raise ValueError(f"{ENV} is built for the V1 model runner")
    return True

# SPDX-License-Identifier: Apache-2.0
"""Several requests in one prefill chunk (``VLLM_NEURON_PREFILL_PACK``).

Without the switch a prefill step carries one request: a request that comes back from the host tier with a short
uncached tail runs alone in a 2,048-row chunk padded to a bucket. With ``VLLM_NEURON_PREFILL_PACK=N`` (2 to 8) the
scheduler fills one chunk with the next pieces of up to N requests, and the runner lays their rows one after another
(padding rows at the end), so one step prefills all of them.

This file holds what the scheduler, the runner and the model share: reading the switch, how a piece that the row
budget cuts is shortened, how the padded row counts are spread, and the per-request vectors of the step.

Layout of a packed step. Row ``i`` of the chunk belongs to request ``j`` when ``start_j <= i < start_j + len_j``; the
requests follow each other in the order of the input batch and every padding row sits after the last request. The
graph takes ``N`` request slots whatever the number of requests in the step: the slots past the last request have
length 0. So one row bucket has one graph shape.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

ENV = "VLLM_NEURON_PREFILL_PACK"
MAX_PACK = 8

# The flat key buffer limits of the library attention kernel (contrib/models/ergo/src/kernels/prefill_flat.py keeps
# the same numbers; a test compares them).
FLAT_MAX_KEYS = 131072
FLAT_KEY_TILE = 512


def pack_size(environ=None) -> int:
    """Most requests in one prefill chunk: 1 when the switch is off.

    Raises:
        ValueError: The value is not an integer from 0 to 8.

    Example:
        >>> pack_size({"VLLM_NEURON_PREFILL_PACK": "2"})
        2
        >>> pack_size({})
        1
    """
    raw = (os.environ if environ is None else environ).get(ENV, "")
    raw = str(raw).strip()
    if raw == "":
        return 1
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{ENV}={raw!r} must be an integer from 0 to {MAX_PACK}") from None
    if not 0 <= value <= MAX_PACK:
        raise ValueError(f"{ENV}={raw!r} must be an integer from 0 to {MAX_PACK}")
    return max(value, 1)


def enabled(environ=None) -> bool:
    """Whether a prefill chunk may carry more than one request."""
    return pack_size(environ) > 1


def cut_to_stride(computed: int, new: int, prompt_end: int, stride: int) -> int:
    """Rows a piece takes when the budget may cut it.

    A piece that reaches the end of its prefill keeps all its rows. A piece that is cut must end on the ownership
    stride (DCP size x KV block size), because the next piece of the request has to start there. The result is 0
    when no whole stride fits.

    Example:
        >>> cut_to_stride(0, 1000, 5000, 256)
        768
        >>> cut_to_stride(0, 1000, 1000, 256)
        1000
        >>> cut_to_stride(0, 200, 5000, 256)
        0
    """
    if stride <= 1 or computed + new >= prompt_end:
        return new
    return new - (computed + new) % stride


def spread_padding(actual: Sequence[int], bucket: int) -> list[int]:
    """Padded row counts of the requests of a packed step: every request keeps its rows, the last one also holds
    all the padding rows, so the rows of the chunk follow each other with no gap.

    Example:
        >>> spread_padding([700, 300], 1024)
        [700, 324]
    """
    total = sum(actual)
    if bucket < total:
        raise ValueError(f"bucket {bucket} is smaller than the {total} rows of the step")
    padded = list(actual)
    padded[-1] += bucket - total
    return padded


def request_vectors(priors: Sequence[int], lens: Sequence[int], slots: int) -> tuple[list[int], list[int]]:
    """Per-request vectors of the step, ``slots`` long: tokens cached before the chunk and rows in the chunk. A slot
    without a request holds 0 and 0.

    Example:
        >>> request_vectors([256, 0], [100, 50], 3)
        ([256, 0, 0], [100, 50, 0])
    """
    if len(priors) != len(lens) or len(lens) > slots:
        raise ValueError(f"{len(lens)} requests do not fit {slots} slots")
    pad = [0] * (slots - len(lens))
    return list(priors) + pad, list(lens) + pad


def pad_sample_rows(rows, slots: int):
    """Sampled rows of a packed step, one per request slot: the last row of each request, and for each empty slot
    a repeat of the last real row (the sampler needs a valid row; its output is dropped).

    ``rows`` is a 1-D int tensor with one entry per real request.
    """
    import torch

    n = rows.shape[0]
    if n > slots:
        raise ValueError(f"{n} sampled rows do not fit {slots} slots")
    if n == slots:
        return rows
    return torch.cat([rows, rows[-1:].expand(slots - n)])


def refuse_v2_runner(use_v2_model_runner: bool, environ=None) -> None:
    """Refuse the switch on the standalone (V2) model runner, which lays out one request per prefill chunk.

    Raises:
        RuntimeError: The switch is on and the V2 runner is selected.
    """
    if use_v2_model_runner and enabled(environ):
        raise RuntimeError(f"{ENV} is not supported by Neuron Model Runner V2; use the V1 runner or unset it.")


def flat_table_fits(slots: int, table_width: int, block_size: int) -> bool:
    """Whether ``slots`` request tables of the global layers fit the flat key buffer of the attention kernel."""
    keys = slots * table_width * block_size
    return -(-keys // FLAT_KEY_TILE) * FLAT_KEY_TILE <= FLAT_MAX_KEYS

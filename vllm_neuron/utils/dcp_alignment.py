# SPDX-License-Identifier: Apache-2.0
"""The DCP prefill start rule, checked for each prefill request.

DCP prefill reads the part of a prompt that is already in the KV cache rank by rank:
rank r holds the blocks whose index is r modulo the DCP size. Every prefill chunk must
therefore start on the ownership stride, ``dcp_size * block_size`` (8 * 32 = 256 for
Ergo with DCP 8). The model runner checks this for every step that is not a decode step.

A decode row sits at any position, so only a row that is a prefill chunk takes part.
The attention kernel reads the cached prefix length of the prefill chunk, so the length
that goes to the device is the largest start among the prefill rows only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple


class StepRow(NamedTuple):
    """One scheduled request of a model step.

    Attributes:
        req_id: Request id.
        num_computed_tokens: Tokens of the request that are already computed.
        num_scheduled_tokens: Tokens the request runs in this step.
        query_len: ``num_scheduled_tokens`` after padding; what the step's decode test
            ``max_query_len <= 1 + max_num_draft_tokens`` sees.
    """

    req_id: str
    num_computed_tokens: int
    num_scheduled_tokens: int
    query_len: int


def dcp_prefill_cached_seq_len(
    rows: Sequence[StepRow] | None,
    cached_seq_len: int,
    dcp_size: int,
    block_size: int,
    decode_token_threshold: int,
) -> int:
    """Check the start of every prefill row and return the cached length of the prefill.

    Args:
        rows: The scheduled requests of the step, or None when the caller knows only the
            batch maximum (a warmup or synthetic step).
        cached_seq_len: The largest computed-token count of the batch.
        dcp_size: Decode context parallel size.
        block_size: KV block size of the cache group.
        decode_token_threshold: ``1 + max_num_draft_tokens``. A row that runs more query
            tokens than this is a prefill chunk.

    Returns:
        The largest ``num_computed_tokens`` among the prefill rows; ``cached_seq_len``
        when ``rows`` is None or holds no prefill row.

    Raises:
        ValueError: A prefill row starts off the ownership stride. The message names the
            request, its computed and scheduled token counts and whether it is a decode.

    Example:
        >>> rows = [StepRow("dec", 2042, 1, 1), StepRow("pre", 2048, 2048, 2048)]
        >>> dcp_prefill_cached_seq_len(rows, 2048, 8, 32, 1)
        2048
    """
    stride = dcp_size * block_size
    if rows is None:
        if cached_seq_len % stride:
            raise ValueError(_message(dcp_size, block_size, stride, cached_seq_len))
        return cached_seq_len
    prefill = [row for row in rows if row.query_len > decode_token_threshold]
    for row in prefill:
        if row.num_computed_tokens % stride:
            raise ValueError(
                _message(dcp_size, block_size, stride, row.num_computed_tokens)
                + f" Request {row.req_id}: "
                f"num_computed_tokens={row.num_computed_tokens}, "
                f"num_scheduled_tokens={row.num_scheduled_tokens}, is_decode=False. "
                f"Rows of the step: {_describe(rows, decode_token_threshold)}."
            )
    if not prefill:
        # No row is a prefill chunk by its length, yet the step is not a decode step
        # (its caller saw a long padded row). Keep the batch rule for it.
        if cached_seq_len % stride:
            raise ValueError(
                _message(dcp_size, block_size, stride, cached_seq_len)
                + f" Rows of the step: {_describe(rows, decode_token_threshold)}."
            )
        return cached_seq_len
    return max(row.num_computed_tokens for row in prefill)


def _message(dcp_size: int, block_size: int, stride: int, got: int) -> str:
    return (
        "DCP prefill requires cached_seq_len to be divisible by "
        "decode_context_parallel_size * block_size "
        f"({dcp_size} * {block_size} = {stride}); got {got}."
    )


def _describe(rows: Sequence[StepRow], decode_token_threshold: int) -> str:
    shown = ", ".join(
        f"{row.req_id}(computed={row.num_computed_tokens}, "
        f"scheduled={row.num_scheduled_tokens}, "
        f"is_decode={row.query_len <= decode_token_threshold})"
        for row in rows[:8]
    )
    return shown + (f", ... {len(rows) - 8} more" if len(rows) > 8 else "")

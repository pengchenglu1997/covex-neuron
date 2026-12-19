# SPDX-License-Identifier: Apache-2.0
"""Persistent batch that re-adds a request from cached arrays.

``NeuronModelRunner._update_states`` drops every request that a step does not schedule from
the persistent batch, and adds it again when a later step schedules it. With the decode and
prefill steps interleaved, every switch between the two kinds evicts and re-adds all the
requests of the other kind. Stock ``InputBatch.add_request`` then converts two Python lists
back into numpy rows for each request: the whole prompt (``token_ids_cpu``) and every block
id of the request (the block table). At 125,000 prompt tokens and 977 blocks per row and
group, that conversion is about 1.8 ms per request, and 113 ms for 64 requests, on each
switch.

``NeuronInputBatch`` converts each list once and keeps the array on the request's
``CachedRequestState``. A re-add then copies an array into the row. The block id list only
grows (the runner extends it, or replaces it on a resume), so a cached array is extended by
the new tail and never rebuilt, unless the list object was replaced or no longer matches.
The rows written are the same as stock ``add_request`` writes, which the unit test checks
by comparing every array of both batches.

Used with ``VLLM_NEURON_INPUT_BATCH_CACHE=1``; the default (0) builds the stock ``InputBatch``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

# Attribute on CachedRequestState that holds the cached arrays of one request.
_CACHE_ATTR = "_neuron_row_cache"


class _Ids(np.ndarray):
    """An int array whose truth value is "not empty", as a list's is.

    ``BlockTable.append_row`` starts with ``if not block_ids``, which raises for an array of
    more than one element.
    """

    def __bool__(self) -> bool:
        return self.size > 0


class _RowCache:
    """The numpy copy of one request's prompt tokens and per-group block ids."""

    __slots__ = ("prompt_src", "prompt", "blocks", "converted")

    def __init__(self) -> None:
        self.prompt_src: list[int] | None = None
        self.prompt: np.ndarray | None = None
        # group -> (source list, array with spare capacity, number of valid entries)
        self.blocks: dict[int, tuple[list[int], np.ndarray, int]] = {}
        # List entries converted so far, so a test can show that a re-add converts none.
        self.converted = 0

    def prompt_array(self, tokens: list[int], dtype: np.dtype) -> np.ndarray:
        """Return the prompt as an array of ``dtype``, converting it only the first time."""
        cached = self.prompt
        if (
            cached is not None
            and self.prompt_src is tokens
            and cached.dtype == dtype
            and len(cached) == len(tokens)
            and (len(tokens) == 0 or cached[-1] == tokens[-1])
        ):
            return cached
        self.prompt = np.asarray(tokens, dtype=dtype)
        self.converted += len(tokens)
        self.prompt_src = tokens
        return self.prompt

    def block_array(self, group: int, ids: list[int], dtype: np.dtype) -> np.ndarray:
        """Return the block ids of one group, converting only entries added since last call."""
        entry = self.blocks.get(group)
        n = len(ids)
        if entry is not None:
            src, buf, have = entry
            if (
                src is ids
                and buf.dtype == dtype
                and have <= n
                and (have == 0 or buf[have - 1] == ids[have - 1])
            ):
                if have < n:
                    if n > len(buf):
                        grown = np.empty(max(n, 2 * len(buf)), dtype=dtype)
                        grown[:have] = buf[:have]
                        buf = grown
                    buf[have:n] = ids[have:n]
                    self.converted += n - have
                    self.blocks[group] = (src, buf, n)
                return buf[:n]
        buf = np.empty(max(n, 16), dtype=dtype)
        buf[:n] = ids
        self.converted += n
        self.blocks[group] = (ids, buf, n)
        return buf[:n]


class NeuronInputBatch(InputBatch):
    """``InputBatch`` whose ``add_request`` reuses the arrays of a request seen before."""

    def add_request(self, request: CachedRequestState) -> int:
        cache = getattr(request, _CACHE_ATTR, None)
        if cache is None:
            cache = _RowCache()
            setattr(request, _CACHE_ATTR, cache)
        prompt, block_ids = request.prompt_token_ids, request.block_ids
        token_dtype = self.token_ids_cpu.dtype
        block_dtype = self.block_table.block_tables[0].block_table.np.dtype
        try:
            if isinstance(prompt, list):
                request.prompt_token_ids = cache.prompt_array(prompt, token_dtype)
            request.block_ids = tuple(
                cache.block_array(g, ids, block_dtype).view(_Ids)
                if isinstance(ids, list)
                else ids
                for g, ids in enumerate(block_ids)
            )
            index = super().add_request(request)
        finally:
            request.prompt_token_ids, request.block_ids = prompt, block_ids
        # Stock hands the logits processors the request's own prompt list; they keep it
        # until the next batch update, so give them that list and not the cached array.
        added = self.batch_update_builder.added
        if added and added[-1][0] == index and added[-1][2] is not prompt:
            added[-1] = (added[-1][0], added[-1][1], prompt, added[-1][3])
        return index


def make_input_batch(enabled: bool, **kwargs: Any) -> InputBatch:
    """Build the persistent batch: the caching subclass, or the stock class when ``enabled`` is false."""
    return (NeuronInputBatch if enabled else InputBatch)(**kwargs)

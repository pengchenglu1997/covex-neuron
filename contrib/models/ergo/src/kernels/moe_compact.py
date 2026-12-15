# SPDX-License-Identifier: Apache-2.0
"""Routed-row compaction for the decode MoE: which rows does each local expert have to process?

At decode a core holds 4 experts, and a row (token) is routed to a local expert only when that expert is among the
row's top-8 of 256. With ``T`` rows, each local expert has about ``T / 32`` routed rows, so running every row through
every busy expert (``moe_tkg_rows``) does mostly wasted matmul work. This kernel turns the dense routing weights
``comb [T, E]`` into, per local expert, the ascending list of the rows that have a nonzero weight there.
``moe_tkg_compact.ergo_moe_tkg_compact_kernel`` then runs each expert on its own rows only, 32 rows at a time.

One ``nisa.nonzero_with_count`` (GpSimd) finds the indices. The instruction works on partitions 0, 16, 32, ..., 112 only
(one per GpSimd core), so expert ``e``'s routed-row mask sits on partition ``16 * e`` and all local experts are
compacted by one instruction.

Attribution. The idea (find the routed rows with ``nonzero_with_count`` instead of a sort, fill unused slots so that
every slot names a real row, and gather the rows with an indirect DMA) is from the GLM-5.3 Trn2 decode MoE in
aws-neuron/nki-library, ``nkilib/models/glm53_trn2/giga_kernel/experimental/glm53/moe_block.py``
(``_compaction_order_lnc2``, ``_gather_tile_rows``), Copyright Amazon.com, Inc. or its affiliates, licensed under the
Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0). That code compacts the rows routed to either of two
experts into one order with a PE-transpose and a bit mask. This file is a different composition (per-expert lists, no
PE transpose, no PSUM); the call pattern of ``nonzero_with_count`` and the clamp of unused slots follow it.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

ROW_TILE = 32     # rows per expert tile (PE column tile of the expert kernel)
LANES = 16        # nonzero_with_count reads and writes partitions 0, 16, 32, ...


def tile_count(rows: int) -> int:
    """Number of 32-row tiles of a ``rows``-row step: the most tiles one expert can need."""
    return -(-rows // ROW_TILE)


@nki.jit(mode="trace")
def ergo_moe_compact_kernel(comb):
    """Per local expert, the ascending list of the rows routed to it.

    Args:
        comb: fp32 ``[T, E]`` dense routing weights of the local experts (0 where a row is not routed there);
            ``E <= 8`` and ``T <= 256``.

    Returns:
        ``idx``: int32 ``[E, R]`` with ``R = 32 * ceil(T / 32)``: row ``e`` holds the rows routed to expert ``e`` in
        ascending order, then 0 (a valid row, so a gather never leaves the array; the caller knows how many entries
        are real from ``count``). ``count``: int32 ``[E, 1]``, how many rows each expert has.
    """
    T, E = comb.shape
    R = ROW_TILE * tile_count(T)
    assert E * LANES <= 128 and T <= 256
    idx = nl.ndarray((E, R), dtype=nl.int32, buffer=nl.shared_hbm)
    count = nl.ndarray((E, 1), dtype=nl.int32, buffer=nl.shared_hbm)

    w = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=w, value=0.0)
    for e in range(E):
        nisa.dma_copy(dst=w[e * LANES:e * LANES + 1, 0:T], src=comb.ap(pattern=[[0, 1], [E, T]], offset=e))
    mask = nl.ndarray((128, R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mask, data=w, op0=nl.not_equal, operand0=0.0)
    pos = nl.ndarray((128, R + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=0)
    nisa.nonzero_with_count(dst=pos, src=mask, index_offset=0, padding_val=-1)
    rows = nl.ndarray((128, R), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rows, data=pos[0:128, 0:R], op0=nl.maximum, operand0=0)   # -1 padding -> row 0
    for e in range(E):
        nisa.dma_copy(dst=idx[e:e + 1, 0:R], src=rows[e * LANES:e * LANES + 1, 0:R])
        nisa.dma_copy(dst=count[e:e + 1, 0:1], src=pos[e * LANES:e * LANES + 1, R:R + 1])
    return idx, count

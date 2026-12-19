# SPDX-License-Identifier: Apache-2.0
"""How many requests one DCP decode kernel call takes, and the row chunks of a verify step.

Moved out of ``model.py`` without a change; ``model.py`` imports them again under the same names.
"""

import torch

# nkilib's attention_block_tkg (Neuron SDK 2.34) on its DCP path exports the softmax statistics of one batch tile
# (_copy_and_export_softmax_stats) into a buffer sized for the whole per-core batch. When the per-core batch outgrows
# one tile (attention_tkg_utils.uses_batch_tiling: a 16 MiB SBUF budget over 8 bytes x q_head x s_active x the
# flash-attention tile of 8192 prior positions), the two shapes differ and tracing fails with "tensor_copy src and
# dst must have the same number of elements per partition". A speculative verify step runs num_seqs x (K + 1)
# one-token rows, so it calls the kernel on row chunks that each fit one tile.
_KERNEL_SBUF_BATCH_BUDGET = 16 * 1024 * 1024
_KERNEL_FA_TILE = 8 * 1024
_KERNEL_PMAX = 128


def dcp_rows_per_kernel_call(q_heads: int, s_prior: int, lnc: int = 2, s_active: int = 1) -> int:
    """Most requests one DCP decode kernel call takes without batch tiling (``s_active`` query tokens each).

    ``q_heads`` = query heads per rank x DCP size (the kernel's q_head after the all-to-all), ``s_prior`` = local
    KV slots of the call (block table columns x block size). At LNC 2 every call of 128 / (q_heads x s_active)
    requests or more is batch-sharded, so each core holds half of them. ``s_active`` 1 is the row layout.

    Example (Ergo at TP 64, DCP 8: 8 query heads, a 65,536-slot bucket):
        >>> dcp_rows_per_kernel_call(8, 65536), dcp_rows_per_kernel_call(8, 262144), dcp_rows_per_kernel_call(8, 4096)
        (64, 64, 128)
        >>> dcp_rows_per_kernel_call(8, 65536, s_active=8)  # 8 requests of 8 tokens: the same 64 query tokens
        8
    """
    tile = min(s_prior, _KERNEL_FA_TILE)  # flash attention tiles prior slots by 8K above 8K
    per_core = max(1, _KERNEL_SBUF_BATCH_BUDGET // (8 * q_heads * s_active * tile))
    group = max(1, _KERNEL_PMAX // (q_heads * s_active))  # the QK-swap path tiles whole groups of requests
    if per_core >= group:
        per_core = per_core // group * group
    return lnc * per_core


def _kernel_call_fits_one_tile(rows: int, q_heads: int, s_prior: int, s_active: int = 1) -> bool:
    """nkilib 2.34's rule at LNC 2: the call is not batch-tiled (is_batch_sharded, uses_batch_tiling with QK swap)."""
    qs = q_heads * s_active
    sharded = rows % 2 == 0 and (rows * qs >= _KERNEL_PMAX or s_prior <= 2 * _KERNEL_PMAX)
    per_core = rows // 2 if sharded else rows
    s_core = s_prior if sharded else s_prior // 2
    tile = min(s_core, _KERNEL_FA_TILE)
    if per_core > max(1, _KERNEL_SBUF_BATCH_BUDGET // (8 * qs * max(tile, 1))):
        return False
    group = max(1, _KERNEL_PMAX // qs)  # QK swap rounds the batch tile down to whole groups
    return per_core <= group or per_core % group == 0


def _dcp_row_state(positions, B, S, block_size, W, dcp_group):
    """A DCP rank's filled slots and its owner gate for each decode row, both float32 [B, 1].

    The cache is dealt out in blocks over the ``W`` DCP ranks. Row b holds ``n`` prior tokens: this rank has
    ``local_filled`` of them, and the new token goes to the rank on which ``owner`` is 1.

    Example (2 ranks, block 32, a row with 100 prior tokens; blocks 0 and 2 on rank 0, blocks 1 and 3 on rank 1):
        rank 0 holds tokens 0..31 and 64..95: local_filled 64, owner 0;
        rank 1 holds tokens 32..63 and 96..99: local_filled 36, owner 1 (token 100 goes to block 3).
    """
    R = dcp_group.rank_in_group_tensor.to(torch.float32)
    vblock = block_size * W
    if (
        block_size > 0
        and (block_size & (block_size - 1)) == 0
        and W > 0
        and (W & (W - 1)) == 0
    ):
        n_int = positions.view(B, S)[:, 0:1].to(torch.int32).clamp(min=0)
        b_shift = block_size.bit_length() - 1
        v_shift = vblock.bit_length() - 1
        full = (n_int >> v_shift).to(torch.float32)
        rem = (n_int & (vblock - 1)).to(torch.float32)
        local_filled = full * block_size + torch.clamp(rem - R * block_size, min=0, max=block_size)
        owner = ((n_int >> b_shift) & (W - 1)).to(torch.float32)
        return local_filled, (owner == R).float()
    n = positions.view(B, S)[:, 0:1].to(torch.float32)  # prior tokens per line
    full = torch.div(n, vblock, rounding_mode="trunc")
    rem = n - full * vblock
    local_filled = full * block_size + torch.clamp(rem - R * block_size, min=0, max=block_size)
    owner = torch.div(rem, block_size, rounding_mode="trunc") % W
    return local_filled, (owner == R).float()


def dcp_row_chunks(rows: int, q_heads: int, s_prior: int, s_active: int = 1) -> list[int]:
    """Request counts of the DCP decode kernel calls for `rows` requests of ``s_active`` tokens each: one call when
    it fits one batch tile. With ``s_active`` 1 these are one-token rows.

    Example (Ergo: 8 query heads, 65,536 local slots; verify steps of num_seqs x (K + 1) rows):
        >>> [dcp_row_chunks(n, 8, 65536) for n in (32, 64, 256, 36, 144)]
        [[32], [64], [64, 64, 64, 64], [32, 4], [64, 64, 16]]
        >>> dcp_row_chunks(32, 8, 65536, s_active=8)  # the same 256 query tokens, as 32 requests of 8
        [8, 8, 8, 8]
    """
    qs = q_heads * s_active
    group = max(1, _KERNEL_PMAX // qs)
    sizes = [dcp_rows_per_kernel_call(q_heads, s_prior, s_active=s_active), 4 * group, 2 * group, group]
    sizes = sorted(
        {n for n in sizes if _kernel_call_fits_one_tile(n, q_heads, s_prior, s_active)}, reverse=True
    )
    chunks, left = [], rows
    while left:
        if _kernel_call_fits_one_tile(left, q_heads, s_prior, s_active):
            chunks.append(left)
            break
        n = next(n for n in sizes if n <= left)  # `group` rows always fit, and fewer rows fit too
        chunks.append(n)
        left -= n
    return chunks

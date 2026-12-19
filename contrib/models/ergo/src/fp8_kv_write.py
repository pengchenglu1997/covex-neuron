# SPDX-License-Identifier: Apache-2.0
"""Write helpers of the packed FP8 K cache, and the block-table widening its decode kernel needs.

Moved out of ``model.py`` without a change; ``model.py`` imports them again under the same names.
"""

import torch

from vllm_neuron.functional.attention.attention_decode import (
    packed_fp8_viable_for_bucket,
    scatter_packed_k,
)
from vllm_neuron.model.kv_cache import paged_slot_indices

# Largest-finite-value byte of float8_e4m3fn for the clamp limits trn2 (240) and OCP (448) use.
_E4M3FN_LIMIT_BYTE = {240.0: 0x77, 448.0: 0x7E}
_E4M3FN_NAN_MAG = 0x7F  # magnitude bits of the e4m3fn NaN (there is no inf)
# Limits that every row dtype below holds exactly (3 significant bits), so clamping in that
# dtype gives the value a float32 clamp gives.
_NARROW_ROW_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NARROW_EXACT_LIMITS = (240.0, 448.0, 57344.0)


def _clamp_rows_narrow(x, limit):
    """Clamp rows to +-limit; after the cast to FP8 the bytes equal those of ``x.float().clamp(-limit, limit)``.

    BF16 / FP16 / FP32 rows: the clamp runs in the row dtype (the limits above are exact in
    each, and a clamp only picks one of its operands, so it commutes with the exact widening to
    float32). One exception, NaN: it stays NaN, but the sign bit of the NaN is up to torch's
    clamp (its BF16 clamp on CPU flips +NaN to -NaN for some patterns), so a NaN input can
    write byte 0xFF where the float32 path writes 0x7F. Both are the e4m3fn NaN; byte identity
    is claimed for every other input. float8_e4m3fn rows: the clamp is on the bytes, since torch
    has no FP8 clamp; a magnitude above the limit byte (NaN excluded) becomes the limit byte
    with the row's sign, and NaN bytes are left as they are, as the float32 round trip leaves
    them. Any other dtype or limit takes the float32 path of the unflagged code.
    """
    dt = x.dtype
    if dt in _NARROW_ROW_DTYPES and limit in _NARROW_EXACT_LIMITS:
        return x.clamp(-limit, limit)
    if dt == torch.float8_e4m3fn and limit in _E4M3FN_LIMIT_BYTE:
        top = _E4M3FN_LIMIT_BYTE[limit]
        u = x.view(torch.uint8)
        mag = u & 0x7F
        over = (mag > top) & (mag != _E4M3FN_NAN_MAG)
        return torch.where(over, (u & 0x80) | top, u).view(torch.float8_e4m3fn)
    return x.float().clamp(-limit, limit)


def _write_packed_k(k_cache, k_rows, blocks, heads, positions):
    """Write K rows into the packed FP8 cache [blocks, heads, block_size // 2, D, 2].

    The packed layout stores positions 2j and 2j+1 of a block in lanes 0 and 1
    of one slot. ``scatter_packed_k`` writes whole slots and keeps the stored
    bytes of a lane whose row points at the null block (block 0). Ergo writes
    K outside the kernels (under DCP only the owning rank writes a token), and
    a prefill chunk can start at an odd position, so the two rows of a slot can
    arrive in different steps. Two passes make every slot have at most one live
    row per pass: even positions first, then odd ones. Shapes stay static.
    """
    zeros = torch.zeros_like(blocks)
    base = positions - positions % 2
    for parity in (0, 1):
        live = (positions % 2 == parity) & (blocks > 0)
        row = torch.where(live.unsqueeze(-1), k_rows, torch.zeros_like(k_rows))
        blk = torch.where(live, blocks, zeros)
        null_row = torch.zeros_like(k_rows)
        lane0, lane1 = (row, null_row) if parity == 0 else (null_row, row)
        b0, b1 = (blk, zeros) if parity == 0 else (zeros, blk)
        scatter_packed_k(
            k_cache,
            torch.stack((lane0, lane1), dim=1).reshape(-1, k_rows.shape[-1]),
            torch.stack((b0, b1), dim=1).reshape(-1),
            torch.stack((heads, heads), dim=1).reshape(-1),
            torch.stack((base, base + 1), dim=1).reshape(-1),
        )


def _write_packed_k_words(words, k_rows, blocks, heads, positions):
    """``_write_packed_k`` on a BF16 carrier: ``words`` is [blocks, heads, block // 2, D] bf16.

    One word is one packed slot: position 2j in the low byte, 2j+1 in the high byte.
    Same two parity passes and the same keep-the-stored-lane rule as
    ``scatter_packed_k``, but slots are read and written as words, and only
    [pairs, D] tensors are ever bitcast, never the cache.
    """
    zeros = torch.zeros_like(blocks)
    base = positions - positions % 2
    d = k_rows.shape[-1]
    for parity in (0, 1):
        live = (positions % 2 == parity) & (blocks > 0)
        row = torch.where(live.unsqueeze(-1), k_rows, torch.zeros_like(k_rows))
        blk = torch.where(live, blocks, zeros)
        null_row = torch.zeros_like(k_rows)
        lane0, lane1 = (row, null_row) if parity == 0 else (null_row, row)
        b0, b1 = (blk, zeros) if parity == 0 else (zeros, blk)
        pairs = torch.stack((lane0, lane1), dim=1).transpose(1, 2).contiguous()  # [n, D, 2]
        valid = torch.stack((b0, b1), dim=1) > 0  # [n, 2]
        use0 = valid[:, 0]
        pair_valid = valid.any(dim=1)
        blk_p = torch.where(use0, b0, b1)
        outer_p = torch.where(use0, base // 2, (base + 1) // 2)
        # All-null pairs self-write block-0 scratch: the merge keeps the stored bytes.
        blk_p = torch.where(pair_valid, blk_p, zeros)
        outer_p = torch.where(pair_valid, outer_p, zeros)
        index = (blk_p, heads, outer_p)
        stored = words[index].unsqueeze(-1).view(k_rows.dtype)  # [n, D, 2]
        merged = torch.where(valid.unsqueeze(1), pairs, stored).contiguous()
        words.index_put_(index, merged.view(torch.bfloat16).reshape(-1, d))


def _write_packed_k_bytes(k_bytes, k_rows, blocks, heads, positions):
    """``_write_packed_k`` on a uint8 carrier: ``k_bytes`` is [blocks, heads, block // 2, D, 2] uint8.

    ``k_rows`` are FP8 rows already bitcast to uint8 (same width). A slot is read as
    [D, 2] bytes, the lane of the live row replaced, and written back; same two parity
    passes and the same keep-the-stored-lane rule as ``scatter_packed_k``. Only [n, D, 2]
    tensors are touched, never a cache-sized view.
    """
    zeros = torch.zeros_like(blocks)
    base = positions - positions % 2
    for parity in (0, 1):
        live = (positions % 2 == parity) & (blocks > 0)
        row = torch.where(live.unsqueeze(-1), k_rows, torch.zeros_like(k_rows))
        blk = torch.where(live, blocks, zeros)
        null_row = torch.zeros_like(k_rows)
        lane0, lane1 = (row, null_row) if parity == 0 else (null_row, row)
        b0, b1 = (blk, zeros) if parity == 0 else (zeros, blk)
        pairs = torch.stack((lane0, lane1), dim=1).transpose(1, 2).contiguous()  # [n, D, 2]
        valid = torch.stack((b0, b1), dim=1) > 0  # [n, 2]
        use0 = valid[:, 0]
        pair_valid = valid.any(dim=1)
        blk_p = torch.where(use0, b0, b1)
        outer_p = torch.where(use0, base // 2, (base + 1) // 2)
        # All-null pairs self-write block-0 scratch: the merge keeps the stored bytes.
        blk_p = torch.where(pair_valid, blk_p, zeros)
        outer_p = torch.where(pair_valid, outer_p, zeros)
        index = (blk_p, heads, outer_p)
        merged = torch.where(valid.unsqueeze(1), pairs, k_bytes[index]).contiguous()
        k_bytes.index_put_(index, merged)


def _write_packed_k_bytes_one_pass(k_bytes, k_rows, blocks, heads, positions):
    """``_write_packed_k_bytes`` with one gather and one scatter, for rows with distinct slots.

    ``k_bytes`` is the packed K cache [blocks, heads, block // 2, D, 2] as uint8 (a uint8
    carrier) or as FP8 (a plain FP8 cache); ``k_rows`` [n, D] has the same dtype.

    The result is byte-identical to the two-pass write when no two live rows
    (block > 0) share a slot (block, head, position // 2). A decode step writes one
    token per request into that request's own block, so this holds there; a prefill
    chunk writes positions 2j and 2j + 1 of one request together and must keep the
    two-pass write. A live row replaces its own lane and keeps the stored byte of the
    other lane; a row of block 0 (padding, or a DCP rank that does not own the
    token) writes the stored bytes of block-0 scratch back, as the two-pass write does.
    """
    zeros = torch.zeros_like(blocks)
    live = blocks > 0
    odd = positions % 2 == 1
    index = (torch.where(live, blocks, zeros), heads, torch.where(live, positions // 2, zeros))
    take = torch.stack((live & ~odd, live & odd), dim=1).unsqueeze(1)  # [n, 1, 2]
    _merge_packed_k_slots(k_bytes, index, take, k_rows)


def _merge_packed_k_slots(k_bytes, index, take, k_rows):
    """Gather the slots ``index`` of the packed K cache, put each live row into its lane, scatter the slots back.

    ``k_bytes`` is [blocks, heads, block // 2, D, 2]; ``take`` [n, 1, 2] says which lane a row takes (neither for a dead
    row)."""
    pairs = k_rows.unsqueeze(-1).expand(-1, -1, 2)  # [n, D, 2]
    k_bytes.index_put_(index, torch.where(take, pairs, k_bytes[index]).contiguous())


def _write_packed_k_bytes_lane_scatter(k_bytes, k_rows, blocks, heads, positions, pre=None):
    """The decode K write as one scatter of the new bytes into their lanes.

    ``k_bytes`` is the packed K cache [blocks, heads, block // 2, D, 2] (uint8 or FP8) and
    ``k_rows`` [n, D] has the same dtype. A live row (block > 0) at position p writes its D
    bytes to lane p % 2 of slot p // 2: ``k_bytes[block, head, p // 2, :, p % 2] = row``. The
    other lane of the slot is not touched, so no gather and no merge are needed. For rows of
    distinct requests this leaves every byte of every block > 0 as ``_write_packed_k_bytes_one_pass``
    does. Two live rows that share a slot but not a lane are also both kept.

    Block 0 differs. The one-pass write puts the stored bytes of block-0 scratch back for padding
    and non-owned rows (block 0 unchanged); here those rows scatter zero bytes to
    [0, head, 0, :, 0], so that lane of block 0 reads zero afterwards. Nothing reads block 0 as
    data (its slots are masked), and zero is finite, so no NaN or inf byte can come out of the
    rows of dead requests. All dead rows write the same zeros to the same place.

    ``pre`` is a ``_decode_write_index`` bundle; without it the indices are computed here.
    """
    if pre is None:
        zeros = torch.zeros_like(blocks)
        live = blocks > 0
        odd = positions % 2 == 1
        index = (torch.where(live, blocks, zeros), heads, torch.where(live, positions // 2, zeros))
        lane = (live & odd).long()  # 0 for even positions and for dead rows
    else:
        live, index = pre["live"], pre["kidx"]
        if "lane" not in pre:  # built by the first layer of the group, reused by the others
            pre["lane"] = (live & pre["odd"]).long()
        lane = pre["lane"]
    rows = torch.where(live.unsqueeze(-1), k_rows, torch.zeros_like(k_rows))
    k_bytes[index[0], index[1], index[2], :, lane] = rows  # index_put_ with a slice over D


def _decode_write_index(slot_mapping, block_size, num_blocks, nkh, device):
    """Everything the decode K/V write needs from the slot mapping, as ``_write_kv`` computes it per layer.

    ``index`` is the (blocks, heads, positions) the V write and the two-pass K write use;
    ``kidx`` and ``take`` are the one-pass K write's slot index and lane mask (see
    ``_write_packed_k_bytes_one_pass``). All tensors are [nkh * n].
    """
    blocks, pos = paged_slot_indices(slot_mapping, block_size, num_blocks)
    heads = torch.arange(nkh, dtype=torch.long, device=device).repeat_interleave(slot_mapping.shape[0])
    blocks, positions = blocks.repeat(nkh), pos.repeat(nkh)
    zeros = torch.zeros_like(blocks)
    live = blocks > 0
    odd = positions % 2 == 1
    return {
        "blocks": blocks,
        "heads": heads,
        "positions": positions,
        "index": (blocks, heads, positions),
        "live": live,
        "odd": odd,
        "kidx": (torch.where(live, blocks, zeros), heads, torch.where(live, positions // 2, zeros)),
        "take": torch.stack((live & ~odd, live & odd), dim=1).unsqueeze(1),  # [n, 1, 2]
    }


def _write_packed_k_bytes_one_pass_hoisted(k_bytes, k_rows, pre):
    """``_write_packed_k_bytes_one_pass`` with the indices of ``_decode_write_index`` already built."""
    _merge_packed_k_slots(k_bytes, pre["kidx"], pre["take"], k_rows)


def _widen_block_table_for_packed_fp8(block_table, block_size, q_heads, s_active):
    """Pad a decode block table until the packed FP8 decode kernel can read it.

    The kernel resizes block_len so that blocks_per_batch fits its tiling, and
    the packed layout needs the resized block_len to stay >= 2. The runner
    trims Ergo's sliding-window tables to 24 blocks of 32 (s_prior 768), where
    it resizes to 1 for every batch size (NCC_INKI016 on device), while 32
    blocks (s_prior 1024) resize to 4. So widen the table in steps that keep
    s_prior a multiple of LNC * P_MAX (Ergo runs at LNC=2) until the bucket is
    viable. The extra entries point at the null block; the decode mask already
    hides every slot at or past a sequence's position, so they are never read
    into the result. Shapes are static per bucket, so warm-up and runtime agree.
    """
    rows, width = block_table.shape
    step = max(1, (2 * 128) // block_size)
    target = width
    for _ in range(16):
        if packed_fp8_viable_for_bucket(block_size, rows, q_heads, s_active, target * block_size):
            break
        target += step
    else:
        raise NotImplementedError(
            f"no packed FP8 decode width found from {width} blocks of {block_size} "
            f"(batch {rows}, {q_heads} query heads)"
        )
    if target == width:
        return block_table
    pad = torch.zeros(rows, target - width, dtype=block_table.dtype, device=block_table.device)
    return torch.cat((block_table, pad), dim=1)

# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo (ErgoForCausalLM) for Trainium 2.

Layout on one trn2.48xlarge (TP = 64 logical cores):

* Attention: TP head sharding, one Q head per core, KV heads copied 8x.
  Sliding-window layers (window 512, RoPE) and global layers (every 4th, no
  RoPE). The checkpoint's interleaved-pair RoPE is turned into the half-split
  RoPE the fork's kernels use by permuting each head's Q/K rows at load time
  (``_rope_perm``); q.k is unchanged by a shared permutation.
* Routed experts: expert parallel, 256 / TP experts per core, each expert whole,
  so its output RMSNorm runs locally. MXFP4 experts are stored as exact FP8 +
  one scale per output row (``mxfp4.py``).
* Shared expert and the layer-0 dense MLP: TP over the intermediate dim.
* Residual stream in fp32 with Ergo's sandwich norms and gated residual.
* Prefill runs sequence parallel (tokens split over cores between layers);
  decode keeps tokens replicated.

Reference for the maths: transformers ``models/ergo/modeling_ergo.py``.
"""

import hashlib
import logging
import math
import os

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.models.interfaces import SupportsEagle3

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.functional.attention.attention_decode import (
    packed_fp8_viable_for_bucket,
    scatter_packed_k,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.prefill_pack import pack_size
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import (
    ErgoConfig,
    decode_exact,
    decode_flat,
    embed_dtype,
    head_rows,
    last_layer_attn_only,
    prefill_global_flat,
    route_local,
)
from . import decode_exact as _decode_exact
from . import decode_opt as _decode_opt
from . import prefill_flat as _prefill_flat
from . import reduce as _reduce
from .moe import ErgoMoE, relu2
from .mxfp4 import expert_fp8_format

logger = logging.getLogger(__name__)

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_SHARD_LAYOUT = 2  # bump when a weight loader changes its output
_DCP_MASK_KEY = "_ergo_dcp_decode_mask"  # per-step cache inside attn_metadata
_DCP_FLAT_KEY = "_ergo_dcp_flat_decode"  # per-step cache inside attn_metadata (VLLM_NEURON_ERGO_DECODE_FLAT)
_DCP_EXACT_KEY = "_ergo_dcp_exact_work"  # per-step work lists of the exact decode kernel (VLLM_NEURON_ERGO_DECODE_EXACT)
# The decode kernel splits the table's slots over the 2 cores of an LNC 2 pair, and each core walks its half in flash tiles of 8,192
# slots. The loop bound only means something when a core has more than one tile, and the kernel refuses it unless a core's half is a
# whole number of tiles: the table must be wider than 16,384 slots and a multiple of 16,384.
_FLASH_ROUND_SLOTS = 2 * 8192
# nkilib 2.34 attention_block_tkg with CP and the loop bound (max_context_len): a call with 128 or more query rows (rows x the 8 heads
# gathered over the DCP group, so 16 rows at DCP 8) returns NaN, while 15 or fewer rows and the same call without the bound are right
# (test_nki_sim_decode_flat.py, strict xfail). Such a batch runs in calls of 8 rows (64 query rows) when the bound is used.
_BOUND_Q_ROWS_LIMIT = 128
_BOUND_CALL_ROWS = 8
# Global-layer prefill with a packed FP8 KV cache. On trn2 the KV-parallel segmented
# kernel's packed-FP8 read gave a degenerate first token for every prompt past the
# first 256 tokens (2026-12-13), while the same kernel on a BF16 cache is correct.
# With this switch on (default), prefill dequantizes the FP8 cache to a BF16
# standard-layout copy and runs the BF16 kernel: the attention reads the same values
# (FP8 -> BF16 is exact; the scale divides only when it is not 1). Off restores the
# packed-FP8 kernel read. Read once: a compiled graph keeps the path of its trace.
_FP8_PREFILL_BF16 = os.environ.get("VLLM_NEURON_ERGO_FP8_PREFILL_BF16", "1") == "1"
# With the BF16 prefill copy on, convert only the blocks the request's block table names
# (index_select, table remapped to arange) instead of the whole per-core pool. Output is
# identical: the kernel reads only table entries. Off by default until a device TTFT
# comparison shows a gain; a table as large as the pool is never gathered.
_FP8_PREFILL_GATHER = os.environ.get("VLLM_NEURON_ERGO_FP8_PREFILL_GATHER", "0") == "1"
# Decode writes one token per request, so no two live rows share a packed K slot and
# the two-parity write can be one gather and one scatter (byte-identical cache).
_FP8_DECODE_ONE_PASS = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_ONE_PASS", "1") == "1"
# The decode kernel hands back the new K/V rows already scaled. Clamp them to the
# largest finite FP8 value of the target before the cast, as the prefill write does:
# on trn2 (max finite 240) an unclamped |x| > 240 casts to a byte that the kernels
# read as inf/NaN, and that byte stays in the cache for every later read of the slot.
_FP8_DECODE_CLAMP = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_CLAMP", "1") == "1"
# Off by default. With the decode clamp on, do it without the float32 round trip where the
# result is byte-identical: clamp in the dtype the rows already have (BF16 / FP16 / FP32), or on
# the bytes of an FP8 row. Rows or limits the helper does not know keep the float32 path.
_FP8_DECODE_CLAMP_NARROW = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW", "0") == "1"
# Off by default. The write indices of a decode step (blocks, heads, positions, live, odd, take)
# depend only on the slot mapping, which the 16 global layers share. With this on, the first
# FP8 layer of a KV cache group builds them and stores them in the group's metadata dict under
# _WRITE_INDEX_KEY; the other layers reuse them. The written bytes do not change.
_FP8_DECODE_HOIST_INDEX = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX", "0") == "1"
_WRITE_INDEX_KEY = "_ergo_decode_write_index"  # per-step, per-KV-cache-group cache inside md
# Off by default, and not to be turned on before a device microbench (tools/fp8_write_bench.py):
# it writes one byte per K element at a stride of 2, which may lower to more or smaller DMA
# descriptors than the contiguous [n, D, 2] scatter it replaces. With this on, the decode K
# write of a packed cache is one scatter of the new bytes into their lanes, with no gather of
# the stored slot and no merge. Needs the one-pass switch on (decode rows of distinct requests).
_FP8_DECODE_LANE_SCATTER = os.environ.get("VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER", "0") == "1"
# On a device the decode K write of a packed FP8 global layer is a kernel
# (kernels/kv_write.py), not torch ops: the torch write made the compiler copy the K pool twice per step. 0 = torch write.
_KV_WRITE_KERNEL = os.environ.get("VLLM_NEURON_ERGO_KV_WRITE_KERNEL", "1") == "1"
# The kernel computes slot numbers on the chip, exact below 2^24 (the limit of ``decode_exact.why_not`` too); a larger pool
# keeps the torch write, whose graphs hold pool-sized copies.
_KV_WRITE_MAX_SLOTS = 1 << 24


def _diag_skip_kv_write(environ=os.environ) -> bool:
    """Timing experiments only: skip the K and V cache writes of every global layer in decode.

    ``VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE=1`` leaves the cache without the new token, so every
    output after the first decode step is wrong. It is refused unless
    ``VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT=1`` is also set, and then it logs a loud warning.
    Raises RuntimeError at import (the start of the server) when the second variable is missing.
    """
    if environ.get("VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE", "0") != "1":
        return False
    if environ.get("VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT", "0") != "1":
        raise RuntimeError(
            "VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE=1 makes every decode output wrong (the KV cache of the "
            "global layers is never written). It is for timing experiments only. Refusing to start; set "
            "VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT=1 as well if that is what you want."
        )
    banner = "!" * 78
    for line in (
        banner,
        "VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE=1: the K and V cache writes of the global layers are SKIPPED.",
        "WRONG OUTPUT: every token after the first decode step is garbage. Timing experiment only.",
        "Do not use any result of this server for accuracy, quality or a benchmark claim.",
        banner,
    ):
        logger.warning(line)
    return True


_DIAG_SKIP_KV_WRITE = _diag_skip_kv_write()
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

# nkilib's attention_block_tkg (Neuron SDK 2.34) on its DCP path exports the softmax statistics of one batch tile
# (_copy_and_export_softmax_stats) into a buffer sized for the whole per-core batch. When the per-core batch outgrows
# one tile (attention_tkg_utils.uses_batch_tiling: a 16 MiB SBUF budget over 8 bytes x q_head x s_active x the
# flash-attention tile of 8192 prior positions), the two shapes differ and tracing fails with "tensor_copy src and
# dst must have the same number of elements per partition". A speculative verify step runs num_seqs x (K + 1)
# one-token rows, so it calls the kernel on row chunks that each fit one tile.
_KERNEL_SBUF_BATCH_BUDGET = 16 * 1024 * 1024
_KERNEL_FA_TILE = 8 * 1024
_KERNEL_PMAX = 128


def verify_attn_mode() -> str:
    """How the DCP global layers run a speculative verify block: ``rows`` (default) or ``block``.

    ``rows``: B x S one-token rows, every row reads the whole local KV of its request.
    ``block``: B requests of S query tokens, one KV read and one merge per request (K01). Read at trace time;
    set ``VLLM_NEURON_ERGO_VERIFY_ATTN=block`` to switch it on once it has run on a device.
    """
    mode = os.environ.get("VLLM_NEURON_ERGO_VERIFY_ATTN", "rows")
    if mode not in ("rows", "block"):
        raise ValueError(f"VLLM_NEURON_ERGO_VERIFY_ATTN must be 'rows' or 'block', got {mode!r}")
    return mode


# nkilib's attention_block_tkg takes at most 8 new tokens per request (its docstring: S_tkg <= 8).
_BLOCK_VERIFY_MAX_S = 8
# With fewer than 4 DCP ranks attention_decode resolves the CP output collective to REDUCE_SCATTER, and nkilib 2.34's
# reduce-scatter combine is wrong for more than one query token per request (CPU simulator, test_nki_sim_verify_block.py); the all-to-all
# combine, used from 4 ranks, is right. Ergo serves DCP 8. Below 4 ranks the block stays rows.
_BLOCK_VERIFY_MIN_DCP = 4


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
    n = positions.view(B, S)[:, 0:1].to(torch.float32)  # prior tokens per line
    R = dcp_group.rank_in_group_tensor.to(torch.float32)
    vblock = block_size * W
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


def _checkpoint_fingerprint(path: str) -> str:
    """Short id of a checkpoint: its real path plus the size and mtime of its config and index."""
    h = hashlib.sha1(os.path.realpath(path).encode())
    for name in ("config.json", "model.safetensors.index.json"):
        f = os.path.join(path, name)
        if os.path.exists(f):
            st = os.stat(f)
            h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:10]


# =============================================================================
# Norms, gates, RoPE
# =============================================================================


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * weight.float() if weight is not None else x


class ErgoRMSNorm(nn.Module):
    """RMSNorm in fp32 with an fp32 weight (the checkpoint stores fp32)."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_fp32(x, self.weight, self.eps)


def _gate_loader(which: str) -> SafetensorsWeightLoader:
    """Ergo's residual gate ``a * branch + b * residual`` from the learned
    ``w``: ``a = sigmoid(w)``, ``b = sqrt(1 + a) * exp(-softplus(w) / 2)``.
    Both are constants, so they are computed once at load."""

    def transform(slices, rank):
        w = slices[0][:].to(torch.float64)
        a = torch.sigmoid(w)
        if which == "branch":
            return a.float()
        return (torch.sqrt(1.0 + a) * torch.exp(-0.5 * nn.functional.softplus(w))).float()

    return SafetensorsWeightLoader(transform=transform)


class ErgoResidualGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.branch = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.residual = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        set_weight_loader(self.branch, _gate_loader("branch"))
        set_weight_loader(self.residual, _gate_loader("residual"))

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.branch * branch + self.residual * residual


def _rope_perm(head_dim: int) -> torch.Tensor:
    """Interleaved pairs (0,1),(2,3),... -> halves: new j <- old 2j, new j+D/2 <- old 2j+1.

    Always on CPU: loaders are built in ``__init__``, which the runner calls
    under ``torch.device("meta")``. A meta index silently gives zeros.
    """
    cpu = torch.device("cpu")
    return torch.cat([torch.arange(0, head_dim, 2, device=cpu), torch.arange(1, head_dim, 2, device=cpu)])


def _rope_tables(theta: float, head_dim: int) -> tuple[torch.Tensor, ...]:
    """cos/sin of f_i * (1024 * h) and f_i * l, h, l in [0, 1024), made in float64.

    The device then only multiplies and adds table rows (angle addition), so
    positions up to 1M keep ~1e-7 phase error, like the reference's fp64
    angles, and no large-argument sin/cos runs on the device.
    """
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    idx = np.arange(1024, dtype=np.float64)[:, None]
    hi, lo = idx * 1024.0 * inv[None, :], idx * inv[None, :]
    return tuple(
        torch.tensor(t, dtype=torch.float32)
        for t in (np.cos(hi), np.sin(hi), np.cos(lo), np.sin(lo))
    )


class ErgoRotaryEmbedding(nn.Module):
    """Half-split cos/sin ``[T, head_dim]`` (``cat(freqs, freqs)`` layout).

    The tables are buffers (not module-level state) so torch.compile sees plain
    graph inputs and installs no guards on Python containers.
    """

    _NAMES = ("cos_hi", "sin_hi", "cos_lo", "sin_lo")

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.theta, self.head_dim = config.rope_theta, config.head_dim
        for name, t in zip(self._NAMES, _rope_tables(self.theta, self.head_dim)):
            self.register_buffer(name, t, persistent=False)

    def materialize(self) -> None:
        """(Re)build the tables as real CPU tensors. The runner builds the model
        on the meta device, so the buffers made in __init__ hold no data."""
        for name, t in zip(self._NAMES, _rope_tables(self.theta, self.head_dim)):
            setattr(self, name, t)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        pos = positions.to(torch.int64)
        hi = torch.clamp(torch.div(pos, 1024, rounding_mode="floor"), 0, 1023)
        lo = pos - hi * 1024
        ch, sh = self.cos_hi.index_select(0, hi), self.sin_hi.index_select(0, hi)
        cl, sl = self.cos_lo.index_select(0, lo), self.sin_lo.index_select(0, lo)
        cos = ch * cl - sh * sl
        sin = sh * cl + ch * sl
        cos = torch.cat((cos, cos), dim=-1)
        sin = torch.cat((sin, sin), dim=-1)
        return cos.to(dtype), sin.to(dtype)


# =============================================================================
# Attention
# =============================================================================


class ErgoAttention(nn.Module):
    """GQA 64 Q / 8 KV heads, head_dim 128, QK-norm, TP head sharding.

    Sliding layers: window 512, RoPE. Global layers: whole context, no RoPE
    (an identity rotation, cos=1 / sin=0, keeps one kernel path for both).
    """

    def __init__(self, config: ErgoConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.dtype = config.torch_dtype
        self.scaling = config.head_dim**-0.5
        self.eps = config.rms_norm_eps
        self.sliding_window = config.sliding_window if config.is_sliding(layer_idx) else None

        self.tp_group = get_tp_group()
        self.world_size = tp = self.tp_group.world_size
        nq, nkv = config.num_attention_heads, config.num_key_value_heads
        assert nq % tp == 0, f"{nq} Q heads do not split over TP={tp}"
        self.num_heads_per_rank = nq // tp
        if tp >= nkv:
            assert tp % nkv == 0
            self.num_kv_heads_per_rank = 1
            self.num_kv_replicas = tp // nkv
        else:
            assert nkv % tp == 0
            self.num_kv_heads_per_rank = nkv // tp
            self.num_kv_replicas = 1
        self.num_kv_groups = self.num_heads_per_rank // self.num_kv_heads_per_rank
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        self.qkv_split = [self.q_size, self.q_size + self.kv_size]

        # DCP: the TP ranks that share one KV head (consecutive ranks, the vLLM
        # DCP group) each keep 1/dcp of the tokens instead of a full copy.
        # Only global layers: vLLM keeps sliding-window KV replicated.
        from vllm.distributed.parallel_state import get_dcp_group

        dcp = get_dcp_group()
        self.dcp_size = dcp.world_size if self.sliding_window is None else 1
        self.dcp_group = dcp if self.dcp_size > 1 else None
        if self.dcp_size > 1:
            assert self.num_kv_replicas % self.dcp_size == 0

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        # Kernel-side gammas are bf16; the checkpoint's are fp32 (rounded once).
        self.q_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))

        # (cache dtype, packed K) when the runner binds this layer's FP8 cache as a
        # uint8 (or legacy BF16) carrier (--kv-cache-dtype-skip-layers); None otherwise.
        self._kv_view = None
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0
        # Packed FP8 K cache ([blocks, heads, block_size // 2, D, 2]); set by
        # bind_kv_cache from the cache shape (neuron_config fp8_packed_kv).
        self.fp8_packed = False
        # Dequantization scales for segmented_attention_cp: [128, 1], one
        # repeated scalar, applied as cached * scale (k_scale is the write-side
        # multiplier, so these are its reciprocal).
        self.k_dequant = None
        self.v_dequant = None
        self._setup_weight_loaders(nq, nkv)

    # The cache tensors are stored in _k_store / _v_store. A global layer with an FP8
    # cache is bound by the runner as a carrier of the same bytes, and k_cache /
    # v_cache reinterpret it here for the kernels (one bitcast per read, no reshape
    # after it). The default carrier is uint8, already in the FP8 shape (V and plain K
    # [nb, heads, block, D], packed K [nb, heads, block // 2, D, 2]): the bitcast is
    # same-width. The legacy carrier is bf16 ([nb, heads, block // 2, D]), which needs
    # a width-changing bitcast that the device compiler rejects at 2,048 or more
    # blocks. Writes never go through these properties: they stay on the carrier
    # (_write_kv_carrier), so the graph input keeps its dtype and no cache-sized
    # bitcast surrounds a write.
    @property
    def k_cache(self):
        c = self._k_store
        if c is None or self._kv_view is None:
            return c
        dtype, packed = self._kv_view
        if c.dtype == torch.uint8:
            # uint8 carrier: already the final shape ([nb, heads, block, D], packed K
            # [nb, heads, block // 2, D, 2]); a same-width bitcast.
            return c.view(dtype)
        if packed:
            # [nb, heads, block // 2, D] bf16 -> [.., D, 2] fp8: the trailing-dim
            # (add-dim) bitcast, with no reshape after it.
            return c.unsqueeze(-1).view(dtype)
        return self._as_rows(c).view(dtype)

    @k_cache.setter
    def k_cache(self, value):
        self._k_store = value

    @property
    def v_cache(self):
        c = self._v_store
        if c is None or self._kv_view is None:
            return c
        if c.dtype == torch.uint8:
            return c.view(self._kv_view[0])
        return self._as_rows(c).view(self._kv_view[0])

    @v_cache.setter
    def v_cache(self, value):
        self._v_store = value

    def _prefill_bf16_cache(self, k_cache, v_cache):
        """Packed FP8 global cache -> BF16 standard-layout K and V for the BF16 prefill kernel.

        K [nb, heads, block // 2, D, 2] (positions 2j, 2j + 1 in lanes 0, 1) becomes
        [nb, heads, block, D]; V [nb, heads, block, D] keeps its shape. The values are the
        stored FP8 values divided by the write-side scale, which is what the packed-FP8
        kernel dequantizes to (k_dequant = 1 / k_scale); FP8 -> BF16 is exact, so with a
        scale of 1 the kernel reads the same numbers. The copy is cache-sized and lives
        only for this layer's attention.
        """
        # Convert right after the read's same-width bitcast (elementwise); every reshape
        # is on the BF16 copy, never on an FP8 view of the cache.
        nb, heads, half, d, _ = k_cache.shape
        k, v = self._dequant(k_cache, self.k_scale_float), self._dequant(v_cache, self.v_scale_float)
        k = k.transpose(3, 4).reshape(nb, heads, half * 2, d)
        return k.contiguous(), v.contiguous()

    def _prefill_bf16_cache_for(self, k_cache, v_cache, block_table):
        """``_prefill_bf16_cache`` for the blocks of ``block_table`` only.

        Returns (k, v, table): the BF16 copy of the gathered blocks and the table remapped
        to index them (entry i of the flattened table -> row i; negative entries stay
        negative, read as the first block would be by ``clamp``). Shapes are static (the
        table's size), so the graph traces the same for every request. Falls back to the
        whole pool when the table has at least as many entries as the pool has blocks.
        """
        n = block_table.numel()
        if not _FP8_PREFILL_GATHER or n >= k_cache.shape[0]:
            k, v = self._prefill_bf16_cache(k_cache, v_cache)
            return k, v, block_table
        flat = block_table.reshape(-1).to(torch.int64)
        ids = flat.clamp(min=0)
        k, v = self._prefill_bf16_cache(k_cache.index_select(0, ids), v_cache.index_select(0, ids))
        rows = torch.arange(n, dtype=torch.int64, device=flat.device)
        table = torch.where(flat < 0, flat, rows).reshape(block_table.shape)
        return k, v, table.to(block_table.dtype)

    def _dequant(self, cache, scale: float):
        if scale != 1.0:
            return (cache.to(torch.float32) / scale).to(self.dtype)
        return cache.to(self.dtype)

    @staticmethod
    def _as_rows(c):
        """[nb, heads, block // 2, D] bf16 carrier -> [nb, heads, block, D // 2] bf16.

        A same-dtype reshape (the bytes are position-major), done BEFORE any dtype
        view so that no reshape follows a width-changing bitcast.
        """
        nb, h, half, d = c.shape
        return c.view(nb, h, half * 2, d // 2)

    def set_kv_cache_scales(self, k_scale: float, v_scale: float, device) -> None:
        """Set every form of the K/V cache scales together.

        k_scale / v_scale multiply K / V before the FP8 cast (write side);
        k_scale_float / v_scale_float fold the inverse into softmax_scale and
        W_out (decode, sliding prefill); k_dequant / v_dequant are the [128, 1]
        dequant tensors segmented_attention_cp multiplies the cache by (global
        prefill), i.e. 1 / scale. Any loader of calibrated scales must use this
        method so the forms cannot disagree. Scales are rounded to BF16 first and every
        form is derived from the rounded value. W_out = o_proj_weight / v_scale is still
        rounded to BF16 per element unless v_scale is a power of two (decode path).
        """
        # The write-side multiplier is a BF16 tensor (the kernels take it in BF16), so it is
        # the value every other form must be derived from: with a scale BF16 cannot hold
        # (0.7), write and read would otherwise disagree by up to 2^-9 relative.
        k_scale = float(torch.tensor(k_scale, dtype=torch.bfloat16))
        v_scale = float(torch.tensor(v_scale, dtype=torch.bfloat16))
        self.k_scale = torch.full((1, 1), k_scale, dtype=torch.bfloat16, device=device)
        self.v_scale = torch.full((1, 1), v_scale, dtype=torch.bfloat16, device=device)
        self.k_scale_float, self.v_scale_float = float(k_scale), float(v_scale)
        self.k_dequant = torch.full((128, 1), 1.0 / k_scale, dtype=torch.float32, device=device)
        self.v_dequant = torch.full((128, 1), 1.0 / v_scale, dtype=torch.float32, device=device)

    def _setup_weight_loaders(self, nq: int, nkv: int):
        D, hpr, kvpr = self.head_dim, self.num_heads_per_rank, self.num_kv_heads_per_rank
        reps, perm = self.num_kv_replicas, _rope_perm(self.head_dim)

        def qkv(slices, rank):
            # wqkv rows: [Q heads 0..63 | K heads 0..7 | V heads 0..7], each 128 rows.
            w = slices[0]
            q0 = rank * hpr
            kv0 = (rank // reps) * kvpr if reps > 1 else rank * kvpr
            q = w[q0 * D : (q0 + hpr) * D, :]
            k = w[(nq + kv0) * D : (nq + kv0 + kvpr) * D, :]
            v = w[(nq + nkv + kv0) * D : (nq + nkv + kv0 + kvpr) * D, :]
            q = q.reshape(hpr, D, -1)[:, perm].reshape(hpr * D, -1)
            k = k.reshape(kvpr, D, -1)[:, perm].reshape(kvpr * D, -1)
            return torch.cat([q, k, v], dim=0).t().contiguous()

        def o_proj(slices, rank):
            # wo [H, nq*D]: this rank's heads are input columns.
            return slices[0][:, rank * hpr * D : (rank + 1) * hpr * D].t().contiguous()

        def qk_norm(slices, rank):
            return slices[0][:][perm].to(self.dtype)

        set_weight_loader(self.qkv_proj_weight, SafetensorsWeightLoader(transform=qkv))
        set_weight_loader(self.o_proj_weight, SafetensorsWeightLoader(transform=o_proj))
        set_weight_loader(self.q_norm_weight, SafetensorsWeightLoader(transform=qk_norm))
        set_weight_loader(self.k_norm_weight, SafetensorsWeightLoader(transform=qk_norm))

    # -- helpers --------------------------------------------------------------

    def _rope(self, position_embeddings):
        cos, sin = position_embeddings
        if self.sliding_window is None:  # global layer: no RoPE
            return torch.ones_like(cos), torch.zeros_like(sin)
        return cos, sin

    def _hoisted_write_index(self, md, slot_mapping, block_size: int):
        """The write indices of this step, computed once per KV cache group and shared by its layers.

        ``md`` is the metadata dict the runner hands to every layer of one KV cache group,
        so a bundle stored in it under a private key (as the DCP mask is stored in
        attn_metadata) is built by the first layer and reused by the other layers of the group.
        The key holds what the indices depend on besides the slot mapping.
        """
        view = getattr(self, "_kv_view", None)
        num_blocks = (self._k_store if view is not None else self.k_cache).shape[0]
        nkh = self.num_kv_heads_per_rank
        shared = md.get(_WRITE_INDEX_KEY)
        if shared is None:
            shared = md[_WRITE_INDEX_KEY] = {}
        key = (num_blocks, block_size, nkh)
        bundle = shared.get(key)
        if bundle is None:
            bundle = shared[key] = _decode_write_index(
                slot_mapping, block_size, num_blocks, nkh, slot_mapping.device
            )
        return bundle

    def _decode_write(self, k_rows, v_rows, md, slot_mapping, block_size: int, S: int, fp8_kv: bool):
        """The cache write of a decode step (one token per request when S == 1)."""
        if _DIAG_SKIP_KV_WRITE and getattr(self, "sliding_window", None) is None:
            return  # timing experiment: no K or V write on a global layer (output is wrong)
        write_index = None
        if _FP8_DECODE_HOIST_INDEX and fp8_kv:
            write_index = self._hoisted_write_index(md, slot_mapping, block_size)
        self._write_kv(
            k_rows, v_rows, slot_mapping, block_size, prescaled=fp8_kv, one_row_per_slot=(S == 1),
            write_index=write_index,
        )

    def _write_kv(
        self, k, v, slot_mapping, block_size: int, prescaled: bool = False, one_row_per_slot: bool = False,
        write_index=None,
    ):
        """Write rows in head-major (head, token) order into the paged cache.

        one_row_per_slot: the caller guarantees one token per request (decode), so a
        packed K slot gets at most one live row and the one-pass K write is exact.
        write_index: the indices of this step from ``_decode_write_index`` (hoisted); None
        computes them here from slot_mapping.
        """
        nkh, D = self.num_kv_heads_per_rank, self.head_dim
        view = getattr(self, "_kv_view", None)  # (dtype, packed) of a carrier
        cache_dtype = view[0] if view is not None else self.k_cache.dtype
        if cache_dtype in _FP8_DTYPES and not prescaled:
            k_flat = (k.reshape(-1, D) * self.k_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
            v_flat = (v.reshape(-1, D) * self.v_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
        elif cache_dtype in _FP8_DTYPES and _FP8_DECODE_CLAMP and _FP8_DECODE_CLAMP_NARROW:
            k_flat = _clamp_rows_narrow(k.reshape(-1, D), FP8_CLAMP_MAX)
            v_flat = _clamp_rows_narrow(v.reshape(-1, D), FP8_CLAMP_MAX)
        elif cache_dtype in _FP8_DTYPES and _FP8_DECODE_CLAMP:
            # Prescaled rows (decode): no scale, but the same saturation. Through float32
            # so rows that come back as FP8 already are clamped by value, not by byte.
            k_flat = k.reshape(-1, D).float().clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
            v_flat = v.reshape(-1, D).float().clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
        else:
            k_flat, v_flat = k.reshape(-1, D), v.reshape(-1, D)
        if write_index is not None:
            index = write_index["index"]
        else:
            num_blocks = (self._k_store if view is not None else self.k_cache).shape[0]
            blocks, pos = paged_slot_indices(slot_mapping, block_size, num_blocks)
            heads = torch.arange(nkh, dtype=torch.long, device=k.device).repeat_interleave(
                slot_mapping.shape[0]
            )
            index = (blocks.repeat(nkh), heads, pos.repeat(nkh))
        if view is not None:
            self._write_kv_carrier(k_flat, v_flat, index, one_row_per_slot, write_index)
            return
        self.v_cache.index_put_(index, v_flat.to(self.v_cache.dtype))
        if self.fp8_packed:
            # A plain FP8 cache (FP8-only buffer, or VLLM_NEURON_FP8_KV_CARRIER=separate_fp8).
            # The one-pass write only gathers, selects and scatters, so it works on FP8
            # elements as on bytes.
            if one_row_per_slot and self._k_write_by_kernel(k_flat, nkh):
                self._write_packed_k_kernel(k_flat, slot_mapping, block_size)
            elif one_row_per_slot and _FP8_DECODE_ONE_PASS and _FP8_DECODE_LANE_SCATTER:
                _write_packed_k_bytes_lane_scatter(
                    self.k_cache, k_flat.to(self.k_cache.dtype), *index, pre=write_index
                )
            elif one_row_per_slot and _FP8_DECODE_ONE_PASS and write_index is not None:
                _write_packed_k_bytes_one_pass_hoisted(
                    self.k_cache, k_flat.to(self.k_cache.dtype), write_index
                )
            elif one_row_per_slot and _FP8_DECODE_ONE_PASS:
                _write_packed_k_bytes_one_pass(self.k_cache, k_flat.to(self.k_cache.dtype), *index)
            else:
                _write_packed_k(self.k_cache, k_flat.to(self.k_cache.dtype), *index)
        else:
            self.k_cache.index_put_(index, k_flat.to(self.k_cache.dtype))

    def _k_write_by_kernel(self, k_flat, nkh: int) -> bool:
        """Whether the decode K write of this layer is ``kernels/kv_write.py`` (a device, one KV head, a plain FP8 pool).

        Written as torch ops the packed K write made the device compiler lay the K pool out again twice around the
        scatter; the kernel writes the pool as it is bound."""
        from vllm_neuron.utils.neuron_utils import can_run_kernel

        return (
            _KV_WRITE_KERNEL
            and getattr(self, "sliding_window", None) is None
            and nkh == 1
            and self.k_cache.dtype in _FP8_DTYPES
            and self.k_cache.dim() == 5
            and self.k_cache.shape[0] * self.k_cache.shape[2] * 2 < _KV_WRITE_MAX_SLOTS
            and can_run_kernel(k_flat)
        )

    def _write_packed_k_kernel(self, k_flat, slot_mapping, block_size: int):
        """Write the K rows (one per request) into their lanes of the packed pool, in place, through the kernel."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        from .kernels.kv_write import kv_write_packed_k_kernel

        pool = self.k_cache
        num_blocks = pool.shape[0]
        blocks, pos = paged_slot_indices(slot_mapping, block_size, num_blocks)
        slot = torch.where(blocks > 0, blocks.to(torch.int32) * block_size + pos.to(torch.int32), -1)
        rows = k_flat.to(pool.dtype).view(torch.uint8)
        wrap_nki(kv_write_packed_k_kernel)[get_logical_nc_config()](
            K=pool, k_new=rows, slot=slot.reshape(-1, 1).to(torch.int32)
        )

    def _write_kv_carrier(self, k_flat, v_flat, index, one_row_per_slot: bool = False, write_index=None):
        """Write into a carrier-bound FP8 cache (uint8 or BF16) at the carrier level.

        The cache is never reinterpreted as FP8 on the write path: only the new rows
        are (T x D bytes), bitcast to the BF16 words that hold them and index_put_
        onto the graph input, as a BF16 layer does. So the traced graph has no
        cache-sized dtype view around the write, and the mutated input stays the
        bf16 tensor the runner bound.
        """
        dtype, packed = self._kv_view
        if self._k_store.dtype == torch.uint8:
            # uint8 carrier: the new rows are bitcast to uint8 (same width) and written
            # onto the graph input as it is bound; the cache is never viewed.
            self._v_store.index_put_(index, v_flat.to(dtype).view(torch.uint8))
            if packed:
                one_pass = one_row_per_slot and _FP8_DECODE_ONE_PASS
                if one_pass and _FP8_DECODE_LANE_SCATTER:
                    _write_packed_k_bytes_lane_scatter(
                        self._k_store, k_flat.to(dtype).view(torch.uint8), *index, pre=write_index
                    )
                    return
                if one_pass and write_index is not None:
                    _write_packed_k_bytes_one_pass_hoisted(
                        self._k_store, k_flat.to(dtype).view(torch.uint8), write_index
                    )
                    return
                write = _write_packed_k_bytes_one_pass if one_pass else _write_packed_k_bytes
                write(self._k_store, k_flat.to(dtype).view(torch.uint8), *index)
            else:
                self._k_store.index_put_(index, k_flat.to(dtype).view(torch.uint8))
            return
        self._as_rows(self._v_store).index_put_(index, v_flat.to(dtype).view(torch.bfloat16))
        if packed:
            _write_packed_k_words(self._k_store, k_flat.to(dtype), *index)
        else:
            self._as_rows(self._k_store).index_put_(
                index, k_flat.to(dtype).view(torch.bfloat16)
            )

    # -- forward --------------------------------------------------------------

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata, is_decode):
        if is_decode:
            return self.forward_decode(hidden_states, positions, position_embeddings, attn_metadata)
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(self, hidden_states, position_embeddings, attn_metadata):
        md = attn_metadata[self.layer_name]
        if md.get("prefill_query_lens") is not None and self.sliding_window and self.num_kv_heads_per_rank != 1:
            raise RuntimeError("a packed prefill chunk needs one KV head per core in the sliding-window layers")
        tokens = hidden_states.shape[0]
        cos, sin = self._rope(position_embeddings)

        qkv = NF.qkv_proj(
            hidden=hidden_states.to(self.dtype).unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_heads_per_rank,
            num_kv_heads=self.num_kv_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.eps,
            qk_norm_pre_rope_q_gamma=self.q_norm_weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm_weight.view(1, -1),
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)
        q = q.view(tokens, self.num_heads_per_rank, self.head_dim).transpose(0, 1)
        k = k.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)

        self._write_kv(k, v, md["slot_mapping"], md["block_size"])

        kv_segment_size = md.get("kv_segment_size")
        if self.dcp_size > 1:
            # Non-owned tokens were written to the null block (slot mapping);
            # attend gathered Q heads to the local token shard, LSE-merge.
            prior = md.get("cached_seq_len")
            if self.fp8_packed and (self.k_dequant is None or self.v_dequant is None):
                raise RuntimeError(
                    "packed FP8 KV cache without dequant scales; set them with set_kv_cache_scales"
                )
            if prefill_global_flat() and self._flat_prefill_fits(md, tokens):
                out = self._flat_prefill_out(q, md, prior, tokens)
                return self._prefill_o_proj(out)
            if md.get("prefill_query_lens") is not None:
                raise RuntimeError(
                    "a packed prefill chunk (VLLM_NEURON_PREFILL_PACK) needs the flat prefill path of the global "
                    "layers: set VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1 and keep the request tables within the flat "
                    "key buffer"
                )
            k_cache, v_cache, fp8_packed = self.k_cache, self.v_cache, self.fp8_packed
            block_tables = md["block_table_tensor"]
            if fp8_packed and _FP8_PREFILL_BF16:
                k_cache, v_cache, block_tables = self._prefill_bf16_cache_for(
                    k_cache, v_cache, block_tables
                )
                fp8_packed = False
            out = NF.segmented_attention_cp(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                block_tables=block_tables,
                prior_tokens=prior // self.dcp_size if prior is not None else None,
                block_size=md["block_size"],
                cp_rank=self.dcp_group.rank_in_group_tensor.reshape(1, 1).to(torch.int32),
                cp_world_size=self.dcp_size,
                cp_kv_cache_interleave_size=md["block_size"],
                cp_group=self.dcp_group,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
                fp8_packed=fp8_packed,
                k_scale=self.k_dequant if fp8_packed else None,
                v_scale=self.v_dequant if fp8_packed else None,
            )
        elif md.get("prefill_query_lens") is not None and self.sliding_window:
            # a packed chunk: the rows of several requests, each over the blocks of its own window
            if self.fp8_packed:
                raise RuntimeError("a packed prefill chunk needs a BF16 cache in the sliding-window layers")
            out = _prefill_flat.flat_window_prefill(
                q, self.k_cache, self.v_cache, md["block_table_tensor"], md["prefill_prior_tokens"],
                md["prefill_query_lens"], md["block_size"], self.sliding_window, self.scaling / self.k_scale_float,
            )
            if self.v_scale_float != 1.0:
                out = out / self.v_scale_float
        elif kv_segment_size:
            out = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=md["block_table_tensor"],
                prior_tokens=md.get("cached_seq_len"),
                block_size=md["block_size"],
                kv_segment_size=kv_segment_size,
                scale=self.scaling / self.k_scale_float,
                sliding_window=self.sliding_window,
                tp_q=True,
                tp_out=True,
                fp8_packed=self.fp8_packed,
            )
            if self.v_scale_float != 1.0:
                out = out / self.v_scale_float
        else:
            k = k.repeat_interleave(self.num_kv_groups, dim=0)
            v = v.repeat_interleave(self.num_kv_groups, dim=0)
            out = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )

        return self._prefill_o_proj(out)

    def _prefill_o_proj(self, out):
        out = NF.o_proj(out.unsqueeze(0), self.o_proj_weight, None).squeeze(0)
        if self.world_size > 1:
            out = _reduce.reduce_scatter(self.tp_group, out, is_decode=False, dim=0)
        return out

    def _flat_prefill_fits(self, md, tokens) -> bool:
        """Whether the flat key buffer of this chunk fits the library kernel (shapes are static).

        The gathered query heads map to the KV heads by blocks, which holds for one KV head per core (the served
        layout); any other layout keeps the segmented kernel."""
        if self.num_kv_heads_per_rank != 1:
            return False
        tables = md["block_table_tensor"]
        n = md["prefill_query_lens"].shape[0] if md.get("prefill_query_lens") is not None else 1
        return _prefill_flat.eligible(n, tables.shape[1], md["block_size"], self.num_heads_per_rank * self.dcp_size)

    def _flat_prefill_out(self, q, md, prior, tokens):
        """Global-layer prefill attention over a flat key buffer (``prefill_flat.py``); ``q`` [Nh, S, D].

        One request per chunk unless the metadata carries ``prefill_query_lens`` ([R] rows per request, in
        order; ``block_table_tensor`` [R, NB] and ``cached_seq_len`` [R] then hold one entry per request).
        """
        if self.fp8_packed and (self.k_dequant is None or self.v_dequant is None):
            raise RuntimeError("packed FP8 KV cache without dequant scales; set them with set_kv_cache_scales")
        tables = md["block_table_tensor"]
        q_lens = md.get("prefill_query_lens")
        if q_lens is None:
            tables = tables[:1]
            q_lens = torch.full((1,), tokens, dtype=torch.int64, device=q.device)
            prior = torch.zeros(1, dtype=torch.int64, device=q.device) if prior is None else prior.reshape(-1)[:1]
        else:
            prior = md.get("prefill_prior_tokens")
            if prior is None:
                prior = torch.zeros_like(q_lens)
        return _prefill_flat.flat_global_prefill(
            q, self.k_cache, self.v_cache, tables, prior, q_lens, md["block_size"],
            self.dcp_group.rank_in_group_tensor, self.dcp_size, self.dcp_group, self.scaling,
            to_bf16=self._prefill_bf16_cache if self.fp8_packed else None,
        )

    def _dcp_decode_mask(self, positions, attn_metadata, B, S, block_size, s_prior):
        """Prior-slot mask for this rank's interleaved token shard; shared by
        all global layers of a step (same positions and table geometry)."""
        mask = attn_metadata.get(_DCP_MASK_KEY)
        if mask is not None:
            return mask
        local_filled, owner = _dcp_row_state(positions, B, S, block_size, self.dcp_size, self.dcp_group)
        mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S).to(torch.float32),
            bs=B,
            q_head=self.num_heads_per_rank * self.dcp_size,
            s_active=S,
            s_prior=s_prior,
            start_pos=None,
            block_len=block_size,
            local_filled_slots=local_filled,
            dcp_active_mask=owner,
        )
        attn_metadata[_DCP_MASK_KEY] = mask
        return mask

    def _dcp_flat_state(self, positions, attn_metadata, B, S, block_size):
        """Inputs of the flat decode graph, shared by all global layers of a step: the rows' filled slots, the owner
        gate, and the loop bound ``max_context_len`` (int32 [1]).

        The bound is the same on every rank: the slots the longest row would fill if its block ended on this
        rank's last block. It never falls below a rank's real fill, so no row loses a key."""
        state = attn_metadata.get(_DCP_FLAT_KEY)
        if state is not None:
            return state
        local_filled, owner = _dcp_row_state(positions, B, S, block_size, self.dcp_size, self.dcp_group)
        n = positions.view(B, S)[:, 0:1].to(torch.float32)
        vblock = block_size * self.dcp_size
        bound = (torch.div(n + (vblock - 1), vblock, rounding_mode="trunc") * block_size).max()
        state = (local_filled, owner, bound.to(torch.int32).view(1))
        attn_metadata[_DCP_FLAT_KEY] = state
        return state

    def _dcp_verify_masks(self, positions, attn_metadata, chunks, B, S, block_size, s_prior):
        """Masks of a verify block of S tokens per request, one per kernel call (``chunks`` requests each).

        Same ownership rule as ``_dcp_decode_mask``, per query token instead of per row: query j of request b sits at
        position n + j, reads this rank's slots below ``local_filled[b, j]`` and gates its own active token by
        ``owner[b, j]``. The block layout of the s_prior axis depends on the call's batch, so each call gets its own
        mask. Shared by all global layers of a step.
        """
        key = f"{_DCP_MASK_KEY}_block_{S}_" + "_".join(map(str, chunks))
        cached = attn_metadata.get(key)
        if cached is not None:
            return cached
        W = self.dcp_size
        R = self.dcp_group.rank_in_group_tensor.to(torch.float32)
        pos = positions.view(B, S).to(torch.float32)
        vblock = block_size * W
        full = torch.div(pos, vblock, rounding_mode="trunc")
        rem = pos - full * vblock
        local_filled = full * block_size + torch.clamp(rem - R * block_size, min=0, max=block_size)
        owner = (torch.div(rem, block_size, rounding_mode="trunc") % W == R).float()
        masks, i = [], 0
        for n in chunks:
            masks.append(
                NF.gen_dcp_verify_mask(
                    local_filled[i : i + n],
                    owner[i : i + n],
                    bs=n,
                    q_head=self.num_heads_per_rank * W,
                    s_active=S,
                    s_prior=s_prior,
                    block_len=block_size,
                )
            )
            i += n
        attn_metadata[key] = masks
        return masks

    def _write_block_kv(self, hidden_states, slot_mapping, block_size):
        """K/V of every token of a verify block, written before any row reads.

        Global layers only (no RoPE). Same maths as the decode kernel's K/V:
        projection, then the per-head RMSNorm of K in fp32. Under DCP the slot
        mapping sends a token to the null block on every rank but its owner.
        """
        assert self.sliding_window is None, "row verify is for the global (NoPE) layers"
        q, kv = self.q_size, self.kv_size
        x = hidden_states.to(self.dtype)
        k = x @ self.qkv_proj_weight[:, q : q + kv]
        v = x @ self.qkv_proj_weight[:, q + kv :]
        k32 = k.float()
        k32 = k32 * torch.rsqrt(k32.pow(2).mean(-1, keepdim=True) + self.eps)
        k = (k32 * self.k_norm_weight.float().view(-1)).to(self.dtype)
        self._write_kv(k, v, slot_mapping, block_size)

    def forward_decode(self, hidden_states, positions, position_embeddings, attn_metadata):
        decode_exact()  # raises when VLLM_NEURON_ERGO_DECODE_EXACT=1 is set without VLLM_NEURON_ERGO_DECODE_FLAT=1
        md = attn_metadata[self.layer_name]
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]
        block_table = md["block_table_tensor"]
        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S = tokens // B
        assert tokens == B * S
        if self.fp8_packed and self.dcp_size == 1:
            # Sliding-window layers: the trimmed table (768 tokens) is too narrow
            # for the packed FP8 kernel. Global (DCP) layers use the 64K/256K
            # decode_context_length_buckets, which are viable; widening them would
            # also have to widen the shared DCP decode mask, so it is not done here.
            block_table = _widen_block_table_for_packed_fp8(
                block_table, block_size, self.num_heads_per_rank, S
            )
        half_d = self.head_dim // 2

        # DCP keeps one active token per decode row: its prior-slot mask and its
        # owner gate are per row. A speculative verify block (S > 1 tokens per
        # request) therefore runs as B * S rows of one token, each with its own
        # position and its request's block table. All rows' K/V go to the cache
        # first, so row j reads rows 0..j-1 of its block as prior tokens.
        #
        # K01: with VLLM_NEURON_ERGO_VERIFY_ATTN=block the block stays B requests of S tokens (S <= 8): one call
        # reads each request's KV once and merges once, instead of S times. The block's K/V are still written
        # first, so a later token reads the earlier ones from the cache exactly as a row does.
        verify = self.dcp_size > 1 and S > 1
        block = (
            verify
            and verify_attn_mode() == "block"
            and S <= _BLOCK_VERIFY_MAX_S
            and self.dcp_size >= _BLOCK_VERIFY_MIN_DCP
        )
        rows = verify and not block
        if verify:
            self._write_block_kv(hidden_states, slot_mapping, block_size)
        if rows:
            block_table = block_table.repeat_interleave(S, dim=0)
            B, S = B * S, 1

        cos, sin = self._rope(position_embeddings)
        cos_k = cos[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
        sin_k = sin[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)

        pos_ids = positions.view(1, B * S)
        start_pos = None
        if self.sliding_window is not None:
            # The runner trimmed this layer's block table to the window and
            # gives the per-sequence offset of the first kept block.
            off = md.get("swa_kv_pos_offset")
            if off is not None:
                pos_ids = pos_ids - off.view(B, 1).expand(B, S).reshape(1, B * S)
                pos_ids = torch.clamp(pos_ids, min=0)
            start_pos = torch.clamp(pos_ids - self.sliding_window + 1, min=0)
        pos_k = pos_ids.view(B, S).to(torch.float32)
        swa_k = start_pos.view(B, S).to(torch.float32) if start_pos is not None else None
        mask = sink = None
        s_prior = block_table.shape[1] * block_size
        # Verify rows can outgrow one kernel batch tile (see dcp_row_chunks): run them in row chunks.
        # Every row only reads the cache here (update_cache=False, the block's K/V are already written), so the
        # chunks are independent and their outputs ([rows, hidden] each) concatenate in row order. A block of
        # S tokens per request is chunked by requests with the same rule (s_active = S).
        chunks = [B]
        if rows or block:
            chunks = dcp_row_chunks(B, self.num_heads_per_rank * self.dcp_size, s_prior, s_active=S)
        masks = None
        owner_k = ctx_bound = None
        exact = False
        # VLLM_NEURON_ERGO_DECODE_FLAT: a one-token row (plain decode, or a verify block run as rows) reads the full-width
        # table with the prior mask built on the chip from its own filled-slot count, and the flash loop stops after the
        # tiles the longest row fills. The graph no longer depends on the context bucket.
        flat = self.dcp_size > 1 and S == 1 and not block and decode_flat()
        if self.dcp_size > 1:
            assert S == 1 or block, "DCP decode takes one token per row"
            if block:
                masks = self._dcp_verify_masks(positions, attn_metadata, chunks, B, S, block_size, s_prior)
            elif flat:
                pos_k, owner_k, bound = self._dcp_flat_state(positions, attn_metadata, B, S, block_size)
                exact = self._decode_exact_applies(block_size, block_table)
                if exact:
                    pass  # our kernel takes the rows whole: no loop bound, no calls of 8 rows
                elif s_prior > _FLASH_ROUND_SLOTS and s_prior % _FLASH_ROUND_SLOTS == 0:
                    ctx_bound = bound
                    heads = self.num_heads_per_rank * self.dcp_size
                    if max(chunks) * heads >= _BOUND_Q_ROWS_LIMIT:
                        # The kernel's loop bound gives NaN once a call holds 128 query rows (see the note at the constant):
                        # run the batch in calls of _BOUND_CALL_ROWS rows. Rows are independent, so the answer is the same.
                        chunks = [_BOUND_CALL_ROWS] * (B // _BOUND_CALL_ROWS) + ([B % _BOUND_CALL_ROWS] if B % _BOUND_CALL_ROWS else [])
            else:
                mask = self._dcp_decode_mask(positions, attn_metadata, B, S, block_size, s_prior)
            if not flat:
                pos_k = None  # the full mask replaces on-chip mask generation
            # A rank can hold no keys yet (fewer than block * (dcp - 1) tokens):
            # its softmax max is -inf and the merge turns that into NaN. A sink
            # logit of -1e4 gives every rank a finite max and adds exp(-1e4 - m)
            # = 0 (fp32) to every real sum, so it changes nothing else.
            sink = torch.full(
                (self.num_heads_per_rank * self.dcp_size, 1), -1e4,
                dtype=self.dtype, device=hidden_states.device,
            )

        view = getattr(self, "_kv_view", None)
        fp8_kv = (view[0] if view is not None else self.k_cache.dtype) in _FP8_DTYPES
        # One KV head per core: drop the head dim (packed K is one dim higher).
        assert self.num_kv_heads_per_rank == 1, "decode path assumes 1 KV head per core"

        if exact:
            # VLLM_NEURON_ERGO_DECODE_EXACT: our own attention over the rows' own pages (decode_exact.py). The new
            # rows are written before the kernel reads the pool (see _decode_exact_out).
            write = None if verify else (
                lambda k_rows, v_rows: self._decode_write(k_rows, v_rows, md, slot_mapping, block_size, S, fp8_kv)
            )
            out = self._decode_exact_out(
                hidden_states.to(self.dtype).view(B, hidden), block_table, pos_k, owner_k, fp8_kv, block_size,
                attn_metadata, write,
            )
            if self.world_size > 1:
                out = _reduce.all_reduce(self.tp_group, out, is_decode=True)
            return out

        # One KV head per core: drop the head dim (packed K is one dim higher).
        k_cache, v_cache = self._squeezed_pools(False)
        x3 = hidden_states.to(self.dtype).view(B, S, hidden)
        table = block_table.to(torch.int32)
        if len(chunks) == 1:  # one call, unsliced: the plain decode graph stays as it was
            out, K_new, V_new = self._attention_decode_call(
                x3, cos_k, sin_k, table, masks[0] if masks else mask, pos_k, swa_k, sink, k_cache, v_cache, fp8_kv,
                owner_k, ctx_bound,
            )
        else:
            outs, ks, vs, i = [], [], [], 0
            for c, n in enumerate(chunks):
                j = i + n
                part, k_part, v_part = self._attention_decode_call(
                    x3[i:j], cos_k[:, i:j], sin_k[:, i:j], table[i:j],
                    masks[c] if masks else (None if mask is None else mask[:, i:j]),
                    None if pos_k is None else pos_k[i:j],
                    None if swa_k is None else swa_k[i:j],
                    sink, k_cache, v_cache, fp8_kv,
                    None if owner_k is None else owner_k[i:j], ctx_bound,
                )
                outs.append(part)
                ks.append(k_part)
                vs.append(v_part)
                i = j
            out = torch.cat(outs, dim=0)
            if not verify:  # plain decode in chunks (flat decode): the new tokens of every chunk, in row order
                K_new, V_new = torch.cat(ks, dim=1), torch.cat(vs, dim=0)
        if not verify:  # a verify block already wrote its K/V before the read
            # New tokens: K_new [D, B, S], V_new [B, 1, S, D] -> rows in (b, s) order.
            k_rows = K_new.permute(1, 2, 0).reshape(B * S, self.head_dim)
            v_rows = V_new.reshape(B * S, self.head_dim)
            self._decode_write(k_rows, v_rows, md, slot_mapping, block_size, S, fp8_kv)
        if self.world_size > 1:
            out = _reduce.all_reduce(self.tp_group, out, is_decode=True)
        return out

    def _decode_pools(self, exact: bool):
        """The K and V pools a decode step hands to its attention kernel.

        Our own kernel (``exact``) takes a uint8 carrier as it is bound and treats the bytes as FP8 only inside, after the
        load into on-chip memory. An FP8 view of the graph input here would be materialised by the device compiler as a
        copy of the whole pool (K and V: 3.6 GiB per global layer at 464,359 pages), because the same graph writes the pool
        after the read. The library kernel is still given the FP8 view it requires."""
        if exact and getattr(self, "_kv_view", None) is not None and self._k_store.dtype == torch.uint8:
            return self._k_store, self._v_store
        return self.k_cache, self.v_cache  # one bitcast each for a carrier layer

    def _squeezed_pools(self, exact: bool):
        """``_decode_pools`` without the head dimension: one KV head per core (packed K is one dim higher)."""
        k_cache, v_cache = self._decode_pools(exact)
        if k_cache.dim() == (5 if self.fp8_packed else 4):
            k_cache = k_cache.squeeze(1)
        if v_cache.dim() == 4:
            v_cache = v_cache.squeeze(1)
        return k_cache, v_cache

    def _decode_exact_applies(self, block_size: int, block_table) -> bool:
        """Whether this global layer's flat decode step takes our own kernel (VLLM_NEURON_ERGO_DECODE_EXACT); else the
        library path stays. One KV head per core, a global layer, and a cache the kernel's page layout fits."""
        if not decode_exact() or self.sliding_window is not None or self.num_kv_heads_per_rank != 1:
            return False
        view = getattr(self, "_kv_view", None)
        pages = (self._k_store if view is not None else self.k_cache).shape[0]
        return _decode_exact.eligible(
            block_size, self.head_dim, self.num_heads_per_rank * self.dcp_size, block_table.shape[1], self.fp8_packed,
            pages,
        )

    def _decode_exact_out(
        self, x, block_table, local_filled, owner, fp8_kv, block_size, attn_metadata, write=None
    ):
        """Attention block of one flat decode step on our kernel: returns the output ``[B, hidden]`` before the TP
        reduction. See decode_exact.py for the steps.

        ``write(k_rows, v_rows)`` stores the step's new token in the cache. It runs BEFORE the kernel reads the pool, and
        the kernel reads the pool as the write left it. The result is the same: the kernel masks every slot at or past a
        row's fill, and the new token's slot is at the fill. In the traced graph the read then follows the write on the
        same buffer (the order every layer of a BF16 pool already has, one layer reading the previous layer's write);
        a read of the bound input followed by a write to it made the device compiler copy the whole FP8 pool."""
        from vllm_neuron.functional.attention.attention_decode import _torch_rms_norm_heads

        B, D, hpr = x.shape[0], self.head_dim, self.num_heads_per_rank
        q, k, v = torch.tensor_split(x @ self.qkv_proj_weight, self.qkv_split, dim=-1)
        q = _torch_rms_norm_heads(q.reshape(B, hpr, D), self.eps, self.q_norm_weight)
        k = _torch_rms_norm_heads(k.reshape(B, D), self.eps, self.k_norm_weight)
        v = v.reshape(B, D)
        f8 = None
        if fp8_kv:
            view = getattr(self, "_kv_view", None)
            f8 = view[0] if view is not None else self.k_cache.dtype
            k_rows = (k * self.k_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)  # scaled, as the library kernel returns it
            v_rows = (v * self.v_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
            k_new, v_new = k_rows.to(f8).to(self.dtype), v_rows.to(f8).to(self.dtype)  # what the cache will hold
        else:
            k_rows, v_rows, k_new, v_new = k, v, k, v
        if write is not None:
            write(k_rows, v_rows)
        k_cache, v_cache = self._squeezed_pools(True)  # after the write: its result is what the kernel reads
        qs = (q.float() * (self.scaling / self.k_scale_float)).to(self.dtype)
        qg = self.dcp_group.all_gather(qs.contiguous(), dim=1) if self.dcp_size > 1 else qs  # [B, Hg, D]
        # the work list depends on the table and the fills only: the layers of a step share one
        held = attn_metadata.get(_DCP_EXACT_KEY)
        if held is None or held[0] is not block_table or held[1] is not local_filled:
            held = attn_metadata[_DCP_EXACT_KEY] = (block_table, local_filled, {})
        o, m, l = _decode_exact.partial_attention(
            qg, k_cache, v_cache, block_table.to(torch.int32), local_filled.reshape(-1), block_size, self.fp8_packed,
            held[2], f8 if fp8_kv else None,
        )
        score = torch.einsum("bhd,bd->bh", qg.float(), k_new.float())
        o, m, l = _decode_exact.add_new_token(o, m, l, score, v_new, owner.reshape(-1))
        attn = _decode_exact.merge_group(o, m, l, self.dcp_group, self.dcp_size).reshape(B, -1)
        w_out = self.o_proj_weight / self.v_scale_float
        return (attn @ w_out).to(self.dtype)

    def _attention_decode_call(
        self, x, cos_k, sin_k, block_table, mask, pos_k, swa_k, sink, k_cache, v_cache, fp8_kv,
        owner=None, ctx_bound=None,
    ):
        """One fused decode-attention kernel call (QKV projection, attention, output projection) over x's rows.

        ``owner`` and ``ctx_bound`` belong to the flat decode graph (mask on the chip from ``pos_k``): the rows'
        owner gate and the loop bound."""
        return NF.attention_decode(
            X=x,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm_weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm_weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_k,
            sin=sin_k,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=mask,
            pos_ids=pos_k,
            swa_start_pos_ids=swa_k,
            softmax_scale=self.scaling / self.k_scale_float,
            sink=sink,
            update_cache=False,
            W_out=self.o_proj_weight / self.v_scale_float,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale if fp8_kv else None,
            v_scale=self.v_scale if fp8_kv else None,
            fp8_packed=self.fp8_packed,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
            dcp_size=self.dcp_size,
            dcp_group=self.dcp_group,
            dcp_active_owner=owner,
            fp8_fused_mask_allowed=owner is not None,
            max_context_len=ctx_bound,
        )


# =============================================================================
# Layer-0 dense MLP (ReLU^2, no gate), TP over the intermediate dim
# =============================================================================


class ErgoDenseMLP(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        tp = self.tp_group.world_size
        inter = config.first_dense_intermediate_size // tp
        self.up_weight = nn.Parameter(torch.empty(config.hidden_size, inter, dtype=config.torch_dtype))
        self.down_weight = nn.Parameter(torch.empty(inter, config.hidden_size, dtype=config.torch_dtype))
        # checkpoint: up [I, H] (out, in), down [H, I]
        set_weight_loader(
            self.up_weight,
            sharding_weight_loader(shard_dim=1, shard_size=inter, num_shards=tp, is_storage_transposed=True),
        )
        set_weight_loader(
            self.down_weight,
            sharding_weight_loader(shard_dim=0, shard_size=inter, num_shards=tp, is_storage_transposed=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [T, H] bf16 (all tokens). Returns the partial sum [T, H]."""
        return relu2(x @ self.up_weight).to(x.dtype) @ self.down_weight


# =============================================================================
# Decoder layer
# =============================================================================


class ErgoDecoderLayer(nn.Module):
    def __init__(self, config: ErgoConfig, layer_idx: int):
        super().__init__()
        H, eps = config.hidden_size, config.rms_norm_eps
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.self_attn = ErgoAttention(config, layer_idx)
        self.dense = config.is_dense(layer_idx)
        self.mlp = ErgoDenseMLP(config) if self.dense else ErgoMoE(config)
        self.input_layernorm = ErgoRMSNorm(H, eps)
        self.post_attention_layernorm = ErgoRMSNorm(H, eps)
        self.pre_feedforward_layernorm = ErgoRMSNorm(H, eps)
        self.post_feedforward_layernorm = ErgoRMSNorm(H, eps)
        self.attention_residual_gate = ErgoResidualGate(H)
        self.feedforward_residual_gate = ErgoResidualGate(H)
        # Layer trace (debug): stop after the attention block. Set by ErgoModel on the
        # last layer only; a plain Python bool, so a traced forward specialises on it.
        self.attn_only = False

    def _ffn(self, x: torch.Tensor, is_decode: bool, token_mask=None) -> torch.Tensor:
        """x: this core's tokens (all tokens in decode, a token shard in prefill)."""
        sp = not is_decode and self.world_size > 1
        routing = None
        if sp and not self.dense and route_local():
            # Route this core's own rows and gather the routing (weights and ids, [T, 2k] fp32), not
            # route every row on every core. Rows are independent, so the values are the same.
            routing = self.tp_group.all_gather(self.mlp.route_rows(x), dim=0)
        if sp:
            x = self.tp_group.all_gather(x, dim=0)
        if self.dense:
            out = self.mlp(x)
            if self.world_size > 1:
                if sp:
                    out = _reduce.reduce_scatter(self.tp_group, out, is_decode, dim=0)
                else:
                    out = _reduce.all_reduce(self.tp_group, out, is_decode)
            return out.float()
        # MoE: routed partial (EP) and shared partial (TP) reduced in one collective
        routed, shared = self.mlp(x, token_mask) if routing is None else self.mlp(x, token_mask, routing)
        both = torch.cat([routed.to(self.dtype), shared.to(self.dtype)], dim=-1)
        if self.world_size > 1:
            if sp:
                both = _reduce.reduce_scatter(self.tp_group, both, is_decode, dim=0)
            else:
                both = _reduce.all_reduce(self.tp_group, both, is_decode)
        routed, shared = both.float().chunk(2, dim=-1)
        return routed + self.mlp.shared_norm(shared)

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata, is_decode, token_mask=None):
        residual = hidden_states
        x = self.input_layernorm(hidden_states).to(self.dtype)
        x = self.self_attn(x, positions, position_embeddings, attn_metadata, is_decode)
        x = self.post_attention_layernorm(x)
        hidden_states = self.attention_residual_gate(x, residual)
        if self.attn_only:
            return hidden_states

        residual = hidden_states
        x = self.pre_feedforward_layernorm(hidden_states).to(self.dtype)
        x = self._ffn(x, is_decode, token_mask)
        x = self.post_feedforward_layernorm(x)
        return self.feedforward_residual_gate(x, residual)


# =============================================================================
# Backbone + LM head
# =============================================================================


def head_rows_apply(sp: bool, num_sampled, num_tokens: int) -> bool:
    """Whether a chunk of ``num_tokens`` rows takes the sampled-rows head (VLLM_NEURON_ERGO_HEAD_ROWS).

    Only a prefill chunk split over the cores, and only when the sampled rows are at most half
    the chunk (the sum over cores costs about two gathers per byte). Static shapes only, so the
    graph traces the same every time.
    """
    return bool(sp) and head_rows() and num_sampled is not None and 2 * num_sampled <= num_tokens


def gather_sampled_rows(group, local: torch.Tensor, positions: torch.Tensor, rank) -> torch.Tensor:
    """Rows ``positions`` of the chunk whose token shards ``local`` ([n, H], core ``rank`` holds rows
    ``rank * n`` onwards) sit on the cores of ``group``; every core gets all of them, ``[S, H]``.

    Each core fills the rows it owns and zeros the rest, then the sum over cores adds one value to
    exact zeros: the result equals the gather of the whole chunk followed by an ``index_select``.
    """
    n = local.shape[0]
    local_pos = positions.to(torch.int64).reshape(-1) - torch.as_tensor(rank).to(torch.int64).reshape(-1)[:1] * n
    owned = (local_pos >= 0) & (local_pos < n)
    rows = local.index_select(0, local_pos.clamp(0, n - 1))
    rows = torch.where(owned.unsqueeze(1), rows, torch.zeros_like(rows))
    out = group.all_reduce(rows)  # in place or out of place, depending on the communicator
    return rows if out is None else out


class ErgoModel(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=embed_dtype(),
            tp_group=self.tp_group.device_group,
            reduce_dtype=torch.float32,
        )  # vocab-sharded; the table is FP32 unless VLLM_NEURON_ERGO_EMBED_DTYPE=bf16; the sum over ranks
        # (one nonzero row plus zeros) and the output are FP32 in both cases; the module sets its own loader
        self.layers = nn.ModuleList(
            [ErgoDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = ErgoRotaryEmbedding(config)
        # Layers whose input stream a speculative drafter reads (set by the runner).
        self.aux_hidden_state_layers: list[int] = []
        if last_layer_attn_only():
            self.layers[-1].attn_only = True
        # One line per start, for the run log (the gate's evidence of FP32 reductions).
        logger.info(_reduce.describe(self.world_size, config.num_hidden_layers, config.num_dense_blocks))

    def forward(self, input_ids, positions, attn_metadata, rank, is_decode, sampling_positions=None):
        """Returns ``(hidden_states, aux)``: the final normed states of all tokens,
        and the residual stream entering each layer of ``aux_hidden_state_layers``
        (BF16, all tokens), concatenated on the last dim, or None.

        With VLLM_NEURON_ERGO_HEAD_ROWS=1 and ``sampling_positions`` given (see
        ``head_rows_apply``), a split prefill chunk returns only those rows of the states:
        ``[S, H]`` instead of all tokens."""
        sp = not is_decode and self.world_size > 1
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank).float()
        position_embeddings = self.rotary_emb(positions, dtype=self.config.torch_dtype)
        # Bucket padding rows write to the null block (slot 0). Layer 0 is a
        # sliding-window layer, never DCP-sharded, so every real token there has
        # a real slot. The MoE drops padding rows from routing, so they wake no
        # expert (decode skips idle experts; prefill runs routed blocks only).
        md0 = attn_metadata.get(self.layers[0].self_attn.layer_name) if attn_metadata else None
        token_mask = md0["slot_mapping"] > 0 if md0 is not None else None
        aux = []
        for idx, layer in enumerate(self.layers):
            if idx in self.aux_hidden_state_layers:
                aux.append(hidden_states.to(self.config.torch_dtype))
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata, is_decode, token_mask
            )
        hidden_states = self.norm(hidden_states)
        aux = torch.cat(aux, dim=-1) if aux else None
        if sp:
            if head_rows_apply(sp, None if sampling_positions is None else sampling_positions.shape[0],
                               hidden_states.shape[0] * self.world_size):
                hidden_states = gather_sampled_rows(self.tp_group, hidden_states, sampling_positions, rank)
            else:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            if aux is not None:  # one gather for all captured layers
                aux = self.tp_group.all_gather(aux, dim=0)
        return hidden_states, aux


@async_speculative_decoding
class ErgoForCausalLM(nn.Module, SupportsEagle3):
    """Ergo target. SupportsEagle3 here means "returns auxiliary hidden states":
    a DSpark drafter reads the residual stream of the layers it names
    (set_aux_hidden_state_layers). @async_speculative_decoding appends the last
    accepted token on verify steps, as the runner expects."""
    # --kv-cache-dtype-skip-layers: _load_kv_cache_scales and the attention
    # read/write follow kv_cache_dtype_for_layer per layer (the runner checks this).
    supports_kv_cache_dtype_skip_layers = True

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
        if len(config.layer_types) != config.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(config.layer_types)} entries for "
                f"{config.num_hidden_layers} layers"
            )
        if pack_size() > 1 and not prefill_global_flat():
            raise ValueError(
                "VLLM_NEURON_PREFILL_PACK needs VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1: the global layers read "
                "several requests' priors in one chunk only through the flat prefill path"
            )
        if os.environ.get("VLLM_NEURON_ERGO_NUM_LAYERS", "").strip():
            logger.warning(
                "[ergo] VLLM_NEURON_ERGO_NUM_LAYERS is set: building only the first %d decoder "
                "layers. The output is not that of the full model.", config.num_hidden_layers,
            )
        if last_layer_attn_only():
            logger.warning(
                "[ergo] VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY is set: the last built layer "
                "skips its MLP. The output is not that of the full model."
            )
        self.model = ErgoModel(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )
        # speculative_config rejection_sample_method="synthetic": per-position
        # conditional rates for the traced rejection sampler (None => real
        # acceptance). Read at construction, where the worker sets the vLLM config.
        from vllm_neuron.nn.rejection_sampler import resolve_synthetic_conditional_rates

        self._synthetic_conditional_rates = resolve_synthetic_conditional_rates()
        self._log_decode_opt_level()

    def _log_decode_opt_level(self) -> None:
        """Check VLLM_NEURON_DECODE_OPT_LEVEL at construction, so a typo fails before the
        weights load, and say once what the switch does."""
        level = _decode_opt.decode_opt_level()
        if level is None:
            return
        explicit = False
        try:
            from vllm.config import get_current_vllm_config

            explicit = bool(
                getattr(get_current_vllm_config(), "_neuron_optimization_level_explicit", False)
            )
        except Exception:  # noqa: BLE001 (no engine config, e.g. host tests)
            pass
        if explicit:
            logger.warning(
                "[ergo] %s=%d has no effect: --optimization-level was given, so every graph "
                "keeps that level.", _decode_opt.ENV_VAR, level,
            )
        else:
            logger.warning(
                "[ergo] decode graphs compile at -O%d (%s); prefill and the other graphs keep "
                "the base level. The NEFF cache key may not include the compiler flags, so a "
                "cache directory that holds NEFFs of another level can serve them here or be "
                "overwritten. Use an empty TORCH_NEURONX_NEFF_CACHE_DIR (now %r) for this level "
                "only.", level, _decode_opt.ENV_VAR,
                os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR", "(unset: backend default)"),
            )

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Per-graph neuronx-cc arguments (the runner calls this unless ``--optimization-level``
        is given). ``None`` means "base arguments": every graph but the plain decode graph, and
        the decode graph too while ``VLLM_NEURON_DECODE_OPT_LEVEL`` is unset (see
        ``decode_opt.py``)."""
        return _decode_opt.compiler_args_for(graph_type, base)

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(ErgoConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ):
        positions = positions.to(torch.int32)
        md0 = attn_metadata["layers.0.self_attn"]
        max_query_len = md0["max_query_len"]
        is_decode = max_query_len <= md0["decode_token_threshold"]
        T = input_ids.shape[0]
        if not is_decode and self.world_size > 1 and T % self.world_size:
            raise ValueError(f"prefill bucket {T} must be a multiple of TP={self.world_size}")

        rows_only = head_rows_apply(
            not is_decode and self.world_size > 1,
            None if sampling_positions is None else sampling_positions.shape[0],
            T,
        )
        if rows_only:  # the model returns only the sampled rows
            h, aux = self.model(input_ids, positions, attn_metadata, rank, is_decode, sampling_positions)
        else:
            hidden_states, aux = self.model(input_ids, positions, attn_metadata, rank, is_decode)
            if is_decode and max_query_len == 1 and spec_decode_metadata is None and (
                hidden_states.shape[0] == sampling_positions.shape[0]
            ):
                h = hidden_states
            else:
                h = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(h.to(self.config.torch_dtype))

        # Return shapes the V1 runner parses (neuron_model_runner, model output
        # parsing): with aux states the runner expects them in second place.
        if self.on_device_sampling_config is None:
            return (logits.float(), aux) if aux is not None else logits.float()
        sampled = self.sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
        gathered = self.tp_group.all_gather(logits, dim=1) if self._gather_logits else None
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            accepted = rejection_sampler(
                spec_decode_metadata,
                sampled,
                synthetic_conditional_rates=self._synthetic_conditional_rates,
            )
            return (accepted, aux, gathered) if aux is not None else accepted
        if aux is not None:
            return sampled, aux, gathered
        return sampled, gathered

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        if layers is not None:
            self.model.aux_hidden_state_layers = list(layers)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        if self.model.aux_hidden_state_layers:
            return tuple(self.model.aux_hidden_state_layers)
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    # -- KV cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_kv_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=layer.self_attn.sliding_window,
                    chunk_size=None,
                )
                for i, layer in enumerate(self.model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise KeyError(f"KV cache for layer {name} not initialized")
            k_cache, v_cache = kv_caches[name][0], kv_caches[name][1]
            attn = layer.self_attn
            # FP8 layer bound as a uint8 carrier (runner, --kv-cache-dtype-skip-layers).
            attn._kv_view = getattr(self, "_kv_cache_views", {}).get(name)
            attn.k_cache = k_cache
            attn.v_cache = v_cache
            # The runner allocates K one dim higher (swizzled pairs) when
            # neuron_config fp8_packed_kv is set with an FP8 KV cache.
            attn.fp8_packed = attn.k_cache.dim() == attn.v_cache.dim() + 1
        self._log_decode_exact_layers()

    def _log_decode_exact_layers(self) -> None:
        """One line at set-up: for how many global layers our own decode kernel applies (VLLM_NEURON_ERGO_DECODE_EXACT).
        A warning with the reason when the switch is on and a layer falls back to the library kernel."""
        if not decode_exact():
            return
        glob = [(i, l.self_attn) for i, l in enumerate(self.model.layers) if l.self_attn.sliding_window is None]
        reasons: dict[str, list[int]] = {}
        for i, a in glob:
            if a.num_kv_heads_per_rank != 1:
                why = f"{a.num_kv_heads_per_rank} KV heads per rank (needs 1)"
            else:
                why = _decode_exact.why_not(
                    a._v_store.shape[-2], a.head_dim, a.num_heads_per_rank * a.dcp_size, 1, a.fp8_packed,
                    a._v_store.shape[0],
                )
            if why is not None:
                reasons.setdefault(why, []).append(i)
        fallback = sum(len(v) for v in reasons.values())
        msg = "Ergo decode kernel (VLLM_NEURON_ERGO_DECODE_EXACT): our own kernel applies to %d of %d global layers" % (
            len(glob) - fallback, len(glob),
        )
        if fallback:
            logger.warning(
                "%s; %d fall back to the library kernel: %s", msg, fallback,
                "; ".join(f"layers {v}: {k}" for k, v in reasons.items()),
            )
        else:
            logger.info(msg)

    # -- weights --------------------------------------------------------------

    def _mappings(self) -> dict:
        m = {
            "model.embed_tokens.weight": "tok_embeddings.weight",
            "model.norm.weight": "norm.weight",
            "lm_head.weight": "output.weight",
        }
        for i, layer in enumerate(self.model.layers):
            p, c = f"model.layers.{i}", f"layers.{i}"
            m[f"{p}.self_attn.qkv_proj_weight"] = f"{c}.attention.wqkv.weight"
            m[f"{p}.self_attn.o_proj_weight"] = f"{c}.attention.wo.weight"
            m[f"{p}.self_attn.q_norm_weight"] = f"{c}.attention.q_norm.weight"
            m[f"{p}.self_attn.k_norm_weight"] = f"{c}.attention.k_norm.weight"
            m[f"{p}.input_layernorm.weight"] = f"{c}.attention_norm.weight"
            m[f"{p}.post_attention_layernorm.weight"] = f"{c}.post_attention_norm.weight"
            m[f"{p}.pre_feedforward_layernorm.weight"] = f"{c}.ffn_norm.weight"
            m[f"{p}.post_feedforward_layernorm.weight"] = f"{c}.post_ffn_norm.weight"
            for g, key in (
                ("attention_residual_gate", "post_attention_residual"),
                ("feedforward_residual_gate", "post_ffn_residual"),
            ):
                m[f"{p}.{g}.branch"] = f"{c}.{key}.scale"
                m[f"{p}.{g}.residual"] = f"{c}.{key}.scale"
            if layer.dense:
                m[f"{p}.mlp.up_weight"] = f"{c}.feed_forward.up.weight"
                m[f"{p}.mlp.down_weight"] = f"{c}.feed_forward.down.weight"
            else:
                m.update(layer.mlp.mappings(p, c))
        return m

    def _shard_cache_path(self, checkpoint_path: str) -> str | None:
        """Per-rank cache of converted weights (MXFP4->FP8 done once), opt-in
        via VLLM_NEURON_ERGO_SHARD_CACHE=<dir>. Keyed by the checkpoint and the
        expert FP8 format (VLLM_NEURON_ERGO_EXPERT_FP8) and the embedding dtype
        (VLLM_NEURON_ERGO_EMBED_DTYPE; the tag of the default FP32 is unchanged), so
        another checkpoint or format never loads these. Bump _SHARD_LAYOUT when a loader
        changes what it produces."""
        root = os.environ.get("VLLM_NEURON_ERGO_SHARD_CACHE")
        if not root:
            return None
        tag = (
            f"tp{self.world_size}_L{len(self.model.layers)}_v{_SHARD_LAYOUT}_{expert_fp8_format()}"
            f"{'_embbf16' if self.model.embed_tokens.weight.dtype == torch.bfloat16 else ''}"
            f"_{_checkpoint_fingerprint(checkpoint_path)}"
        )
        return os.path.join(root, tag, f"rank{self.rank:02d}.safetensors")

    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        from safetensors.torch import load_file, save_file

        self.model.rotary_emb.materialize()
        cached = self._shard_cache_path(checkpoint_path)
        if cached and os.path.exists(cached):
            state = load_file(cached, device=str(device) if device.type == "cpu" else "cpu")
            logger.info("[ergo] rank %d: weights from shard cache %s", self.rank, cached)
        else:
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            state = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, self._mappings(), device
            ).state_dict
            flushed = sum(
                getattr(layer.mlp, "load_stats", {}).get("clamped", 0) for layer in self.model.layers
            )
            if flushed:
                logger.info(
                    "[ergo] rank %d: set %d MXFP4 blocks to zero (e4m3 experts: scale more than 13 binades "
                    "below their row's largest; see mxfp4.py)", self.rank, flushed,
                )
            if cached:
                os.makedirs(os.path.dirname(cached), exist_ok=True)
                save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, cached + ".tmp")
                os.replace(cached + ".tmp", cached)
        self._load_kv_cache_scales(device)
        missing, unexpected = self.load_state_dict(state, strict=False, assign=True)
        missing = [k for k in missing if "k_cache" not in k and "v_cache" not in k]
        if missing:
            logger.warning("[ergo] params without checkpoint data: %s", missing[:20])
        logger.info("[ergo] loaded %d tensors on rank %d", len(state), self.rank)

    def load_weights_lite(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        self.model.rotary_emb.materialize()
        # CPU compile moves the model to meta afterwards, but the KV scales are plain attributes, not buffers: built on
        # the CPU they meet meta K/V rows in _write_kv ("Tensor device mismatch"). Build them on meta there.
        from vllm_neuron import envs as _neuron_envs
        self._load_kv_cache_scales(torch.device("meta") if _neuron_envs.VLLM_NEURON_CPU_COMPILE else device)

    def _load_kv_cache_scales(self, device):
        from vllm.config import get_current_vllm_config
        from vllm_neuron.utils.dtype_utils import (
            QUANTIZED_KV_CACHE_DTYPES,
            kv_cache_dtype_for_layer,
        )

        cache_config = get_current_vllm_config().cache_config
        for layer in self.model.layers:
            attn = layer.self_attn
            # Only layers whose KV cache is quantized (the same rule as the runner's
            # specs). A BF16 layer (--kv-cache-dtype-skip-layers) keeps no scales,
            # so its read never divides by a scale its write did not apply.
            dtype = kv_cache_dtype_for_layer(cache_config, attn.layer_idx, attn.sliding_window)
            if dtype not in QUANTIZED_KV_CACHE_DTYPES:
                continue
            # The checkpoint has no KV scales; a calibrated loader would pass them here.
            attn.set_kv_cache_scales(1.0, 1.0, device)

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
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import ErgoConfig
from .moe import ErgoMoE, relu2

logger = logging.getLogger(__name__)

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_SHARD_LAYOUT = 1  # bump when a weight loader changes its output
_DCP_MASK_KEY = "_ergo_dcp_decode_mask"  # per-step cache inside attn_metadata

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

        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0
        self._setup_weight_loaders(nq, nkv)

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

    def _write_kv(self, k, v, slot_mapping, block_size: int, prescaled: bool = False):
        """Write rows in head-major (head, token) order into the paged cache."""
        nkh, D = self.num_kv_heads_per_rank, self.head_dim
        if self.k_cache.dtype in _FP8_DTYPES and not prescaled:
            k_flat = (k.reshape(-1, D) * self.k_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
            v_flat = (v.reshape(-1, D) * self.v_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
        else:
            k_flat, v_flat = k.reshape(-1, D), v.reshape(-1, D)
        blocks, pos = paged_slot_indices(slot_mapping, block_size, self.k_cache.shape[0])
        heads = torch.arange(nkh, dtype=torch.long, device=k.device).repeat_interleave(
            slot_mapping.shape[0]
        )
        index = (blocks.repeat(nkh), heads, pos.repeat(nkh))
        self.k_cache.index_put_(index, k_flat.to(self.k_cache.dtype))
        self.v_cache.index_put_(index, v_flat.to(self.v_cache.dtype))

    # -- forward --------------------------------------------------------------

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata, is_decode):
        if is_decode:
            return self.forward_decode(hidden_states, positions, position_embeddings, attn_metadata)
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(self, hidden_states, position_embeddings, attn_metadata):
        md = attn_metadata[self.layer_name]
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
            out = NF.segmented_attention_cp(
                q=q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=md["block_table_tensor"],
                prior_tokens=prior // self.dcp_size if prior is not None else None,
                block_size=md["block_size"],
                cp_rank=self.dcp_group.rank_in_group_tensor.reshape(1, 1).to(torch.int32),
                cp_world_size=self.dcp_size,
                cp_kv_cache_interleave_size=md["block_size"],
                cp_group=self.dcp_group,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )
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

        out = NF.o_proj(out.unsqueeze(0), self.o_proj_weight, None).squeeze(0)
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out

    def _dcp_decode_mask(self, positions, attn_metadata, B, S, block_size, s_prior):
        """Prior-slot mask for this rank's interleaved token shard; shared by
        all global layers of a step (same positions and table geometry)."""
        mask = attn_metadata.get(_DCP_MASK_KEY)
        if mask is not None:
            return mask
        n = positions.view(B, S)[:, 0:1].to(torch.float32)  # prior tokens per line
        W = self.dcp_size
        R = self.dcp_group.rank_in_group_tensor.to(torch.float32)
        vblock = block_size * W
        full = torch.div(n, vblock, rounding_mode="trunc")
        rem = n - full * vblock
        local_filled = full * block_size + torch.clamp(rem - R * block_size, min=0, max=block_size)
        owner = torch.div(rem, block_size, rounding_mode="trunc") % W
        mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S).to(torch.float32),
            bs=B,
            q_head=self.num_heads_per_rank * W,
            s_active=S,
            s_prior=s_prior,
            start_pos=None,
            block_len=block_size,
            local_filled_slots=local_filled,
            dcp_active_mask=(owner == R).float(),
        )
        attn_metadata[_DCP_MASK_KEY] = mask
        return mask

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
        md = attn_metadata[self.layer_name]
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]
        block_table = md["block_table_tensor"]
        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S = tokens // B
        assert tokens == B * S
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
        if self.dcp_size > 1:
            assert S == 1 or block, "DCP decode takes one token per row"
            if block:
                masks = self._dcp_verify_masks(positions, attn_metadata, chunks, B, S, block_size, s_prior)
            else:
                mask = self._dcp_decode_mask(positions, attn_metadata, B, S, block_size, s_prior)
            pos_k = None  # the full mask replaces on-chip mask generation
            # A rank can hold no keys yet (fewer than block * (dcp - 1) tokens):
            # its softmax max is -inf and the merge turns that into NaN. A sink
            # logit of -1e4 gives every rank a finite max and adds exp(-1e4 - m)
            # = 0 (fp32) to every real sum, so it changes nothing else.
            sink = torch.full(
                (self.num_heads_per_rank * self.dcp_size, 1), -1e4,
                dtype=self.dtype, device=hidden_states.device,
            )

        fp8_kv = self.k_cache.dtype in _FP8_DTYPES
        k_cache = self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
        v_cache = self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
        assert self.num_kv_heads_per_rank == 1, "decode path assumes 1 KV head per core"

        x3 = hidden_states.to(self.dtype).view(B, S, hidden)
        table = block_table.to(torch.int32)
        if len(chunks) == 1:  # one call, unsliced: the plain decode graph stays as it was
            out, K_new, V_new = self._attention_decode_call(
                x3, cos_k, sin_k, table, masks[0] if masks else mask, pos_k, swa_k, sink, k_cache, v_cache, fp8_kv
            )
        else:
            outs, i = [], 0
            for c, n in enumerate(chunks):
                j = i + n
                part, _, _ = self._attention_decode_call(
                    x3[i:j], cos_k[:, i:j], sin_k[:, i:j], table[i:j],
                    masks[c] if masks else (None if mask is None else mask[:, i:j]),
                    None if pos_k is None else pos_k[i:j],
                    None if swa_k is None else swa_k[i:j],
                    sink, k_cache, v_cache, fp8_kv,
                )
                outs.append(part)
                i = j
            out = torch.cat(outs, dim=0)
        if not verify:  # a verify block already wrote its K/V before the read
            # New tokens: K_new [D, B, S], V_new [B, 1, S, D] -> rows in (b, s) order.
            k_rows = K_new.permute(1, 2, 0).reshape(B * S, self.head_dim)
            v_rows = V_new.reshape(B * S, self.head_dim)
            self._write_kv(k_rows, v_rows, slot_mapping, block_size, prescaled=fp8_kv)
        if self.world_size > 1:
            self.tp_group.all_reduce(out)
        return out

    def _attention_decode_call(self, x, cos_k, sin_k, block_table, mask, pos_k, swa_k, sink, k_cache, v_cache, fp8_kv):
        """One fused decode-attention kernel call (QKV projection, attention, output projection) over x's rows."""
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
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
            dcp_size=self.dcp_size,
            dcp_group=self.dcp_group,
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

    def _ffn(self, x: torch.Tensor, is_decode: bool, token_mask=None) -> torch.Tensor:
        """x: this core's tokens (all tokens in decode, a token shard in prefill)."""
        sp = not is_decode and self.world_size > 1
        if sp:
            x = self.tp_group.all_gather(x, dim=0)
        if self.dense:
            out = self.mlp(x)
            if self.world_size > 1:
                if sp:
                    out = self.tp_group.reduce_scatter(out, dim=0)
                else:
                    self.tp_group.all_reduce(out)
            return out.float()
        # MoE: routed partial (EP) and shared partial (TP) reduced in one collective
        routed, shared = self.mlp(x, token_mask)
        both = torch.cat([routed.to(self.dtype), shared.to(self.dtype)], dim=-1)
        if self.world_size > 1:
            if sp:
                both = self.tp_group.reduce_scatter(both, dim=0)
            else:
                self.tp_group.all_reduce(both)
        routed, shared = both.float().chunk(2, dim=-1)
        return routed + self.mlp.shared_norm(shared)

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata, is_decode, token_mask=None):
        residual = hidden_states
        x = self.input_layernorm(hidden_states).to(self.dtype)
        x = self.self_attn(x, positions, position_embeddings, attn_metadata, is_decode)
        x = self.post_attention_layernorm(x)
        hidden_states = self.attention_residual_gate(x, residual)

        residual = hidden_states
        x = self.pre_feedforward_layernorm(hidden_states).to(self.dtype)
        x = self._ffn(x, is_decode, token_mask)
        x = self.post_feedforward_layernorm(x)
        return self.feedforward_residual_gate(x, residual)


# =============================================================================
# Backbone + LM head
# =============================================================================


class ErgoModel(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=torch.float32,
            tp_group=self.tp_group.device_group,
        )  # fp32 table, vocab-sharded; the module sets its own loader
        self.layers = nn.ModuleList(
            [ErgoDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = ErgoRotaryEmbedding(config)
        # Layers whose input stream a speculative drafter reads (set by the runner).
        self.aux_hidden_state_layers: list[int] = []

    def forward(self, input_ids, positions, attn_metadata, rank, is_decode):
        """Returns ``(hidden_states, aux)``: the final normed states of all tokens,
        and the residual stream entering each layer of ``aux_hidden_state_layers``
        (BF16, all tokens), concatenated on the last dim, or None."""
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

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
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

            accepted = rejection_sampler(spec_decode_metadata, sampled)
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
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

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
        via VLLM_NEURON_ERGO_SHARD_CACHE=<dir>. Keyed by the checkpoint, so
        another checkpoint never loads these. Bump _SHARD_LAYOUT when a loader
        changes what it produces."""
        root = os.environ.get("VLLM_NEURON_ERGO_SHARD_CACHE")
        if not root:
            return None
        tag = (
            f"tp{self.world_size}_L{len(self.model.layers)}_v{_SHARD_LAYOUT}"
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
                    "[ergo] rank %d: set %d MXFP4 blocks to zero (scale more than 13 binades below "
                    "their row's largest; see mxfp4.py)", self.rank, flushed,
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
        self._load_kv_cache_scales(device)

    def _load_kv_cache_scales(self, device):
        from vllm.config import get_current_vllm_config
        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES

        if get_current_vllm_config().cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
            return
        for layer in self.model.layers:
            attn = layer.self_attn
            attn.k_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
            attn.v_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
            attn.k_scale_float = attn.v_scale_float = 1.0

# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE prefill (CTE): block-sparse, dropless, FP8 expert weights.

This is nkilib's shard-on-I blockwise kernel with the hybrid static/dynamic
block loop (``blockwise_mm_baseline_shard_intermediate_hybrid``), adapted to
Ergo's experts:

* ungated ReLU^2, so there is only an up weight, ``[E, H, I]`` (the library
  loads a fused ``[E, H, 2, I]`` gate/up tensor);
* every expert output gets its own RMSNorm, times the expert's weight vector,
  *before* the routing weight and the sum over experts.

A block holds up to ``block_size`` tokens routed to one local expert. Its
tokens are gathered, run through up -> ReLU^2 -> down with the FP8 weights
upcast in SBUF (bf16 matmuls, activations stay bf16; the two cores' partial
sums and the sum over experts are kept in FP32 and cast to bf16 once at the
end), normalized, scaled by their routing weight and added into their output
rows. Only real blocks run:
the loop count is read on device, so the work follows the routing instead of
``T x E_local`` as a dense masked MoE does.

The two Ergo changes are hooks around two library functions. They act only
while an Ergo kernel is being traced; otherwise they call the originals.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.moe.moe_cte import bwmm_shard_on_I as _K
from nkilib.core.moe.moe_cte.moe_cte_utils import (
    PSUM_SIZE,
    TILE_SIZE,
    ActivationQuantMode,
    Configs,
    InputTensors,
    SkipMode,
    div_ceil,
    stream_shuffle_broadcast,
)
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

from . import expert_fp8_dtype

# Set while an Ergo kernel is traced: {"norm": HBM [E, H] fp32, "eps": float}.
_ctx: dict = {}
# Dtype of the cross-expert sum and of the exchanged partial sums: FP32, per POLICY.md. The tests
# set bfloat16 to rebuild the earlier behaviour for an error comparison.
_ACC_DTYPE = nl.float32
_orig_load_up = _K.load_gate_up_proj_weights_shard_intermediate
_orig_down = _K.compute_down_proj_shard_on_intermediate


def _load_up(gate_or_up, w, block_expert, cfg, num_shards, shard_id, load_dst=None):
    """Load this shard's slice of an ``[E, H, I]`` up weight in the library's
    SBUF layout ``[h_outer][TILE, h_inner, 1, I / num_shards]``."""
    if not _ctx or len(w.shape) != 3:
        return _orig_load_up(gate_or_up, w, block_expert, cfg, num_shards, shard_id, load_dst)
    _, H, I = w.shape
    per = I // num_shards
    h_outer = div_ceil(H, PSUM_SIZE)
    h_inner = PSUM_SIZE // TILE_SIZE
    if load_dst is None:
        load_dst = [
            nl.ndarray((TILE_SIZE, h_inner, 1, per), dtype=cfg.weight_dtype, buffer=nl.sbuf)
            for _ in range(h_outer)
        ]
    for h_i in range(h_outer):
        for h_j in range(h_inner):
            row = PSUM_SIZE * h_i + TILE_SIZE * h_j
            nisa.dma_copy(
                dst=load_dst[h_i][0:TILE_SIZE, h_j, 0:1, 0:per],
                src=w.ap(
                    pattern=[[I, TILE_SIZE], [I, 1], [1, per]],
                    offset=row * I + per * shard_id,
                    scalar_offset=block_expert,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.error,
            )
    return load_dst


def _down(intermediate_states, inps, dims, cfg, block_expert, expert_affinity, block_old, shard_id, **kw):
    """Down projection, then Ergo's per-expert RMSNorm, routing weight and
    accumulation: ``old + w * g_e * y / rms(y)`` for each of this core's rows."""
    if not _ctx:
        return _orig_down(
            intermediate_states, inps, dims, cfg, block_expert, expert_affinity, block_old, shard_id, **kw
        )
    # Without affinity and old block the library returns the raw expert rows.
    rows = _orig_down(intermediate_states, inps, dims, cfg, block_expert, None, None, shard_id, **kw)
    H = dims.H
    g_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=g_row[0:1, 0:H],
        src=_ctx["norm"].ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=block_expert, indirect_dim=0),
        oob_mode=nisa.oob_mode.error,
    )
    g = nl.ndarray((TILE_SIZE, H), dtype=nl.float32, buffer=nl.sbuf)
    stream_shuffle_broadcast(g_row, g)
    eps = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps, value=_ctx["eps"])
    first = dims.NUM_B_TILES_SHARDED * shard_id
    for b in range(dims.NUM_B_TILES_SHARDED):
        y = rows[b]
        sq = nl.ndarray((TILE_SIZE, H), dtype=y.dtype, buffer=nl.sbuf)
        ss = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=y, reduce_op=nl.add, reduce_res=ss)
        r = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps)
        nisa.tensor_tensor(dst=r, data1=r, data2=expert_affinity[first + b][0:TILE_SIZE, 0:1], op=nl.multiply)
        nisa.scalar_tensor_tensor(dst=y, data=y, op0=nl.multiply, operand0=r, op1=nl.multiply, operand1=g)
        if block_old is not None:
            nisa.tensor_tensor(dst=y, data1=y, data2=block_old[first + b][0:TILE_SIZE, 0:H], op=nl.add)
    return rows


_K.load_gate_up_proj_weights_shard_intermediate = _load_up
_K.compute_down_proj_shard_on_intermediate = _down


@nki.jit(mode="trace")
def ergo_moe_cte_kernel(
    hidden_states,
    expert_affinities_masked,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    expert_norm,
    token_position_to_id,
    block_to_expert,
    conditions,
    block_size: int,
    num_static_block: int = 0,
    eps: float = 1e-6,
):
    """Routed experts for one core's ``E`` local experts.

    Args:
        hidden_states: bf16 ``[T, H]``.
        expert_affinities_masked: bf16 ``[T * E, 1]``, routing weight of token t
            for local expert e at ``t * E + e`` (0 if not routed).
        up_weight: fp8 ``[E, H, I]``. up_scale: fp32 ``[E, 2, I]``, slot 1 used.
        down_weight: fp8 ``[E, I, H]``. down_scale: fp32 ``[E, 1, H]``.
        expert_norm: fp32 ``[E, H]``, each expert's RMSNorm weight.
        token_position_to_id: int32 ``[N * B]``, -1 for padding slots.
        block_to_expert: int32 ``[N]``. conditions: int32 ``[N + 2]``, 1 for
            real blocks (which come first), 0 after.
        block_size: B, a multiple of 256. num_static_block: blocks run in the
            static loop (must be real); the rest run in the dynamic loop.

    Returns:
        bf16 ``[T, H]``: sum over local experts of ``w * g_e * y / rms(y)``.
    """
    T, H = hidden_states.shape
    E, I, _ = down_weight.shape
    N = token_position_to_id.shape[0] // block_size
    # e5m2 weights stay e5m2; e4m3fn ones are read as Trn2's legacy e4m3 (same bits below 240).
    f8 = expert_fp8_dtype(up_weight)
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_weight = up_weight.view(f8)
    down_weight = down_weight.view(f8)
    shard = nl.program_id(axis=0)
    dims = _K.DimensionSizes(T=T, H=H, B=block_size, E=E, N=N, I_TP=I)
    dims.derive_all_dims()
    inps = InputTensors(
        hidden_states=hidden_states,
        gate_up_proj_weight=up_weight,
        gate_and_up_proj_bias=None,
        down_proj_bias=None,
        down_proj_weight=down_weight,
        gate_up_proj_scale=up_scale,
        down_proj_scale=down_scale,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        expert_affinities_masked=expert_affinities_masked,
    )
    cfg = Configs(
        skip_dma=SkipMode(skip_token=True, skip_weight=False),
        compute_dtype=nl.bfloat16,
        scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        weight_dtype=up_weight.dtype,
        io_dtype=hidden_states.dtype,
        is_tensor_update_accumulating=True,
        use_dynamic_while=False,
        linear_bias=False,
        activation_function=ActFnType.SquaredReLU,
        is_quant=True,
        fuse_gate_and_up_load=False,
        gate_clamp_upper_limit=None,
        gate_clamp_lower_limit=None,
        up_clamp_lower_limit=None,
        up_clamp_upper_limit=None,
        skip_gate_proj=True,
        quant_activation_mode=ActivationQuantMode.NONE,
        quant_is_per_tensor=False,
        is_block_quant=False,
        accumulation_dtype=_ACC_DTYPE,
    )
    _K.check_blockwise_mm_shard_I_kernel_compatibility(dims, cfg)
    # The cross-expert sum lives in an FP32 HBM buffer; the two cores' partial
    # sums are exchanged and added in FP32 and the per-block rows stay FP32 in
    # SBUF. The sum is cast to the hidden dtype once, after the last block.
    acc = nl.ndarray(hidden_states.shape, dtype=_ACC_DTYPE, buffer=nl.shared_hbm)
    outs = _K.OutputTensors(gate_up_activations_T=None, down_activations=None, output=acc)
    _K.output_initialization(acc)

    _ctx["norm"] = expert_norm
    _ctx["eps"] = eps
    for block_idx in nl.sequential_range(num_static_block):
        _K.compute_one_block(block_idx, dims, inps, outs, cfg, shard)
        nisa.core_barrier(acc, (0, 1))

    # Dynamic loop over the remaining real blocks; the count is read on device.
    cfg.use_dynamic_while = True
    cond_sbuf = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    conditions_sbuf = nl.ndarray((1, conditions.shape[0]), buffer=nl.sbuf, dtype=nl.int32)
    nisa.dma_copy(dst=conditions_sbuf, src=conditions.reshape((1, conditions.shape[0])))
    nisa.tensor_reduce(dst=cond_sbuf, data=conditions_sbuf, op=nl.add, axis=1)
    cond_reg = nisa.register_alloc()
    nisa.register_load(cond_reg, cond_sbuf)
    block_idx = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    nisa.memset(block_idx, value=num_static_block)

    def _body(i):
        _K.compute_one_block(block_idx, dims, inps, outs, cfg, shard)
        nisa.core_barrier(acc, (0, 1))
        nisa.tensor_scalar(dst=block_idx, data=block_idx, op0=nl.add, operand0=1)
        nisa.core_barrier(block_idx, (0, 1))

    nl.fori_loop(num_static_block, cond_reg, _body)
    _ctx.clear()
    if _ACC_DTYPE == hidden_states.dtype:
        return acc
    # Both cores passed the last barrier, so every row is final. Each core casts its half of the rows.
    output = nl.ndarray(hidden_states.shape, dtype=hidden_states.dtype, buffer=nl.shared_hbm)
    per_core = div_ceil(T, dims.NUM_SHARDS)
    lo = shard * per_core
    n = min(per_core, T - lo)
    nisa.dma_copy(dst=output[lo : lo + n, 0:H], src=acc[lo : lo + n, 0:H])
    return output

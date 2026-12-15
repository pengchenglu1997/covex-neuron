# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE decode (TKG): FP8 experts read directly, idle experts skipped.

At decode a core holds 4 experts but a step routes few tokens: at batch 1
only 8 of 256 experts are used, so most cores have 0, 1 or 2 busy experts.
A dense loop still streams all 4 experts' weights (64 MB each) from HBM.
Here the caller lists the busy experts first and the kernel loops over those
only, so an idle expert costs no HBM traffic and no matmuls.

Per expert, the two physical cores of the logical core split the
intermediate dim: core ``s`` computes ``h_s = relu(x Wu[:, I_s] * su)^2`` and
the partial ``y_s = h_s Wd[I_s, :]``. Nothing crosses cores inside the
kernel; the caller adds the two partials, applies the down scale, the expert
RMSNorm, the routing weights and the sum over experts (small ``[E, H, T]``
tensors).

With weights as the stationary operand, the Tensor Engine would reload a
128x128 weight tile for every T columns of tokens, so a small batch leaves it
waiting on weight loads. Instead the token tile ``[128, T]`` is stationary
and occupies only T of the 128 PE columns, so four matmuls run side by side in
32-column tiles (``tile_position``), each streaming its own 512 FP8 weight
columns. The four tiles write to four 32-partition quarters of one PSUM bank,
so nothing needs a cross-tile reduction:

    up:   quarter c of the bank holds I columns [512c, 512c + 512)
    down: bank b, quarter c holds H columns [512(4b + c), ... + 512)
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from . import expert_fp8_dtype

P = 128         # partitions / PE rows


CT = 32          # PE column tile width (T <= 32 tokens per tile)
CT_N = 512       # moving columns per matmul = one 2 KB fp32 PSUM bank
UP_G = 4         # H tiles per up-weight DMA


def _transpose_tiles(dst, src, ident, n, T):
    """dst[p, j, t] = src[t, j * P + p] for j < n: PE transposes, batched so that
    one PSUM bank (2 KB per partition) collects many and one copy drains it.
    PSUM writes must be 4-byte aligned, so a bf16 slot is at least 2 wide."""
    TS = T + (T * 2) % 4 // 2           # slot width: T rounded up to 4 bytes of bf16
    per_bank = min(n, 1024 // TS)
    for j0 in range(0, n, per_bank):
        nb = min(per_bank, n - j0)
        tp = nl.ndarray((P, nb, TS), dtype=src.dtype, buffer=nl.psum)
        for jj in range(nb):
            j = j0 + jj
            nisa.nc_matmul(dst=tp[0:P, jj, 0:T], stationary=src[0:T, j * P:(j + 1) * P], moving=ident,
                           is_transpose=True)
        nisa.tensor_copy(dst=dst[0:P, j0:j0 + nb, 0:T], src=tp[0:P, 0:nb, 0:T])


@nki.jit(mode="trace")
def ergo_moe_tkg_ctl_kernel(x, ids, count, up_weight, up_scale, down_weight, dge: str = "auto", nbuf: int = 6):
    """Column-tiled decode kernel with one loop over the busy experts only.

    A runtime-trip loop per expert would cost a fixed ~20 µs even when it runs
    zero times. Instead the caller lists the busy experts first in ``ids``
    (int32 ``[1, E, 1]``) and passes their number in ``count`` (int32
    ``[1, 1]``). One loop runs ``count`` times. Iteration i copies ``ids[i]``
    to a fixed 1x1 tile, which every weight, scale and output DMA uses as an
    indirect ``scalar_offset`` on the expert dimension.

    Args:
        x: bf16 ``[T, H]`` tokens, T <= 32.
        up_weight: FP8 bits ``[E, H, I]``; up_scale: fp32 ``[E, I]``.
        down_weight: FP8 bits ``[E, I, H]`` (the caller applies its scale).
        dge: how the weight DMAs inside the loop get their descriptors: "auto"
            (compiler: software DGE on GpSimd), "hw" (DGE hardware block) or
            "hw2" (hardware DGE alternating between the Sync and Scalar queues).
        nbuf: weight buffers per projection (weight DMAs in flight at once).

    Returns:
        fp32 ``[2, E, T, H]``: per physical core, the partial (over its half
        of I) of ``relu(x Wu su)^2 Wd``. Idle experts' entries are not written.
    """
    T, H = x.shape
    E, _, I = up_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    Ih = I // n_shards
    HT, IT = H // P, Ih // P
    NQ = Ih // CT_N
    HQ = H // CT_N
    QB = P // CT
    assert T <= CT and NQ <= QB and HQ % QB == 0 and HT % UP_G == 0, (
        f"moe_tkg shape limits: (1) T={T} <= CT={CT}; (2) NQ={NQ} (= I/n_shards/{CT_N}, I={I}, n_shards={n_shards}) "
        f"<= QB={QB}; (3) HQ={HQ} (= H/{CT_N}, H={H}) divisible by QB={QB} (the tiny test model's hidden size 512 "
        f"fails this term; Ergo's 8192 and the 2048 tiny model hold); (4) HT={HT} (= H/{P}) divisible by UP_G={UP_G}"
    )

    f8 = expert_fp8_dtype(up_weight)  # e5m2 (default format) or legacy e4m3, as the tensor holds
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    out = nl.ndarray((n_shards, E, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    x_sb = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    ident = nl.shared_identity_matrix(T, dtype=x.dtype)
    xT = nl.ndarray((P, HT, T), dtype=x.dtype, buffer=nl.sbuf)
    _transpose_tiles(xT, x_sb, ident, HT, T)

    ids_sb = nl.ndarray((1, E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    wu = [nl.ndarray((P, UP_G, Ih), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, H), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    usb = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hpre = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((T, Ih), dtype=x.dtype, buffer=nl.sbuf)
    hT = nl.ndarray((P, IT, T), dtype=x.dtype, buffer=nl.sbuf)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)

    def body(i):
        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        nisa.dma_copy(dst=usb, src=up_scale.ap(pattern=[[0, T], [1, Ih]], offset=s * Ih,
                                               scalar_offset=cur, indirect_dim=0))
        ps_up = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
        for g in range(HT // UP_G):
            buf = wu[g % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=up_w.ap(pattern=[[I, P], [P * I, UP_G], [1, Ih]], offset=g * UP_G * P * I + s * Ih,
                            scalar_offset=cur, indirect_dim=0),
                dge_mode=mode, engine=engines[g % 2],
            )
            for jj in range(UP_G):
                j = g * UP_G + jj
                for q in range(NQ):
                    nisa.nc_matmul(dst=ps_up[q * CT:q * CT + T, 0:CT_N], stationary=xT[0:P, j, 0:T],
                                   moving=buf[0:P, jj, q * CT_N:(q + 1) * CT_N],
                                   tile_position=(0, q * CT), tile_size=(P, CT))
        for q in range(NQ):
            cols = slice(q * CT_N, (q + 1) * CT_N)
            nisa.tensor_tensor(dst=hpre[0:T, cols], data1=ps_up[q * CT:q * CT + T, 0:CT_N],
                               data2=usb[0:T, cols], op=nl.multiply)
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        _transpose_tiles(hT, h, ident, IT, T)

        ps_dn = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(HQ // QB)]
        for it in range(IT):
            buf = wd[it % nbuf]
            nisa.dma_copy(dst=buf, src=dn_w.ap(pattern=[[H, P], [1, H]], offset=(s * Ih + it * P) * H,
                                               scalar_offset=cur, indirect_dim=0),
                          dge_mode=mode, engine=engines[it % 2])
            for k in range(HQ):
                q = k % QB
                nisa.nc_matmul(dst=ps_dn[k // QB][q * CT:q * CT + T, 0:CT_N], stationary=hT[0:P, it, 0:T],
                               moving=buf[0:P, k * CT_N:(k + 1) * CT_N],
                               tile_position=(0, q * CT), tile_size=(P, CT))
        for k in range(HQ):
            q = k % QB
            nisa.tensor_copy(dst=y[0:T, k * CT_N:(k + 1) * CT_N], src=ps_dn[k // QB][q * CT:q * CT + T, 0:CT_N])
        nisa.dma_copy(dst=out.ap(pattern=[[H, T], [1, H]], offset=s * E * T * H, scalar_offset=cur, indirect_dim=1),
                      src=y)

    nl.fori_loop(0, cnt, body)
    return out

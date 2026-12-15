# SPDX-License-Identifier: Apache-2.0
"""Decode MoE for 33..256 rows in one kernel call: each busy expert's weights are read from HBM once.

``moe_tkg.ergo_moe_tkg_ctl_kernel`` holds a 32-row token tile stationary and streams one busy expert's FP8
weights past it. A caller with more rows has to call it once per 32-row tile, and every call reads every busy expert
again. This kernel takes ``T`` rows (``T <= 256``), cuts them into 32-row tiles and runs every tile against each
weight block while the block is in SBUF, so a busy expert's up and down weights are each read once per call,
whatever ``T`` is. Experts no row picked are not read (the caller lists the busy experts first, as for the
single-tile kernel). Per tile the accumulation order is the single-tile kernel's, so the result for a tile equals a
single-tile call on the same rows. The output layout is the single-tile kernel's: fp32 ``[2, E, T, H]``, one
partial per physical core (over its half of I), idle experts' entries not written.

PSUM is the limit: the up output of ``T`` rows is ``T x I/2`` fp32 and the down output ``T x H``, and PSUM holds 8
banks of 2 KB per partition. A bank is four 32-partition "slots" of 512 columns (the PE column tiles of the
single-tile kernel), one slot per (row tile, 512-column block). Both projections therefore run in column passes:
a pass computes ``q`` blocks of 512 output columns for all tiles (``ceil(tiles * q / 4)`` banks), reading only
the weight columns of those blocks. The passes cover disjoint columns, so each weight byte is still read once. ``q``
is the largest of 1, 2, 4 that fits ``max_banks``; a pass of ``q`` blocks moves ``q * 512`` bytes per partition
row per weight DMA (2 KB at 4, 1 KB at 2, 512 B at 1). The PSUM banks are allocated once and reused by every
pass, with explicit ``accumulate`` flags (first matmul of a slot overwrites).

The FP8 format is taken from the stored weight tensor (``expert_fp8_dtype``), not fixed here.

What is checked and what is not is in ``test/unit/test_moe_tkg_rows_sim.py`` (numpy simulator) and
``test/unit/test_moe_tkg_rows_birsim.py`` (neuronx-cc compile and BIRSim). Device time, DMA efficiency of the
narrower weight rows and PE-versus-DMA balance at 256 rows are device questions.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from . import expert_fp8_dtype
from .moe_tkg import CT, CT_N, P, UP_G

MAX_ROWS = 256
QB = P // CT          # slots per PSUM bank


def pass_blocks(n_blocks: int, tiles: int, max_banks: int) -> int:
    """Largest ``q`` in (1, 2, 4) dividing ``n_blocks`` whose pass (``tiles * q`` slots) fits ``max_banks`` banks."""
    best = 1
    for q in (1, 2, 4):
        if n_blocks % q == 0 and -(-tiles * q // QB) <= max_banks:
            best = q
    assert -(-tiles // QB) <= max_banks, (tiles, max_banks)
    return best


def psum_banks(tiles: int, q: int) -> int:
    return -(-tiles * q // QB)


def _transpose_into(dst, joff, src, ident, n, rows, tp):
    """dst[p, joff + j, t] = src[t, j * P + p] for j < n (PE transposes through the shared PSUM tile ``tp``
    ``[P, slots, 32]``; one copy drains a full ``tp``)."""
    per = tp.shape[1]
    for j0 in range(0, n, per):
        nb = min(per, n - j0)
        for jj in range(nb):
            j = j0 + jj
            nisa.nc_matmul(dst=tp[0:P, jj, 0:rows], stationary=src[0:rows, j * P:(j + 1) * P], moving=ident,
                           is_transpose=True)
        nisa.tensor_copy(dst=dst[0:P, joff + j0:joff + j0 + nb, 0:rows], src=tp[0:P, 0:nb, 0:rows])


@nki.jit(mode="trace")
def ergo_moe_tkg_rows_kernel(x, ids, count, up_weight, up_scale, down_weight, dge: str = "auto", nbuf: int = 6,
                             max_banks: int = 6, up_blocks: int = 0, down_blocks: int = 0):
    """``ergo_moe_tkg_ctl_kernel`` for ``T <= 256`` rows, each busy expert's weights read once.

    Args are those of the single-tile kernel, plus ``max_banks`` (PSUM banks the accumulators may use, 2..6; two more
    banks hold the transposes) and ``up_blocks`` / ``down_blocks`` (512-column blocks per pass; 0 picks the largest
    that fits ``max_banks``).

    Returns fp32 ``[2, E, T, H]`` (see the module docstring).
    """
    T, H = x.shape
    E, _, I = up_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    Ih = I // n_shards
    HT, IT = H // P, Ih // P
    NQ = Ih // CT_N                    # 512-column blocks of the up output of this core
    HQ = H // CT_N                     # 512-column blocks of the down output
    assert 1 <= T <= MAX_ROWS and Ih % CT_N == 0 and H % CT_N == 0 and HT % UP_G == 0
    assert 2 <= max_banks <= 6     # 8 banks: up to 6 accumulators + 2 transpose banks

    tiles = [(r0, min(CT, T - r0)) for r0 in range(0, T, CT)]
    NT = len(tiles)
    qu = up_blocks or pass_blocks(NQ, NT, max_banks)
    qd = down_blocks or pass_blocks(HQ, NT, max_banks)
    assert NQ % qu == 0 and HQ % qd == 0 and psum_banks(NT, qu) <= max_banks and psum_banks(NT, qd) <= max_banks
    Wu, Wd = qu * CT_N, qd * CT_N      # columns per pass
    n_acc = max(psum_banks(NT, qu), psum_banks(NT, qd))

    f8 = expert_fp8_dtype(up_weight)
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    out = nl.ndarray((n_shards, E, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    # PSUM: one bank for the PE transposes before the loop; inside the loop body (a PSUM tile may not live across
    # the loop boundary) n_acc accumulator banks reused by every pass, plus one bank for the h transposes.
    tp0 = nl.ndarray((P, 1024 // CT, CT), dtype=x.dtype, buffer=nl.psum)

    idents = {}
    xT = []
    x_sb = nl.ndarray((CT, H), dtype=x.dtype, buffer=nl.sbuf)
    for r0, rows in tiles:
        if rows not in idents:
            idents[rows] = nl.shared_identity_matrix(rows, dtype=x.dtype)
        nisa.dma_copy(dst=x_sb[0:rows, 0:H], src=x[r0:r0 + rows, 0:H])
        xt = nl.ndarray((P, HT, rows), dtype=x.dtype, buffer=nl.sbuf)
        _transpose_into(xt, 0, x_sb, idents[rows], HT, rows, tp0)
        xT.append(xt)

    ids_sb = nl.ndarray((1, E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    wu = [nl.ndarray((P, UP_G, Wu), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, Wd), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    usb = nl.ndarray((CT, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hpre = [nl.ndarray((CT, Wu), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
    h = [nl.ndarray((CT, Wu), dtype=x.dtype, buffer=nl.sbuf) for _ in range(2)]
    hT = [nl.ndarray((P, IT, rows), dtype=x.dtype, buffer=nl.sbuf) for _, rows in tiles]
    ych = [nl.ndarray((CT, Wd), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]

    def body(i):
        acc = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(n_acc)]
        tp = nl.ndarray((P, 1024 // CT, CT), dtype=x.dtype, buffer=nl.psum)

        def slot(t, q, per_tile):
            k = t * per_tile + q
            return acc[k // QB], (k % QB) * CT

        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        nisa.dma_copy(dst=usb, src=up_scale.ap(pattern=[[0, CT], [1, Ih]], offset=s * Ih,
                                               scalar_offset=cur, indirect_dim=0))
        # up projection: pass pu covers h columns [pu * Wu, (pu + 1) * Wu) of this core for every tile
        n = 0
        for pu in range(NQ // qu):
            for g in range(HT // UP_G):
                buf = wu[n % nbuf]
                nisa.dma_copy(
                    dst=buf,
                    src=up_w.ap(pattern=[[I, P], [P * I, UP_G], [1, Wu]],
                                offset=g * UP_G * P * I + s * Ih + pu * Wu, scalar_offset=cur, indirect_dim=0),
                    dge_mode=mode, engine=engines[n % 2],
                )
                n += 1
                for t in range(NT):
                    rows = tiles[t][1]
                    for jj in range(UP_G):
                        j = g * UP_G + jj
                        for q in range(qu):
                            bank, p0 = slot(t, q, qu)
                            nisa.nc_matmul(dst=bank[p0:p0 + rows, 0:CT_N], stationary=xT[t][0:P, j, 0:rows],
                                           moving=buf[0:P, jj, q * CT_N:(q + 1) * CT_N],
                                           accumulate=(j > 0), tile_position=(0, p0), tile_size=(P, CT))
            for t in range(NT):
                rows = tiles[t][1]
                hp, hh = hpre[t % 2], h[t % 2]
                for q in range(qu):
                    bank, p0 = slot(t, q, qu)
                    nisa.tensor_tensor(dst=hp[0:rows, q * CT_N:(q + 1) * CT_N], data1=bank[p0:p0 + rows, 0:CT_N],
                                       data2=usb[0:rows, pu * Wu + q * CT_N:pu * Wu + (q + 1) * CT_N], op=nl.multiply)
                nisa.activation(dst=hp[0:rows, 0:Wu], op=nl.relu, data=hp[0:rows, 0:Wu])
                nisa.activation(dst=hh[0:rows, 0:Wu], op=nl.square, data=hp[0:rows, 0:Wu])
                _transpose_into(hT[t], pu * (Wu // P), hh, idents[rows], Wu // P, rows, tp)

        # down projection: pass pd covers output columns [pd * Wd, (pd + 1) * Wd) for every tile
        n = 0
        for pd in range(HQ // qd):
            for it in range(IT):
                buf = wd[n % nbuf]
                nisa.dma_copy(dst=buf, src=dn_w.ap(pattern=[[H, P], [1, Wd]],
                                                   offset=(s * Ih + it * P) * H + pd * Wd,
                                                   scalar_offset=cur, indirect_dim=0),
                              dge_mode=mode, engine=engines[n % 2])
                n += 1
                for t in range(NT):
                    rows = tiles[t][1]
                    for q in range(qd):
                        bank, p0 = slot(t, q, qd)
                        nisa.nc_matmul(dst=bank[p0:p0 + rows, 0:CT_N], stationary=hT[t][0:P, it, 0:rows],
                                       moving=buf[0:P, q * CT_N:(q + 1) * CT_N],
                                       accumulate=(it > 0), tile_position=(0, p0), tile_size=(P, CT))
            for t in range(NT):
                r0, rows = tiles[t]
                yc = ych[t % 2]
                for q in range(qd):
                    bank, p0 = slot(t, q, qd)
                    nisa.tensor_copy(dst=yc[0:rows, q * CT_N:(q + 1) * CT_N], src=bank[p0:p0 + rows, 0:CT_N])
                nisa.dma_copy(dst=out.ap(pattern=[[H, rows], [1, Wd]],
                                         offset=s * E * T * H + r0 * H + pd * Wd,
                                         scalar_offset=cur, indirect_dim=1),
                              src=yc[0:rows, 0:Wd])

    nl.fori_loop(0, cnt, body)
    return out

# SPDX-License-Identifier: Apache-2.0
"""PROBE, not wired into the model: decode MoE for more than 32 rows in one kernel call.

``moe_tkg.ergo_moe_tkg_ctl_kernel`` holds the token tile ``[128, 32]`` stationary and streams each busy expert's
FP8 weights past it once per call. For 33..256 rows a caller would have to call it once per 32-row tile, and every
call re-reads every busy expert (the kernel keeps nothing across calls).

This variant takes ``T`` rows, cuts them into 32-row tiles and streams each weight block once for a group of up to
``tiles_per_pass`` tiles: the weight DMA is issued once and its matmuls run for every tile of the group. A group
costs one read of the busy experts, so T rows cost ``ceil(T / (32 * tiles_per_pass))`` reads instead of
``ceil(T / 32)``. Per tile the accumulation order is the same as in the single-tile kernel, so the result for a tile
is bit-identical to a single-tile call on the same rows.

Differences from the single-tile kernel:

* The up projection accumulates one PSUM bank per tile of the group, all live while the up weights stream.
* The down projection is cut into column passes of ``QB * CT_N`` = 2048 output columns: one PSUM bank per tile
  holds a pass, so a pass needs ``tiles_per_pass`` banks (the single-tile kernel holds all ``H / 2048`` banks of its
  one tile). The down weight DMA therefore moves ``[128, 2048]`` blocks (2 KB per partition row) instead of
  ``[128, H]`` rows, and the number of down DMAs grows by ``H / 2048``.
* PSUM use is ``tiles_per_pass`` banks (reused by the up and the down phase) plus one for transposes, of 8.

Not checked: that the neuronx-cc allocator lowers this PSUM reuse, SBUF fit at the production shape, DMA
efficiency of 2 KB rows, or any timing. ``nki.simulate`` shows the function and the instruction mix only.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from .moe_tkg import CT, CT_N, P, UP_G, _transpose_tiles


@nki.jit(mode="trace")
def ergo_moe_tkg_multi_kernel(x, ids, count, up_weight, up_scale, down_weight, dge: str = "auto", nbuf: int = 6,
                              tiles_per_pass: int = 4):
    """Same contract as ``ergo_moe_tkg_ctl_kernel`` with ``T`` any size (rows are cut into 32-row tiles).

    Returns fp32 ``[2, E, T, H]``. ``tiles_per_pass`` (<= 7, PSUM) tiles share one read of the busy experts.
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
    HC = HQ // QB                      # down column passes of QB * CT_N columns
    assert NQ <= QB and HQ % QB == 0 and HT % UP_G == 0 and 1 <= tiles_per_pass <= 7

    tiles = [(r0, min(CT, T - r0)) for r0 in range(0, T, CT)]
    groups = [list(range(g, min(g + tiles_per_pass, len(tiles)))) for g in range(0, len(tiles), tiles_per_pass)]

    f8 = nl.float8_e4m3
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    out = nl.ndarray((n_shards, E, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    idents = {}
    xT = []
    for r0, rows in tiles:
        if rows not in idents:
            idents[rows] = nl.shared_identity_matrix(rows, dtype=x.dtype)
        x_sb = nl.ndarray((rows, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x[r0:r0 + rows, 0:H])
        xt = nl.ndarray((P, HT, rows), dtype=x.dtype, buffer=nl.sbuf)
        _transpose_tiles(xt, x_sb, idents[rows], HT, rows)
        xT.append(xt)

    ids_sb = nl.ndarray((1, E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    wu = [nl.ndarray((P, UP_G, Ih), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, QB * CT_N), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    usb = nl.ndarray((CT, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hpre = nl.ndarray((CT, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((CT, Ih), dtype=x.dtype, buffer=nl.sbuf)
    hT = [nl.ndarray((P, IT, rows), dtype=x.dtype, buffer=nl.sbuf) for _, rows in tiles]
    ych = nl.ndarray((CT, QB * CT_N), dtype=nl.float32, buffer=nl.sbuf)

    def body(i):
        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        nisa.dma_copy(dst=usb, src=up_scale.ap(pattern=[[0, CT], [1, Ih]], offset=s * Ih,
                                               scalar_offset=cur, indirect_dim=0))
        for grp in groups:
            # up: one read of the expert's up weights for every tile of the group
            ps_up = {t: nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for t in grp}
            for g in range(HT // UP_G):
                buf = wu[g % nbuf]
                nisa.dma_copy(
                    dst=buf,
                    src=up_w.ap(pattern=[[I, P], [P * I, UP_G], [1, Ih]], offset=g * UP_G * P * I + s * Ih,
                                scalar_offset=cur, indirect_dim=0),
                    dge_mode=mode, engine=engines[g % 2],
                )
                for t in grp:
                    rows = tiles[t][1]
                    for jj in range(UP_G):
                        j = g * UP_G + jj
                        for q in range(NQ):
                            nisa.nc_matmul(dst=ps_up[t][q * CT:q * CT + rows, 0:CT_N], stationary=xT[t][0:P, j, 0:rows],
                                           moving=buf[0:P, jj, q * CT_N:(q + 1) * CT_N],
                                           tile_position=(0, q * CT), tile_size=(P, CT))
            for t in grp:
                rows = tiles[t][1]
                for q in range(NQ):
                    cols = slice(q * CT_N, (q + 1) * CT_N)
                    nisa.tensor_tensor(dst=hpre[0:rows, cols], data1=ps_up[t][q * CT:q * CT + rows, 0:CT_N],
                                       data2=usb[0:rows, cols], op=nl.multiply)
                nisa.activation(dst=hpre[0:rows, 0:Ih], op=nl.relu, data=hpre[0:rows, 0:Ih])
                nisa.activation(dst=h[0:rows, 0:Ih], op=nl.square, data=hpre[0:rows, 0:Ih])
                _transpose_tiles(hT[t], h, idents[rows], IT, rows)

            # down: column passes; each pass reads the expert's down weights once for the whole group
            n = 0
            for hc in range(HC):
                ps_dn = {t: nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for t in grp}
                for it in range(IT):
                    buf = wd[n % nbuf]
                    nisa.dma_copy(dst=buf, src=dn_w.ap(pattern=[[H, P], [1, QB * CT_N]],
                                                       offset=(s * Ih + it * P) * H + hc * QB * CT_N,
                                                       scalar_offset=cur, indirect_dim=0),
                                  dge_mode=mode, engine=engines[n % 2])
                    n += 1
                    for t in grp:
                        rows = tiles[t][1]
                        for q in range(QB):
                            nisa.nc_matmul(dst=ps_dn[t][q * CT:q * CT + rows, 0:CT_N], stationary=hT[t][0:P, it, 0:rows],
                                           moving=buf[0:P, q * CT_N:(q + 1) * CT_N],
                                           tile_position=(0, q * CT), tile_size=(P, CT))
                for t in grp:
                    r0, rows = tiles[t]
                    for q in range(QB):
                        nisa.tensor_copy(dst=ych[0:rows, q * CT_N:(q + 1) * CT_N],
                                         src=ps_dn[t][q * CT:q * CT + rows, 0:CT_N])
                    nisa.dma_copy(dst=out.ap(pattern=[[H, rows], [1, QB * CT_N]],
                                             offset=s * E * T * H + r0 * H + hc * QB * CT_N,
                                             scalar_offset=cur, indirect_dim=1),
                                  src=ych[0:rows, 0:QB * CT_N])

    nl.fori_loop(0, cnt, body)
    return out

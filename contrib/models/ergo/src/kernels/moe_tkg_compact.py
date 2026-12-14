# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE decode on compacted rows: each local expert runs on its own routed rows only.

``moe_tkg.ergo_moe_tkg_ctl_kernel`` runs every row of the step through each busy expert, 32 rows at most.
``moe_tkg_rows.ergo_moe_tkg_rows_kernel`` lifts the 32-row limit and runs every row through every busy expert, so
the matmul work grows with ``T`` times the number of busy experts even though a row is routed to only about one in
eight of the local experts' worth of rows. Here the caller first compacts the routed rows per expert
(``moe_compact.ergo_moe_compact_kernel``) and this kernel runs one *item* per (expert, 32-row tile): it gathers the
tile's rows from ``x`` with an indirect DMA, then does exactly the single-tile kernel's work on them. An expert with
at most 32 routed rows is one item; an expert with more takes one item per further 32 rows (its weights are read
again for each item). Experts with no routed rows have no item, so their weights are not read.

Per item the arithmetic is the single-tile kernel's (same matmul order, same tile layout), so the result of an item
equals ``ergo_moe_tkg_ctl_kernel`` on the same 32 rows. Output: fp32 ``[2, E * L, 32, H]``, one partial per physical
core (over its half of I); item ``e * L + l`` holds expert ``e``'s rows ``32 l .. 32 l + 31`` of its list (entries
past the expert's row count are real but unused rows; items that did not run are not written).

The FP8 format is taken from the stored weight tensor (``expert_fp8_dtype``).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from . import expert_fp8_dtype
from .moe_tkg import CT, CT_N, P, UP_G, _transpose_tiles


@nki.jit(mode="trace")
def ergo_moe_tkg_compact_kernel(x, idx, item_expert, item_id, count, up_weight, up_scale, down_weight,
                                dge: str = "auto", nbuf: int = 6):
    """Run the listed (expert, tile) items.

    Args:
        x: bf16 ``[T, H]`` all rows of the step.
        idx: int32 ``[E * L, 32]``: item ``e * L + l`` names the 32 rows of ``x`` it processes (a valid row index in
            every slot).
        item_expert: int32 ``[1, E * L, 1]`` expert of the i-th item to run; ``item_id``: int32 ``[1, E * L, 1]`` its
            item number ``e * L + l`` (row of ``idx``, slot of the output). Entries past ``count`` are never read.
        count: int32 ``[1, 1]`` number of items to run.
        up_weight / up_scale / down_weight: as the single-tile kernel (FP8 bits ``[E, H, I]``, fp32 ``[E, I]``,
            FP8 bits ``[E, I, H]``).
    """
    T, H = x.shape
    E, _, I = up_weight.shape
    NI = idx.shape[0]
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    Ih = I // n_shards
    HT, IT = H // P, Ih // P
    NQ = Ih // CT_N
    HQ = H // CT_N
    QB = P // CT
    assert idx.shape[1] == CT and NQ <= QB and HQ % QB == 0 and HT % UP_G == 0

    f8 = expert_fp8_dtype(up_weight)
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    out = nl.ndarray((n_shards, NI, CT, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    ident = nl.shared_identity_matrix(CT, dtype=x.dtype)
    exp_sb = nl.ndarray((1, NI, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=exp_sb, src=item_expert)
    item_sb = nl.ndarray((1, NI, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=item_sb, src=item_id)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)       # expert of this item
    cur_item = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # item number

    rows_sb = nl.ndarray((CT, 1), dtype=nl.int32, buffer=nl.sbuf)
    xg = nl.ndarray((CT, H), dtype=x.dtype, buffer=nl.sbuf)
    xT = nl.ndarray((P, HT, CT), dtype=x.dtype, buffer=nl.sbuf)
    wu = [nl.ndarray((P, UP_G, Ih), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, H), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    usb = nl.ndarray((CT, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hpre = nl.ndarray((CT, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((CT, Ih), dtype=x.dtype, buffer=nl.sbuf)
    hT = nl.ndarray((P, IT, CT), dtype=x.dtype, buffer=nl.sbuf)
    y = nl.ndarray((CT, H), dtype=nl.float32, buffer=nl.sbuf)

    def body(i):
        nisa.tensor_copy(dst=cur, src=exp_sb.select(1, i))
        nisa.tensor_copy(dst=cur_item, src=item_sb.select(1, i))
        # the item's 32 row numbers, then the rows themselves (indirect DMA on the row index)
        nisa.dma_copy(dst=rows_sb, src=idx.ap(pattern=[[1, CT], [1, 1]], offset=0, scalar_offset=cur_item,
                                              indirect_dim=0))
        nisa.dma_copy(dst=xg, src=x.ap(pattern=[[H, CT], [1, H]], offset=0,
                                       vector_offset=rows_sb.ap(pattern=[[1, CT], [1, 1]], offset=0),
                                       indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
        _transpose_tiles(xT, xg, ident, HT, CT)

        nisa.dma_copy(dst=usb, src=up_scale.ap(pattern=[[0, CT], [1, Ih]], offset=s * Ih,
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
                    nisa.nc_matmul(dst=ps_up[q * CT:q * CT + CT, 0:CT_N], stationary=xT[0:P, j, 0:CT],
                                   moving=buf[0:P, jj, q * CT_N:(q + 1) * CT_N],
                                   tile_position=(0, q * CT), tile_size=(P, CT))
        for q in range(NQ):
            cols = slice(q * CT_N, (q + 1) * CT_N)
            nisa.tensor_tensor(dst=hpre[0:CT, cols], data1=ps_up[q * CT:q * CT + CT, 0:CT_N],
                               data2=usb[0:CT, cols], op=nl.multiply)
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        _transpose_tiles(hT, h, ident, IT, CT)

        ps_dn = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(HQ // QB)]
        for it in range(IT):
            buf = wd[it % nbuf]
            nisa.dma_copy(dst=buf, src=dn_w.ap(pattern=[[H, P], [1, H]], offset=(s * Ih + it * P) * H,
                                               scalar_offset=cur, indirect_dim=0),
                          dge_mode=mode, engine=engines[it % 2])
            for k in range(HQ):
                q = k % QB
                nisa.nc_matmul(dst=ps_dn[k // QB][q * CT:q * CT + CT, 0:CT_N], stationary=hT[0:P, it, 0:CT],
                               moving=buf[0:P, k * CT_N:(k + 1) * CT_N],
                               tile_position=(0, q * CT), tile_size=(P, CT))
        for k in range(HQ):
            q = k % QB
            nisa.tensor_copy(dst=y[0:CT, k * CT_N:(k + 1) * CT_N], src=ps_dn[k // QB][q * CT:q * CT + CT, 0:CT_N])
        nisa.dma_copy(dst=out.ap(pattern=[[H, CT], [1, H]], offset=s * NI * CT * H, scalar_offset=cur_item,
                                 indirect_dim=1),
                      src=y)

    nl.fori_loop(0, cnt, body)
    return out

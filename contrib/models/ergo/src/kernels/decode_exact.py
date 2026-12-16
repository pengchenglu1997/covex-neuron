# SPDX-License-Identifier: Apache-2.0
"""Decode attention of a global layer that reads only the pages a row has: ``VLLM_NEURON_ERGO_DECODE_EXACT``.

The library decode kernel ends its loop in steps of 16,384 local slots, so a short context scans far more keys than
it has. This kernel loops over a work list that is exact to 512 slots: each row has ``ceil(filled / 512)`` items,
and one item is 512 consecutive local slots of that row. It returns the unnormalised partial of one DCP rank
(``o = sum exp(s - m) v``, the row maximum ``m`` and the sum ``l``) for each of the gathered query heads; the caller
adds the new token, merges the partials over the DCP group and applies the output projection.

Work list (built by the caller, ``src/decode_exact.py``):

* ``kidx`` ``[n_prg, B, NIl, 128, NS]`` int32. Item ``(row b, local item li)`` of program ``p`` is global item
  ``li * n_prg + p`` of the row (the two cores of an LNC 2 pair take every other item). Column ``s`` of
  ``kidx[p, b, li]`` holds, per partition, the row of the flattened K pool that partition reads for sub-tile ``s``.
  A sub-tile is 128 pool rows; four sub-tiles of BF16 pages or two of packed FP8 pages make 512 slots.
* ``lens`` ``[H, B]`` fp32: the filled local slots of each row, repeated on every partition.
* ``trips`` ``[n_prg, B]`` int32: the items each program runs for each row (a row with no keys runs none).

The loop of one row is a ``fori_loop`` whose bound is read from ``trips``. Per item: gather the K and V rows of the
pages from HBM (one indirect DMA per sub-tile and tensor; FP8 pages are cast to BF16 by the DMA), transpose K on the
tensor engine, ``S^T = q^T K^T`` for the ``H`` heads at once, mask the slots at or past the row's fill, one online
softmax step along the free axis, transpose ``P`` and accumulate ``P V``. The mask is arithmetic (an additive
``-1e30`` on the slots at or past the fill), so a slot the row does not have may hold any finite value.

Packed FP8 K: a page is ``[block / 2, D, 2]`` (lane ``l`` of pair ``j`` is token ``2 j + l``). A K row is then one pair
(``2 D`` bytes), the sub-tile has two lanes, and V rows ``2 * row + l`` give the matching tokens: lane ``l`` of the
sub-tile is its own transpose, score block and matmul.

Returns fp32 ``[n_prg, B, H, D + 2]``: ``o`` (unnormalised), ``m`` and ``l`` per head. A program with no item for a
row returns ``o = 0``, ``m = -1e4``, ``l = 0``.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
ITEM_COLS = 512  # slots of one item (the width of one PSUM bank in fp32)
NEG = -1.0e30
M_INIT = -1.0e4  # running maximum before any key: finite, so a fully masked item keeps exp(-1e30 - m) == 0


def item_layout(block_size: int, packed: bool) -> dict:
    """Shapes of the work list for a pool with ``block_size`` slots per page.

    ``rpp`` pool rows per page, ``np_`` pages per sub-tile, ``ns`` sub-tiles per item, ``lanes`` tokens per row.
    """
    lanes = 2 if packed else 1
    rpp = block_size // lanes
    assert block_size % lanes == 0 and P % rpp == 0, (block_size, packed)
    return {"lanes": lanes, "rpp": rpp, "np_": P // rpp, "ns": ITEM_COLS // (P * lanes)}


def _kv(x):
    """FP8 pools are read as Trainium's float8_e4m3 (bytes of float8_e4m3fn below 240); BF16 as they are.

    A pool bound as uint8 (the bytes of an FP8 cache) is taken as it is and viewed here, on the kernel's own tensor handle:
    a view of the graph input in torch would make the compiler copy the whole pool."""
    if x.dtype == nl.bfloat16 or x.dtype == nl.float8_e4m3:
        return x
    return x.view(nl.float8_e4m3)


@nki.jit(mode="trace")
def decode_exact_kernel(qT, K, V, kidx, lens, trips, packed: bool = False):
    """Partials of the gathered query heads over each row's own pages. See the module docstring.

    Args:
        qT: ``[B, D, H]`` BF16, the queries of row ``b`` transposed and already scaled by the softmax scale.
        K, V: the page pools, ``[pages, block, D]``; K of a packed FP8 cache is ``[pages, block / 2, D, 2]``.
        kidx, lens, trips: the work list.
        packed: K is the packed FP8 layout.
    """
    B, D, H = qT.shape
    n_prg, _, NIl, _, NS = kidx.shape
    assert D == P and H <= P and lens.shape == (H, B) and trips.shape == (n_prg, B), (qT.shape, kidx.shape)
    prg = nl.program_id(axis=0)
    assert nl.num_programs(axes=0) == n_prg, "one work list per program"
    Kf, Vf = _kv(K), _kv(V)
    block = V.shape[1]
    lay = item_layout(block, packed)
    NL, rpp, NP = lay["lanes"], lay["rpp"], lay["np_"]
    assert NS == lay["ns"], (NS, lay)
    KB = NS * NL  # 128-column blocks of one item
    W = D * NL  # elements of one K pool row
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    K_rows = Kf.reshape((K.shape[0] * rpp, W))
    V_rows = Vf.reshape((V.shape[0] * block, D))
    out = nl.ndarray((n_prg, B, H, D + 2), dtype=f32, buffer=nl.shared_hbm)

    # position of column c of an item within the item's 512 slots; columns are (sub-tile, lane, page, row of page)
    pos_i = nl.ndarray((H, ITEM_COLS), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pos_i, pattern=[[P * NL, NS], [1, NL], [block, NP], [NL, rpp]], offset=0, channel_multiplier=0)
    pos = nl.ndarray((H, ITEM_COLS), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pos, src=pos_i)
    li_i = nl.ndarray((H, NIl), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=li_i, pattern=[[1, NIl]], offset=0, channel_multiplier=0)
    li_f = nl.ndarray((H, NIl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=li_f, src=li_i)
    lens_sb = nl.ndarray((H, B), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lens_sb, src=lens)

    for b in range(B):
        q_b = nl.ndarray((D, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_b, src=qT[b])
        m = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
        ls = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
        o = nl.ndarray((H, D), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=m, value=M_INIT)
        nisa.memset(dst=ls, value=0.0)
        nisa.memset(dst=o, value=0.0)
        # fill left for item li of this program: filled - (li * n_prg + prg) * 512
        lcol = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lcol, data=lens_sb[:, b:b + 1], op0=nl.add, operand0=float(-prg * ITEM_COLS))
        thr_tbl = nl.ndarray((H, NIl), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=thr_tbl, data=li_f, op0=nl.multiply, operand0=float(-n_prg * ITEM_COLS),
                           op1=nl.add, operand1=lcol)
        trip_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=trip_sb, src=trips[prg:prg + 1, b:b + 1])
        reg = nisa.register_alloc()
        nisa.register_load(reg, trip_sb[0:1, 0:1])
        base = (prg * B + b) * NIl * P * NS

        def body(i, q_b=q_b, m=m, ls=ls, o=o, thr_tbl=thr_tbl, base=base):
            ids = nl.ndarray((P, NS), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ids, src=kidx.ap(pattern=[[NS, P], [1, NS]], offset=base, scalar_offset=i,
                                               indirect_dim=2))
            thr = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=thr, src=thr_tbl.select(1, i))
            kt = nl.ndarray((P, NS, W), dtype=bf16, buffer=nl.sbuf)
            vt = nl.ndarray((P, KB, D), dtype=bf16, buffer=nl.sbuf)
            for s in range(NS):
                kid = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=kid, src=ids[:, s:s + 1])
                nisa.dma_copy(dst=kt[:, s, :],
                              src=K_rows.ap(pattern=[[W, P], [1, W]], vector_offset=kid, indirect_dim=0))
                for l in range(NL):
                    vid = kid
                    if NL > 1:
                        vid = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=vid, data=kid, op0=nl.multiply, operand0=float(NL),
                                           op1=nl.add, operand1=float(l))
                    nisa.dma_copy(dst=vt[:, s * NL + l, :],
                                  src=V_rows.ap(pattern=[[D, P], [1, D]], vector_offset=vid, indirect_dim=0))
            kT_ps = nl.ndarray((D, ITEM_COLS), dtype=bf16, buffer=nl.psum)
            for s in range(NS):
                for l in range(NL):
                    kb = s * NL + l
                    if NL == 1:
                        lane = kt[:, s, :]
                    else:
                        lane = nl.ndarray((P, D), dtype=bf16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=lane, src=kt[:, s, l::NL])
                    nisa.nc_transpose(dst=kT_ps[:, kb * P:(kb + 1) * P], data=lane)
            kT = nl.ndarray((D, ITEM_COLS), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kT, src=kT_ps)
            s_ps = nl.ndarray((H, ITEM_COLS), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=s_ps, stationary=q_b, moving=kT)
            # mask the slots at or past the fill, then one online-softmax step along the free axis
            bias = nl.ndarray((H, ITEM_COLS), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=bias, data=pos, op0=nl.greater_equal, operand0=thr, op1=nl.multiply,
                               operand1=NEG)
            sc = nl.ndarray((H, ITEM_COLS), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sc, data1=s_ps, data2=bias, op=nl.add)
            pm = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=pm, op=nl.maximum, data=sc, axis=1)
            m_new = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=m_new, data1=m, data2=pm, op=nl.maximum)
            dm = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dm, data1=m, data2=m_new, op=nl.subtract)
            alpha = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=alpha, op=nl.exp, data=dm)
            neg_m = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_m, data=m_new, op0=nl.multiply, operand0=-1.0)
            p = nl.ndarray((H, ITEM_COLS), dtype=bf16, buffer=nl.sbuf)
            lsum = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=p, op=nl.exp, data=sc, bias=neg_m, reduce_op=nl.add, reduce_res=lsum,
                            reduce_cmd=nisa.reduce_cmd.reset_reduce)
            nisa.scalar_tensor_tensor(dst=ls, data=ls, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=lsum)
            nisa.tensor_copy(dst=m, src=m_new)
            pT_ps = nl.ndarray((P, KB * H), dtype=bf16, buffer=nl.psum)
            for kb in range(KB):
                nisa.nc_transpose(dst=pT_ps[:, kb * H:(kb + 1) * H], data=p[:, kb * P:(kb + 1) * P])
            pT = nl.ndarray((P, KB * H), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pT, src=pT_ps)
            o_ps = nl.ndarray((H, D), dtype=f32, buffer=nl.psum)
            for kb in range(KB):
                nisa.nc_matmul(dst=o_ps, stationary=pT[:, kb * H:(kb + 1) * H], moving=vt[:, kb, :],
                               accumulate=kb > 0)
            nisa.scalar_tensor_tensor(dst=o, data=o, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=o_ps)

        nl.fori_loop(0, reg, body)
        fin = nl.ndarray((H, D + 2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fin[:, 0:D], src=o)
        nisa.tensor_copy(dst=fin[:, D:D + 1], src=m)
        nisa.tensor_copy(dst=fin[:, D + 1:D + 2], src=ls)
        nisa.dma_copy(dst=out[prg, b], src=fin)
    return out

# SPDX-License-Identifier: Apache-2.0
"""Decode attention of a global layer with the cost of the row's own context: ``VLLM_NEURON_ERGO_DECODE_EXACT=1``.

The library decode kernel ends its loop in steps of 16,384 local slots, so a row of 1,000 tokens scans as much as a
row of 130,000. With this switch the global layers of a flat decode step (``VLLM_NEURON_ERGO_DECODE_FLAT=1``) do the
work in pieces:

1. QKV projection and the per-head RMS norm of Q and K in torch (a global layer has no RoPE).
2. Gather the queries of the DCP group's heads.
3. Our kernel (``kernels/decode_exact.py``): from a work list that is exact to 512 slots per row, it reads only the
   pages the row fills and returns this rank's partial ``(o, m, l)`` per head.
4. The new token joins the partial of the rank that owns its slot (torch, tiny).
5. The partials are merged over the DCP group (all-gather of ``m`` and ``l``, each rank scales its ``o``, rounds it to
   BF16 and the group reduce-scatters over heads with FP32 accumulation, as ``prefill_flat.merge`` does).
6. The output projection.

The rows' K and V for the cache write are returned as the library kernel returns them (scaled for an FP8 cache), so
the caller's write is unchanged. An FP8 cache's new token takes part in the attention after the same FP8 rounding it
will have in the cache.

Where the kernel does not apply (``eligible``) the caller keeps the library path.
"""

from __future__ import annotations

import torch

from . import reduce as _reduce
from .kernels.decode_exact import ITEM_COLS, M_INIT, NEG, P, item_layout

MAX_ROWS = 32  # rows of one kernel call: the kernel runs one loop per row, so a larger batch runs in several calls
_PAGE_SLOTS = (16, 32, 64, 128)  # page sizes whose pages tile a 128-row sub-tile


def why_not(block_size: int, head_dim: int, heads: int, table_width: int, packed: bool, num_pages: int):
    """The reason the kernel does not take this layer's cache, or None when it does: a page size that divides a sub-tile
    and a 512-slot item, head dimension 128, at most 128 gathered heads, and pool row numbers that fit float32 exactly."""
    if block_size not in _PAGE_SLOTS or (packed and block_size % 2):
        return f"page size {block_size} (needs one of {_PAGE_SLOTS}, even when packed)"
    if head_dim != P:
        return f"head dimension {head_dim} (needs {P})"
    if not 1 <= heads <= P:
        return f"{heads} gathered query heads (needs 1 to {P})"
    if table_width < 1:
        return "an empty block table"
    if num_pages * block_size >= (1 << 24):
        return (
            f"a pool of {num_pages} pages x {block_size} slots = {num_pages * block_size} rows (pool row numbers must be "
            f"below 2^24 = {1 << 24} to be exact in float32)"
        )
    return None


def eligible(block_size: int, head_dim: int, heads: int, table_width: int, packed: bool, num_pages: int) -> bool:
    """Whether the kernel takes this layer's cache (see ``why_not``)."""
    return why_not(block_size, head_dim, heads, table_width, packed, num_pages) is None


def work_list(table: torch.Tensor, filled: torch.Tensor, block_size: int, packed: bool, n_prg: int):
    """The kernel's work list for rows with block table ``table`` ``[B, T]`` and ``filled`` local slots ``[B]``.

    Returns ``(kidx, trips)``: ``kidx`` int32 ``[n_prg, B, NIl, 128, NS]`` (the pool row each partition reads for each
    sub-tile of each item) and ``trips`` int32 ``[n_prg, B]`` (rounds per row; the same for every program). The table is padded with
    page 0 up to whole items; the items past a row's fill are never run.
    """
    lay = item_layout(block_size, packed)
    rpp, np_, ns = lay["rpp"], lay["np_"], lay["ns"]
    b, t = table.shape
    ppi = ITEM_COLS // block_size  # pages of one item
    n_items = -(-t // ppi)
    nil = -(-n_items // n_prg)
    width = nil * n_prg * ppi
    tab = table.to(torch.int32).clamp(min=0)
    if width > t:
        tab = torch.cat([tab, tab.new_zeros(b, width - t)], dim=1)
    # Every page past a row's last filled page is replaced by that page: the slots are masked, but they are read, and
    # a program that has no real item left in a round (both cores must run the same number of rounds) reads them too.
    last = ((filled.reshape(-1).to(torch.int64) - 1).clamp(min=0)) // block_size
    cols = torch.arange(width, device=table.device).view(1, -1)
    tab = torch.gather(tab, 1, torch.minimum(cols, last.view(-1, 1)))
    tab = tab.view(b, nil, n_prg, ns, np_).permute(2, 0, 1, 3, 4)  # item li of program p is item li * n_prg + p
    rows = tab.unsqueeze(-1) * rpp + torch.arange(rpp, dtype=torch.int32, device=table.device)
    kidx = rows.reshape(n_prg, b, nil, ns, P).permute(0, 1, 2, 4, 3).contiguous()
    items = torch.div(filled.reshape(-1).to(torch.int64) + (ITEM_COLS - 1), ITEM_COLS, rounding_mode="floor")
    prg = torch.arange(n_prg, device=table.device, dtype=torch.int64).view(-1, 1)
    # both cores run every round of a row: the compiler puts a barrier at the end of the loop body, so a core that
    # stopped early would leave the other one waiting. A round past a program's last item is fully masked.
    trips = torch.div(items.view(1, b) + (n_prg - 1), n_prg, rounding_mode="floor").clamp(0, nil).expand(n_prg, b)
    return kidx, trips.to(torch.int32).contiguous()


def partial_torch(qs, k_cache, v_cache, table, filled, block_size: int, packed: bool, f8=None):
    """The kernel's contract in torch: ``qs`` ``[B, H, D]`` (scaled), pools, ``table`` ``[B, T]``, ``filled`` ``[B]``
    -> ``(o [B, H, D] fp32 unnormalised, m [B, H], l [B, H])`` over each row's first ``filled`` local slots.

    A pool bound as uint8 is read as ``f8`` (the FP8 dtype of the cache). A row with no keys returns ``o = 0``,
    ``m = -1e4``, ``l = 0``."""
    if f8 is not None:
        k_cache = k_cache.view(f8) if k_cache.dtype == torch.uint8 else k_cache
        v_cache = v_cache.view(f8) if v_cache.dtype == torch.uint8 else v_cache
    b, t = table.shape
    d = qs.shape[-1]
    ids = table.reshape(-1).to(torch.int64).clamp(min=0)
    k = k_cache.to(torch.bfloat16)
    if packed:
        from vllm_neuron.functional.attention.attention_decode import _unswizzle_packed_k

        k = _unswizzle_packed_k(k)
    k = k.index_select(0, ids).reshape(b, t * block_size, d).float()
    v = v_cache.to(torch.bfloat16).index_select(0, ids).reshape(b, t * block_size, d).float()
    scores = torch.einsum("bhd,bsd->bhs", qs.float(), k)
    keep = (torch.arange(t * block_size, device=qs.device).view(1, -1) < filled.reshape(-1, 1).to(torch.int64)).unsqueeze(1)
    scores = scores.masked_fill(~keep, float("-inf"))
    m = torch.clamp(scores.amax(dim=-1), min=M_INIT)
    p = torch.where(keep, torch.exp(scores - m.unsqueeze(-1)), torch.zeros_like(scores))
    return torch.einsum("bhs,bsd->bhd", p, v), m, p.sum(dim=-1)


def merge_programs(out: torch.Tensor):
    """Kernel output ``[n_prg, B, H, D + 2]`` -> ``(o [B, H, D], m [B, H], l [B, H])``, the programs' partials merged."""
    d = out.shape[-1] - 2
    o, m, l = out[..., :d], out[..., d], out[..., d + 1]
    top = m.amax(dim=0)
    w = torch.exp(m - top)
    return (o * w.unsqueeze(-1)).sum(dim=0), top, (l * w).sum(dim=0)


def partial_kernel(qs, k_cache, v_cache, table, filled, block_size: int, packed: bool, cache=None):
    """The library-free device call: our kernel over chunks of ``MAX_ROWS`` rows, the two cores' partials merged.

    ``cache``: a dict that holds the work lists for as long as the table and the fills stay the same (one decode step: all
    global layers share them), so the layers do not each build their own."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    from .kernels.decode_exact import decode_exact_kernel

    n_prg = get_logical_nc_config()
    heads = qs.shape[1]
    outs = []
    for i in range(0, qs.shape[0], MAX_ROWS):
        j = min(i + MAX_ROWS, qs.shape[0])
        key = (i, block_size, packed, n_prg, heads)
        work = None if cache is None else cache.get(key)
        if work is None:
            kidx, trips = work_list(table[i:j], filled[i:j], block_size, packed, n_prg)
            lens = filled[i:j].reshape(1, -1).to(torch.float32).expand(heads, j - i).contiguous()
            work = (kidx, trips, lens)
            if cache is not None:
                cache[key] = work
        kidx, trips, lens = work
        out = wrap_nki(decode_exact_kernel)[n_prg](
            qT=qs[i:j].transpose(1, 2).contiguous(), K=k_cache, V=v_cache, kidx=kidx, lens=lens, trips=trips,
            packed=packed,
        )
        outs.append(merge_programs(out[0] if isinstance(out, (tuple, list)) else out))
    return tuple(torch.cat(x, dim=0) for x in zip(*outs))


def partial_attention(qs, k_cache, v_cache, table, filled, block_size: int, packed: bool, cache=None, f8=None):
    """This rank's partial over each row's prior slots: the kernel on a device, torch elsewhere.

    The pools may be bound as uint8 (an FP8 cache carrier): the kernel takes them as they are and reads the bytes as FP8
    inside, after the load, so the graph holds no pool-sized view of the input; ``f8`` is the FP8 dtype the torch
    path views them as."""
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    num_pages = k_cache.shape[0]
    if can_run_kernel(qs) and eligible(block_size, qs.shape[-1], qs.shape[1], table.shape[1], packed, num_pages):
        return partial_kernel(qs, k_cache, v_cache, table, filled, block_size, packed, cache)
    return partial_torch(qs, k_cache, v_cache, table, filled, block_size, packed, f8)


def add_new_token(o, m, l, score, v_new, owner):
    """Join the new token to the partial of the rank that owns its slot.

    ``score`` ``[B, H]`` (the new token's scaled logit), ``v_new`` ``[B, D]``, ``owner`` ``[B]`` (1 on the owning rank).
    A rank that does not own the slot gets a logit of ``-1e30`` for it, which carries weight 0."""
    s = torch.where(owner.reshape(-1, 1) > 0, score, torch.full_like(score, NEG))
    top = torch.maximum(m, s)
    a = torch.exp(m - top)
    e = torch.exp(s - top)
    return o * a.unsqueeze(-1) + e.unsqueeze(-1) * v_new.float().unsqueeze(1), top, l * a + e


def merge_group(o, m, l, group, world: int):
    """Combine the DCP group's partials: ``o`` ``[B, Hg, D]`` fp32 unnormalised, ``m`` / ``l`` ``[B, Hg]``.

    Returns this rank's head(s), ``[B, Hg / world, D]`` BF16."""
    if world > 1:
        b, hg = m.shape
        stats = group.all_gather(torch.stack([m, l]).reshape(2 * b, hg).contiguous(), dim=0).view(world, 2, b, hg)
        top = stats[:, 0].amax(dim=0)
        denom = (torch.exp(stats[:, 0] - top) * stats[:, 1]).sum(dim=0)
    else:
        top, denom = m, l
    w = torch.exp(m - top) / denom.clamp(min=1e-30)
    out = (o * w.unsqueeze(-1)).to(torch.bfloat16)
    if world > 1:
        out = _reduce.reduce_scatter(group, out.contiguous(), is_decode=True, dim=1)
    return out

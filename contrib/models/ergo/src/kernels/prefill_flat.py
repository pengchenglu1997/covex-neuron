# SPDX-License-Identifier: Apache-2.0
"""Plain attention over a flat key list with a per-query key range, returning the softmax statistics.

Prefill of a global layer with a flat key buffer (``prefill_flat.py``) needs, per query row, the unnormalised
output ``o = exp(s - m) @ V``, the row maximum ``m`` and the row sum ``l = sum exp(s - m)`` over the keys in
``[bound_min, bound_max)`` of the buffer: the partial of one KV-parallel rank, merged across the group by the caller.
The library kernel ``attention_cte`` does exactly this when it is given the bounds (sequence packing),
``cache_softmax`` and ``skip_output_normalization``; no kernel of our own is needed, so this file only fixes the call
and turns the kernel's statistics into ``(m, l)`` per query row.

``flat_attention_partial`` runs the library kernel on a device and a torch implementation of the same contract
elsewhere (CPU mode, shapes the kernel does not take); the tests check both against each other and against a dense
reference.
"""

from __future__ import annotations

import torch

# attention_cte limits (vllm_neuron/functional/attention/attention_cte.py)
MAX_KEYS = 131072
MAX_BATCH = 512
KEY_TILE = 512


def prefill_flat_cte(q, k, v, bound_min, bound_max):
    """The library call. ``q`` [B, S, D] BF16, pre-scaled (the kernel scale is 1); ``k`` / ``v`` [Hkv, L, D] BF16,
    ``L`` a multiple of 512; ``bound_min`` / ``bound_max`` [B, S, 1] fp32: row ``i`` attends to keys ``j`` with
    ``bound_min <= j < bound_max``. Returns (unnormalised output fp32 [B, S, D], negated row max, row sum), the
    statistics as ``[B, 128, ceil(S / 128)]``."""
    import nki.language as nl
    from nkilib.core.attention.attention_cte import attention_cte

    return attention_cte(
        q, k, v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True, tp_out=False, cache_softmax=True,
        skip_output_normalization=True, bound_min=bound_min, bound_max=bound_max, out_dtype=nl.float32,
    )


def stats_to_rows(stat, rows: int):
    """Kernel statistic ``[B, 128, G]`` (query row ``g * 128 + p`` at ``[p, g]``) -> ``[B, rows]``."""
    b, p, g = stat.shape
    return stat.transpose(1, 2).reshape(b, g * p)[:, :rows]


def from_kernel(out, neg_max, row_sum, rows: int):
    """Kernel outputs -> ``(o [B, S, D] fp32, m [B, S] fp32, l [B, S] fp32)``."""
    return out.float(), -stats_to_rows(neg_max, rows).float(), stats_to_rows(row_sum, rows).float()


def torch_partial(q, k, v, bound_min, bound_max):
    """Same contract in torch. ``q`` [B, S, D] (scaled), ``k`` / ``v`` [Hkv, L, D], bounds [B, S, 1] fp32.

    A row without keys returns ``o = 0``, ``m = -1e30``, ``l = 0``.
    """
    b, s, _ = q.shape
    hkv = k.shape[0]
    rep = b // hkv
    kf = k.float().repeat_interleave(rep, dim=0)
    vf = v.float().repeat_interleave(rep, dim=0)
    scores = torch.bmm(q.float(), kf.transpose(1, 2))
    pos = torch.arange(k.shape[1], device=q.device, dtype=torch.float32).view(1, 1, -1)
    keep = (pos >= bound_min) & (pos < bound_max)
    scores = scores.masked_fill(~keep, float("-inf"))
    m = scores.amax(dim=-1)
    has = keep.any(dim=-1)
    m = torch.where(has, m, torch.full_like(m, -1e30))
    p = torch.exp(scores - m.unsqueeze(-1))
    p = torch.where(keep, p, torch.zeros_like(p))
    return torch.bmm(p, vf), m, p.sum(dim=-1)


def flat_attention_partial(q, k, v, bound_min, bound_max):
    """Partial attention of every row over its key range -> ``(o, m, l)`` as in ``torch_partial``.

    The library kernel runs when a device is present and the shapes fit its limits; otherwise torch.
    """
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    b, s, d = q.shape
    if not can_run_kernel(q) or k.shape[1] > MAX_KEYS or b > MAX_BATCH or d > 128 or k.shape[1] % KEY_TILE:
        return torch_partial(q, k, v, bound_min, bound_max)
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    out, neg_max, row_sum = wrap_nki(nki.jit()(prefill_flat_cte))[get_logical_nc_config()](
        q=q, k=k, v=v, bound_min=bound_min, bound_max=bound_max
    )
    o, m, l = from_kernel(out, neg_max, row_sum, s)
    has = bound_max > bound_min
    return (
        torch.where(has, o, torch.zeros_like(o)),
        torch.where(has.squeeze(-1), m, torch.full_like(m, -1e30)),
        torch.where(has.squeeze(-1), l, torch.zeros_like(l)),
    )

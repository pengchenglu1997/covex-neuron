# SPDX-License-Identifier: Apache-2.0
"""CPU test: FP8 packed KV bound as a BF16 carrier (1590dfa) against the direct FP8 binding.

Each case builds two ErgoAttention objects over two raw int8 buffers that start equal:
  direct  - the pre-carrier layout: K packed [nb, 1, B//2, D, 2] fp8 and V [nb, 1, B, D] fp8
            views of the raw bytes (what the runner bound before 1590dfa);
  carrier - the runner's layout: raw.view(bf16).view(2, nb, 1, B//2, D) slices with
            _kv_view = (fp8, packed), reinterpreted by ErgoAttention.k_cache / v_cache.
The model's own write (_write_kv) and the same kernel calls forward_prefill / forward_decode
make are run on both. Raw bytes and kernel outputs must be bit-identical; against BF16 they
must agree within FP8 tolerance.
"""

import math
import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn as nn

import vllm_neuron.functional as NF
from ergo_neuron.model import ErgoAttention
from vllm_neuron.functional.attention.attention_decode import _unswizzle_packed_k
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

FP8 = torch.float8_e4m3fn
BLOCK = 32
D = 128
NB = 12


def _raw():
    return torch.zeros(2 * NB * BLOCK * D, dtype=torch.int8)


def _mk(k, v, view, packed, scale):
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank = 1
    a.head_dim = D
    a._kv_view = view
    a.k_cache = k
    a.v_cache = v
    a.k_scale = torch.full((1, 1), scale, dtype=torch.bfloat16)
    a.v_scale = torch.full((1, 1), scale, dtype=torch.bfloat16)
    a.fp8_packed = packed
    return a


def direct_attn(raw, packed=True, scale=1.0):
    t = raw.view(FP8).view(2, NB, 1, BLOCK, D)
    k = t[0].view(NB, 1, BLOCK // 2, D, 2) if packed else t[0]
    return _mk(k, t[1], None, packed, scale)


def carrier_attn(raw, packed=True, scale=1.0):
    t = raw.view(torch.bfloat16).view(2, NB, 1, BLOCK // 2, D)
    a = _mk(t[0], t[1], (FP8, packed), packed, scale)
    a.fp8_packed = a.k_cache.dim() == a.v_cache.dim() + 1  # what bind_kv_cache computes
    assert a.fp8_packed == packed
    return a


def bf16_attn():
    t = torch.zeros(2, NB, 1, BLOCK, D, dtype=torch.bfloat16)
    return _mk(t[0], t[1], None, False, 1.0)


def _slots(block, start, n):
    return torch.arange(start, start + n) + block * BLOCK


def _write(a, k, v, slots, prescaled=False):
    ErgoAttention._write_kv(a, k.unsqueeze(0), v.unsqueeze(0), slots, BLOCK, prescaled)


def _fill(a, k, v, block_ids):
    slots = torch.cat([_slots(b, 0, BLOCK) for b in block_ids])[: k.shape[0]]
    cut = 37  # odd: the second chunk starts inside a packed pair
    _write(a, k[:cut], v[:cut], slots[:cut])
    _write(a, k[cut:], v[cut:], slots[cut:])


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


class _OneRank:
    ranks = (0,)

    def all_gather(self, x, dim=0):
        return x

    def reduce_scatter(self, x, dim=0):
        return x


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_write_path_bytes_equal_direct(packed, scale):
    torch.manual_seed(0)
    rd, rc = _raw(), _raw()
    d, c = direct_attn(rd, packed, scale), carrier_attn(rc, packed, scale)
    pad = torch.tensor([-1, -1])
    steps = [
        torch.cat([_slots(3, 0, 21), pad]),
        torch.cat([_slots(3, 21, 11), _slots(5, 0, 9)]),
        _slots(5, 9, 1),
        _slots(5, 10, 1),
        torch.cat([pad[:1], _slots(7, 30, 2), pad[:1]]),
    ]
    for s in steps:
        k = torch.randn(s.shape[0], D, dtype=torch.bfloat16) * 3
        v = torch.randn(s.shape[0], D, dtype=torch.bfloat16) * 3
        _write(d, k, v, s)
        _write(c, k, v, s)
    assert rd.view(torch.uint8).any()
    assert torch.equal(rd, rc), "carrier write landed on different bytes than the direct FP8 write"
    # and the carrier reads back exactly what was stored
    assert torch.equal(c.k_cache.view(torch.uint8), d.k_cache.view(torch.uint8))
    assert torch.equal(c.v_cache.view(torch.uint8), d.v_cache.view(torch.uint8))


def test_packed_layout_position_lanes_in_carrier_bytes():
    """Position 2j of a block is lane 0 and 2j+1 lane 1 of the packed slot, so in the BF16 carrier
    element (j, d) the low byte (little endian) is position 2j and the high byte is 2j+1."""
    rc = _raw()
    c = carrier_attn(rc, True, 1.0)
    k = torch.zeros(2, D, dtype=torch.bfloat16)
    k[0], k[1] = 1.0, -2.0  # positions 4 and 5 of block 3
    v = torch.zeros(2, D, dtype=torch.bfloat16)
    _write(c, k, v, _slots(3, 4, 2))
    carrier = rc.view(torch.bfloat16).view(2, NB, 1, BLOCK // 2, D)[0]
    raw16 = carrier.view(torch.int16)[3, 0, 2]  # slot j = 4 // 2 = 2
    lo = (raw16 & 0xFF).to(torch.uint8)
    hi = ((raw16 >> 8) & 0xFF).to(torch.uint8)
    one = torch.tensor([1.0]).to(FP8).view(torch.uint8)
    m2 = torch.tensor([-2.0]).to(FP8).view(torch.uint8)
    assert (lo == one).all() and (hi == m2).all()


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_sliding_and_global_prefill_reads(scale):
    torch.manual_seed(1)
    prior, s_q, nh = 64, 64, 2
    n = prior + s_q
    ids = [1, 3, 8, 10]
    k = torch.randn(n, D, dtype=torch.bfloat16)
    v = torch.randn(n, D, dtype=torch.bfloat16)
    q = torch.randn(nh, s_q, D, dtype=torch.bfloat16)
    rd, rc = _raw(), _raw()
    d, c, b = direct_attn(rd, True, scale), carrier_attn(rc, True, scale), bf16_attn()
    for a in (d, c, b):
        _fill(a, k, v, ids)
    assert torch.equal(rd, rc)
    table = torch.tensor([ids], dtype=torch.int32)
    scaling = 1.0 / math.sqrt(D)
    prior_t = torch.full((nh, 1), prior, dtype=torch.int32)

    def sliding(a, k_scale_float):
        out = NF.segmented_attention(
            q, k_cache=a.k_cache, v_cache=a.v_cache, block_tables=table, prior_tokens=prior_t,
            block_size=BLOCK, kv_segment_size=2048, scale=scaling / k_scale_float,
            sliding_window=512, tp_q=True, tp_out=True, fp8_packed=a.fp8_packed,
        )
        return out / k_scale_float if k_scale_float != 1.0 else out

    dq = torch.full((128, 1), 1.0 / scale, dtype=torch.float32)

    def glob(a):
        return NF.segmented_attention_cp(
            q=q, k_cache=a.k_cache, v_cache=a.v_cache, block_tables=table,
            prior_tokens=torch.tensor(prior), block_size=BLOCK,
            cp_rank=torch.zeros(1, 1, dtype=torch.int32), cp_world_size=1,
            cp_kv_cache_interleave_size=BLOCK, cp_group=_OneRank(), scale=scaling,
            tp_q=True, tp_out=True, fp8_packed=a.fp8_packed,
            k_scale=dq if a.fp8_packed else None, v_scale=dq if a.fp8_packed else None,
        )

    sd, sc, sb = sliding(d, scale), sliding(c, scale), sliding(b, 1.0)
    gd, gc, gb = glob(d), glob(c), glob(b)
    assert torch.equal(sd, sc) and torch.equal(gd, gc)
    assert torch.isfinite(sc.float()).all() and torch.isfinite(gc.float()).all()
    assert _rel(sc, sb) < 8e-2 and _rel(gc, gb) < 8e-2


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_decode_read_and_write(scale):
    torch.manual_seed(3)
    H, B = 256, 2
    priors = [45, 70]
    tables = [[2, 4, 6, 8], [3, 5, 7, 9]]
    rd, rc = _raw(), _raw()
    d, c, b = direct_attn(rd, True, scale), carrier_attn(rc, True, scale), bf16_attn()
    for n, blocks in zip(priors, tables):
        k = torch.randn(n, D, dtype=torch.bfloat16)
        v = torch.randn(n, D, dtype=torch.bfloat16)
        for a in (d, c, b):
            _fill(a, k, v, blocks)
    X = torch.randn(B, 1, H, dtype=torch.bfloat16)
    Wq = (torch.randn(H, 3 * D) / math.sqrt(H)).to(torch.bfloat16)
    Wo = (torch.randn(D, H) / math.sqrt(D)).to(torch.bfloat16)
    table = torch.tensor(tables, dtype=torch.int32)
    pos = torch.tensor(priors, dtype=torch.float32).view(B, 1)
    ones = torch.ones(1, D, dtype=torch.bfloat16)

    def run(a, ksf):
        # the same cache handling as ErgoAttention.forward_decode
        fp8_kv = a.k_cache.dtype == FP8
        kc = a.k_cache.squeeze(1) if a.k_cache.dim() == (5 if a.fp8_packed else 4) else a.k_cache
        vc = a.v_cache.squeeze(1) if a.v_cache.dim() == 4 else a.v_cache
        return NF.attention_decode(
            X=X, X_hidden_dim_actual=H, rmsnorm_X_enabled=False, W_qkv=Wq, bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=1e-6,
            rmsnorm_QK_pre_rope_W_Q=ones, rmsnorm_QK_pre_rope_W_K=ones,
            rmsnorm_QK_post_rope_enabled=False, cos=None, sin=None, rope_contiguous_layout=True,
            K_cache_transposed=False, active_blocks_table=table, K_cache=kc, V_cache=vc,
            pos_ids=pos, softmax_scale=(1.0 / math.sqrt(D)) / ksf, update_cache=False,
            W_out=Wo / ksf, bias_out=None, transposed_out=False, out_in_sb=False,
            k_scale=a.k_scale if fp8_kv else None, v_scale=a.v_scale if fp8_kv else None,
            fp8_packed=a.fp8_packed,
        )

    od, kd, vd = run(d, scale)
    oc, kc_, vc_ = run(c, scale)
    ob, _, _ = run(b, 1.0)
    assert torch.equal(od, oc) and torch.equal(kd, kc_) and torch.equal(vd, vc_)
    assert _rel(oc, ob) < 8e-2
    slots = torch.tensor([bl[p // BLOCK] * BLOCK + p % BLOCK for p, bl in zip(priors, tables)])
    for a, kn, vn in ((d, kd, vd), (c, kc_, vc_)):
        _write(a, kn.permute(1, 2, 0).reshape(B, D), vn.reshape(B, D), slots, prescaled=True)
    assert torch.equal(rd, rc)

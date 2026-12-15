"""FP8 global KV bound as a BF16 carrier (--kv-cache-dtype-skip-layers sliding_window).

One raw buffer holds a global FP8 layer and BF16 sliding layers. AOTAutograd refuses
input mutations on aliased views of different dtypes, which stopped the first device
start (12-12). The runner binds the FP8 layer as a BF16 view of the same bytes and
ErgoAttention.k_cache / v_cache reinterpret it inside the graph.
"""

import pytest
import torch
import torch.nn as nn
from ergo_neuron.model import ErgoAttention

FP8 = torch.float8_e4m3fn
NB, H, BS, D = 6, 1, 32, 8  # global block 32; the sliding BF16 block is 16


def _attn_with(k, v, view):
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a._kv_view = None
    a.k_cache = None
    a.v_cache = None
    a._kv_view = view
    a.k_cache = k
    a.v_cache = v
    return a


def _raw():
    return torch.zeros(2 * NB * H * BS * D, dtype=torch.int8)


@pytest.mark.parametrize("packed", [True, False])
def test_carrier_reinterprets_the_same_bytes(packed):
    raw = _raw()
    direct = raw.view(FP8).view(2, NB, H, BS, D)
    carrier = raw.view(torch.bfloat16).view(2, NB, H, BS // 2, D)
    a = _attn_with(carrier[0], carrier[1], (FP8, packed))
    k, v = a.k_cache, a.v_cache
    assert k.dtype == FP8 and v.dtype == FP8
    assert tuple(v.shape) == (NB, H, BS, D)
    assert tuple(k.shape) == ((NB, H, BS // 2, D, 2) if packed else (NB, H, BS, D))
    # Writes through the reinterpreted views land on exactly the bytes the direct
    # FP8 views address.
    vals = torch.randn(NB, H, BS, D).clamp(-200, 200).to(FP8)
    v.copy_(vals)
    assert torch.equal(direct[1].view(torch.uint8), vals.view(torch.uint8))
    kk = torch.randn(k.shape).clamp(-200, 200).to(FP8)
    k.copy_(kk)
    want = direct[0].view(k.shape) if packed else direct[0]
    assert torch.equal(want.view(torch.uint8), kk.view(torch.uint8))


def test_no_view_returns_the_bound_tensor():
    raw = _raw()
    t = raw.view(torch.bfloat16).view(2, NB, H, BS // 2, D)
    k, v = t[0], t[1]
    a = _attn_with(k, v, None)
    assert a.k_cache is k and a.v_cache is v


def test_bind_kv_cache_sets_views_and_packed_flag():
    from ergo_neuron.model import ErgoForCausalLM

    raw = _raw()
    carrier = raw.view(torch.bfloat16).view(2, NB, H, BS // 2, D)
    m = ErgoForCausalLM.__new__(ErgoForCausalLM)
    nn.Module.__init__(m)
    layer = nn.Module()
    layer.self_attn = _attn_with(None, None, None)
    m.model = nn.Module()
    m.model.layers = nn.ModuleList([layer])
    m._kv_cache_views = {"layers.0.self_attn": (FP8, True)}
    m.bind_kv_cache({"layers.0.self_attn": [carrier[0], carrier[1]]})
    assert layer.self_attn.fp8_packed is True
    assert layer.self_attn.k_cache.dtype == FP8


def _mutate(k_fp8, v_fp8, k_sl, v_sl, idx, kv, sl):
    k_fp8.index_put_((idx,), kv.to(k_fp8.dtype))
    v_fp8.index_put_((idx,), kv.to(v_fp8.dtype))
    k_sl.index_put_((idx,), sl)
    v_sl.index_put_((idx,), sl)
    return k_fp8.float().sum() + k_sl.float().sum()


def test_compiled_graph_accepts_carriers_and_matches_eager():
    """aot_eager: the carrier layout compiles, and its writes equal eager's."""
    raw_c = _raw()
    sl = raw_c.view(torch.bfloat16).view(2, NB, H, BS // 2, D)  # sliding BF16 b16

    def step(gk, gv, sk, sv, idx, kv, s):
        k = gk.view(FP8).view(NB, H, BS // 2, D, 2)
        v = gv.view(FP8).view(NB, H, BS, D)
        k.view(NB, H, BS, D).index_put_((idx,), kv.to(FP8))
        v.index_put_((idx,), kv.to(FP8))
        sk.index_put_((idx,), s)
        sv.index_put_((idx,), s)
        return v.float().sum() + sk.float().sum()

    idx = torch.tensor([1, 4])
    kv = torch.randn(2, H, BS, D)
    s = torch.randn(2, H, BS // 2, D).to(torch.bfloat16)
    raw_e = _raw()
    sl_e = raw_e.view(torch.bfloat16).view(2, NB, H, BS // 2, D)
    step(sl_e[0], sl_e[1], sl_e[0], sl_e[1], idx, kv, s)
    torch._dynamo.reset()
    compiled = torch.compile(step, backend="aot_eager", fullgraph=True)
    compiled(sl[0], sl[1], sl[0], sl[1], idx, kv, s)
    assert torch.equal(raw_c, raw_e)


def test_old_layout_hits_the_device_error_on_cpu():
    """The layout before the fix (FP8 and BF16 views of one buffer as graph inputs)
    raises the same AOTAutograd error the device start logged."""
    raw = _raw()
    g = raw.view(FP8).view(2, NB, H, BS, D)
    sl = raw.view(torch.bfloat16).view(2, NB, H, BS // 2, D)

    def step(gk, gv, sk, sv, idx, kv, s):
        gk.index_put_((idx,), kv.to(FP8))
        gv.index_put_((idx,), kv.to(FP8))
        sk.index_put_((idx,), s)
        sv.index_put_((idx,), s)
        return gv.float().sum() + sk.float().sum()

    idx = torch.tensor([1, 4])
    kv = torch.randn(2, H, BS, D)
    s = torch.randn(2, H, BS // 2, D).to(torch.bfloat16)
    torch._dynamo.reset()
    compiled = torch.compile(step, backend="aot_eager", fullgraph=True)
    with pytest.raises(Exception, match="views with different dtypes"):
        compiled(g[0], g[1], sl[0], sl[1], idx, kv, s)

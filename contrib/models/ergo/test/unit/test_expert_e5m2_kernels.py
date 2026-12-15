# SPDX-License-Identifier: Apache-2.0
"""NKI CPU-simulator checks of the expert kernels with FP8 e5m2 weights, against the torch reference.

The decode kernel (``moe_tkg``) and the prefill kernel (``moe_cte``) run in ``nki.simulate`` (LNC 2) on weights made
by ``mxfp4_to_fp8_rows``, and are compared with ``moe.expert_ffn`` (the dense torch reference, which upcasts the FP8
weight with ``.to(bf16)``). The same MXFP4 weights go through the e4m3 and e5m2 conversions: both are value-exact
there (scales within 14 binades), so the two kernels must give the same output.

What this shows: the kernels take an e5m2 weight tensor (dtype picked from the tensor, no e4m3 left in the path),
index it correctly and compute the same function. What it does not show: neuronx-cc lowering, device numerics or
timing. The simulator accepts things the hardware lowering rejects, so a device smoke run is still needed.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

from ergo_neuron.kernels.moe_cte import ergo_moe_cte_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel  # noqa: E402
from ergo_neuron.moe import expert_ffn  # noqa: E402
from ergo_neuron.mxfp4 import mxfp4_to_fp8_rows  # noqa: E402

BF16 = ml_dtypes.bfloat16
EPS = 1e-6
_NP_FP8 = {torch.float8_e5m2: ml_dtypes.float8_e5m2, torch.float8_e4m3fn: ml_dtypes.float8_e4m3fn}


def _np(t):
    """torch tensor -> numpy array; FP8 and bf16 go through their bits."""
    if t.dtype in _NP_FP8:
        return t.contiguous().view(torch.uint8).numpy().view(_NP_FP8[t.dtype])
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(BF16)
    return t.contiguous().numpy()


def _experts(fmt, E, H, I, seed, lo=118, hi=124):
    """E random MXFP4 experts converted as the loader does: up ``[E, H, I]`` + scale ``[E, I]``, down
    ``[E, I, H]`` + scale ``[E, H]``, all in FP8 of ``fmt`` (blocks and scales are the same for any ``fmt``)."""
    g = torch.Generator().manual_seed(seed)

    def one(out, inn):
        b = torch.randint(0, 256, (E, out, inn // 2), dtype=torch.uint8, generator=g)
        s = torch.randint(lo, hi + 1, (E, out, inn // 32), dtype=torch.uint8, generator=g)
        ws, rs = [], []
        for e in range(E):
            w, r, n = mxfp4_to_fp8_rows(b[e], s[e], fmt)
            assert n == 0
            ws.append(w.t().contiguous())
            rs.append(r)
        return torch.stack(ws), torch.stack(rs)

    up, up_s = one(I, H)
    down, down_s = one(H, I)
    return up, up_s, down, down_s


def _tkg(x, ids, count, up, up_s, down):
    out = nki.simulate(ergo_moe_tkg_ctl_kernel)(
        x=_np(x), ids=ids.numpy(), count=count.numpy(), up_weight=_np(up), up_scale=up_s.numpy(),
        down_weight=_np(down), dge="auto", nbuf=6,
    )
    return torch.from_numpy(np.asarray(out, np.float32).copy())  # [2, E, T, H]


def _tkg_expert(out, e, down_s, norm_w):
    """The epilogue ``ErgoMoE._routed_tkg`` applies to the kernel's two partials of expert ``e``."""
    y = out[:, e].sum(0) * down_s[e]
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)
    return y * norm_w[e]


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 13, 17, 24, 31, 32])
def test_tkg_e5m2_matches_the_torch_reference(T):
    E, H, I = 3, 2048, 1024
    up, up_s, down, down_s = _experts("e5m2", E, H, I, seed=T)
    assert up.dtype == torch.float8_e5m2
    g = torch.Generator().manual_seed(100 + T)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    norm_w = 1.0 + 0.1 * torch.randn(E, H, generator=g)
    busy = [2, 0]  # expert 1 is idle: never read, never written
    ids = torch.tensor(busy + [1], dtype=torch.int32).view(1, E, 1)
    out = _tkg(x, ids, torch.tensor([[len(busy)]], dtype=torch.int32), up, up_s, down)
    assert out.shape == (2, E, T, H)
    for e in busy:
        got = _tkg_expert(out, e, down_s, norm_w)
        ref = expert_ffn(x, up[e], up_s[e], down[e], down_s[e], norm_w[e], EPS)
        assert not torch.isnan(got).any()
        assert _rel(got, ref) < 0.02, (e, _rel(got, ref))


@pytest.mark.parametrize("T", [1, 7, 32])
def test_tkg_e5m2_equals_e4m3_on_the_same_mxfp4_weights(T):
    # Both formats hold these weights exactly, so the kernel's arithmetic is the same: the outputs agree.
    E, H, I = 2, 2048, 1024
    a = _experts("e5m2", E, H, I, seed=7)
    b = _experts("e4m3", E, H, I, seed=7)
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    ids = torch.tensor([0, 1], dtype=torch.int32).view(1, E, 1)
    count = torch.tensor([[2]], dtype=torch.int32)
    o5 = _tkg(x, ids, count, a[0], a[1], a[2])
    o4 = _tkg(x, ids, count, b[0], b[1], b[2])
    assert not torch.isnan(o5).any()
    assert _rel(o5 * a[3][None, :, None, :], o4 * b[3][None, :, None, :]) < 1e-3


def _blockwise(comb, B):
    """token_position_to_id, block_to_expert, conditions for ``comb [T, E]`` (what NF.build_blockwise_mapping
    returns): blocks of up to B tokens per expert, then one padding block, then the two extra condition slots."""
    T, E = comb.shape
    tok, blk = [], []
    for e in range(E):
        ids = (comb[:, e] != 0).nonzero().flatten().tolist()
        for i in range(0, len(ids), B):
            chunk = ids[i : i + B]
            tok += chunk + [-1] * (B - len(chunk))
            blk.append(e)
    n_real = len(blk)
    tok += [-1] * B
    blk.append(0)
    cond = [1] * n_real + [0] * 3
    return (torch.tensor(tok, dtype=torch.int32), torch.tensor(blk, dtype=torch.int32),
            torch.tensor(cond, dtype=torch.int32))


def _cte(x, comb, up, up_s, down, down_s, norm_w, B=256):
    T, E = comb.shape
    tok, blk, cond = _blockwise(comb, B)
    up_s2 = torch.stack([torch.zeros_like(up_s), up_s], dim=1)  # the library reads [E, 2, I]; Ergo has no gate
    out = nki.simulate(ergo_moe_cte_kernel)(
        hidden_states=_np(x), expert_affinities_masked=_np(comb.to(torch.bfloat16).reshape(-1, 1)),
        up_weight=_np(up), up_scale=up_s2.numpy(), down_weight=_np(down),
        down_scale=down_s.view(E, 1, -1).numpy(), expert_norm=norm_w.numpy(),
        token_position_to_id=tok.numpy(), block_to_expert=blk.numpy(), conditions=cond.numpy(),
        block_size=B, num_static_block=0, eps=EPS,
    )
    return torch.from_numpy(np.asarray(out, np.float32).copy())


def _cte_reference(x, comb, up, up_s, down, down_s, norm_w):
    ref = torch.zeros(x.shape[0], x.shape[1])
    for e in range(comb.shape[1]):
        y = expert_ffn(x, up[e], up_s[e], down[e], down_s[e], norm_w[e], EPS)
        ref = ref + y * comb[:, e : e + 1].to(torch.bfloat16).float()
    return ref


def _routing(T, E, k, seed):
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(T, E, generator=g)
    top = scores.topk(k, dim=-1).indices
    comb = torch.zeros(T, E)
    comb.scatter_(1, top, 0.5 + torch.rand(T, k, generator=g))
    return comb


@pytest.mark.parametrize("T", [129, 200, 300])
def test_cte_e5m2_matches_the_torch_reference(T):
    E, H, I = 3, 2048, 1024
    up, up_s, down, down_s = _experts("e5m2", E, H, I, seed=T)
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    norm_w = 1.0 + 0.1 * torch.randn(E, H, generator=g)
    comb = _routing(T, E, 2, seed=T)
    got = _cte(x, comb, up, up_s, down, down_s, norm_w)
    ref = _cte_reference(x, comb, up, up_s, down, down_s, norm_w)
    assert got.shape == ref.shape and not torch.isnan(got).any()
    assert _rel(got, ref) < 0.02, _rel(got, ref)


def test_cte_e5m2_equals_e4m3_on_the_same_mxfp4_weights():
    E, H, I, T = 3, 2048, 1024, 200
    a = _experts("e5m2", E, H, I, seed=11)
    b = _experts("e4m3", E, H, I, seed=11)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    norm_w = 1.0 + 0.1 * torch.randn(E, H, generator=g)
    comb = _routing(T, E, 2, seed=5)
    o5 = _cte(x, comb, *a, norm_w)
    o4 = _cte(x, comb, *b, norm_w)
    assert not torch.isnan(o5).any()
    assert _rel(o5, o4) < 1e-3


def test_tkg_check_rejects_e5m2_bytes_read_as_e4m3():
    # Self-check of the comparison above: the same bytes labelled e4m3 (what a hard-coded e4m3 view does) are far off.
    E, H, I, T = 2, 2048, 1024, 4
    up, up_s, down, down_s = _experts("e5m2", E, H, I, seed=3)
    g = torch.Generator().manual_seed(9)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    norm_w = torch.ones(E, H)
    ids = torch.tensor([0, 1], dtype=torch.int32).view(1, E, 1)
    out = nki.simulate(ergo_moe_tkg_ctl_kernel)(
        x=_np(x), ids=ids.numpy(), count=np.array([[2]], np.int32),
        up_weight=_np(up).view(np.uint8).view(ml_dtypes.float8_e4m3fn), up_scale=up_s.numpy(),
        down_weight=_np(down).view(np.uint8).view(ml_dtypes.float8_e4m3fn), dge="auto", nbuf=6,
    )
    out = torch.from_numpy(np.asarray(out, np.float32).copy())
    got = _tkg_expert(out, 0, down_s, norm_w)
    ref = expert_ffn(x, up[0], up_s[0], down[0], down_s[0], norm_w[0], EPS)
    assert _rel(got, ref) > 0.5


def test_tkg_e5m2_with_scales_spread_over_28_binades():
    # Scales 100..128: rows whose blocks lie up to 28 binades apart, which e4m3 cannot hold (e5m2 stays exact).
    E, H, I, T = 2, 2048, 1024, 6
    up, up_s, down, down_s = _experts("e5m2", E, H, I, seed=21, lo=100, hi=128)
    g = torch.Generator().manual_seed(21)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    norm_w = 1.0 + 0.1 * torch.randn(E, H, generator=g)
    ids = torch.tensor([1, 0], dtype=torch.int32).view(1, E, 1)
    out = _tkg(x, ids, torch.tensor([[2]], dtype=torch.int32), up, up_s, down)
    for e in (0, 1):
        got = _tkg_expert(out, e, down_s, norm_w)
        ref = expert_ffn(x, up[e], up_s[e], down[e], down_s[e], norm_w[e], EPS)
        assert not torch.isnan(got).any()
        assert _rel(got, ref) < 0.02, (e, _rel(got, ref))


@pytest.mark.parametrize("T", [1, 32])
def test_tkg_e5m2_at_the_served_shape(T):
    # H 8192, I 4096 (the released model's expert), scales spread over 14 binades as in the checkpoint's widest rows.
    E, H, I = 2, 8192, 4096
    up, up_s, down, down_s = _experts("e5m2", E, H, I, seed=1, lo=111, hi=125)
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    norm_w = 1.0 + 0.1 * torch.randn(E, H, generator=g)
    ids = torch.tensor([1, 0], dtype=torch.int32).view(1, E, 1)
    out = _tkg(x, ids, torch.tensor([[2]], dtype=torch.int32), up, up_s, down)
    for e in (0, 1):
        got = _tkg_expert(out, e, down_s, norm_w)
        ref = expert_ffn(x, up[e], up_s[e], down[e], down_s[e], norm_w[e], EPS)
        assert _rel(got, ref) < 0.02, (e, _rel(got, ref))


@pytest.mark.slow
def test_cte_e5m2_at_the_served_shape():
    E, H, I, T = 2, 8192, 4096, 200
    up, up_s, down, down_s = _experts("e5m2", E, H, I, seed=1, lo=111, hi=125)
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    norm_w = 1.0 + 0.1 * torch.randn(E, H, generator=g)
    comb = _routing(T, E, 1, seed=T)
    got = _cte(x, comb, up, up_s, down, down_s, norm_w)
    ref = _cte_reference(x, comb, up, up_s, down, down_s, norm_w)
    assert not torch.isnan(got).any()
    assert _rel(got, ref) < 0.02, _rel(got, ref)

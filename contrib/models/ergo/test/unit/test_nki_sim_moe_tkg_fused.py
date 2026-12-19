# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the fused LNC2 SBUF epilogue in ``moe_tkg.py`` and ``moe_tkg_rows.py``.

Verifies both ``ergo_moe_tkg_ctl_kernel`` (T <= 32) and ``ergo_moe_tkg_rows_kernel`` (T <= 256)
against the exact FP32 torch reference (sum over busy experts of ``comb * expert_ffn``):
  - ``nki.simulate`` across decode/verify row counts, empty/partial/full busy sets,
    both ``e5m2`` and ``e4m3`` weights, poisoned idle experts (NaN bytes), and unrouted
    tokens (``comb == 0``).
  - Real ``neuronx-cc`` LNC2 compilation + BIRSim when ``ERGO_RUN_BIRSIM=1``.
"""

import os
import shutil
import subprocess

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg_rows import ergo_moe_tkg_rows_kernel  # noqa: E402
from ergo_neuron.moe import expert_ffn  # noqa: E402

EPS = 1e-6
E = 4
H, I = 4096, 2048
FMTS = {
    "e5m2": (torch.float8_e5m2, ml_dtypes.float8_e5m2, 48.0),
    "e4m3": (torch.float8_e4m3fn, ml_dtypes.float8_e4m3fn, 192.0),
}
BIRSIM_FMTS = {
    "e5m2": (ml_dtypes.float8_e5m2, 48.0),
    "e4m3": (ml_dtypes.float8_e4m3, 192.0),
}


def _np(t):
    for tdt, ndt, _ in FMTS.values():
        if t.dtype == tdt:
            return t.contiguous().view(torch.uint8).numpy().view(ndt)
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


def _make_problem(fmt, T, busy, seed=7, h=H, i=I):
    tdt, _, top = FMTS[fmt]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, h, generator=g).to(torch.bfloat16)
    up = (torch.randn(E, h, i, generator=g) * 0.25).clamp(-top, top).to(tdt)
    down = (torch.randn(E, i, h, generator=g) * 0.25).clamp(-top, top).to(tdt)
    up_s = torch.exp2(torch.randint(-3, 1, (E, i), generator=g).float())
    down_s = torch.exp2(torch.randint(-3, 1, (E, h), generator=g).float())
    norm_w = 1.0 + 0.1 * torch.randn(E, h, generator=g)
    comb = torch.zeros(E, T, dtype=torch.float32)
    for e in busy:
        comb[e] = torch.rand(T, generator=g)
    if T >= 2 and busy:
        comb[:, -1] = 0.0  # unrouted token must stay exact zero
    up_p, down_p = up.clone(), down.clone()
    for e in range(E):
        if e not in busy:
            up_p[e] = torch.full_like(up_p[e].view(torch.uint8), 0x7F).view(tdt)
            down_p[e] = torch.full_like(down_p[e].view(torch.uint8), 0x7F).view(tdt)
    order = busy + [e for e in range(E) if e not in busy]
    ids = torch.tensor(order, dtype=torch.int32).view(1, E, 1)
    count = torch.tensor([[len(busy)]], dtype=torch.int32)
    return dict(
        x=x, up=up, down=down, up_p=up_p, down_p=down_p,
        up_s=up_s, down_s=down_s, norm_w=norm_w, comb=comb,
        ids=ids, count=count,
    )


def _ref(p, busy):
    out = torch.zeros(p["x"].shape[0], p["x"].shape[1], dtype=torch.float32)
    for e in busy:
        y = expert_ffn(
            p["x"], p["up"][e], p["up_s"][e], p["down"][e], p["down_s"][e], p["norm_w"][e], EPS
        )
        out = out + y * p["comb"][e].unsqueeze(1)
    return out


@pytest.mark.parametrize("fmt", ["e5m2", "e4m3"])
@pytest.mark.parametrize("T,busy", [(1, [2]), (8, [0, 3]), (14, [1, 2, 3]), (16, [0, 1, 2, 3]), (32, [2, 0])])
def test_ctl_fused_epilogue_matches_reference(fmt, T, busy):
    p = _make_problem(fmt, T, busy, seed=100 + T)
    got = nki.simulate(ergo_moe_tkg_ctl_kernel)(
        x=_np(p["x"]), ids=p["ids"].numpy(), count=p["count"].numpy(),
        up_weight=_np(p["up_p"]), up_scale=p["up_s"].numpy(), down_weight=_np(p["down_p"]),
        down_scale=p["down_s"].numpy(), expert_norm=p["norm_w"].numpy(),
        comb=p["comb"].numpy(), eps=EPS, dge="auto", nbuf=6,
    )
    got = torch.from_numpy(np.asarray(got, np.float32).copy())
    ref = _ref(p, busy)
    assert got.shape == ref.shape == (T, H)
    assert torch.isfinite(got).all()
    if T >= 2:
        assert torch.equal(got[-1], torch.zeros_like(got[-1]))
    rel = float((got - ref).abs().max() / ref.abs().max())
    assert rel < 0.02, f"ctl fused rel err={rel:.5f}"


def test_ctl_fused_epilogue_zero_busy_returns_zeros():
    p = _make_problem("e5m2", 8, [], seed=55)
    got = nki.simulate(ergo_moe_tkg_ctl_kernel)(
        x=_np(p["x"]), ids=p["ids"].numpy(), count=p["count"].numpy(),
        up_weight=_np(p["up_p"]), up_scale=p["up_s"].numpy(), down_weight=_np(p["down_p"]),
        down_scale=p["down_s"].numpy(), expert_norm=p["norm_w"].numpy(),
        comb=p["comb"].numpy(), eps=EPS, dge="auto", nbuf=6,
    )
    got = torch.from_numpy(np.asarray(got, np.float32).copy())
    assert got.shape == (8, H)
    assert torch.equal(got, torch.zeros_like(got))


@pytest.mark.parametrize("fmt", ["e5m2", "e4m3"])
@pytest.mark.parametrize("T,busy", [(33, [1, 3]), (48, [0, 2]), (64, [2, 0, 1]), (96, [3, 1])])
def test_rows_fused_epilogue_matches_reference(fmt, T, busy):
    p = _make_problem(fmt, T, busy, seed=200 + T)
    got = nki.simulate(ergo_moe_tkg_rows_kernel)(
        x=_np(p["x"]), ids=p["ids"].numpy(), count=p["count"].numpy(),
        up_weight=_np(p["up_p"]), up_scale=p["up_s"].numpy(), down_weight=_np(p["down_p"]),
        down_scale=p["down_s"].numpy(), expert_norm=p["norm_w"].numpy(),
        comb=p["comb"].numpy(), eps=EPS, dge="auto", nbuf=6,
    )
    got = torch.from_numpy(np.asarray(got, np.float32).copy())
    ref = _ref(p, busy)
    assert got.shape == ref.shape == (T, H)
    assert torch.isfinite(got).all()
    assert torch.equal(got[-1], torch.zeros_like(got[-1]))
    rel = float((got - ref).abs().max() / ref.abs().max())
    assert rel < 0.02, f"rows fused rel err={rel:.5f}"


def test_rows_fused_epilogue_zero_busy_returns_zeros():
    p = _make_problem("e5m2", 96, [], seed=56)
    got = nki.simulate(ergo_moe_tkg_rows_kernel)(
        x=_np(p["x"]), ids=p["ids"].numpy(), count=p["count"].numpy(),
        up_weight=_np(p["up_p"]), up_scale=p["up_s"].numpy(), down_weight=_np(p["down_p"]),
        down_scale=p["down_s"].numpy(), expert_norm=p["norm_w"].numpy(),
        comb=p["comb"].numpy(), eps=EPS, dge="auto", nbuf=6,
    )
    got = torch.from_numpy(np.asarray(got, np.float32).copy())
    assert got.shape == (96, H)
    assert torch.equal(got, torch.zeros_like(got))


def _backend_missing_libs():
    try:
        import neuronxcc
    except ImportError:
        return "neuronxcc is not installed"
    walrus = os.path.join(os.path.dirname(neuronxcc.__file__), "starfish", "bin", "walrus_driver")
    if not os.path.exists(walrus) or shutil.which("ldd") is None:
        return None
    out = subprocess.run(["ldd", walrus], capture_output=True, text=True).stdout
    missing = [line.split()[0] for line in out.splitlines() if "not found" in line]
    return f"walrus_driver needs {', '.join(missing)}" if missing else None


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("kernel,T", [
    (ergo_moe_tkg_ctl_kernel, 16),
    (ergo_moe_tkg_ctl_kernel, 32),
    (ergo_moe_tkg_rows_kernel, 64),
    (ergo_moe_tkg_rows_kernel, 96),
    (ergo_moe_tkg_rows_kernel, 128),
])
def test_fused_epilogue_birsim_production_shape(kernel, T):
    missing = _backend_missing_libs()
    if missing:
        pytest.skip(missing)
    from nki.framework.compiled import StandaloneKernel

    Hp = int(os.environ.get("K02_H", 8192))
    Ip = int(os.environ.get("K02_I", 4096))
    nd, top = BIRSIM_FMTS["e5m2"]
    rng = np.random.default_rng(300 + T)
    busy = [2, 0]
    x = rng.standard_normal((T, Hp)).astype(np.float32).astype(ml_dtypes.bfloat16)
    up = (rng.standard_normal((E, Hp, Ip)).astype(np.float32) * 0.25).clip(-top, top).astype(nd)
    down = (rng.standard_normal((E, Ip, Hp)).astype(np.float32) * 0.25).clip(-top, top).astype(nd)
    up_s = np.exp2(rng.integers(-3, 1, (E, Ip))).astype(np.float32)
    down_s = np.exp2(rng.integers(-3, 1, (E, Hp))).astype(np.float32)
    norm_w = (1.0 + 0.1 * rng.standard_normal((E, Hp))).astype(np.float32)
    comb = np.zeros((E, T), dtype=np.float32)
    for e in busy:
        comb[e] = rng.random(T).astype(np.float32)
    comb[:, -1] = 0.0
    up_p, down_p = up.copy(), down.copy()
    for e in range(E):
        if e not in busy:
            up_p[e] = np.full(up[e].shape, 0x7F, np.uint8).view(nd)
            down_p[e] = np.full(down[e].shape, 0x7F, np.uint8).view(nd)
    ids = np.array(busy + [e for e in range(E) if e not in busy], np.int32).reshape(1, E, 1)
    count = np.array([[len(busy)]], np.int32)

    got = np.asarray(
        StandaloneKernel(func=kernel.func, target="trn2", _enable_simulation=True, lnc=2)(
            x=x, ids=ids, count=count,
            up_weight=up_p, up_scale=up_s, down_weight=down_p,
            down_scale=down_s, expert_norm=norm_w, comb=comb, eps=EPS,
            dge="auto", nbuf=6,
        ),
        np.float32,
    )
    assert got.shape == (T, Hp)
    assert np.isfinite(got).all()
    assert np.array_equal(got[-1], np.zeros(Hp, dtype=np.float32))
    xb = torch.from_numpy(np.asarray(x, np.float32).copy()).to(torch.bfloat16)
    ref = torch.zeros(T, Hp, dtype=torch.float32)
    for e in busy:
        y = expert_ffn(
            xb,
            torch.from_numpy(np.asarray(up[e], np.float32).copy()).to(torch.bfloat16),
            torch.from_numpy(up_s[e].copy()),
            torch.from_numpy(np.asarray(down[e], np.float32).copy()).to(torch.bfloat16),
            torch.from_numpy(down_s[e].copy()),
            torch.from_numpy(norm_w[e].copy()),
            EPS,
        )
        ref = ref + y * torch.from_numpy(comb[e].copy()).unsqueeze(1)
    rel = float((torch.from_numpy(got.copy()) - ref).abs().max() / ref.abs().max())
    assert rel < 0.02, f"BIRSIM {kernel.__name__} T={T} rel err={rel:.5f}"

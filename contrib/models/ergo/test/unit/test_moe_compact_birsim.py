# SPDX-License-Identifier: Apache-2.0
"""neuronx-cc compile for trn2 (LNC 2) and BIRSim of the row-compaction kernels, on the CPU.

``nki.simulate`` (test_moe_compact_sim.py) runs the kernels' Python on numpy. Here they go through the real compiler:
SBUF and PSUM allocation, DMA and GpSimd legality, scheduling, and the compiler's instruction simulator. That is the
gate before a device run. It is not the device: hardware numerics and every timing question stay device questions.

Opt-in: ``ERGO_RUN_BIRSIM=1`` (needs ``libarchive13t64`` for the backend; see test_moe_tkg_rows_birsim.py).
``K02_BIRSIM_T`` (comma list) overrides the row counts; ``K02_H`` / ``K02_I`` the shape (default 8192 / 4096).
Routing here is synthetic: a hit matrix where each local expert gets about T / 32 rows (uniform top-8 of 256) plus a
skewed case with one expert above 32 rows (two items).
"""

import os
import shutil
import subprocess

import pytest

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1"),
]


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


_missing = _backend_missing_libs() if os.environ.get("ERGO_RUN_BIRSIM") == "1" else None
if _missing:
    pytest.skip(_missing, allow_module_level=True)

from nki.framework.compiled import StandaloneKernel  # noqa: E402

from ergo_neuron.kernels.moe_compact import ergo_moe_compact_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg_compact import ergo_moe_tkg_compact_kernel  # noqa: E402
from ergo_neuron.moe import expert_ffn  # noqa: E402

BF16 = ml_dtypes.bfloat16
FMT = {"e4m3": (ml_dtypes.float8_e4m3, 192.0), "e5m2": (ml_dtypes.float8_e5m2, 48.0)}
H, I = int(os.environ.get("K02_H", 8192)), int(os.environ.get("K02_I", 4096))
E = 4
EPS = 1e-6
TOL = 0.02
ROWS = [int(v) for v in os.environ.get("K02_BIRSIM_T", "33,64,128,256").split(",")]


def _compiled(kernel, art=None, **kw):
    opts = {}
    if art and os.environ.get("K02_ARTIFACTS"):
        opts["artifacts_dir"] = os.path.join(os.environ["K02_ARTIFACTS"], art)
        os.makedirs(opts["artifacts_dir"], exist_ok=True)
    return StandaloneKernel(func=kernel.func, target="trn2", _enable_simulation=True, lnc=2, **opts)(**kw)


def _t(a):
    return torch.from_numpy(np.asarray(a, np.float32).copy())


def _comb(T, kind, seed=0):
    rng = np.random.default_rng(seed + T)
    if kind == "uniform":
        hit = np.zeros((T, E), bool)
        for r in range(T):
            hit[r, [e for e in rng.choice(256, 8, replace=False) if e < E]] = True
    else:      # skewed: expert 1 gets 40 rows (or all if fewer), expert 3 gets a few
        hit = np.zeros((T, E), bool)
        hit[:min(40, T), 1] = True
        hit[rng.choice(T, min(3, T), replace=False), 3] = True
    return (hit * (0.05 + rng.random((T, E)))).astype(np.float32)


@pytest.mark.parametrize("T", ROWS)
def test_compaction_kernel_compiles_and_lists_the_routed_rows(T):
    comb = _comb(T, "uniform")
    idx, cnt = _compiled(ergo_moe_compact_kernel, art=f"compact_T{T}", comb=comb)
    idx, cnt = np.asarray(idx), np.asarray(cnt)
    for e in range(E):
        rows = np.nonzero(comb[:, e])[0]
        assert cnt[e, 0] == len(rows)
        assert (idx[e, :len(rows)] == rows).all() and (idx[e, len(rows):] == 0).all()


def _case(fmt, T, kind, art=None):
    nd, top = FMT[fmt]
    rng = np.random.default_rng(3)
    w = lambda a, b: (rng.standard_normal((E, a, b)).astype(np.float32) * 0.25).clip(-top, top).astype(nd)  # noqa: E731
    up, down = w(H, I), w(I, H)
    up_s = np.exp2(rng.integers(-3, 1, (E, I))).astype(np.float32)
    down_s = np.exp2(rng.integers(-3, 1, (E, H))).astype(np.float32)
    x = np.random.default_rng(100 + T).standard_normal((T, H)).astype(np.float32).astype(BF16)
    comb = _comb(T, kind)
    n = (comb != 0).sum(0)
    L = -(-T // 32)
    NI = E * L
    idx = np.asarray(_compiled(ergo_moe_compact_kernel, art=None, comb=comb)[0]).reshape(NI, 32)
    busy = [e * L + l for e in range(E) for l in range(L) if n[e] > 32 * l]
    items = busy + [i for i in range(NI) if i not in busy]
    up_p, down_p = up.copy(), down.copy()
    for e in range(E):
        if n[e] == 0:      # idle experts: NaN bytes (0x7f is NaN in both e4m3 and e5m2)
            up_p[e] = np.full(up[e].shape, 0x7F, np.uint8).view(up.dtype)
            down_p[e] = np.full(down[e].shape, 0x7F, np.uint8).view(down.dtype)
    out = np.asarray(_compiled(
        ergo_moe_tkg_compact_kernel, art=art, x=x, idx=idx,
        item_expert=np.array([i // L for i in items], np.int32).reshape(1, NI, 1),
        item_id=np.array(items, np.int32).reshape(1, NI, 1), count=np.array([[len(busy)]], np.int32),
        up_weight=up_p, up_scale=up_s, down_weight=down_p, dge="auto", nbuf=6), np.float32)
    assert out.shape == (2, NI, 32, H), out.shape
    xb = _t(x).to(torch.bfloat16)
    worst = 0.0
    for it in busy:
        e = it // L
        rows = torch.from_numpy(idx[it]).long()
        y = _t(out[:, it]).sum(0) * _t(down_s[e])
        got = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)
        assert not torch.isnan(got).any(), it
        ref = expert_ffn(xb[rows], _t(up[e]).to(torch.bfloat16), _t(up_s[e]), _t(down[e]).to(torch.bfloat16),
                         _t(down_s[e]), torch.ones(H), EPS)
        worst = max(worst, float((got - ref).abs().max() / ref.abs().max()))
    print(f"BIRSIM compact {fmt} T={T} {kind} rows/expert={n.tolist()} items={len(busy)} max rel err {worst:.5f}")
    return worst


@pytest.mark.parametrize("T", ROWS)
def test_compact_kernel_compiles_and_matches_e4m3(T):
    assert _case("e4m3", T, "uniform", art=f"compact_e4m3_T{T}") < TOL


@pytest.mark.parametrize("T", sorted({ROWS[0], ROWS[-1]}))
def test_compact_kernel_matches_with_e5m2_weights(T):
    assert _case("e5m2", T, "uniform", art=f"compact_e5m2_T{T}") < TOL


def test_compact_kernel_expert_with_two_tiles():
    """Expert 1 has 40 rows: two items, the second with a 32-row slot holding 8 real rows."""
    assert _case("e4m3", 64, "skewed", art="compact_e4m3_T64_skew") < TOL

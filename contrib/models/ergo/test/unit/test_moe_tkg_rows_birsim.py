# SPDX-License-Identifier: Apache-2.0
"""neuronx-cc compile for trn2 (LNC 2) and BIRSim of the single-pass decode MoE kernel, on the CPU.

``nki.simulate`` (test_moe_tkg_rows_sim.py) runs the kernel's Python on numpy. Here the kernel goes through the real
compiler: SBUF and PSUM allocation, the legality of every DMA and matmul, scheduling, and the compiler's own
instruction simulator. That is the gate a kernel must pass before a device run. It is still not the device: numerics
of the hardware matmul and every timing question stay device questions.

Opt-in: ``ERGO_RUN_BIRSIM=1``. The backend binary ``walrus_driver`` links ``libarchive.so.13`` (Ubuntu 26.04:
``apt install libarchive13t64``); without it the module skips and names the library. The compile path takes the trn2
FP8 formats ``float8_e4m3`` (legacy, largest finite 240) and ``float8_e5m2``.

``K02_BIRSIM_T`` (comma list) overrides the row counts; ``K02_H`` / ``K02_I`` the shape (default: production 8192 / 4096,
LNC 2 so each core holds half of I).
"""

import os
import shutil
import subprocess
import time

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

from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg_rows import ergo_moe_tkg_rows_kernel  # noqa: E402
from ergo_neuron.moe import expert_ffn  # noqa: E402

BF16 = ml_dtypes.bfloat16
FMT = {"e4m3": (ml_dtypes.float8_e4m3, 192.0), "e5m2": (ml_dtypes.float8_e5m2, 48.0)}
H, I = int(os.environ.get("K02_H", 8192)), int(os.environ.get("K02_I", 4096))
E = 4
EPS = 1e-6
TOL = 0.02
ROWS = [int(v) for v in os.environ.get("K02_BIRSIM_T", "33,48,64,96,128,192,224,256").split(",")]


def _experts(fmt, seed=3):
    nd, top = FMT[fmt]
    rng = np.random.default_rng(seed)

    def w(a, b):
        return (rng.standard_normal((E, a, b)).astype(np.float32) * 0.25).clip(-top, top).astype(nd)

    def sc(n):
        return np.exp2(rng.integers(-3, 1, (E, n))).astype(np.float32)

    return w(H, I), sc(I), w(I, H), sc(H)


def _t(a):
    return torch.from_numpy(np.asarray(a, np.float32).copy())


def _compiled(kernel, art=None, **kw):
    """Compile and run through BIRSim. ``art``: label of an artifacts directory under ``K02_ARTIFACTS`` (kept, so the
    NEFF size can be read); without ``K02_ARTIFACTS`` the compiler uses a scratch directory."""
    opts = {}
    if art and os.environ.get("K02_ARTIFACTS"):
        opts["artifacts_dir"] = os.path.join(os.environ["K02_ARTIFACTS"], art)
        os.makedirs(opts["artifacts_dir"], exist_ok=True)
    return StandaloneKernel(func=kernel.func, target="trn2", _enable_simulation=True, lnc=2, **opts)(**kw)


def _neff_bytes(art):
    root = os.environ.get("K02_ARTIFACTS")
    if not (art and root):
        return None
    sizes = [os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.join(root, art))
             for f in fs if f.endswith(".neff")]
    return max(sizes) if sizes else None


def _case(fmt, T, busy, kernel=ergo_moe_tkg_rows_kernel, art=None, **kw):
    up, up_s, down, down_s = _experts(fmt)
    rng = np.random.default_rng(100 + T)
    x = rng.standard_normal((T, H)).astype(np.float32).astype(BF16)
    norm_w = (1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32)
    ids = np.array(busy + [e for e in range(E) if e not in busy], np.int32).reshape(1, E, 1)
    up_p, down_p = up.copy(), down.copy()
    for e in range(E):
        if e not in busy:      # idle experts: NaN bytes (0x7f is NaN in both e4m3 and e5m2)
            up_p[e] = np.full(up[e].shape, 0x7F, np.uint8).view(up.dtype)
            down_p[e] = np.full(down[e].shape, 0x7F, np.uint8).view(down.dtype)
    t0 = time.time()
    out = np.asarray(_compiled(kernel, art=art, x=x, ids=ids, count=np.array([[len(busy)]], np.int32), up_weight=up_p,
                               up_scale=up_s, down_weight=down_p, dge="auto", nbuf=6, **kw), np.float32)
    dt = time.time() - t0
    assert out.shape == (2, E, T, H), out.shape
    xb = _t(x).to(torch.bfloat16)
    worst = 0.0
    for e in busy:
        y = _t(out[:, e]).sum(0) * _t(down_s[e])
        got = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS) * _t(norm_w[e])
        assert not torch.isnan(got).any(), e
        ref = expert_ffn(xb, _t(up[e]).to(torch.bfloat16), _t(up_s[e]), _t(down[e]).to(torch.bfloat16), _t(down_s[e]),
                         _t(norm_w[e]), EPS)
        worst = max(worst, float((got - ref).abs().max() / ref.abs().max()))
    print(f"BIRSIM {fmt} T={T} H={H} I={I} busy={busy} max rel err vs torch reference {worst:.5f} ({dt:.0f} s) "
          f"neff_bytes={_neff_bytes(art)}")
    return worst, out


@pytest.mark.parametrize("T", ROWS)
def test_rows_kernel_compiles_and_matches_at_each_row_count_e4m3(T):
    worst, _ = _case("e4m3", T, [2, 0], art=f"rows_e4m3_T{T}")
    assert worst < TOL


@pytest.mark.parametrize("T", sorted({ROWS[0], ROWS[-1]}))
def test_rows_kernel_compiles_and_matches_with_e5m2_weights(T):
    worst, _ = _case("e5m2", T, [3, 1], art=f"rows_e5m2_T{T}")
    assert worst < TOL


def test_rows_kernel_idle_expert_listed_as_busy_is_caught():
    """The poison can fail on the compiled path too: an idle (NaN-filled) expert listed as busy gives NaN."""
    T = ROWS[0]
    up, up_s, down, down_s = _experts("e4m3")
    nan = lambda a: np.full(a.shape, 0x7F, np.uint8).view(a.dtype)  # noqa: E731
    up[1], down[1] = nan(up[1]), nan(down[1])
    rng = np.random.default_rng(1)
    x = rng.standard_normal((T, H)).astype(np.float32).astype(BF16)
    out = np.asarray(_compiled(ergo_moe_tkg_rows_kernel, x=x, ids=np.array([0, 1, 2, 3], np.int32).reshape(1, E, 1),
                               count=np.array([[2]], np.int32), up_weight=up, up_scale=up_s, down_weight=down,
                               dge="auto", nbuf=6), np.float32)
    assert not np.isnan(out[:, 0]).any() and np.isnan(out[:, 1]).all()


@pytest.mark.parametrize("kw", [dict(up_blocks=1, down_blocks=1), dict(max_banks=2)])
def test_rows_kernel_other_psum_plans_compile_and_match(kw):
    worst, _ = _case("e4m3", 96, [2, 0], **kw)
    assert worst < TOL


def test_single_tile_kernel_reference_point_for_neff_size():
    """The single-tile kernel at 32 rows through the same path: the size and numbers to compare the rows kernel with."""
    worst, _ = _case("e4m3", 32, [2, 0], kernel=ergo_moe_tkg_ctl_kernel, art="ctl_e4m3_T32")
    assert worst < TOL

# SPDX-License-Identifier: Apache-2.0
"""Compile path on CPU for the DSpark ring attention kernel: neuronx-cc for trn2 (LNC 2), then BIRSim.

``nki.simulate`` (test_dspark_ring_kernel.py) runs the kernel's Python on numpy. Here the kernel is compiled by
neuronx-cc for trn2: allocation, scheduling, the DMA and matmul legality checks and the compiler's own
instruction simulator (BIRSim) all run on the CPU, and the output is compared with the same exact reference.
That catches what the numpy simulator cannot: a tile shape or dtype an instruction does not accept, an
SBUF/PSUM allocation that does not fit, a read of memory that nothing wrote (NCC_ISIM019), and a runtime-bound
loop the backend cannot lower. It does not run on the device, so device numerics, DMA speed and the real
cost of the tile loop stay a device question.

Opt-in (each shape compiles for tens of seconds to minutes):
  * set ERGO_RUN_BIRSIM=1;
  * the backend binary ``walrus_driver`` links ``libarchive.so.13``; without it the module skips, naming it.

Shapes. The serving shapes of the drafter on one rank at TP 64 (one kv head of 128, one query head per rank):
``B`` in the sequence buckets 1 .. 32, ``N`` = drafts per step 7 (32 sequences) or 8, ``R`` = 4104 (window
4096) and 32776 (window 32768).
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

pytestmark = pytest.mark.skipif(
    os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1"
)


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

import vllm_neuron.functional.attention.ring_attention as ra  # noqa: E402
from test_dspark_ring_kernel import REL, SCALE, make_ring, reference, rel_err  # noqa: E402

BF = ml_dtypes.bfloat16


def _birsim(q, kr, vr, rp, qpos, slots, window):
    B, N = qpos.shape
    R = kr.shape[1]
    vis = (rp[slots][:, None, :] <= qpos[:, :, None]) & (rp[slots][:, None, :] > qpos[:, :, None] - window)
    mask = ra.build_ring_mask(torch.from_numpy(vis), R).float().numpy().astype(BF)
    row_base = ra.ring_attention_row_base(torch.tensor(slots), R).numpy()
    n_tiles = ra.ring_attention_n_tiles(torch.from_numpy(qpos.max(axis=1)), R).numpy()
    func = getattr(ra.ring_attention_kernel, "func", ra.ring_attention_kernel)
    kernel = StandaloneKernel(func=func, target="trn2", _enable_simulation=True)
    out = kernel(q=q, k_ring=kr, v_ring=vr, mask=mask, row_base=row_base, n_tiles=n_tiles, scale=SCALE)
    return np.asarray(out, np.float32)


def test_birsim_rejects_a_read_of_sbuf_nothing_wrote():
    """The compile path can fail: a matmul that reads an SBUF tile nothing wrote is an error here (NCC_ISIM019),
    although ``nki.simulate`` would run it on zeros. Without this the passes below would show only that BIRSim
    ran, not that it checks."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.compiler._errors import NCCError

    def bad(a):
        out = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.shared_hbm)
        ta = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
        tb = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)  # never written
        nisa.dma_copy(dst=ta, src=a)
        ps = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=ta, moving=tb)
        so = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=so, src=ps)
        nisa.dma_copy(dst=out, src=so)
        return out

    a = np.ones((128, 128), BF)
    with pytest.raises(NCCError):
        StandaloneKernel(func=bad, target="trn2", _enable_simulation=True)(a=a)


SHAPES = [
    # (B, N, R, window, history of each request, slots)
    (1, 7, 4104, 4096, [3000], [0]),
    (2, 8, 4104, 4096, [50, 9000], [1, 0]),
    (4, 8, 4104, 4096, [40, 600, 2500, 6000], [0, 1, 2, 3]),
    (8, 8, 4104, 4096, [10, 300, 511, 512, 2000, 4090, 4200, 9000], list(range(8))),
    (16, 8, 4104, 4096, [100 * (i + 1) for i in range(16)], list(range(16))),
    (32, 7, 4104, 4096, [37 * (i + 1) for i in range(32)], list(range(32))),
    (1, 8, 32776, 32768, [20000], [0]),
    (2, 8, 32776, 32768, [100, 40000], [1, 0]),
    (4, 8, 32776, 32768, [5, 700, 33000, 70000], [0, 1, 2, 3]),
    (8, 8, 32776, 32768, [10, 300, 4000, 9000, 20000, 32770, 40000, 90000], list(range(8))),
    (16, 8, 32776, 32768, [1000 * (i + 1) for i in range(16)], list(range(16))),
    (32, 7, 32776, 32768, [1500 * (i + 1) for i in range(32)], list(range(32))),
]


@pytest.mark.parametrize("shape", SHAPES, ids=[f"B{s[0]}-N{s[1]}-R{s[2]}" for s in SHAPES])
def test_compiles_and_matches_reference(shape):
    B, N, R, window, hist, slots = shape
    q, kr, vr, rp, qpos = make_ring(B, 1, 1, N, R, hist, slots, window, seed=B + R, extra_slots=2)
    out = _birsim(q, kr, vr, rp, qpos, slots, window)
    ref = reference(q, kr, vr, rp, qpos, slots, window)
    assert not np.isnan(out).any()
    err = rel_err(out, ref)
    print(f"BIRSim B{B} N{N} R{R}: relative max err {err:.2e}")
    assert err < REL


@pytest.mark.parametrize("shape", [SHAPES[2], SHAPES[8]], ids=["B4-R4104-lnc2", "B4-R32776-lnc2"])
def test_compiles_at_lnc_two_and_matches_reference(shape):
    """The serving compile is LNC 2. At LNC 2 the kernel compiles (both cores have the same control flow) and the
    output, which program 0 alone writes, is the reference. With program 0 writing its spare buffer instead, BIRSim
    produces no output and this test fails."""
    B, N, R, window, hist, slots = shape
    q, kr, vr, rp, qpos = make_ring(B, 1, 1, N, R, hist, slots, window, seed=B + R, extra_slots=2)
    vis = (rp[slots][:, None, :] <= qpos[:, :, None]) & (rp[slots][:, None, :] > qpos[:, :, None] - window)
    mask = ra.build_ring_mask(torch.from_numpy(vis), R).float().numpy().astype(BF)
    row_base = ra.ring_attention_row_base(torch.tensor(slots), R).numpy()
    n_tiles = ra.ring_attention_n_tiles(torch.from_numpy(qpos.max(axis=1)), R).numpy()
    func = getattr(ra.ring_attention_kernel, "func", ra.ring_attention_kernel)
    kernel = StandaloneKernel(func=func, lnc=2, target="trn2", _enable_simulation=True)
    out = np.asarray(kernel(q=q, k_ring=kr, v_ring=vr, mask=mask, row_base=row_base, n_tiles=n_tiles, scale=SCALE), np.float32)
    ref = reference(q, kr, vr, rp, qpos, slots, window)
    assert not np.isnan(out).any()
    assert rel_err(out, ref) < REL


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("B,R,window,hist,slots", [
    (3, 32776, 32768, [100, 20000, 40000], [0, 2, 1]),  # 24 slots over 8 replicas
    (4, 32776, 32768, [5, 700, 33000, 70000], [0, 1, 2, 3]),  # 32 slots
], ids=["B3", "B4"])
def test_split_ring_shape_compiles_and_matches_reference(B, R, window, hist, slots, lnc):
    """``VLLM_NEURON_DSPARK_GROUP_RING`` at TP 64: one rank computes the 8 query heads of its kv head, 8 rows each."""
    q, kr, vr, rp, qpos = make_ring(B, 1, 8, 8, R, hist, slots, window, seed=B + R)
    vis = (rp[slots][:, None, :] <= qpos[:, :, None]) & (rp[slots][:, None, :] > qpos[:, :, None] - window)
    mask = ra.build_ring_mask(torch.from_numpy(vis), R).float().numpy().astype(BF)
    row_base = ra.ring_attention_row_base(torch.tensor(slots), R).numpy()
    n_tiles = ra.ring_attention_n_tiles(torch.from_numpy(qpos.max(axis=1)), R).numpy()
    func = getattr(ra.ring_attention_kernel, "func", ra.ring_attention_kernel)
    kernel = StandaloneKernel(func=func, lnc=lnc, target="trn2", _enable_simulation=True)
    out = np.asarray(kernel(q=q, k_ring=kr, v_ring=vr, mask=mask, row_base=row_base, n_tiles=n_tiles, scale=SCALE), np.float32)
    ref = reference(q, kr, vr, rp, qpos, slots, window)
    assert not np.isnan(out).any()
    err = rel_err(out, ref)
    print(f"BIRSim split ring B{B} lnc{lnc}: relative max err {err:.2e}")
    assert err < REL

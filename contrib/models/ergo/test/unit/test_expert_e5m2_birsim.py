# SPDX-License-Identifier: Apache-2.0
"""neuronx-cc compile for trn2 (LNC 2) and BIRSim of the two expert kernels with FP8 e5m2 weights, on the CPU.

``test_expert_e5m2_kernels.py`` runs the kernels in ``nki.simulate`` (Python on numpy). Here the kernels go through the
real compiler for target trn2: SBUF and PSUM allocation, the legality of every DMA, copy and matmul on e5m2 data, the
scheduler, and the compiler's own instruction simulator. That is the gate before a device run. It is not the device:
the hardware matmul's rounding, DGE timing, and hangs that depend on engine timing stay device questions.

What each test shows:

* decode kernel (``ergo_moe_tkg_ctl_kernel``) at the production expert (H 8192, I 4096, 4 local experts), at every
  decode row count the server runs (``num_seqs_buckets`` 1, 2, 4, 8, 16, 32) and a few between: it compiles for trn2
  and its output equals the plain float32 dequantisation of the original MXFP4 values (``mxfp4_dequant_reference``,
  which shares no code with the converter) within the bf16 activation rounding;
* prefill kernel (``ergo_moe_cte_kernel``) at the 2048-token chunk, with skewed routing (one hot expert, an idle one,
  full and partial blocks, bucket-padding rows that route nowhere), same reference;
* no FP8 x FP8 matmul: every ``nc_matmul`` the two kernels issue is recorded while they are traced, and none has an
  FP8 stationary and an FP8 moving operand or ``perf_mode`` double-row (the interleaved FP8xFP8 form is known to hang
  on hardware). Our kernels multiply bf16 activations by FP8 weights (decode: bf16 stationary, FP8 moving)
  or by the weights upcast to bf16 in SBUF (prefill);
* the checks can fail: e5m2 bytes read as e4m3 give a large error on the compiled path, an idle expert holding NaN bytes
  that is listed as busy gives NaN, and the matmul recorder flags a real FP8 x FP8 call.

Opt-in: ``ERGO_RUN_BIRSIM=1`` (each compile takes minutes; the cases are marked slow). The backend binary
``walrus_driver`` links ``libarchive.so.13`` (Ubuntu 26.04: ``apt install libarchive13t64``); without it the module
skips and names the library. ``K14_TKG_T`` (comma list) overrides the decode row counts, ``K14_CTE_T`` the prefill
token count, ``K14_H`` / ``K14_I`` the expert shape.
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

import nki.isa as nisa  # noqa: E402
from nki.framework.compiled import StandaloneKernel  # noqa: E402

from ergo_neuron.kernels.moe_cte import ergo_moe_cte_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel  # noqa: E402
from ergo_neuron.mxfp4 import mxfp4_dequant_reference, mxfp4_to_fp8_rows  # noqa: E402

BF16 = ml_dtypes.bfloat16
LEGACY_E4M3 = ml_dtypes.float8_e4m3  # Trn2's e4m3 (largest finite 240); float8_e4m3fn is the OCP format
H, I =int(os.environ.get("K14_H", 8192)), int(os.environ.get("K14_I", 4096))
E = 4  # local experts per core: 256 experts over 64 cores
EPS = 1e-6
TOL = 0.02  # max |got - ref| / max |ref|; the kernels round the activations to bf16
TKG_T = [int(v) for v in os.environ.get("K14_TKG_T", ",".join(str(t) for t in range(1, 33))).split(",")]
CTE_T = int(os.environ.get("K14_CTE_T", 2048))
CTE_BLOCK = 256


# ---------------------------------------------------------------------------
# FP8 x FP8 recorder: wraps nisa.nc_matmul while a kernel is traced
# ---------------------------------------------------------------------------


def _is_fp8(t):
    return "float8" in str(getattr(t, "dtype", ""))


class MatmulLog:
    """Dtype pairs of every ``nc_matmul`` issued inside the ``with`` block."""

    def __init__(self):
        self.calls = []

    def __enter__(self):
        self._orig = nisa.nc_matmul
        log = self

        def spy(*args, **kw):
            stat = kw.get("stationary", args[1] if len(args) > 1 else None)
            mov = kw.get("moving", args[2] if len(args) > 2 else None)
            perf = str(kw.get("perf_mode", "none"))
            log.calls.append((str(getattr(stat, "dtype", "?")), str(getattr(mov, "dtype", "?")),
                              _is_fp8(stat) and _is_fp8(mov), perf))
            return log._orig(*args, **kw)

        nisa.nc_matmul = spy
        return self

    def __exit__(self, *exc):
        nisa.nc_matmul = self._orig

    def fp8_x_fp8(self):
        return [c for c in self.calls if c[2] or "double" in c[3].lower()]

    def pairs(self):
        return sorted({(c[0], c[1]) for c in self.calls})


# ---------------------------------------------------------------------------
# Weights: random MXFP4, the converter's e5m2 image, and the independent float32 dequantisation
# ---------------------------------------------------------------------------


def _mx(rng, out, inn, lo, hi):
    blocks = torch.from_numpy(rng.integers(0, 256, (E, out, inn // 2), dtype=np.uint8))
    scales = torch.from_numpy(rng.integers(lo, hi + 1, (E, out, inn // 32), dtype=np.uint8))
    return blocks, scales


def _experts(seed, lo=112, hi=126, fmt="e5m2"):
    """Returns (fp8 weights and row scales as the loader stores them, the MXFP4 originals)."""
    rng = np.random.default_rng(seed)
    ub, us = _mx(rng, I, H, lo, hi)      # up: [E, I, H] (out, in)
    db, ds = _mx(rng, H, I, lo, hi)      # down: [E, H, I]
    up, up_s, down, down_s = [], [], [], []
    for e in range(E):
        w, r, n = mxfp4_to_fp8_rows(ub[e], us[e], fmt)
        assert n == 0
        up.append(w.t().contiguous()), up_s.append(r)
        w, r, n = mxfp4_to_fp8_rows(db[e], ds[e], fmt)
        assert n == 0
        down.append(w.t().contiguous()), down_s.append(r)
    stored = dict(up=torch.stack(up), up_s=torch.stack(up_s), down=torch.stack(down), down_s=torch.stack(down_s))
    return stored, dict(ub=ub, us=us, db=db, ds=ds)


_NP = {torch.float8_e5m2: ml_dtypes.float8_e5m2, torch.float8_e4m3fn: ml_dtypes.float8_e4m3fn}


def _np(t):
    if t.dtype in _NP:
        return t.contiguous().view(torch.uint8).numpy().view(_NP[t.dtype])
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(BF16)
    return t.contiguous().numpy()


def _reference_rows(x, orig, e, norm_w):
    """One expert on the rows of ``x`` straight from the MXFP4 originals: float32 ``rmsnorm(relu2(x Wu) Wd) * g``.

    Nothing here comes from the converter or from FP8: ``mxfp4_dequant_reference`` reads the nibbles and the E8M0
    scale bytes. Activations stay float32 (the kernels round them to bf16, which is most of the tolerance).
    """
    wu = mxfp4_dequant_reference(orig["ub"][e], orig["us"][e])     # [I, H]
    h = torch.relu(x.float() @ wu.t()).square()
    del wu
    wd = mxfp4_dequant_reference(orig["db"][e], orig["ds"][e])     # [H, I]
    y = h @ wd.t()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)
    return y * norm_w[e]


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def _compiled(kernel, **kw):
    return StandaloneKernel(func=kernel.func, target="trn2", _enable_simulation=True, lnc=2)(**kw)


# ---------------------------------------------------------------------------
# Decode kernel
# ---------------------------------------------------------------------------


def _tkg_inputs(T, busy, stored, poison=True):
    rng = np.random.default_rng(100 + T)
    x = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)
    norm_w = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))
    up, down = stored["up"].clone(), stored["down"].clone()
    if poison:
        for e in range(E):
            if e not in busy:  # idle experts hold NaN bytes (0x7f is NaN in e5m2): they must never be read
                up[e] = torch.full(up[e].shape, 0x7F, dtype=torch.uint8).view(up.dtype)
                down[e] = torch.full(down[e].shape, 0x7F, dtype=torch.uint8).view(down.dtype)
    ids = np.array(busy + [e for e in range(E) if e not in busy], np.int32).reshape(1, E, 1)
    kw = dict(x=_np(x), ids=ids, count=np.array([[len(busy)]], np.int32), up_weight=_np(up),
              up_scale=stored["up_s"].numpy(), down_weight=_np(down), dge="auto", nbuf=6)
    return x, norm_w, kw


def _tkg_run(T, busy, stored, orig, *, relabel_e4m3=False):
    x, norm_w, kw = _tkg_inputs(T, busy, stored)
    if relabel_e4m3:  # the same bytes labelled e4m3: what a hard-coded e4m3 view would read
        for k in ("up_weight", "down_weight"):
            kw[k] = kw[k].view(np.uint8).view(LEGACY_E4M3)
    log = MatmulLog()
    t0 = time.time()
    with log:
        out = np.asarray(_compiled(ergo_moe_tkg_ctl_kernel, **kw), np.float32)
    dt = time.time() - t0
    assert out.shape == (2, E, T, H), out.shape
    out = torch.from_numpy(out.copy())
    worst, rms = 0.0, 1e9
    for e in busy:
        y = out[:, e].sum(0) * stored["down_s"][e]
        got = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS) * norm_w[e]
        assert not torch.isnan(got).any(), f"NaN in the decoded output of expert {e}"
        ref = _reference_rows(x, orig, e, norm_w)
        worst = max(worst, _rel(got, ref))
        rms = min(rms, float(ref.abs().mean()))
    print(f"BIRSIM tkg e5m2 T={T} H={H} I={I} busy={busy} max rel err vs MXFP4 float32 reference {worst:.5f} "
          f"({dt:.0f} s, nc_matmul calls {len(log.calls)}, dtype pairs {log.pairs()})")
    return worst, log


@pytest.fixture(scope="module")
def experts():
    return _experts(seed=3)


@pytest.mark.parametrize("T", TKG_T)
def test_tkg_e5m2_compiles_for_trn2_and_matches_the_mxfp4_reference(T, experts):
    busy = [2, 0] if T % 2 == 0 else [3, 1, 0]
    worst, log = _tkg_run(T, busy, *experts)
    assert worst < TOL, worst
    assert log.calls, "the matmul recorder saw no nc_matmul: the FP8 x FP8 check below would be empty"
    assert not log.fp8_x_fp8(), log.fp8_x_fp8()
    assert all(c[0] == "bfloat16" or "bfloat16" in c[0] for c in log.calls), log.pairs()


def test_tkg_e5m2_widest_row_spread_of_the_checkpoint(experts):
    """Scales over 18 binades in a row (the released checkpoint's widest row spans 18): still exact in e5m2."""
    stored, orig = _experts(seed=5, lo=109, hi=127)
    worst, log = _tkg_run(8, [1, 3], stored, orig)
    assert worst < TOL, worst
    assert not log.fp8_x_fp8()


def test_tkg_check_fails_for_e5m2_bytes_read_as_e4m3(experts):
    """The comparison can fail on the compiled path: the same bytes labelled e4m3 are far off the reference."""
    try:
        worst, _ = _tkg_run(4, [2, 0], *experts, relabel_e4m3=True)
    except AssertionError as exc:
        # Only the NaN check inside _tkg_run counts: any other assertion (shape, a broken harness) must fail here.
        assert "NaN in the decoded output" in str(exc), f"unrelated assertion failure: {exc!r}"
        return
    assert worst > 0.5, worst


def test_compiler_refuses_ocp_e4m3fn_typed_weights(experts):
    """Hazard record: an input typed float8_e4m3fn (OCP) next to the kernel's legacy e4m3 view is a compile error
    (NCC_EOCP001), so a weight tensor must reach the kernel as e5m2 or legacy e4m3. e5m2 has no such pair."""
    _, _, kw = _tkg_inputs(4, [2, 0], experts[0])
    for k in ("up_weight", "down_weight"):
        kw[k] = kw[k].view(np.uint8).view(ml_dtypes.float8_e4m3fn)
    with pytest.raises(Exception, match="NCC_EOCP001"):
        _compiled(ergo_moe_tkg_ctl_kernel, **kw)


def test_tkg_idle_expert_listed_as_busy_gives_nan(experts):
    """The poison works on the compiled path: an idle (NaN-filled) expert listed as busy produces NaN."""
    T, stored = 4, experts[0]
    x, norm_w, kw = _tkg_inputs(T, [0, 2], stored)
    kw["ids"] = np.array([0, 1, 2, 3], np.int32).reshape(1, E, 1)
    kw["count"] = np.array([[3]], np.int32)  # expert 1 (NaN bytes) is now read
    out = np.asarray(_compiled(ergo_moe_tkg_ctl_kernel, **kw), np.float32)
    assert not np.isnan(out[:, 0]).any() and np.isnan(out[:, 1]).all()


# ---------------------------------------------------------------------------
# Prefill kernel
# ---------------------------------------------------------------------------


def _routing(T, counts, seed, routed_rows=None):
    """``[T, E]`` routing weights: expert e gets ``counts[e]`` tokens (rows below ``routed_rows``; the rest of the
    bucket is padding that routes nowhere)."""
    rng = np.random.default_rng(seed)
    rows = routed_rows or T
    comb = torch.zeros(T, E)
    for e, n in enumerate(counts):
        pick = torch.from_numpy(rng.permutation(rows)[:n])
        comb[pick, e] = torch.from_numpy((0.5 + rng.random(n)).astype(np.float32))
    return comb


def _blockwise(comb, B):
    """token_position_to_id, block_to_expert, conditions for ``comb [T, E]``: blocks of up to B tokens per expert,
    then one padding block, then the two extra condition slots (what ``build_blockwise_mapping`` returns)."""
    T, Ee = comb.shape
    tok, blk = [], []
    for e in range(Ee):
        ids = (comb[:, e] != 0).nonzero().flatten().tolist()
        for i in range(0, len(ids), B):
            chunk = ids[i:i + B]
            tok += chunk + [-1] * (B - len(chunk))
            blk.append(e)
    n_real = len(blk)
    tok += [-1] * B
    blk.append(0)
    cond = [1] * n_real + [0] * 3
    return (torch.tensor(tok, dtype=torch.int32), torch.tensor(blk, dtype=torch.int32),
            torch.tensor(cond, dtype=torch.int32), n_real)


def _cte_run(T, counts, stored, orig, *, routed_rows=None, relabel_e4m3=False):
    rng = np.random.default_rng(7 + T)
    x = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)
    norm_w = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))
    comb = _routing(T, counts, seed=T, routed_rows=routed_rows)
    tok, blk, cond, n_real = _blockwise(comb, CTE_BLOCK)
    up_s2 = torch.stack([torch.zeros_like(stored["up_s"]), stored["up_s"]], dim=1)  # library layout [E, 2, I]
    up_w, down_w = _np(stored["up"]), _np(stored["down"])
    if relabel_e4m3:
        up_w = up_w.view(np.uint8).view(LEGACY_E4M3)
        down_w = down_w.view(np.uint8).view(LEGACY_E4M3)
    log = MatmulLog()
    t0 = time.time()
    with log:
        out = _compiled(
            ergo_moe_cte_kernel, hidden_states=_np(x), expert_affinities_masked=_np(comb.to(torch.bfloat16).reshape(-1, 1)),
            up_weight=up_w, up_scale=up_s2.numpy(), down_weight=down_w,
            down_scale=stored["down_s"].view(E, 1, -1).numpy(), expert_norm=norm_w.numpy(),
            token_position_to_id=tok.numpy(), block_to_expert=blk.numpy(), conditions=cond.numpy(),
            block_size=CTE_BLOCK, num_static_block=0, eps=EPS,
        )
    dt = time.time() - t0
    got = torch.from_numpy(np.asarray(out, np.float32).copy())
    assert got.shape == (T, H)
    ref = torch.zeros(T, H)
    for e, n in enumerate(counts):  # rows are independent: run each expert on its own tokens only
        rows = (comb[:, e] != 0).nonzero().flatten()
        if len(rows):
            y = _reference_rows(x[rows], orig, e, norm_w)
            ref[rows] += y * comb[rows, e:e + 1].to(torch.bfloat16).float()
    assert not torch.isnan(got).any(), "NaN in the prefill kernel output"
    err = _rel(got, ref)
    print(f"BIRSIM cte e5m2 T={T} H={H} I={I} tokens per expert {counts} blocks {n_real} max rel err vs MXFP4 float32 "
          f"reference {err:.5f} ({dt:.0f} s, nc_matmul calls {len(log.calls)}, dtype pairs {log.pairs()})")
    return err, log, ref, got


def test_cte_e5m2_compiles_for_trn2_at_the_2048_chunk_with_hot_expert_routing(experts):
    # 1500 real tokens, 548 bucket-padding rows that route nowhere. Expert 0 hot (900: 3 full blocks + a 132 tail),
    # expert 1 exactly two full blocks (512), expert 2 idle, expert 3 a handful.
    T = CTE_T
    rows = min(1500, T)
    counts = [min(900, rows), min(512, rows), 0, min(20, rows)]
    err, log, ref, got = _cte_run(T, counts, *experts, routed_rows=rows)
    assert err < TOL, err
    assert float(ref.abs().mean()) > 1e-2  # the per-expert RMSNorm acts on O(1) rows, not on its eps
    assert log.calls and not log.fp8_x_fp8(), log.fp8_x_fp8()
    assert all("float8" not in c[0] and "float8" not in c[1] for c in log.calls), log.pairs()
    assert not torch.isnan(got).any() and float(got[rows:].abs().max()) == 0.0  # padding rows stay exactly zero


def test_cte_e5m2_compiles_for_trn2_with_uniform_routing(experts):
    # top-8 of 256 experts: about T * 8 / 256 tokens on each local expert
    T = CTE_T
    n = max(1, T * 8 // 256)
    err, log, _, _ = _cte_run(T, [n, n + 7, max(1, n - 9), n + 3], *experts)
    assert err < TOL, err
    assert not log.fp8_x_fp8()


@pytest.mark.parametrize("T", [129, 1024])
def test_cte_e5m2_compiles_at_the_other_token_counts_the_kernel_can_take(T, experts):
    """Not served today (the one prefill bucket is 2048): the smallest T the model sends to this kernel and half the
    chunk, so a later tail bucket starts from a known result."""
    err, log, _, _ = _cte_run(T, [T // 3, T // 2, 1, 0], *experts)
    assert err < TOL, err
    assert not log.fp8_x_fp8()


def test_cte_check_fails_for_e5m2_bytes_read_as_e4m3(experts):
    T = min(CTE_T, 512)
    try:
        err, _, _, _ = _cte_run(T, [60, 30, 0, 10], *experts, relabel_e4m3=True)
    except AssertionError as exc:
        # Only the NaN check inside _cte_run counts: any other assertion (shape, a broken harness) must fail here.
        assert "NaN in the prefill kernel output" in str(exc), f"unrelated assertion failure: {exc!r}"
        return
    assert err > 0.5, err


# ---------------------------------------------------------------------------
# The recorder itself can fail
# ---------------------------------------------------------------------------


def test_recorder_flags_an_fp8_x_fp8_matmul_and_double_row():
    log = MatmulLog()

    class T8:
        dtype = "float8_e5m2"

    class T16:
        dtype = "bfloat16"

    seen = []
    orig = nisa.nc_matmul
    nisa.nc_matmul = lambda *a, **k: seen.append(1)  # stand-in so the spy has something to call
    try:
        with log:
            nisa.nc_matmul(dst=None, stationary=T16(), moving=T8())
            assert not log.fp8_x_fp8()
            nisa.nc_matmul(dst=None, stationary=T8(), moving=T8())
            nisa.nc_matmul(dst=None, stationary=T16(), moving=T16(), perf_mode="double_row")
    finally:
        nisa.nc_matmul = orig
    assert len(log.fp8_x_fp8()) == 2 and len(seen) == 3

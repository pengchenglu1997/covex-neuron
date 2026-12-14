# SPDX-License-Identifier: Apache-2.0
"""CPU-simulator tests of the single-pass decode MoE kernel (``kernels/moe_tkg_rows.py``) and its dispatch.

The kernel takes T = 33..256 rows in one call and reads each busy expert's FP8 weights once. Here it runs in
``nki.simulate`` (LNC 2) and is compared with the torch reference ``moe.expert_ffn`` on every busy expert, for both
FP8 weight formats (the kernel takes the format from the stored tensor), with the idle experts' weights poisoned
(NaN-valued FP8 bytes: a read of one gives NaN). The tests can fail: a poisoned expert listed as busy gives NaN,
a perturbed weight breaks the reference match, and the weight-byte count is asserted exactly.

Not shown here: neuronx-cc lowering (``test_moe_tkg_rows_birsim.py`` does that on the CPU), device numerics and
timing. ``nki.simulate`` accepts things the hardware lowering rejects.

Routing: no routing dump of the real model exists, so the busy sets come from sampling top-8 of 256 experts per row;
the four experts of one EP rank are the local ones and a local expert is busy if any row picked it. ``uniform`` is
equal probability; ``zipf`` is probability 1 / (rank + 1), a synthetic skew, not measured. The kernel result does not
depend on the routing: it computes every row for each busy expert; routing only decides which experts are busy.

Weights are random FP8 values (not MXFP4-derived): the conversion lives in ``mxfp4.py`` and is tested there.
Set ``K02_H`` / ``K02_I`` for the production shape (8192 / 4096; the default is the smallest shape that keeps the
production loop structure). ``K02_REPORT=<prefix>`` writes the counter tables as JSON.
"""

import json
import os
import threading
from collections import Counter

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
import nki.isa as nisa  # noqa: E402

from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg_rows import ergo_moe_tkg_rows_kernel, pass_blocks, psum_banks  # noqa: E402
from ergo_neuron.moe import expert_ffn  # noqa: E402

EPS = 1e-6
E_LOCAL, E_ALL, TOP_K = 4, 256, 8
H, I = int(os.environ.get("K02_H", 4096)), int(os.environ.get("K02_I", 2048))
FMTS = {"e4m3": (torch.float8_e4m3fn, ml_dtypes.float8_e4m3fn, 192.0), "e5m2": (torch.float8_e5m2, ml_dtypes.float8_e5m2, 48.0)}


class Counts:
    """ISA calls of a simulated kernel (both LNC cores together; they run the same program)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.n = Counter()
        self.weight_bytes = 0       # DMA into SBUF with an FP8 destination: the expert weights
        self.mm_cols = 0

    def add(self, name, kwargs):
        with self.lock:
            self.n[name] += 1
            if name == "dma_copy":
                dst = kwargs.get("dst")
                if "float8" in str(dst.dtype):
                    self.weight_bytes += int(np.prod(dst.shape))
            elif name == "nc_matmul":
                self.mm_cols += int(np.prod(kwargs["moving"].shape[1:]))


class counting:
    NAMES = ("dma_copy", "nc_matmul", "tensor_copy", "tensor_tensor", "activation")

    def __enter__(self):
        self.c = Counts()
        self.orig = {n: getattr(nisa, n) for n in self.NAMES}
        for n in self.NAMES:
            def wrap(*a, __n=n, **kw):
                self.c.add(__n, kw)
                return self.orig[__n](*a, **kw)
            setattr(nisa, n, wrap)
        return self.c

    def __exit__(self, *exc):
        for n, f in self.orig.items():
            setattr(nisa, n, f)


def _np(t):
    for tdt, ndt, _ in FMTS.values():
        if t.dtype == tdt:
            return t.contiguous().view(torch.uint8).numpy().view(ndt)
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


def make_experts(fmt, E, seed, h=None, i=None):
    """FP8 experts ``up [E, H, I]``, ``down [E, I, H]`` (values within the format, e4m3 kept below 240) and
    power-of-two per-output-column fp32 scales."""
    h, i = h or H, i or I
    tdt, _, top = FMTS[fmt]
    g = torch.Generator().manual_seed(seed)

    def w(a, b):
        return (torch.randn(E, a, b, generator=g) * 0.25).clamp(-top, top).to(tdt)

    def sc(n):
        return torch.exp2(torch.randint(-3, 1, (E, n), generator=g).float())

    return w(h, i), sc(i), w(i, h), sc(h)


def route(T, kind, seed):
    """Local-expert hit matrix ``[T, E_LOCAL]`` (bool) of the first EP rank, T rows routed top-8 of 256."""
    g = torch.Generator().manual_seed(seed)
    p = torch.ones(E_ALL) if kind == "uniform" else 1.0 / (torch.arange(E_ALL, dtype=torch.float32) + 1.0)
    picks = torch.multinomial(p.expand(T, E_ALL), TOP_K, replacement=False, generator=g)
    hit = torch.zeros(T, E_ALL, dtype=torch.bool)
    hit.scatter_(1, picks, True)
    return hit[:, :E_LOCAL]


def busy_of(hit):
    return sorted(hit.any(0).nonzero().flatten().tolist())


def _poison(w, busy):
    """Idle experts' weights become all-NaN FP8 bytes (0x7f, NaN in both e4m3fn and e5m2)."""
    w = w.clone()
    for e in range(w.shape[0]):
        if e not in busy:
            w[e] = torch.full_like(w[e].view(torch.uint8), 0x7F).view(w.dtype)
    return w


def _ids(busy, E=E_LOCAL):
    order = busy + [e for e in range(E) if e not in busy]
    return torch.tensor(order, dtype=torch.int32).view(1, E, 1), torch.tensor([[len(busy)]], dtype=torch.int32)


def run(kernel, x, busy, w, listed=None, **kw):
    """Simulate ``kernel``; the experts in ``busy`` keep their weights, the others are poisoned. ``listed`` (default
    ``busy``) is the list the kernel is told about."""
    ids, count = _ids(busy if listed is None else listed)
    out = nki.simulate(kernel)(x=_np(x), ids=ids.numpy(), count=count.numpy(), up_weight=_np(_poison(w["up"], busy)),
                               up_scale=w["up_s"].numpy(), down_weight=_np(_poison(w["down"], busy)),
                               dge="auto", nbuf=6, **kw)
    return torch.from_numpy(np.asarray(out, np.float32).copy())  # [2, E, T, H]


def expert_out(out, e, w):
    """The epilogue ``ErgoMoE._routed_tkg`` applies to one expert's two partials."""
    y = out[:, e].sum(0) * w["down_s"][e]
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)
    return y * w["norm_w"][e]


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def reference(x, w, e):
    return expert_ffn(x, w["up"][e], w["up_s"][e], w["down"][e], w["down_s"][e], w["norm_w"][e], EPS)


def check(w, x, out, busy, tol=0.02):
    errs = []
    for e in busy:
        got = expert_out(out, e, w)
        assert not torch.isnan(got).any(), e
        errs.append(rel(got, reference(x, w, e)))
        assert errs[-1] < tol, (e, errs[-1])
    return max(errs)


@pytest.fixture(scope="module", params=["e4m3", "e5m2"])
def world(request):
    fmt = request.param
    up, up_s, down, down_s = make_experts(fmt, E_LOCAL, seed=11)
    g = torch.Generator().manual_seed(5)
    return dict(fmt=fmt, up=up, up_s=up_s, down=down, down_s=down_s,
                norm_w=1.0 + 0.1 * torch.randn(E_LOCAL, H, generator=g),
                x=torch.randn(256, H, generator=g).to(torch.bfloat16))


# ---------------------------------------------------------------------------------------------------------------
# the PSUM plan (pure Python)
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_blocks", [2, 4, 16])
@pytest.mark.parametrize("tiles", range(1, 9))
def test_psum_plan_fits_the_banks(n_blocks, tiles):
    for banks in (2, 4, 6):
        if -(-tiles // 4) > banks:
            continue
        q = pass_blocks(n_blocks, tiles, banks)
        assert n_blocks % q == 0 and psum_banks(tiles, q) <= banks


# ---------------------------------------------------------------------------------------------------------------
# numerics
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [33, 64, 96, 128, 256])
def test_rows_kernel_matches_the_reference(world, T):
    """Uniform routing, the serving row counts that need more than one tile (plus the 1-row last tile at 33)."""
    x = world["x"][:T]
    busy = busy_of(route(T, "uniform", seed=T))
    assert busy
    out = run(ergo_moe_tkg_rows_kernel, x, busy, world)
    assert out.shape == (2, E_LOCAL, T, H)
    err = check(world, x, out, busy)
    print(f"[{world['fmt']} T={T} busy={busy}] max rel err vs torch reference {err:.5f}")


@pytest.mark.parametrize("T", [40, 100, 224])
def test_rows_kernel_ragged_last_tile(world, T):
    x = world["x"][:T]
    busy = [3, 1]
    out = run(ergo_moe_tkg_rows_kernel, x, busy, world)
    check(world, x, out, busy)


def test_rows_kernel_skewed_routing_all_experts_busy(world):
    T = 256
    busy = busy_of(route(T, "zipf", seed=7))
    assert busy == [0, 1, 2, 3]
    check(world, world["x"][:T], run(ergo_moe_tkg_rows_kernel, world["x"][:T], busy, world), busy)


@pytest.mark.parametrize("kw", [dict(up_blocks=1, down_blocks=1), dict(max_banks=2), dict(max_banks=6)])
def test_rows_kernel_other_psum_plans_same_result(world, kw):
    """Smaller passes or other bank budgets change the DMA and PSUM plan, not the numbers."""
    if world["fmt"] != "e4m3":
        pytest.skip("plan equality is format independent; run once")
    T = 100
    x, busy = world["x"][:T], [2, 0]
    base = run(ergo_moe_tkg_rows_kernel, x, busy, world)
    other = run(ergo_moe_tkg_rows_kernel, x, busy, world, **kw)
    assert torch.equal(base[:, busy], other[:, busy])


def test_rows_kernel_is_bit_identical_to_the_single_tile_kernel_per_tile(world):
    if world["fmt"] != "e4m3":
        pytest.skip("the single-tile kernel on this branch reads e4m3 only")
    T, busy = 96, [2, 0]
    x = world["x"][:T]
    out = run(ergo_moe_tkg_rows_kernel, x, busy, world)
    for r0 in range(0, T, 32):
        one = run(ergo_moe_tkg_ctl_kernel, x[r0:r0 + 32], busy, world)
        for e in busy:
            assert torch.equal(out[:, e, r0:r0 + 32], one[:, e]), (r0, e)


def test_poisoned_expert_listed_as_busy_gives_nan(world):
    """The poison check can fail: reading an idle (poisoned) expert shows up as NaN."""
    T = 40
    out = run(ergo_moe_tkg_rows_kernel, world["x"][:T], [0], world, listed=[0, 1])
    assert not torch.isnan(out[:, 0]).any()
    assert torch.isnan(out[:, 1]).all()


def test_reference_check_detects_a_wrong_weight(world):
    T, busy = 40, [1]
    x = world["x"][:T]
    out = run(ergo_moe_tkg_rows_kernel, x, busy, world)
    bad = dict(world, up=world["up"].clone())
    bad["up"][1, :, :64] = bad["up"][1, :, 64:128]
    with pytest.raises(AssertionError):
        check(bad, x, out, busy)


# ---------------------------------------------------------------------------------------------------------------
# weight reads
# ---------------------------------------------------------------------------------------------------------------
def _tiled_baseline(w, x, hit):
    """What a caller does with the single-tile kernel above 32 rows: one call per 32-row tile, busy experts of
    that tile only."""
    with counting() as c:
        for r0 in range(0, x.shape[0], 32):
            busy = busy_of(hit[r0:r0 + 32])
            if busy:
                run(ergo_moe_tkg_ctl_kernel, x[r0:r0 + 32], busy, w)
    return c


@pytest.mark.parametrize("kind", ["uniform", "zipf"])
def test_each_busy_expert_is_read_once(kind):
    w = dict(zip(("up", "up_s", "down", "down_s"), make_experts("e4m3", E_LOCAL, seed=11)))
    g = torch.Generator().manual_seed(5)
    w["norm_w"] = 1.0 + 0.1 * torch.randn(E_LOCAL, H, generator=g)
    xs = torch.randn(256, H, generator=g).to(torch.bfloat16)
    per_expert = 2 * H * I          # up + down FP8 bytes of one expert, both cores together
    rows = []
    for T in (33, 64, 128, 256):
        x = xs[:T]
        hit = route(T, kind, seed=1000 + T)
        busy = busy_of(hit)
        base = _tiled_baseline(w, x, hit)
        with counting() as rows_c:
            out = run(ergo_moe_tkg_rows_kernel, x, busy, w)
        check(w, x, out, busy)
        assert rows_c.weight_bytes == len(busy) * per_expert, (T, rows_c.weight_bytes)   # exactly once each
        rows.append(dict(kind=kind, T=T, busy=busy, tiles=-(-T // 32),
                         base_expert_loads=base.weight_bytes / per_expert, rows_expert_loads=rows_c.weight_bytes / per_expert,
                         base_dma=base.n["dma_copy"], rows_dma=rows_c.n["dma_copy"],
                         base_matmul=base.n["nc_matmul"], rows_matmul=rows_c.n["nc_matmul"],
                         base_mm_cols=base.mm_cols, rows_mm_cols=rows_c.mm_cols,
                         base_instr=sum(base.n.values()), rows_instr=sum(rows_c.n.values())))
        print(rows[-1])
    if os.environ.get("K02_REPORT"):
        json.dump(rows, open(os.environ["K02_REPORT"] + "." + kind + ".json", "w"), indent=1)

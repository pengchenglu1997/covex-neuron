# SPDX-License-Identifier: Apache-2.0
"""CPU-simulator harness for the multi-tile decode MoE probe (``kernels/moe_tkg_multi.py``).

Runs the current kernel (``moe_tkg.ergo_moe_tkg_ctl_kernel``, T <= 32 rows per call) and the probe kernel (T rows in
one call, weights streamed once per group of 32-row tiles) in ``nki.simulate`` (LNC 2) on random MXFP4-derived FP8
experts, and checks both against the torch reference ``moe.expert_ffn``. The baseline for T > 32 is what a caller
has to do today: one single-tile call per 32-row tile (each with the busy experts of its own rows).

Checks: the single-tile kernel at T = 32 matches the reference; the probe matches the reference at T = 33 .. 256;
the probe's rows of every 32-row tile are bit-identical to the single-tile kernel on the same rows (same
accumulation order); idle experts are never read (their weights are poisoned with NaN-valued FP8 bytes).

Measured, not timed: the simulator runs the kernel's instructions on numpy, so this counts DMA bytes and
instructions issued. It says nothing about device time (neuronx-cc lowering, DMA queues, PE stalls). Set
``K02_REPORT=<path>`` to write the counts as JSON.

Routing: no routing dump of the real model exists, so rows are routed to experts by sampling, and the result is
labelled. ``uniform``: 8 distinct experts of 256 per token, equal probability. ``zipf``: the same with probability
proportional to 1 / (rank + 1), synthetic skew (not measured). The four experts of one EP rank are the kernel's
local experts; a local expert is busy if any row of the call picked it.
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
from ergo_neuron.kernels.moe_tkg_multi import ergo_moe_tkg_multi_kernel  # noqa: E402
from ergo_neuron.moe import expert_ffn  # noqa: E402
from ergo_neuron.mxfp4 import mxfp4_to_fp8_rows  # noqa: E402

EPS = 1e-6
E_LOCAL, E_ALL, TOP_K = 4, 256, 8
# Production shape is H 8192, I 4096 (Ih 2048). These are the smallest shapes that keep the production loop
# structure: several up weight groups, NQ > 1, and HC = 2 down column passes.
H, I = int(os.environ.get("K02_H", 4096)), int(os.environ.get("K02_I", 2048))   # K02_H=8192 K02_I=4096: production


# --------------------------------------------------------------------------------------------------
# counters
# --------------------------------------------------------------------------------------------------
class Counts:
    """Counts the ISA calls a simulated kernel makes (both LNC cores together; they run the same program)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.n = Counter()
        self.weight_bytes = 0       # DMA into SBUF with an FP8 destination: the expert weights
        self.dma_bytes = 0          # all DMA bytes (dst size)
        self.mm_cols = 0            # sum of the moving free size of every matmul (PE streaming work, proxy)

    def add(self, name, kwargs):
        with self.lock:
            self.n[name] += 1
            if name == "dma_copy":
                dst = kwargs.get("dst")
                nbytes = int(np.prod(dst.shape)) * np.dtype(_np_dtype(dst.dtype)).itemsize
                self.dma_bytes += nbytes
                if "float8" in str(dst.dtype):
                    self.weight_bytes += nbytes
            elif name == "nc_matmul":
                mv = kwargs.get("moving")
                self.mm_cols += int(np.prod(mv.shape[1:]))


def _np_dtype(d):
    s = str(d)
    if "float8" in s:
        return np.uint8
    if "bfloat16" in s:
        return np.uint16
    if "float32" in s or "int32" in s:
        return np.float32
    raise ValueError(s)


class counting:
    """Patch ``nki.isa`` so every call is counted; the kernels reach ``nisa.<fn>`` at call time."""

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


# --------------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------------
def _np(t):
    if t.dtype == torch.float8_e4m3fn:
        return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


def _experts(E, seed):
    g = torch.Generator().manual_seed(seed)

    def one(out, inn):
        b = torch.randint(0, 256, (E, out, inn // 2), dtype=torch.uint8, generator=g)
        s = torch.randint(118, 125, (E, out, inn // 32), dtype=torch.uint8, generator=g)
        ws, rs = [], []
        for e in range(E):
            w, r, n = mxfp4_to_fp8_rows(b[e], s[e])
            assert n == 0
            ws.append(w.t().contiguous())
            rs.append(r)
        return torch.stack(ws), torch.stack(rs)

    up, up_s = one(I, H)
    down, down_s = one(H, I)
    return up, up_s, down, down_s


def route(T, kind, seed):
    """Local-expert hit matrix ``[T, E_LOCAL]`` (bool) of the first EP rank, for T tokens routed top-8 of 256."""
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":
        p = torch.ones(E_ALL)
    else:
        p = 1.0 / (torch.arange(E_ALL, dtype=torch.float32) + 1.0)   # expert 0 hottest
    picks = torch.multinomial(p.expand(T, E_ALL), TOP_K, replacement=False, generator=g)
    hit = torch.zeros(T, E_ALL, dtype=torch.bool)
    hit.scatter_(1, picks, True)
    return hit[:, :E_LOCAL]


def _poison(w, busy):
    """Idle experts' weights become all-NaN FP8 (0x7f): a kernel that reads one gives NaN."""
    w = w.clone()
    for e in range(w.shape[0]):
        if e not in busy:
            w[e] = torch.full_like(w[e].view(torch.uint8), 0x7F).view(w.dtype)
    return w


def _ids(busy):
    order = busy + [e for e in range(E_LOCAL) if e not in busy]
    return (torch.tensor(order, dtype=torch.int32).view(1, E_LOCAL, 1),
            torch.tensor([[len(busy)]], dtype=torch.int32))


def _run(kernel, x, busy, up, up_s, down, **kw):
    ids, count = _ids(busy)
    out = nki.simulate(kernel)(x=_np(x), ids=ids.numpy(), count=count.numpy(), up_weight=_np(_poison(up, busy)),
                               up_scale=up_s.numpy(), down_weight=_np(_poison(down, busy)), dge="auto", nbuf=6, **kw)
    return torch.from_numpy(np.asarray(out, np.float32).copy())  # [2, E, T, H]


def _expert_out(out, e, down_s, norm_w):
    """The epilogue ``ErgoMoE._routed_tkg`` applies to one expert's two partials."""
    y = out[:, e].sum(0) * down_s[e]
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)
    return y * norm_w[e]


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


@pytest.fixture(scope="module")
def world():
    up, up_s, down, down_s = _experts(E_LOCAL, seed=11)
    g = torch.Generator().manual_seed(5)
    norm_w = 1.0 + 0.1 * torch.randn(E_LOCAL, H, generator=g)
    xs = torch.randn(256, H, generator=g).to(torch.bfloat16)
    return dict(up=up, up_s=up_s, down=down, down_s=down_s, norm_w=norm_w, x=xs)


def _check(w, x, out, busy, tol=0.02):
    for e in busy:
        got = _expert_out(out, e, w["down_s"], w["norm_w"])
        ref = expert_ffn(x, w["up"][e], w["up_s"][e], w["down"][e], w["down_s"][e], w["norm_w"][e], EPS)
        assert not torch.isnan(got).any(), e
        assert _rel(got, ref) < tol, (e, _rel(got, ref))


def _tiled_baseline(w, x, hit, tile=32):
    """What a caller does today above 32 rows: one single-tile call per 32-row tile, busy experts of that tile."""
    T = x.shape[0]
    outs = [None] * E_LOCAL
    with counting() as c:
        for r0 in range(0, T, tile):
            xt = x[r0:r0 + tile]
            busy = sorted(hit[r0:r0 + tile].any(0).nonzero().flatten().tolist())
            if not busy:
                continue
            o = _run(ergo_moe_tkg_ctl_kernel, xt, busy, w["up"], w["up_s"], w["down"])
            for e in busy:
                if outs[e] is None:
                    outs[e] = torch.zeros(2, T, H)
                outs[e][:, r0:r0 + xt.shape[0]] = o[:, e]
    return outs, c


# --------------------------------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------------------------------
def test_single_tile_kernel_at_32_rows_matches_the_reference(world):
    x = world["x"][:32]
    busy = [2, 0]
    out = _run(ergo_moe_tkg_ctl_kernel, x, busy, world["up"], world["up_s"], world["down"])
    _check(world, x, out, busy)


@pytest.mark.parametrize("T", [32, 33, 64, 100, 128, 256])
@pytest.mark.parametrize("tpp", [4])
def test_multi_tile_matches_reference_and_the_single_tile_kernel(world, T, tpp):
    x = world["x"][:T]
    hit = route(T, "uniform", seed=T)
    busy = sorted(hit.any(0).nonzero().flatten().tolist())
    assert busy
    out = _run(ergo_moe_tkg_multi_kernel, x, busy, world["up"], world["up_s"], world["down"], tiles_per_pass=tpp)
    assert out.shape == (2, E_LOCAL, T, H)
    _check(world, x, out, busy)
    # bit-identical to the single-tile kernel on every 32-row tile
    for r0 in range(0, T, 32):
        xt = x[r0:r0 + 32]
        one = _run(ergo_moe_tkg_ctl_kernel, xt, busy, world["up"], world["up_s"], world["down"])
        for e in busy:
            assert torch.equal(out[:, e, r0:r0 + xt.shape[0]], one[:, e]), (r0, e)


@pytest.mark.parametrize("kind", ["uniform", "zipf"])
def test_weight_reads_and_instruction_counts(world, kind):
    rows = []
    for T in (32, 64, 128, 256):
        x = world["x"][:T]
        hit = route(T, kind, seed=1000 + T)
        busy = sorted(hit.any(0).nonzero().flatten().tolist())
        outs, base = _tiled_baseline(world, x, hit)
        with counting() as multi:
            out = _run(ergo_moe_tkg_multi_kernel, x, busy, world["up"], world["up_s"], world["down"],
                       tiles_per_pass=4)
        _check(world, x, out, busy)
        per_expert = 2 * H * I          # up + down FP8 bytes of one expert, both cores together (1 byte each)
        rows.append(dict(
            kind=kind, T=T, busy=busy, tiles=-(-T // 32),
            base_calls=sum(1 for r0 in range(0, T, 32) if hit[r0:r0 + 32].any()),
            base_weight_expert_loads=base.weight_bytes / per_expert, multi_weight_expert_loads=multi.weight_bytes / per_expert,
            base_weight_bytes=base.weight_bytes, multi_weight_bytes=multi.weight_bytes,
            base_dma_calls=base.n["dma_copy"], multi_dma_calls=multi.n["dma_copy"],
            base_matmuls=base.n["nc_matmul"], multi_matmuls=multi.n["nc_matmul"],
            base_mm_cols=base.mm_cols, multi_mm_cols=multi.mm_cols,
            base_instr=sum(base.n.values()), multi_instr=sum(multi.n.values()),
        ))
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
        assert r["multi_weight_bytes"] <= r["base_weight_bytes"]
        # same arithmetic: the matmul work is the same up to the busy-expert difference
    if os.environ.get("K02_REPORT"):
        path = os.environ["K02_REPORT"] + "." + kind + ".json"
        json.dump(rows, open(path, "w"), indent=1)

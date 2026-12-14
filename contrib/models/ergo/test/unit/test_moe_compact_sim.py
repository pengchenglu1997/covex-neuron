# SPDX-License-Identifier: Apache-2.0
"""CPU-simulator tests of the routed-row compaction path (``kernels/moe_compact.py``, ``kernels/moe_tkg_compact.py``
and ``ErgoMoE._routed_compacted``).

The whole routed-expert function runs: ``comb`` (dense routing weights) goes through the compaction kernel, the
item list, the expert kernel on gathered rows and the torch epilogue, in ``nki.simulate`` (LNC 2), and is compared with
``ErgoMoE._routed_reference`` (every local expert on every row, torch, clean weights). Experts that no row picked get
NaN-valued FP8 weights in the kernel's copy: a read of one gives NaN, so a pass shows the kernel never touched them.
Both FP8 formats run (the kernel takes the format from the stored tensor).

Routing assumption (labelled): no routing dump of the real model exists, so the hit matrix is sampled. ``uniform`` is
top-8 of 256 experts with equal probability, the four experts of one EP rank are the local ones. ``zipf`` is probability
1 / (rank + 1), a made-up skew, not measured. ``one_expert`` sends every row to local expert 2 (the worst case for the
item count: ``ceil(T / 32)`` items). ``none`` routes no row to this rank. The kernel result does not depend on the
routing distribution; the distribution decides how many items run.

The tests can fail: an idle expert listed as an item gives NaN, a compaction that drops a row, or an expert kernel given
the wrong rows, breaks the reference match, and the weight-byte count is asserted exactly.

Not shown here: neuronx-cc lowering (``test_moe_compact_birsim.py``), device numerics and timing.
Set ``K02_H`` / ``K02_I`` for the production shape (default is the small shape that keeps the loop structure).
"""

import os
from types import SimpleNamespace

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

from ergo_neuron import moe as M  # noqa: E402
from ergo_neuron.kernels.moe_compact import ergo_moe_compact_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg_compact import ergo_moe_tkg_compact_kernel  # noqa: E402
from test_moe_tkg_rows_sim import (  # noqa: E402
    E_LOCAL, FMTS, H, I, counting, make_experts, route, _np,
)

EPS = 1e-6
TOL = 0.02


class SimNki:
    """Stands in for ``wrap_nki(kernel)[grid]``: runs the kernel in ``nki.simulate`` on numpy copies."""

    def __init__(self, kernel, calls, hook=None):
        self.kernel, self.calls, self.hook = kernel, calls, hook

    def __getitem__(self, grid):
        return self

    def __call__(self, **kw):
        arrays = {k: (_np(v) if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
        name = self.kernel.func.__name__ if hasattr(self.kernel, "func") else self.kernel.__name__
        self.calls.append(name)
        out = nki.simulate(self.kernel)(**arrays)
        conv = lambda a: torch.from_numpy(np.asarray(a).copy())  # noqa: E731
        out = tuple(conv(o) for o in out) if isinstance(out, (tuple, list)) else conv(out)
        return self.hook(name, kw, out) if self.hook else out


def install(monkeypatch, hook=None):
    import libtorch_neuronx_lite.nki.nki_hop as hop

    calls = []
    monkeypatch.setattr(hop, "wrap_nki", lambda kernel: SimNki(kernel, calls, hook))
    return calls


def comb_of(T, kind, seed):
    """Dense routing weights ``[T, E_LOCAL]`` fp32: routed pairs get a positive weight, others 0."""
    g = torch.Generator().manual_seed(seed)
    if kind == "one_expert":
        hit = torch.zeros(T, E_LOCAL, dtype=torch.bool)
        hit[:, 2] = True
    elif kind == "none":
        hit = torch.zeros(T, E_LOCAL, dtype=torch.bool)
    else:
        hit = route(T, kind, seed)
    return hit.float() * (0.05 + torch.rand(T, E_LOCAL, generator=g))


def make_module(fmt, comb):
    """Two stand-ins for ``ErgoMoE``: ``clean`` (all weights real) and ``poisoned`` (experts without a row NaN)."""
    up, up_s, down, down_s = make_experts(fmt, E_LOCAL, seed=11)
    g = torch.Generator().manual_seed(5)
    norm = 1.0 + 0.1 * torch.randn(E_LOCAL, H, generator=g)
    idle = ~(comb != 0).any(0)

    def poison(w):
        w = w.clone()
        for e in range(E_LOCAL):
            if idle[e]:
                w[e] = torch.full_like(w[e].view(torch.uint8), 0x7F).view(w.dtype)
        return w

    base = dict(up_scale=up_s, down_scale=down_s, expert_norm=norm, eps=EPS, num_local=E_LOCAL)
    clean = SimpleNamespace(up_weight=up, down_weight=down, **base)
    poisoned = SimpleNamespace(up_weight=poison(up), down_weight=poison(down), **base)
    return clean, poisoned


def xs(T, seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(256, H, generator=g).to(torch.bfloat16)[:T]


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def compare(fmt, T, kind, monkeypatch, hook=None, seed=None):
    comb = comb_of(T, kind, seed if seed is not None else T)
    clean, poisoned = make_module(fmt, comb)
    x = xs(T)
    calls = install(monkeypatch, hook)
    got = M.ErgoMoE._routed_compacted(poisoned, x, comb)
    ref = M.ErgoMoE._routed_reference(clean, x, comb)
    return got, ref, calls, comb


@pytest.fixture(params=["e4m3", "e5m2"])
def fmt(request):
    return request.param


# ---------------------------------------------------------------------------------------------------------------
# the compaction kernel alone
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [1, 5, 33, 64, 96, 128, 200, 256])
@pytest.mark.parametrize("kind", ["uniform", "zipf", "one_expert", "none"])
def test_compaction_lists_the_routed_rows_in_order(T, kind):
    comb = comb_of(T, kind, seed=T + 3)
    idx, cnt = nki.simulate(ergo_moe_compact_kernel)(comb=comb.numpy())
    idx, cnt = np.asarray(idx), np.asarray(cnt)
    R = 32 * -(-T // 32)
    assert idx.shape == (E_LOCAL, R) and cnt.shape == (E_LOCAL, 1)
    for e in range(E_LOCAL):
        rows = np.nonzero(comb[:, e].numpy())[0]
        assert cnt[e, 0] == len(rows)
        assert (idx[e, :len(rows)] == rows).all()
        assert (idx[e, len(rows):] == 0).all()           # unused slots name row 0: always a valid row


def test_compaction_check_can_fail():
    """The check above is a real comparison: a wrong list is not equal."""
    comb = comb_of(64, "uniform", seed=1)
    idx, _ = nki.simulate(ergo_moe_compact_kernel)(comb=comb.numpy())
    rows = np.nonzero(comb[:, 0].numpy())[0]
    wrong = np.asarray(idx)[0, :len(rows)].copy()
    wrong[0] += 1
    assert not (wrong == rows).all()


# ---------------------------------------------------------------------------------------------------------------
# the whole routed function against the dense torch reference
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [33, 40, 64, 96, 128, 256])
@pytest.mark.parametrize("kind", ["uniform", "zipf"])
def test_compacted_matches_the_reference(fmt, T, kind, monkeypatch):
    got, ref, calls, comb = compare(fmt, T, kind, monkeypatch)
    assert calls == ["ergo_moe_compact_kernel", "ergo_moe_tkg_compact_kernel"]
    assert not torch.isnan(got).any()
    err = rel(got, ref)
    print(f"[{fmt} T={T} {kind} rows/expert={(comb != 0).sum(0).tolist()}] max rel err vs reference {err:.5f}")
    assert err < TOL


@pytest.mark.parametrize("T", [33, 128, 256])
def test_every_row_to_one_expert_needs_every_tile(fmt, T, monkeypatch):
    """Worst case for the item count: all T rows on one expert, ceil(T / 32) items, the others idle (poisoned)."""
    got, ref, _, _ = compare(fmt, T, "one_expert", monkeypatch)
    assert not torch.isnan(got).any()
    assert rel(got, ref) < TOL


def test_no_row_routed_here_gives_zeros_and_touches_no_weight(fmt, monkeypatch):
    got, ref, _, _ = compare(fmt, 64, "none", monkeypatch)
    assert torch.equal(got, torch.zeros_like(got)) and torch.equal(ref, torch.zeros_like(ref))


def test_ragged_row_counts(fmt, monkeypatch):
    for T in (34, 65, 129, 255):
        got, ref, _, _ = compare(fmt, T, "uniform", monkeypatch, seed=100 + T)
        assert rel(got, ref) < TOL, T


# ---------------------------------------------------------------------------------------------------------------
# the checks can fail
# ---------------------------------------------------------------------------------------------------------------
def test_poisoned_idle_expert_listed_as_item_gives_nan(monkeypatch):
    """Listing an idle expert's item makes the kernel read the poisoned weights: NaN in that item's slot."""
    comb = comb_of(64, "one_expert", seed=3)
    clean, poisoned = make_module("e4m3", comb)
    x = xs(64)
    NI = E_LOCAL * 2                                   # L = 2 tiles for 64 rows
    idx = torch.zeros(NI, 32, dtype=torch.int32)
    expert = np.zeros((1, NI, 1), np.int32)
    item = np.zeros((1, NI, 1), np.int32)
    expert[0, 0, 0], item[0, 0, 0] = 2, 2 * 2          # first item: expert 2 (the busy one), item number 2 * L
    expert[0, 1, 0], item[0, 1, 0] = 0, 0              # second item: expert 0, idle and poisoned
    out = nki.simulate(ergo_moe_tkg_compact_kernel)(
        x=_np(x), idx=idx.numpy(), item_expert=expert, item_id=item,
        count=np.array([[2]], np.int32), up_weight=_np(poisoned.up_weight), up_scale=poisoned.up_scale.numpy(),
        down_weight=_np(poisoned.down_weight), dge="auto", nbuf=6)
    out = np.asarray(out, np.float32)
    assert not np.isnan(out[:, 4]).any()     # item 4 = expert 2, level 0 (L = 2): a real expert
    assert np.isnan(out[:, 0]).all()         # item 0 = expert 0 (idle, poisoned)


def test_a_dropped_row_breaks_the_match(monkeypatch):
    """A compaction that loses one routed row (here the first row of expert 0's list) is caught by the reference."""
    def drop(name, kw, out):
        if name == "ergo_moe_compact_kernel":
            idx, cnt = out
            idx = idx.clone()
            idx[:, 0] = (idx[:, 0] + 1) % 64
            return idx, cnt
        return out

    got, ref, _, _ = compare("e4m3", 64, "uniform", monkeypatch, hook=drop)
    assert rel(got, ref) > TOL


def test_a_perturbed_weight_breaks_the_match(monkeypatch):
    comb = comb_of(64, "uniform", seed=64)
    clean, poisoned = make_module("e4m3", comb)
    busy = [e for e in range(E_LOCAL) if (comb[:, e] != 0).any()]
    x = xs(64)
    install(monkeypatch)
    ref = M.ErgoMoE._routed_reference(clean, x, comb)
    bad = SimpleNamespace(**vars(poisoned))
    bad.up_weight = poisoned.up_weight.clone()
    bad.up_weight[busy[0], :, :64] = bad.up_weight[busy[0], :, 64:128]
    assert rel(M.ErgoMoE._routed_compacted(bad, x, comb), ref) > TOL


# ---------------------------------------------------------------------------------------------------------------
# weight reads and work
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["uniform", "zipf"])
def test_weights_read_once_per_item_and_matmuls_follow_the_routed_rows(kind, monkeypatch):
    """Weight bytes: each item reads its expert once (expert with <= 32 rows: once). Matmul columns: the compacted
    kernel runs one 32-row tile per item, the single-tile baseline one 32-row tile per (tile, busy expert)."""
    per_expert = 2 * H * I
    rows = []
    for T in (33, 64, 128, 256):
        comb = comb_of(T, kind, seed=1000 + T)
        clean, poisoned = make_module("e4m3", comb)
        n = (comb != 0).sum(0)
        items = int(sum(-(-int(v) // 32) for v in n))
        x = xs(T)
        install(monkeypatch)
        with counting() as c:
            got = M.ErgoMoE._routed_compacted(poisoned, x, comb)
        assert rel(got, M.ErgoMoE._routed_reference(clean, x, comb)) < TOL
        assert c.weight_bytes == items * per_expert, (T, items, c.weight_bytes / per_expert)
        base_items = sum(len(set(np.nonzero((comb[r0:r0 + 32] != 0).any(0).numpy())[0])) for r0 in range(0, T, 32))
        rows.append(dict(kind=kind, T=T, rows_per_expert=n.tolist(), items=items, baseline_tile_expert_units=base_items))
        print(rows[-1])
        assert items <= base_items or items <= E_LOCAL + T // 32


def test_gathered_rows_are_the_listed_rows(monkeypatch):
    """The expert kernel's item for (e, l) equals the single-tile kernel run on x[rows of that item]: bit for bit."""
    T = 96
    comb = comb_of(T, "zipf", seed=9)
    clean, poisoned = make_module("e4m3", comb)
    x = xs(T)
    seen = {}

    def grab(name, kw, out):
        if name == "ergo_moe_tkg_compact_kernel":
            seen.update(kw=kw, out=out)
        return out

    install(monkeypatch, grab)
    M.ErgoMoE._routed_compacted(poisoned, x, comb)
    kw, out = seen["kw"], np.asarray(seen["out"], np.float32)
    idx = kw["idx"].numpy()
    n_items = int(kw["count"].item())
    for i in range(n_items):
        e, it = int(kw["item_expert"].view(-1)[i]), int(kw["item_id"].view(-1)[i])
        rows = idx[it]
        one = nki.simulate(ergo_moe_tkg_ctl_kernel)(
            x=_np(x[torch.from_numpy(rows).long()]), ids=np.array([e] + [k for k in range(E_LOCAL) if k != e], np.int32).reshape(1, E_LOCAL, 1),
            count=np.array([[1]], np.int32), up_weight=_np(poisoned.up_weight), up_scale=poisoned.up_scale.numpy(),
            down_weight=_np(poisoned.down_weight), dge="auto", nbuf=6)
        assert np.array_equal(np.asarray(one, np.float32)[:, e], out[:, it]), (e, it)

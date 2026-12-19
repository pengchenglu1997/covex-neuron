# SPDX-License-Identifier: Apache-2.0
"""The flat prefill kernel call (``kernels/prefill_flat.py``) in the NKI CPU simulator, target trn2.

``prefill_flat_cte`` is the library attention kernel with per-query key ranges, the softmax statistics and no output
normalisation. Here it runs in ``nki.simulate`` on the shapes the flat path builds and is checked against

 - the torch implementation of the same contract (``torch_partial``): output, row maximum and row sum, for ranges
   that start above 0, end inside a key tile, and are empty (a row without keys);
 - the dense float32 attention of ``test_prefill_flat.Scene``, through the whole ``flat_global_prefill`` (gather, row
   ranges, kernel, statistic exchange, merge) on a group of two ranks, BF16 and FP8 caches, several requests in the
   chunk, a prior ending inside a block, padding rows.

Tolerance: ``ATOL`` 0.1, the one of ``test_nki_sim_kernels.py`` (BF16 probabilities and output inside the kernel;
O(1) outputs; a range or layout fault moves the output by 1 or more). Not shown here: neuronx-cc lowering
(``test_prefill_flat_birsim.py``), device numerics and timing.
"""

import os
import threading

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

import ergo_neuron.kernels.prefill_flat as K  # noqa: E402
import ergo_neuron.prefill_flat as PF  # noqa: E402
from test_prefill_flat import D, SCALING, Scene, live_rows, run_flat  # noqa: E402

ATOL = 0.1
LOCK = threading.Lock()  # the simulator is not shared between the rank threads


def _np(t):
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


class SimNki:
    """Stands in for ``wrap_nki(kernel)[grid]``: runs the kernel in ``nki.simulate`` on numpy copies."""

    def __init__(self, kernel, calls):
        self.kernel, self.calls = kernel, calls

    def __getitem__(self, grid):
        return self

    def __call__(self, **kw):
        arrays = {k: _np(v) for k, v in kw.items()}
        with LOCK:
            self.calls.append(1)
            out = nki.simulate(self.kernel)(**arrays)
        return tuple(torch.from_numpy(np.asarray(o, np.float32).copy()) for o in out)


@pytest.fixture
def sim(monkeypatch):
    import libtorch_neuronx_lite.nki.nki_hop as hop
    import vllm_neuron.utils.neuron_utils as NU

    calls = []
    monkeypatch.setattr(hop, "wrap_nki", lambda kernel: SimNki(kernel, calls))
    monkeypatch.setattr(NU, "can_run_kernel", lambda *a, **k: True)
    return calls


def _inputs(b, s, hkv, length, bounds, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(b, s, D, generator=g) * 0.3).to(torch.bfloat16)
    k = torch.randn(hkv, length, D, generator=g).to(torch.bfloat16)
    v = torch.randn(hkv, length, D, generator=g).to(torch.bfloat16)
    lo = torch.zeros(b, s, 1)
    hi = torch.zeros(b, s, 1)
    for i in range(s):
        lo[:, i, 0], hi[:, i, 0] = bounds(i)
    return q, k, v, lo, hi


def _ranges(i):
    if i < 40:
        return 0, 0  # empty
    if i < 100:
        return 0, 1 + (i * 7) % 300
    if i < 170:
        return 256, 256 + 1 + (i % 90)  # starts above 0 (second request), ends inside a key tile
    return 0, 512


def test_kernel_matches_the_torch_contract(sim):
    q, k, v, lo, hi = _inputs(2, 256, 1, 512, _ranges)
    o, m, l = K.flat_attention_partial(q, k, v, lo, hi)
    assert sim, "the simulator ran"
    ro, rm, rl = K.torch_partial(q, k, v, lo, hi)
    live = (hi > lo).squeeze(-1)
    assert torch.equal(o[~live[:, :, None].expand_as(o)], torch.zeros(int((~live).sum()) * D))  # empty rows: zeros
    assert (m[~live] == -1e30).all() and (l[~live] == 0).all()
    err_o = (o - ro).abs().max()
    assert err_o < ATOL, err_o
    assert torch.allclose(m[live], rm[live], atol=1e-2, rtol=1e-3), (m[live] - rm[live]).abs().max()
    assert torch.allclose(l[live], rl[live], rtol=2e-2), ((l[live] - rl[live]) / rl[live]).abs().max()
    assert ro.abs().max() > 0.5


def test_the_check_rejects_a_wrong_range(sim):
    """The same comparison against ranges shifted by one key fails: the tolerance is tight enough to see a bound fault."""
    q, k, v, lo, hi = _inputs(2, 256, 1, 512, _ranges, seed=1)
    o, m, l = K.flat_attention_partial(q, k, v, lo, hi)
    ro, rm, rl = K.torch_partial(q, k, v, lo, hi + 1)
    live = (hi > lo).squeeze(-1)
    assert not torch.allclose(l[live], rl[live], rtol=2e-3)


@pytest.mark.parametrize("fp8", [False, True])
def test_whole_path_matches_dense_reference_in_the_simulator(sim, fp8):
    scene = Scene(2, [(0, 40), (37, 45)], heads_local=1, pad_rows=43, fp8=fp8, scale=2.0 if fp8 else 1.0, seed=8)
    assert scene.rows == 128
    out = run_flat(scene)
    ref = scene.dense()
    rows = live_rows(scene)
    err = (out[:, rows].float() - ref[:, rows]).abs().max()
    assert err < ATOL, err
    assert ref[:, rows].abs().max() > 0.1
    assert torch.equal(out[:, rows.stop :], torch.zeros_like(out[:, rows.stop :]))
    assert len(sim) == 2  # one kernel call per rank


def test_whole_path_with_a_leaking_range_is_caught(sim, monkeypatch):
    scene = Scene(2, [(0, 40), (37, 45)], heads_local=1, pad_rows=43, seed=8)
    real = PF.row_ranges

    def leak(*a, **kw):
        lo, hi, pos = real(*a, **kw)
        return torch.zeros_like(lo), hi, pos

    monkeypatch.setattr(PF, "row_ranges", leak)
    out = run_flat(scene)
    ref = scene.dense()
    rows = live_rows(scene)
    assert (out[:, rows].float() - ref[:, rows]).abs().max() > ATOL

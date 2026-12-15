# SPDX-License-Identifier: Apache-2.0
"""The MoE decode kernel path of ``ErgoMoE`` (``_routed_tkg``: expert ordering, kernel, row scale, output norm)
against ``_routed_reference`` (every expert on every token in torch) at T = 1..32, at the shape of the tiny
end-to-end checkpoint (hidden 2048, expert size 1024).

The end-to-end test compares arm with arm, so it never says whether the kernel path is right; this does.
Not a device verdict: the kernel runs in the NKI simulator.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import pytest
import torch

pytest.importorskip("nki")

import test_expert_e5m2_kernels as K  # noqa: E402
from ergo_neuron.moe import ErgoMoE  # noqa: E402

E, H, I = 4, 2048, 1024


@pytest.fixture(autouse=True)
def _simulator(monkeypatch):
    """Only while these tests run: set at import, the variable would send every other test's kernels to the
    simulator too (the whole directory is imported at collection)."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")


def _moe(fmt, seed):
    up, up_s, down, down_s = K._experts(fmt, E, H, I, seed=seed)
    m = ErgoMoE.__new__(ErgoMoE)
    torch.nn.Module.__init__(m)
    m.up_weight, m.up_scale, m.down_weight, m.down_scale = up, up_s, down, down_s
    m.expert_norm = torch.ones(E, H)
    m.eps, m.num_local = K.EPS, E
    return m


@pytest.mark.parametrize("T", [1, 2, 5, 8, 17, 32])
def test_routed_tkg_matches_routed_reference(T):
    m = _moe("e5m2", seed=T)
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    comb = K._routing(T, E, 2, T)
    got = m._routed_tkg(x, comb)
    ref = m._routed_reference(x, comb)
    assert torch.isfinite(got).all()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 2e-2, f"T={T}: kernel path differs from the torch reference by {rel:.3g}"


def test_routed_tkg_skips_experts_no_token_picked():
    """Only one expert is picked: the others' rows must contribute exactly nothing (they are never written)."""
    T = 4
    m = _moe("e5m2", seed=9)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    comb = torch.zeros(T, E)
    comb[:, 2] = 1.0
    got = m._routed_tkg(x, comb)
    ref = m._routed_reference(x, comb)
    assert ((got - ref).norm() / ref.norm()).item() < 2e-2

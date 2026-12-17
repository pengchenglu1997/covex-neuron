# SPDX-License-Identifier: Apache-2.0
"""FP32 o_proj output for the prefill reduce-scatter (VLLM_NEURON_ERGO_OPROJ_FP32_OUT).

The library o_proj kernel rounds its PSUM sum to a BF16 tile and widens it only in the output DMA, so asking for an FP32
output gives the BF16 values widened. The reduce-scatter then needs no ``x.float()`` copy. Checked here on CPU (mocked
group that adds rank after rank in the dtype it receives, like test_fp32_reduce.py):
 - the new path (FP32 o_proj output, reduce.reduce_scatter_f32) equals the present path (BF16 o_proj output, then
   reduce.reduce_scatter with its x.float() and .to(bf16)) with torch.equal, in the modes all and prefill;
 - the collective sees one FP32 tensor in both paths; the new path makes no float() copy;
 - the modes off, the switch off and world 1 keep the present path;
 - negative controls: a planted fault (an FP32 output that skips the BF16 rounding, a wrong cast target, a lost rank in
   the sum) makes the equality fail.
"""

import os
from types import SimpleNamespace

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch

import ergo_neuron.attention as M
import ergo_neuron.reduce as R
import vllm_neuron.functional as NF

BF16, F32 = torch.bfloat16, torch.float32
W, S, ND, H = 8, 64, 128, 256


class SimGroup:
    """Rank 0 of a W-rank group; ``partials`` hold every rank's BF16 o_proj output. Adds in the dtype it is given."""

    def __init__(self, partials, drop_rank=None):
        self.partials = partials
        self.drop_rank = drop_rank
        self.seen = []

    def reduce_scatter(self, x, dim=0):
        self.seen.append((x.dtype, tuple(x.shape)))
        acc = x
        for r, p in enumerate(self.partials[1:], start=1):
            if r != self.drop_rank:
                acc = acc + p.to(x.dtype)
        return acc.chunk(W, dim=dim)[0].contiguous()


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    att = [(torch.randn(S, ND, generator=g) * 0.5).to(BF16) for _ in range(W)]
    wt = (torch.randn(ND, H, generator=g) * 0.05).to(BF16)
    # the other ranks' partials, as the present BF16 o_proj gives them
    partials = [NF.o_proj(a.unsqueeze(0), wt, None).squeeze(0) for a in att]
    return att, wt, partials


def _layer(group, wt):
    return SimpleNamespace(o_proj_weight=wt, world_size=W, tp_group=group)


def _run(monkeypatch, mode, switch, att, wt, partials, **gkw):
    monkeypatch.setattr(R, "_MODE", mode)
    monkeypatch.setattr(M, "_OPROJ_FP32_OUT", switch)
    g = SimGroup(partials, **gkw)
    out = M.ErgoAttention._prefill_o_proj(_layer(g, wt), att[0])
    return out, g


@pytest.mark.parametrize("mode", ["all", "prefill"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_new_path_equals_present_path(monkeypatch, mode, seed):
    att, wt, partials = _inputs(seed)
    want, gw = _run(monkeypatch, mode, False, att, wt, partials)
    got, gg = _run(monkeypatch, mode, True, att, wt, partials)
    assert got.dtype == BF16 and want.dtype == BF16
    assert torch.equal(got, want)
    # the one collective is FP32 and equal in shape in both paths
    assert gw.seen == [(F32, (S, H))] and gg.seen == [(F32, (S, H))]
    # and the sum is not the trivial one: it differs from the BF16-collective result on this data
    bf = SimGroup(partials).reduce_scatter(partials[0], 0)
    assert not torch.equal(bf, got)


def test_new_path_makes_no_float_copy(monkeypatch):
    """The present path calls x.float() on the BF16 o_proj output; the new path hands the FP32 kernel output over."""
    att, wt, partials = _inputs()
    calls = []
    orig = torch.Tensor.float

    def spy(self, *a, **k):
        calls.append(tuple(self.shape))
        return orig(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "float", spy)
    _run(monkeypatch, "all", False, att, wt, partials)
    n_present = sum(1 for s in calls if s == (S, H))
    calls.clear()
    _run(monkeypatch, "all", True, att, wt, partials)
    n_new = sum(1 for s in calls if s == (S, H))
    assert n_present == 1 and n_new == 0, (n_present, n_new)


def test_other_modes_keep_the_present_path(monkeypatch):
    att, wt, partials = _inputs()
    # mode off: BF16 collective, switch or not
    a, ga = _run(monkeypatch, "off", True, att, wt, partials)
    b, gb = _run(monkeypatch, "off", False, att, wt, partials)
    assert torch.equal(a, b) and ga.seen == gb.seen == [(BF16, (S, H))]
    # switch off in mode all: the present FP32 path
    _, g = _run(monkeypatch, "all", False, att, wt, partials)
    assert g.seen == [(F32, (S, H))]
    # world 1: no collective at all, the BF16 o_proj output is returned
    monkeypatch.setattr(R, "_MODE", "all")
    monkeypatch.setattr(M, "_OPROJ_FP32_OUT", True)
    lyr = SimpleNamespace(o_proj_weight=wt, world_size=1, tp_group=None)
    out = M.ErgoAttention._prefill_o_proj(lyr, att[0])
    assert out.dtype == BF16 and torch.equal(out, partials[0])


def test_o_proj_fp32_output_is_the_bf16_output_widened():
    att, wt, partials = _inputs()
    o32 = NF.o_proj(att[0].unsqueeze(0), wt, None, output_dtype=F32)
    assert o32.dtype == F32
    assert torch.equal(o32.to(BF16), partials[0].unsqueeze(0))
    assert torch.equal(o32, partials[0].unsqueeze(0).float())
    assert NF.o_proj(att[0].unsqueeze(0), wt, None).dtype == BF16  # default unchanged


# -- planted faults: the equality must fail ------------------------------------------------


def test_fault_fp32_output_without_bf16_rounding_fails(monkeypatch):
    att, wt, partials = _inputs()
    want, _ = _run(monkeypatch, "all", False, att, wt, partials)
    real = NF.o_proj

    def unrounded(active, weight, bias=None, **kw):
        if kw.get("output_dtype") == F32:  # FP32 straight from the accumulator, no BF16 tile in between
            return (active.float() @ weight.float())
        return real(active, weight, bias, **kw)

    monkeypatch.setattr(NF, "o_proj", unrounded)
    got, _ = _run(monkeypatch, "all", True, att, wt, partials)
    assert not torch.equal(got, want)


def test_fault_one_lost_rank_fails(monkeypatch):
    att, wt, partials = _inputs()
    want, _ = _run(monkeypatch, "all", False, att, wt, partials)
    got, _ = _run(monkeypatch, "all", True, att, wt, partials, drop_rank=3)
    assert not torch.equal(got, want)


def test_fault_truncating_downcast_fails(monkeypatch):
    """A downcast that truncates instead of rounding to nearest even."""
    att, wt, partials = _inputs()
    want, _ = _run(monkeypatch, "all", False, att, wt, partials)

    def trunc(group, x32, out_dtype, dim=0):
        s = group.reduce_scatter(x32, dim=dim).contiguous()
        return (s.view(torch.int32) & -65536).view(F32).to(out_dtype)

    monkeypatch.setattr(R, "reduce_scatter_f32", trunc)
    got, _ = _run(monkeypatch, "all", True, att, wt, partials)
    assert not torch.equal(got, want)

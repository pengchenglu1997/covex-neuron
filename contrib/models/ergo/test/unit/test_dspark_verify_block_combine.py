# SPDX-License-Identifier: Apache-2.0
"""CPU test of the K01 cross-rank combine: DCP 4, 8 and 16 ranks, block verify against a dense reference.

BIRSim runs one rank, so it cannot show that the per-rank partial attention outputs add up to attention over the whole
context. Here W ranks (W threads, in-process collectives) each hold their block-interleaved shard of every request's KV and
run ``ErgoAttention.forward_decode`` in ``block`` mode (B requests of S query tokens per call). The per-rank partial
results go through the model's real combine code (the softmax-statistics merge of the torch fallback of
``attention_decode`` and the tensor-parallel all-reduce of ``forward_decode``). The result is compared with plain dense
attention over the UNSHARDED K/V of each request, computed here in float32 from the same weights and tokens
(no DCP, no mask tricks): query j of a request reads prior tokens plus block tokens 0..j.

Self-checks (the test must be able to fail): a dense reference that leaves out one rank's shard of the KV is rejected, and
so is one that lets query j read block token j + 1.

What this does not show: the NKI kernel's own in-kernel combine (test_nki_sim_verify_block.py runs it on W = 4, 8, 16 in the
CPU simulator), device numerics, time, or FP8 KV (bf16 cache here).
"""

import pytest
import torch
from test_dspark_verify_rows import (  # noqa: F401  (fixture and harness of the rows test)
    BLOCK,
    D,
    _case,
    _run_ranks,
    _weights,
    ergo_model,
    per_thread_groups,
)

# (ranks, prior tokens per request, S): stride = ranks x 32 tokens; each rank holds 128 local slots
CASES = [
    (4, [30, 61, 100], 8),  # blocks cross a rank boundary (32) and the 128-token stride
    (4, [0, 5], 4),
    (4, [127, 129, 250], 8),  # one token either side of the stride
    (8, [30, 200, 250], 8),  # the served group size
    (8, [0, 255, 100], 4),  # prior 255: the block starts on the last token of the stride
    (16, [30, 300, 500], 8),
    (16, [511, 0], 4),  # a block that starts at the end of the stride; ranks with no prior tokens
]


def _rms(x, w, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def dense_reference(case, skip_rank_shard=None, look_ahead=0):
    """Attention over each request's whole (unsharded) K/V, summed over the heads' output projections: [B*S, H].

    ``skip_rank_shard``: leave out the tokens that rank holds (mutation, must be rejected).
    ``look_ahead``: let query j read block tokens up to j + look_ahead (mutation, must be rejected).
    """
    priors, S, _table, prior_kv, block_x, seed, world, _window = case
    wq, wk, wv, wo, qn, kn = _weights(seed, world)
    wq, wk, wv, wo = (t.to(torch.bfloat16).float() for t in (wq, wk, wv, wo))
    x = block_x.float()
    out = torch.zeros(len(priors) * S, wo.shape[-1])
    for b, n in enumerate(priors):
        k_prior, v_prior = (t.float() for t in prior_kv[b])
        k_blk = _rms(x[b] @ wk, kn.to(torch.bfloat16)).to(torch.bfloat16).float()
        v_blk = (x[b] @ wv).to(torch.bfloat16).float()
        keys, vals = torch.cat([k_prior, k_blk]), torch.cat([v_prior, v_blk])
        owner = (torch.arange(n + S) // BLOCK) % world
        for j in range(S):
            keep = torch.arange(n + S) <= n + min(j + look_ahead, S - 1)
            if skip_rank_shard is not None:
                keep &= owner != skip_rank_shard
            for r in range(world):
                q = _rms(x[b, j] @ wq[r], qn.to(torch.bfloat16)).to(torch.bfloat16).float()
                p = torch.softmax((keys[keep] @ q) * D**-0.5, 0)
                out[b * S + j] += (p @ vals[keep]) @ wo[r]
    return out


@pytest.fixture
def block_mode(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block")


@pytest.mark.parametrize("world,priors,S", CASES)
def test_block_verify_matches_dense_reference_over_the_unsharded_kv(per_thread_groups, block_mode, monkeypatch, world, priors, S):
    calls = []
    real = ergo_model.NF.attention_decode

    def spy(*a, **kw):
        calls.append(tuple(kw["X"].shape))
        return real(*a, **kw)

    monkeypatch.setattr(ergo_model.NF, "attention_decode", spy)
    case = _case(priors, S, world=world)
    results = _run_ranks(case)
    ref = dense_reference(case)
    assert any(c[1] == S for c in calls), "block mode did not run (the call kept one token per row)"
    for rank, (_ref_out, blk_out, _ref, _blk) in enumerate(results):
        assert torch.isfinite(blk_out.float()).all()
        torch.testing.assert_close(blk_out.float(), ref, atol=3e-2, rtol=3e-2, msg=lambda m: f"rank {rank}: {m}")


@pytest.mark.parametrize("world,priors,S", [CASES[0], CASES[3], CASES[5]])
def test_checker_rejects_a_reference_that_drops_a_shard_or_looks_ahead(per_thread_groups, block_mode, world, priors, S):
    case = _case(priors, S, world=world)
    out = _run_ranks(case)[0][1].float()
    assert (out - dense_reference(case)).abs().max() < 3e-2  # the honest reference agrees
    assert (out - dense_reference(case, skip_rank_shard=world - 1)).abs().max() > 0.1
    assert (out - dense_reference(case, look_ahead=1)).abs().max() > 0.1

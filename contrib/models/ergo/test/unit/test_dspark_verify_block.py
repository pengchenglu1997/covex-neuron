# SPDX-License-Identifier: Apache-2.0
"""CPU test of K01: a verify block of S tokens per request in ONE kernel call per request on the DCP global layers.

``VLLM_NEURON_ERGO_VERIFY_ATTN=block`` keeps a verify block as B requests of S query tokens (S <= 8), so one call
reads each request's KV once and merges once. The default ``rows`` runs it as B x S one-token rows (test_dspark_verify_rows.py).
Both must equal token-by-token decode. Same harness as the rows test: two DCP ranks in two threads, in-process
collectives, the torch fallback of ``attention_decode`` (which implements the kernel's contract: the S active tokens
take the last S slots of the window, the full mask decides what each query reads).

What this shows: the mask of a block (per-query prior threshold, own-token owner gate) and the model code around it.
It does not show the NKI kernel (see test_nki_sim_verify_block.py for the CPU simulator, and the BIRSim compile test),
and nothing here says anything about speed.
"""

import numpy as np
import pytest
import torch
from test_dspark_verify_rows import (  # noqa: F401  (fixture and harness of the rows test)
    BLOCK,
    W,
    _case,
    _run_ranks,
    attention_mod,
    ergo_model,
    per_thread_groups,
)

from vllm_neuron.functional.attention.attention_decode_mask import (
    _build_block_kv_iota,
    _resize_block_len,
    gen_dcp_verify_mask,
)

CASES = [
    # (prior tokens per request, S): S = K + 1
    ([30, 61, 100], 4),  # K = 3; blocks cross a rank boundary (32) and a virtual-block boundary (64)
    ([30, 61, 100], 8),  # K = 7
    ([0, 5], 8),  # a prior of 0, and a rank that holds no prior token yet
    ([0], 4),
    ([64], 2),  # the prior ends on the stride (2 ranks x 32)
    ([45, 77, 3, 90], 8),  # not multiples of the stride
    ([200], 8),  # a long prior in a 4-block window (128 local slots per rank): the block ends near its capacity
]


@pytest.fixture
def block_mode(monkeypatch):
    """Block mode on the two-rank harness. The model keeps rows below 4 DCP ranks (the kernel's reduce-scatter combine
    is wrong for S > 1); the torch fallback of attention_decode merges on its own, so the guard is lowered here."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block")
    monkeypatch.setattr(attention_mod, "_BLOCK_VERIFY_MIN_DCP", 2)


@pytest.mark.parametrize("priors,S", CASES)
def test_block_verify_equals_token_by_token_decode(per_thread_groups, block_mode, priors, S):
    results = _run_ranks(_case(priors, S))
    for rank, (ref_out, block_out, ref, blk) in enumerate(results):
        assert torch.isfinite(block_out.float()).all()
        torch.testing.assert_close(block_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(blk.k_cache[1:], ref.k_cache[1:]), f"K cache differs on rank {rank}"
        assert torch.equal(blk.v_cache[1:], ref.v_cache[1:]), f"V cache differs on rank {rank}"


@pytest.mark.parametrize("priors,S", CASES[:3])
def test_block_verify_equals_row_verify(per_thread_groups, monkeypatch, priors, S):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "rows")
    rows = [r[1] for r in _run_ranks(_case(priors, S))]
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block")
    block = [r[1] for r in _run_ranks(_case(priors, S))]
    for r, b in zip(rows, block):
        torch.testing.assert_close(b.float(), r.float(), atol=1e-2, rtol=1e-2)


def test_block_mode_calls_the_kernel_once_per_request_group(per_thread_groups, block_mode, monkeypatch):
    """4 requests x 8 tokens: the kernel sees X of [requests, 8, H] and a block table with one row per request."""
    calls = []
    real = ergo_model.NF.attention_decode

    def spy(*a, **kw):
        calls.append((tuple(kw["X"].shape), tuple(kw["active_blocks_table"].shape), tuple(kw["attention_mask"].shape)))
        return real(*a, **kw)

    monkeypatch.setattr(ergo_model.NF, "attention_decode", spy)
    _run_ranks(_case([45, 77, 3, 90], 8))
    block_calls = [c for c in calls if c[0][1] == 8]
    assert len(block_calls) == W  # one verify call per rank (the reference runs S = 1 calls)
    for x, table, mask in block_calls:
        assert x[0] == table[0] == 4 and mask[1:] == (4, W, 8)  # [s_prior, requests, q heads, S]


def test_block_mode_falls_back_to_rows_above_eight_tokens(per_thread_groups, block_mode, monkeypatch):
    calls = []
    real = ergo_model.NF.attention_decode

    def spy(*a, **kw):
        calls.append(tuple(kw["X"].shape))
        return real(*a, **kw)

    monkeypatch.setattr(ergo_model.NF, "attention_decode", spy)
    results = _run_ranks(_case([30, 61], 9))
    assert any(c[:2] == (18, 1) for c in calls)  # 2 requests x 9 tokens as 18 one-token rows
    for ref_out, out, _, _ in results:
        torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("priors,S", [([30, 61, 100], 8), ([0, 5], 4)])
def test_block_verify_on_four_ranks_with_the_real_guard(per_thread_groups, monkeypatch, priors, S):
    """DCP 4, the smallest group the model runs block mode on without lowering the guard."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block")
    calls = []
    real = ergo_model.NF.attention_decode

    def spy(*a, **kw):
        calls.append(tuple(kw["X"].shape))
        return real(*a, **kw)

    monkeypatch.setattr(ergo_model.NF, "attention_decode", spy)
    case = _case(priors, S, world=4)
    results = _run_ranks(case)
    assert any(c[1] == S for c in calls)
    for ref_out, out, ref, blk in results:
        torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(blk.k_cache[1:], ref.k_cache[1:])


def test_block_mode_stays_rows_below_four_dcp_ranks(per_thread_groups, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block")
    calls = []
    real = ergo_model.NF.attention_decode

    def spy(*a, **kw):
        calls.append(tuple(kw["X"].shape))
        return real(*a, **kw)

    monkeypatch.setattr(ergo_model.NF, "attention_decode", spy)
    _run_ranks(_case([30, 61], 4))
    assert any(c[:2] == (8, 1) for c in calls) and not any(c[1] == 4 for c in calls)


def test_unknown_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "blocks")
    with pytest.raises(ValueError, match="VLLM_NEURON_ERGO_VERIFY_ATTN"):
        ergo_model.verify_attn_mode()


@pytest.mark.parametrize("priors,S", [([30, 61, 100], 8), ([45, 77, 3, 90], 4)])
def test_checker_rejects_a_mask_that_lets_a_query_see_later_tokens(per_thread_groups, block_mode, monkeypatch, priors, S):
    """Self-check: if the active section were a causal staircase (key i visible to every query j >= i) instead of the
    diagonal, each token would be counted twice (once from the cache, once as active) and the result must differ."""
    real = ergo_model.NF.gen_dcp_verify_mask

    def staircase(local_filled, owner, bs, q_head, s_active, s_prior, block_len, kv_heads=1):
        m = real(local_filled, owner, bs, q_head, s_active, s_prior, block_len, kv_heads)
        pos = _build_block_kv_iota(s_prior, block_len, m.device, torch.float32).view(s_prior, 1, 1, 1)
        tail = s_prior - s_active
        key = (pos - tail).clamp(min=0)
        q = torch.arange(s_active, device=m.device).view(1, 1, 1, s_active)
        stair = (pos >= tail) & (key <= q) & (owner.view(1, bs, 1, s_active) > 0)
        return torch.where(pos >= tail, stair, m.bool()).to(torch.uint8)

    monkeypatch.setattr(ergo_model.NF, "gen_dcp_verify_mask", staircase)
    results = _run_ranks(_case(priors, S))
    worst = max((out.float() - ref.float()).abs().max().item() for ref, out, _, _ in results)
    assert worst > 5e-2, f"the tolerance would accept a wrong mask (max diff {worst})"


# ---- the mask function against a brute-force loop -------------------------------------------------------------


def _brute(local_filled, owner, bs, q_head, S, s_prior, block_len):
    """Per (slot position, request, query): prior slot below the threshold, or the query's own active slot."""
    out = np.zeros((s_prior, bs, q_head, S), np.uint8)
    for b in range(bs):
        for j in range(S):
            for p in range(s_prior - S):  # sequential slot position
                out[p, b, :, j] = p < local_filled[b][j]
            out[s_prior - S + j, b, :, j] = int(owner[b][j] > 0)
    return out


@pytest.mark.parametrize("S", [1, 2, 4, 8])
@pytest.mark.parametrize("s_prior", [128, 256, 1024])
def test_verify_mask_matches_brute_force(S, s_prior):
    bs, q_head = 3, 2
    rng = np.random.default_rng(S + s_prior)
    lf = rng.integers(0, s_prior - S, size=(bs, S)).astype(np.float32)
    lf[0] = 0  # a rank without a prior token
    owner = rng.integers(0, 2, size=(bs, S)).astype(np.float32)
    mask = gen_dcp_verify_mask(torch.tensor(lf), torch.tensor(owner), bs, q_head, S, s_prior, BLOCK).numpy()
    expect = _brute(lf, owner, bs, q_head, S, s_prior, BLOCK)
    # gen_dcp_verify_mask is in the kernel's block layout: linear index i holds sequential position iota[i]
    # (the kernel's rule may resize the block length: the iota uses the resized one)
    block_len = _resize_block_len(BLOCK, bs, q_head, S, s_prior)
    iota = _build_block_kv_iota(s_prior, block_len, torch.device("cpu"), torch.float32).view(-1).long().numpy()
    assert np.array_equal(mask[np.argsort(iota)], expect)


def test_verify_mask_with_one_query_is_the_row_mask():
    """S = 1 is a row: the same mask gen_attention_decode_mask builds for a DCP row."""
    from vllm_neuron.functional.attention.attention_decode_mask import gen_attention_decode_mask

    bs, q_head, s_prior = 4, 2, 256
    lf = torch.tensor([[0.0], [31.0], [64.0], [100.0]])
    owner = torch.tensor([[1.0], [0.0], [1.0], [1.0]])
    row = gen_attention_decode_mask(
        pos_ids=torch.zeros(1, bs),
        bs=bs,
        q_head=q_head,
        s_active=1,
        s_prior=s_prior,
        block_len=BLOCK,
        local_filled_slots=lf.view(bs),
        dcp_active_mask=owner.view(bs),
    )
    mine = gen_dcp_verify_mask(lf, owner, bs, q_head, 1, s_prior, BLOCK)
    assert torch.equal(row.to(torch.uint8), mine)

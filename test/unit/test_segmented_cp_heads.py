# SPDX-License-Identifier: Apache-2.0
"""KV-parallel segmented prefill kernel with several q heads per kernel call.

The kernel hands the heads of one LNC core (Nh_local * DCP / LNC) to the inner
segmented kernel as batch rows, and the inner kernel reads block-table row h for
head h. segmented_attention_cp passes a single-sequence table, so the wrapper
must repeat the row once per head (_cp_kernel_block_tables).

These tests run the real wrapper (_nki_segmented_attention_cp_impl) and feed the
arguments it builds to the real nkilib kernel under nki.multi_rank_simulate; the
result is compared with a dense float32 reference. Heads per call 1, 2 and 4 (the
device value: TP 64, DCP 8, LNC 2, one q head per rank), prior 0 and > 0,
chunk 512.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

ml_dtypes = pytest.importorskip("ml_dtypes")
nki = pytest.importorskip("nki")
A = pytest.importorskip("vllm_neuron.functional.attention.attention_segmented_cte")

LNC = 2
S, D, BS, NBLK = 512, 128, 32, 16
BF16 = ml_dtypes.bfloat16


class _Group:
    def __init__(self, world):
        self.ranks = tuple(range(world))
        self.world_size = world


class _Rec:
    """Stands in for wrap_nki(kernel): records the kwargs of kernel[lnc](**kw)."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, lnc):
        def call(**kw):
            self.calls.append((lnc, kw))

        return call


def _np(x):
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.bfloat16:
            return x.float().numpy().astype(BF16)
        return x.numpy()
    return x


def _make_ranks(world, nh, prior_local, seed=0):
    rng = np.random.default_rng(seed)
    ranks = []
    for _ in range(world):
        ranks.append(
            dict(
                k=rng.standard_normal((NBLK + 1, 1, BS, D)).astype(BF16),
                v=rng.standard_normal((NBLK + 1, 1, BS, D)).astype(BF16),
                table=(rng.permutation(NBLK) + 1).astype(np.int32).reshape(1, NBLK),
                q=rng.standard_normal((nh, S, D)).astype(BF16),
            )
        )
    return ranks


def _kernel_outputs(monkeypatch, ranks, world, nh, prior_local):
    """Run the real wrapper once per rank to collect the kernel arguments, then
    simulate the kernel on all ranks together."""
    rec = _Rec()
    monkeypatch.setattr(A, "_wrapped_attention_kv_parallel_segmented_cte", rec)
    monkeypatch.setattr(A, "get_logical_nc_config", lambda: LNC)
    scale = D**-0.5
    for r, R in enumerate(ranks):
        A._nki_segmented_attention_cp_impl(
            q=torch.from_numpy(R["q"].astype(np.float32)).to(torch.bfloat16),
            k_cache=torch.from_numpy(R["k"].astype(np.float32)).to(torch.bfloat16),
            v_cache=torch.from_numpy(R["v"].astype(np.float32)).to(torch.bfloat16),
            block_tables=torch.from_numpy(R["table"]),
            prior_tokens=torch.tensor([[prior_local]], dtype=torch.int32),
            block_size=BS,
            cp_rank=torch.full((1, 1), r, dtype=torch.int32),
            cp_world_size=world,
            cp_kv_cache_interleave_size=BS,
            cp_group=_Group(world),
            scale=scale,
            tp_q=True,
            tp_out=True,
        )
    assert len(rec.calls) == world
    heads_per_nc = nh * world // LNC
    inputs = []
    for lnc, kw in rec.calls:
        assert lnc == LNC
        assert kw["block_tables"].shape == (heads_per_nc if heads_per_nc > 1 else 1, NBLK)
        inputs.append(((), {k: _np(v) for k, v in kw.items()}))
    out = nki.multi_rank_simulate(
        A._attention_kv_parallel_segmented_cte_wrapper,
        world_size=world,
        per_rank_inputs=inputs,
    )
    return [np.asarray(o, np.float32) for o in out], scale


def _reference(ranks, world, nh, prior_local, scale):
    """Dense causal attention over all ranks' KV, float32. Returns [world][nh, D, S]."""
    prior_global = prior_local * world
    s_local = S // world
    filled = prior_local + s_local
    pos, ks, vs = [], [], []
    for r, R in enumerate(ranks):
        for s in range(filled):
            blk = R["table"][0, s // BS]
            ks.append(R["k"][blk, 0, s % BS].astype(np.float32))
            vs.append(R["v"][blk, 0, s % BS].astype(np.float32))
            pos.append((s // BS) * (world * BS) + r * BS + (s % BS))
    pos = np.array(pos)
    K, V = np.stack(ks), np.stack(vs)
    qpos = prior_global + np.arange(S)
    allowed = pos[None, :] <= qpos[:, None]
    outs = []
    for R in ranks:
        o = np.zeros((nh, D, S), np.float32)
        for j in range(nh):
            q = R["q"][j].astype(np.float32) * scale
            sc = np.where(allowed, q @ K.T, -np.inf)
            sc = sc - sc.max(axis=1, keepdims=True)
            w = np.exp(sc)
            w /= w.sum(axis=1, keepdims=True)
            o[j] = (w @ V).T
        outs.append(o)
    return outs


def test_block_tables_helper():
    bt = torch.arange(6, dtype=torch.int64).reshape(1, 6)
    assert torch.equal(A._cp_kernel_block_tables(bt, 1), bt.to(torch.int32))
    rep = A._cp_kernel_block_tables(bt, 4)
    assert rep.shape == (4, 6) and rep.dtype == torch.int32
    assert all(torch.equal(rep[i], bt[0].to(torch.int32)) for i in range(4))
    two = torch.arange(12, dtype=torch.int32).reshape(2, 6)
    assert torch.equal(A._cp_kernel_block_tables(two, 4), two)


# (world, q heads per rank) -> heads per kernel call = world * nh / LNC
CASES = [(2, 1, 1), (4, 1, 2), (2, 2, 2), (8, 1, 4)]


@pytest.mark.parametrize("prior_local", [0, 64], ids=["prior0", "prior64"])
@pytest.mark.parametrize("world,nh,heads", CASES, ids=[f"heads{c[2]}_dcp{c[0]}" for c in CASES])
def test_kernel_matches_reference(monkeypatch, world, nh, heads, prior_local):
    assert world * nh // LNC == heads
    ranks = _make_ranks(world, nh, prior_local)
    out, scale = _kernel_outputs(monkeypatch, ranks, world, nh, prior_local)
    ref = _reference(ranks, world, nh, prior_local, scale)
    for r in range(world):
        assert out[r].shape == ref[r].shape, (out[r].shape, ref[r].shape)
        assert not np.isnan(out[r]).any(), f"rank {r}: NaN"
        np.testing.assert_allclose(out[r], ref[r], atol=0.05, rtol=0.05, err_msg=f"rank {r}")


def test_unrepeated_table_is_wrong(monkeypatch):
    """The gate can fail: with the old one-row table the kernel disagrees with the reference."""
    monkeypatch.setattr(
        A, "_cp_kernel_block_tables", lambda bt, heads: bt.to(torch.int32)
    )
    world, nh, prior_local = 4, 1, 64
    ranks = _make_ranks(world, nh, prior_local)
    rec = _Rec()
    monkeypatch.setattr(A, "_wrapped_attention_kv_parallel_segmented_cte", rec)
    monkeypatch.setattr(A, "get_logical_nc_config", lambda: LNC)
    inputs = []
    for r, R in enumerate(ranks):
        A._nki_segmented_attention_cp_impl(
            q=torch.from_numpy(R["q"].astype(np.float32)).to(torch.bfloat16),
            k_cache=torch.from_numpy(R["k"].astype(np.float32)).to(torch.bfloat16),
            v_cache=torch.from_numpy(R["v"].astype(np.float32)).to(torch.bfloat16),
            block_tables=torch.from_numpy(R["table"]),
            prior_tokens=torch.tensor([[prior_local]], dtype=torch.int32),
            block_size=BS,
            cp_rank=torch.full((1, 1), r, dtype=torch.int32),
            cp_world_size=world,
            cp_kv_cache_interleave_size=BS,
            cp_group=_Group(world),
            scale=D**-0.5,
            tp_q=True,
            tp_out=True,
        )
        inputs.append(((), {k: _np(v) for k, v in rec.calls[-1][1].items()}))
    out = nki.multi_rank_simulate(
        A._attention_kv_parallel_segmented_cte_wrapper, world_size=world, per_rank_inputs=inputs
    )
    ref = _reference(ranks, world, nh, prior_local, D**-0.5)
    bad = any(
        not np.allclose(np.asarray(out[r], np.float32), ref[r], atol=0.05, rtol=0.05)
        for r in range(world)
    )
    assert bad

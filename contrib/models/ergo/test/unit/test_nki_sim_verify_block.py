# SPDX-License-Identifier: Apache-2.0
"""NKI CPU simulator, several ranks: nkilib's attention_block_tkg with context parallelism, a verify block as rows and as S tokens.

K01 replaces B x S one-token rows by B requests of S query tokens on the DCP global layers. This runs the REAL kernel
(``nki.multi_rank_simulate``, in-kernel CP collectives included) on W ranks that hold block-interleaved shards of
each request's KV, once per layout, and checks both against an exact numpy reference of causal attention over the
whole context:

* rows:  X [B*S, 1, H], block table repeated per row, per-row prior mask (gen_dcp_verify_mask with S = 1);
* block: X [B, S, H],  block table per request,        per-query prior mask (gen_dcp_verify_mask with S tokens).

Both read the earlier tokens of the block from the cache (already written), and take the query's own token from the kernel's
active section (owner gated), as ``ErgoAttention.forward_decode`` does. Head dim 128, one query head per rank, one KV head,
block 32. QK-norm and RoPE are off (the global layers have no RoPE; the norm is checked in the torch-level test).

The simulator shows layout, index and merge errors on the real kernel code. It does not show device compilation (see
test_nki_birsim_verify_block.py), device numerics or time. Collectives here are simulated in-process: how many the
kernel issues per call is counted from the kernel source in test_dcp_block_verify_limit.py.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
torch = pytest.importorskip("torch")

import nki.collectives as ncc  # noqa: E402  (the kernel's collectives)
from nkilib.core.utils.common_types import QuantizationType  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg_sharding import CPCollectiveMode  # noqa: E402

from vllm_neuron.functional.attention.attention_decode_mask import (  # noqa: E402
    gen_dcp_verify_mask,
    maybe_transpose_mask_for_qk_swap,
)

BF16 = ml_dtypes.bfloat16
D, H, BLOCK, TABLE = 128, 256, 32, 4  # TABLE blocks x BLOCK = 128 local slots per request
ATOL = 0.06


def _owner_slot(p, W):
    """Rank and local slot of global position p (blocks dealt round robin over the ranks)."""
    blk = p // BLOCK
    return blk % W, (blk // W) * BLOCK + p % BLOCK


class _Case:
    def __init__(self, W, priors, S, seed=0):
        self.W, self.priors, self.S = W, priors, S
        B = len(priors)
        rng = np.random.default_rng(seed + 17 * S + sum(priors))
        self.x = (rng.standard_normal((B, S, H)) * 0.5).astype(BF16)
        self.wq = [(rng.standard_normal((H, D)) / H**0.5).astype(BF16) for _ in range(W)]  # one head per rank
        self.wk = (rng.standard_normal((H, D)) / H**0.5).astype(BF16)
        self.wv = (rng.standard_normal((H, D)) / H**0.5).astype(BF16)
        self.wo = [(rng.standard_normal((D, H)) / D**0.5).astype(BF16) for _ in range(W)]
        # keys / values of every token of every request, in global order: prior tokens first, then the block
        self.k = [(rng.standard_normal((n + S, D))).astype(BF16) for n in priors]
        self.v = [(rng.standard_normal((n + S, D))).astype(BF16) for n in priors]
        # the block's own K/V are the projection of X (what _write_block_kv writes): overwrite those tokens
        xk = (self.x.astype(np.float32) @ self.wk.astype(np.float32)).astype(BF16)
        xv = (self.x.astype(np.float32) @ self.wv.astype(np.float32)).astype(BF16)
        for b, n in enumerate(priors):
            self.k[b][n:] = xk[b]
            self.v[b][n:] = xv[b]
        nb = 1 + B * TABLE
        self.table = np.stack([np.arange(1 + b * TABLE, 1 + (b + 1) * TABLE) for b in range(B)]).astype(np.int32)
        self.kc = [np.zeros((nb, BLOCK, D), BF16) for _ in range(W)]
        self.vc = [np.zeros((nb, BLOCK, D), BF16) for _ in range(W)]
        for b, n in enumerate(priors):
            for p in range(n + S):  # the block's tokens are in the cache before the read
                r, slot = _owner_slot(p, W)
                blk = self.table[b, slot // BLOCK]
                self.kc[r][blk, slot % BLOCK] = self.k[b][p]
                self.vc[r][blk, slot % BLOCK] = self.v[b][p]

    def reference(self):
        """[W, B*S, H]: rank r's partial output (its head, through its slice of the output projection)."""
        W, S, B = self.W, self.S, len(self.priors)
        out = np.zeros((W, B * S, H), np.float32)
        for r in range(W):
            for b, n in enumerate(self.priors):
                keys = self.k[b].astype(np.float32)
                vals = self.v[b].astype(np.float32)
                for j in range(S):
                    q = self.x[b, j].astype(np.float32) @ self.wq[r].astype(np.float32)
                    sc = keys[: n + j + 1] @ q * D**-0.5
                    p = np.exp(sc - sc.max())
                    p /= p.sum()
                    out[r, b * S + j] = (p @ vals[: n + j + 1]) @ self.wo[r].astype(np.float32)
        return out

    def masks(self, layout):
        W, S, B = self.W, self.S, len(self.priors)
        n = np.array(self.priors, np.float32)
        pos = n[:, None] + np.arange(S, dtype=np.float32)[None, :]  # [B, S]
        vblock = BLOCK * W
        full = np.floor(pos / vblock)
        rem = pos - full * vblock
        out = []
        for r in range(W):
            lf = full * BLOCK + np.clip(rem - r * BLOCK, 0, BLOCK)
            owner = (np.floor(rem / BLOCK) % W == r).astype(np.float32)
            if layout == "rows":
                m = gen_dcp_verify_mask(
                    torch.tensor(lf.reshape(B * S, 1)), torch.tensor(owner.reshape(B * S, 1)),
                    B * S, W, 1, TABLE * BLOCK, BLOCK,
                )
            else:
                m = gen_dcp_verify_mask(
                    torch.tensor(lf), torch.tensor(owner), B, W, S, TABLE * BLOCK, BLOCK
                )
            m = maybe_transpose_mask_for_qk_swap(m, d_head=D)
            out.append(m.numpy())
        return out

    def run(self, layout):
        W, S, B = self.W, self.S, len(self.priors)
        inputs, masks = [], self.masks(layout)
        rows = layout == "rows"
        for r in range(W):
            x = self.x.reshape(B * S, 1, H) if rows else self.x
            table = np.repeat(self.table, S, axis=0) if rows else self.table
            kw = dict(
                X=x, X_hidden_dim_actual=H, rmsnorm_X_enabled=False, rmsnorm_X_eps=None, rmsnorm_X_gamma=None,
                W_qkv=np.concatenate([self.wq[r], self.wk, self.wv], axis=1), bias_qkv=None,
                quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None,
                input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=False, rmsnorm_QK_pre_rope_eps=1e-6,
                rmsnorm_QK_pre_rope_W_Q=None, rmsnorm_QK_pre_rope_W_K=None, cos=None, sin=None,
                rope_contiguous_layout=True, rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=1e-6,
                rmsnorm_QK_post_rope_W_Q=None, rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False,
                active_blocks_table=table, K_cache=self.kc[r], V_cache=self.vc[r], attention_mask=masks[r],
                sink=np.full((W, 1), -1e4, BF16), update_cache=False, kv_cache_update_idx=None,
                W_out=self.wo[r], bias_out=None, quantization_type_out=QuantizationType.NONE,
                weight_dequant_scale_out=None, input_dequant_scale_out=None, transposed_out=False, out_in_sb=False,
                softmax_scale=D**-0.5, CP=W, CP_replica_group=ncc.ReplicaGroup([list(range(W))]) if W > 1 else None,
                CP_collective_mode=getattr(self, "mode", CPCollectiveMode.ALL_TO_ALL),
            )
            inputs.append(((), kw))
        outs = nki.multi_rank_simulate(attention_block_tkg, world_size=W, per_rank_inputs=inputs)
        return np.stack([np.asarray(o[0] if isinstance(o, (tuple, list)) else o, np.float32).reshape(B * S, H) for o in outs])


CASES = [
    # (DCP ranks, prior tokens per request, S = K + 1); the stride is ranks x 32 tokens
    (4, [30, 61], 4),  # K = 3, blocks cross a rank boundary
    (4, [0, 5], 4),  # a prior of 0 and ranks without a prior token
    (4, [45, 77, 120], 8),  # K = 7, not multiples of the stride (128)
    (4, [128, 100], 8),  # one prior exactly on the stride
    (4, [127, 129, 255], 4),  # one token either side of the stride
    (8, [30, 200], 8),  # the served group size (DCP 8)
    (8, [250, 256, 100], 4),  # prior just below, on, and inside the 256-token stride
    (16, [30, 300], 8),  # DCP 16: one local block per rank in 512 tokens
    (16, [511, 0], 4),  # a block that starts on the last token of the stride; ranks that hold nothing yet
]


@pytest.mark.parametrize("layout", ["rows", "block"])
@pytest.mark.parametrize("W,priors,S", CASES)
def test_kernel_matches_reference(W, priors, S, layout):
    case = _Case(W, priors, S)
    out = case.run(layout)
    ref = case.reference()
    assert not np.isnan(out).any()
    err = np.abs(out - ref).max()
    assert err < ATOL, f"{layout}: max |kernel - reference| {err:.4f}"


@pytest.mark.parametrize("W,priors,S", CASES[:3])
def test_block_equals_rows(W, priors, S):
    case = _Case(W, priors, S)
    assert np.abs(case.run("block") - case.run("rows")).max() < ATOL


def test_checker_rejects_a_wrong_reference():
    """Self-check: a reference that lets a query read one more token than it should is rejected."""
    case = _Case(4, [0, 5], 4)
    out = case.run("block")
    # wrong reference: a query ignores the earlier tokens of its own block (reads the prior and itself only)
    wrong = np.zeros_like(out)
    S = case.S
    for r in range(case.W):
        for b, n in enumerate(case.priors):
            for j in range(S):
                idx = list(range(n)) + [n + j]
                q = case.x[b, j].astype(np.float32) @ case.wq[r].astype(np.float32)
                sc = case.k[b].astype(np.float32)[idx] @ q * D**-0.5
                p = np.exp(sc - sc.max())
                p /= p.sum()
                wrong[r, b * S + j] = (p @ case.v[b].astype(np.float32)[idx]) @ case.wo[r].astype(np.float32)
    assert np.abs(out - wrong).max() > 3 * ATOL


@pytest.fixture(autouse=True)
def _simulator_runs_at_lnc_1(monkeypatch):
    """The simulator launches the kernel without a grid (LNC 1). The mask layout (block length, QK swap) depends on
    the LNC degree, so the masks built here must use the same degree the kernel sees (the server uses 2 for both)."""
    import vllm_neuron.functional.attention.attention_decode_mask as M

    monkeypatch.setattr(M, "get_logical_nc_config", lambda: 1)


@pytest.mark.xfail(
    strict=True,
    reason="nkilib 2.34 attention_block_tkg, CP with CPCollectiveMode.REDUCE_SCATTER and S_tkg > 1: the combined output is "
    "wrong (max error 0.8 against outputs of 0.5; S_tkg = 1 and the ALL_TO_ALL mode are right). attention_decode "
    "resolves to REDUCE_SCATTER below 4 DCP ranks, so ErgoAttention keeps rows there.",
)
@pytest.mark.parametrize("S", [2, 4])
def test_reduce_scatter_combine_with_several_query_tokens(S):
    case = _Case(2, [30, 61], S)
    case.mode = CPCollectiveMode.REDUCE_SCATTER
    assert np.abs(case.run("block") - case.reference()).max() < ATOL

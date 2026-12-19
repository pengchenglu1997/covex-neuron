# SPDX-License-Identifier: Apache-2.0
"""NKI CPU simulator, several ranks: the flat decode call of the global layers (VLLM_NEURON_ERGO_DECODE_FLAT).

Today a decode graph is built per context bucket: the block table is as wide as the bucket and a pre-built mask, one
value per slot of that width, hides the slots a row does not have. The flat call keeps ONE table width and replaces both
by the kernel's own machinery: each row's filled-slot count (``pos_ids``) makes the prior mask on the chip, and the flash
loop runs only the tiles that the longest row fills (a tile is 8,192 slots on each of the 2 cores) (``max_context_len``).

This runs the REAL kernel (``nki.multi_rank_simulate``, in-kernel CP collectives included) on W ranks that hold
block-interleaved shards of each request's KV, with a table of 32,768 local slots (the kernel gives each of 2 cores 16,384 of them, two flash tiles each), and checks
* the flat call against an exact numpy reference of attention over the whole context,
* the flat call against the old call (full mask, every tile) on the same inputs,
for rows of very different lengths in one batch, a row at a tile-round edge, a padded row (null block, prior 0) and a
prior of 0. The last test plants the fault the bound could cause (a loop bound below what a row fills) and shows the
checks reject it.

What this shows: layout, index, mask and merge errors on the real kernel code, and that the loop bound drops tiles
without changing the answer. It does not show device compilation, device numerics, the two-core split of the tiles
(the simulator runs one core), or time.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
torch = pytest.importorskip("torch")

import nki.collectives as ncc  # noqa: E402
from nkilib.core.utils.common_types import QuantizationType  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg_sharding import CPCollectiveMode  # noqa: E402

from vllm_neuron.functional.attention.attention_decode_mask import (  # noqa: E402
    gen_dcp_verify_mask,
    maybe_transpose_mask_for_qk_swap,
)

BF16 = ml_dtypes.bfloat16
F8 = ml_dtypes.float8_e4m3  # the kernel's FP8 cache type
D, H, BLOCK, W = 128, 256, 32, 4
TABLE = 1024  # blocks per request: 1024 x 32 = 32,768 local slots; the kernel gives each of 2 cores 16,384 = two 8,192-slot flash tiles
TILE = 16384  # local slots one round of flash tiles covers (a tile of 8,192 on each of the 2 cores)
ATOL = 0.06


def _local_state(priors):
    """Per rank: filled slots and owner gate of each row (the model's _dcp_row_state), numpy."""
    n = np.array(priors, np.float32)
    vblock = BLOCK * W
    full = np.floor(n / vblock)
    rem = n - full * vblock
    out = []
    for r in range(W):
        lf = full * BLOCK + np.clip(rem - r * BLOCK, 0, BLOCK)
        owner = (np.floor(rem / BLOCK) % W == r).astype(np.float32)
        out.append((lf[:, None].astype(np.float32), owner[:, None]))
    return out


def _bound(priors):
    """The model's loop bound: slots the longest row fills if its block ended on this rank (same on every rank)."""
    vblock = BLOCK * W
    return int(max(-(-n // vblock) * BLOCK for n in priors))


class _Case:
    def __init__(self, priors, padded_last=False, seed=0, kv="bf16", share=False):
        """kv: "bf16", "fp8" (K and V as FP8, scale 1) or "fp8_packed" (K two tokens to a lane pair, as served).
        share: every row reads the same keys and values through the same table (rows differ in length and query),
        so many rows need the memory of one."""
        self.priors, self.padded_last, self.kv = priors, padded_last, kv
        B = len(priors)
        rng = np.random.default_rng(seed + sum(priors))
        self.x = (rng.standard_normal((B, 1, H)) * 0.5).astype(BF16)
        self.wq = [(rng.standard_normal((H, D)) / H**0.5).astype(BF16) for _ in range(W)]
        self.wk = (rng.standard_normal((H, D)) / H**0.5).astype(BF16)
        self.wv = (rng.standard_normal((H, D)) / H**0.5).astype(BF16)
        self.wo = [(rng.standard_normal((D, H)) / D**0.5).astype(BF16) for _ in range(W)]
        if share:
            k_all = rng.standard_normal((max(priors), D)).astype(BF16)
            v_all = rng.standard_normal((max(priors), D)).astype(BF16)
            self.k, self.v = [k_all[:n] for n in priors], [v_all[:n] for n in priors]
        else:
            self.k = [rng.standard_normal((n, D)).astype(BF16) for n in priors]
            self.v = [rng.standard_normal((n, D)).astype(BF16) for n in priors]
        # Tokens past the first round of flash tiles carry values with a mean of 3, so a loop that drops that round moves the
        # output by about the share of keys it drops (with zero-mean random values it would barely move at all).
        self.v = [(a.astype(np.float32) + 3.0 * (np.arange(len(a)) >= TILE * W)[:, None]).astype(BF16) for a in self.v]
        cdt = BF16 if kv == "bf16" else F8
        if kv != "bf16":  # the cache holds the rounded values; the reference reads the same ones
            self.k = [a.astype(np.float32).astype(F8) for a in self.k]
            self.v = [a.astype(np.float32).astype(F8) for a in self.v]
        nb = 1 + (1 if share else B) * TABLE
        self.table = np.stack(
            [np.arange(1 + (0 if share else b) * TABLE, 1 + ((0 if share else b) + 1) * TABLE) for b in range(B)]
        ).astype(np.int32)
        if padded_last:
            self.table[-1] = 0  # a padded row: the null block everywhere
        self.kc = [np.zeros((nb, BLOCK, D), cdt) for _ in range(W)]
        self.vc = [np.zeros((nb, BLOCK, D), cdt) for _ in range(W)]
        for b, n in enumerate(priors):
            if n == 0 or (padded_last and b == B - 1) or (share and n < max(priors)):
                continue
            p = np.arange(n)
            blk = p // BLOCK
            rank, slot = blk % W, (blk // W) * BLOCK + p % BLOCK
            for r in range(W):
                sel = rank == r
                tb = self.table[b, slot[sel] // BLOCK]
                self.kc[r][tb, slot[sel] % BLOCK] = self.k[b][sel]
                self.vc[r][tb, slot[sel] % BLOCK] = self.v[b][sel]
        if kv == "fp8_packed":  # [nb, BLOCK, D] -> [nb, BLOCK // 2, D, 2]: lane l of pair j is token 2j + l
            self.kc = [c.reshape(nb, BLOCK // 2, 2, D).transpose(0, 1, 3, 2).copy() for c in self.kc]

    def reference(self):
        """[W, B, H]: rank r's output (head r over the whole context plus the new token, through its slice of W_out)."""
        B = len(self.priors)
        out = np.zeros((W, B, H), np.float32)
        for b, n in enumerate(self.priors):
            xk = self.x[b, 0].astype(np.float32) @ self.wk.astype(np.float32)
            xv = self.x[b, 0].astype(np.float32) @ self.wv.astype(np.float32)
            keys = np.concatenate([self.k[b].astype(np.float32), xk[None]])
            vals = np.concatenate([self.v[b].astype(np.float32), xv[None]])
            for r in range(W):
                q = self.x[b, 0].astype(np.float32) @ self.wq[r].astype(np.float32)
                sc = keys @ q * D**-0.5
                p = np.exp(sc - sc.max())
                p /= p.sum()
                out[r, b] = (p @ vals) @ self.wo[r].astype(np.float32)
        return out

    def run(self, mode, bound=None):
        """mode "old": full pre-built mask, every tile. mode "flat": mask on the chip from pos_ids, loop bound."""
        B = len(self.priors)
        state = _local_state(self.priors)
        inputs = []
        for r in range(W):
            lf, owner = state[r]
            kw = dict(
                X=self.x, X_hidden_dim_actual=H, rmsnorm_X_enabled=False, rmsnorm_X_eps=None, rmsnorm_X_gamma=None,
                W_qkv=np.concatenate([self.wq[r], self.wk, self.wv], axis=1), bias_qkv=None,
                quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None,
                input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=False, rmsnorm_QK_pre_rope_eps=1e-6,
                rmsnorm_QK_pre_rope_W_Q=None, rmsnorm_QK_pre_rope_W_K=None, cos=None, sin=None,
                rope_contiguous_layout=True, rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=1e-6,
                rmsnorm_QK_post_rope_W_Q=None, rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False,
                active_blocks_table=self.table, K_cache=self.kc[r], V_cache=self.vc[r],
                sink=np.full((W, 1), -1e4, BF16), update_cache=False, kv_cache_update_idx=None,
                W_out=self.wo[r], bias_out=None, quantization_type_out=QuantizationType.NONE,
                weight_dequant_scale_out=None, input_dequant_scale_out=None, transposed_out=False, out_in_sb=False,
                softmax_scale=D**-0.5, CP=W, CP_replica_group=ncc.ReplicaGroup([list(range(W))]),
                CP_collective_mode=CPCollectiveMode.ALL_TO_ALL,
            )
            if self.kv != "bf16":
                kw.update(k_scale=np.ones((1, 1), np.float32), v_scale=np.ones((1, 1), np.float32),
                          fp8_packed=self.kv == "fp8_packed")
            if mode == "old":
                m = gen_dcp_verify_mask(
                    torch.tensor(lf), torch.tensor(owner), B, W, 1, TABLE * BLOCK, BLOCK
                )
                kw["attention_mask"] = maybe_transpose_mask_for_qk_swap(
                    m, d_head=D, is_fp8_kv=self.kv != "bf16", fp8_packed=self.kv == "fp8_packed"
                ).numpy()
            else:
                # active-only overlay [1, B, heads, 1]: the new token counts on its owner rank only
                kw["attention_mask"] = np.broadcast_to(owner.reshape(1, B, 1, 1), (1, B, W, 1)).astype(np.float32).copy()
                kw["pos_ids"] = lf
                if bound is not None:
                    kw["max_context_len"] = np.array([bound], np.int32)
            inputs.append(((), kw))
        outs = nki.multi_rank_simulate(attention_block_tkg, world_size=W, per_rank_inputs=inputs)
        return np.stack([np.asarray(o[0] if isinstance(o, (tuple, list)) else o, np.float32).reshape(B, H) for o in outs])


CASES = [
    # (prior tokens per row, padded last row); a rank holds a quarter of them, a flash tile is 8,192 local slots
    ([5, 100, 2000], False),  # all rows inside the first tile
    ([65500, 65536, 65600], False),  # just below, at and above the first tile edge (16,384 local slots = 65,536 tokens at 4 ranks)
    ([65536, 100], False),  # the longest row ends exactly on the tile edge: one round of tiles
    ([120000, 3], False),  # a long and a tiny row in one batch: both rounds
    ([0, 7], False),  # a prior of 0 (ranks that hold nothing yet)
    ([90000, 20000, 0], True),  # a padded row (null table, prior 0) next to real ones
]
IDS = ["short", "edge_below_at_above", "edge_exact", "long_and_tiny", "prior0", "padded"]


@pytest.mark.parametrize("priors,padded", CASES, ids=IDS)
def test_flat_call_matches_reference_and_old_call(priors, padded):
    _check(priors, padded, "bf16", ATOL)


# FP8 KV: the cache holds rounded values, so the reference (which reads the same values) differs from the kernel only by
# the kernel's own FP8 handling of the probabilities, as it does in the old call; the bound on the flat call against the
# old call stays the same as for BF16.
FP8_ATOL = 0.12


@pytest.mark.parametrize("kv", ["fp8", "fp8_packed"])
@pytest.mark.parametrize("priors,padded", [CASES[1], CASES[3], CASES[5]], ids=[IDS[1], IDS[3], IDS[5]])
def test_flat_call_fp8_matches_reference_and_old_call(priors, padded, kv):
    _check(priors, padded, kv, FP8_ATOL)


def _check(priors, padded, kv, atol):
    case = _Case(priors, padded, kv=kv)
    ref = case.reference()
    flat = case.run("flat", _bound(priors))
    assert not np.isnan(flat).any()
    real = [b for b in range(len(priors)) if not (padded and b == len(priors) - 1)]
    err = np.abs(flat[:, real] - ref[:, real]).max()
    assert err < atol, f"flat call vs exact reference: max error {err:.4f}"
    old = case.run("old")
    err = np.abs(flat[:, real] - old[:, real]).max()
    assert err < atol, f"flat call vs old call: max error {err:.4f}"


def test_a_loop_bound_below_the_longest_row_is_caught():
    """Self-check: with the bound of the short row only (one round of tiles), the long row loses its second round and both
    checks above reject the result. Without this the bound could silently cut keys."""
    priors = [120000, 3]
    assert _bound(priors) > TILE > _bound([3])
    case = _Case(priors)
    cut = case.run("flat", _bound([3]))
    ref = case.reference()
    assert np.abs(cut[:, 0] - ref[:, 0]).max() > 3 * ATOL


def test_bound_formula_never_falls_below_a_rank_fill():
    """The model's bound is the same on every rank and at least the slots any rank has filled."""
    for priors in ([0], [1], [127], [128], [129], [65535], [65536], [65537], [120000], [5, 60000]):
        bound = _bound(priors)
        for lf, _ in _local_state(priors):
            assert bound >= lf.max()
        assert bound - max(_local_state(priors)[r][0].max() for r in range(W)) < BLOCK


# The served group size, 8 ranks: a call of B rows holds B x 8 query rows (the heads of the group are gathered). Rows share one
# set of keys and values (memory of one request), and differ in length and query. Minutes of CPU: opt in with ERGO_RUN_SLOW=1.
EIGHT_RANK_PRIORS = [5, 9000, 262144, 70000, 100, 250000, 66000, 0, 64000, 131072, 4000, 20000, 180000, 2, 130, 111111]


@pytest.mark.slow
def test_bound_with_eight_rows_at_the_served_group_size(monkeypatch):
    import sys

    monkeypatch.setattr(sys.modules[__name__], "W", 8)
    priors = EIGHT_RANK_PRIORS[:8]
    case = _Case(priors, share=True)
    out = case.run("flat", _bound(priors))
    assert not np.isnan(out).any()
    assert np.abs(out - case.reference()).max() < ATOL


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="nkilib 2.34 attention_block_tkg, CP with the loop bound (max_context_len) and a call of 128 or more query rows "
    "(16 rows x 8 heads gathered at DCP 8): the output is NaN. 8 and 12 rows, and 16 rows without the bound, are right. "
    "ErgoAttention runs such a batch in calls of 8 rows (_BOUND_CALL_ROWS); when this xfail turns into a pass, drop that split.",
)
def test_bound_with_sixteen_rows_at_the_served_group_size(monkeypatch):
    import sys

    monkeypatch.setattr(sys.modules[__name__], "W", 8)
    case = _Case(EIGHT_RANK_PRIORS, share=True)
    out = case.run("flat", _bound(EIGHT_RANK_PRIORS))
    assert not np.isnan(out).any()
    assert np.abs(out - case.reference()).max() < ATOL


@pytest.fixture(autouse=True)
def _simulator_runs_at_lnc_1(monkeypatch):
    """The simulator launches the kernel without a grid (LNC 1); the mask layout depends on the LNC degree, so the
    old call's mask must use the same degree the kernel sees (the server uses 2 for both)."""
    import vllm_neuron.functional.attention.attention_decode_mask as M

    monkeypatch.setattr(M, "get_logical_nc_config", lambda: 1)

# SPDX-License-Identifier: Apache-2.0
"""Prefill tail buckets 512 and 1024 beside 2048: the three prefill kernels in the NKI CPU simulator.

Today the server compiles one prefill graph, ``num_batched_tokens_buckets = [2048]``. A tail bucket is a smaller graph
for the last chunk of a prompt. These tests run the kernels that such a graph would contain at T = 512 and 1024 (and
the prior context 0 and > 0 where it applies) against exact references:

* the sliding-window prefill kernel (3 of every 4 layers), served call: window 512, one Q head, ``kv_segment_size``
  2048 (the segment axis stays 2048 whatever the chunk bucket is), block 16 (FP8 server) and 32 (BF16 server);
* the KV-parallel kernel of the global layers through the real wrapper (``_nki_segmented_attention_cp_impl``), the call
  that ``test_segmented_cp_heads.py`` covers at chunk 512 only, here at 512 and 1024 with 1, 2 and 4 heads per call;
* the routed-expert prefill kernel (``ergo_moe_cte_kernel``), with routing like the served one (each token picks about
  8 of 256 experts, 4 experts per rank, so a chunk puts a few tens of tokens on each local expert), padding rows that
  route nowhere, and a dense case that spills over the 256-row block.

The prior context only enters through attention; the MoE kernel sees the T tokens of the chunk and nothing else.

What this shows: the numpy simulator runs the kernel's index arithmetic and tile logic, so a layout, mask or prior-count
error shows. What it does not show: compilation, SBUF allocation or device timing; those are in ``test_k10_birsim.py``
(opt-in). Tolerances: the attention kernels return BF16 with O(1) outputs, their error is 0.002 to 0.04 against a
float32 reference, ATOL is 0.1; the MoE kernel has outputs up to about 15 and a measured relative error of 0.006 to
0.008, the bound is 0.03 of the largest reference value.
"""

import importlib.util
import os
import pathlib

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
torch = pytest.importorskip("torch")

import vllm_neuron.functional.attention.attention_segmented_cte as A  # noqa: E402
from test_nki_sim_kernels import ATOL, D, _sliding_reference  # noqa: E402

BF16 = ml_dtypes.bfloat16
FP8 = ml_dtypes.float8_e4m3fn
SW = 512
TAILS = [512, 1024]


# --------------------------------------------------------------------------------------------------
# sliding-window prefill, served call
# --------------------------------------------------------------------------------------------------
def _run_sliding(seq, prior, block, seg):
    scale = D**-0.5
    rng = np.random.default_rng(seq * 7 + prior + 1)
    total = prior + seq
    q = rng.standard_normal((seq, D)).astype(BF16)
    k = rng.standard_normal((total, D)).astype(BF16)
    v = rng.standard_normal((total, D)).astype(BF16)
    used = -(-total // block)
    nblocks = used + 40
    lay = np.random.default_rng(block * 1000 + prior + seq)
    phys = lay.permutation(np.arange(1, nblocks))[:used].astype(np.int32)
    kc = (lay.standard_normal((nblocks, 1, block, D)) * 3).astype(BF16)  # unwritten slots hold junk
    vc = (lay.standard_normal((nblocks, 1, block, D)) * 3).astype(BF16)
    for j in range(used):
        lo, hi = j * block, min(total, (j + 1) * block)
        kc[phys[j], 0, : hi - lo] = k[lo:hi]
        vc[phys[j], 0, : hi - lo] = v[lo:hi]
    stale = lay.integers(1, nblocks, size=8).astype(np.int32)
    table = np.concatenate([phys, stale]).reshape(1, used + 8)
    q_scaled = (q.astype(np.float32) * scale).astype(BF16)
    kw = dict(
        q=q_scaled.reshape(1, seq, D), k_cache=kc, v_cache=vc, block_tables=table,
        prior_tokens=np.full((1, 1), prior, np.int32), block_size=block, prior_seg_size=seg, scale=1.0,
        tp_q=True, tp_out=True, sliding_window=SW, sink=None, num_q_heads=1, k_scale=None, v_scale=None,
        allow_vector_exp=True,
    )
    if A._SEGMENTED_KERNEL_HAS_FP8_PACKED:
        kw["fp8_packed"] = False
    out = nki.multi_rank_simulate(A._attention_segmented_cte_jit, world_size=1, per_rank_inputs=[((), kw)])[0]
    out = np.asarray(out, np.float32).reshape(D, seq).T
    return out, _sliding_reference(q_scaled, k, v, prior, SW)


@pytest.mark.parametrize("block", [16, 32])
@pytest.mark.parametrize("prior", [0, 512])
@pytest.mark.parametrize("seq", TAILS)
def test_sliding_tail_chunk_matches_reference(seq, prior, block):
    """Served call: segment axis 2048 (off the diagonal for a tail chunk)."""
    out, ref = _run_sliding(seq, prior, block, seg=2048)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < ATOL


@pytest.mark.parametrize("seq", TAILS)
def test_sliding_tail_chunk_segment_equal_to_chunk(seq):
    out, ref = _run_sliding(seq, 512, 32, seg=seq)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < ATOL


@pytest.mark.slow
@pytest.mark.parametrize("seq", TAILS)
def test_sliding_tail_chunk_long_prior(seq):
    out, ref = _run_sliding(seq, 2048, 32, seg=2048)
    assert np.abs(out - ref).max() < ATOL


def test_sliding_checker_rejects_wrong_window():
    """Self-check: a reference with window 4096 (a sliding layer read as global) is rejected."""
    out, ref = _run_sliding(512, 2048, 32, seg=2048)
    assert np.abs(out - ref).max() < ATOL
    seq, prior = 512, 2048
    r = np.random.default_rng(seq * 7 + prior + 1)  # the seed _run_sliding uses
    q = r.standard_normal((seq, D)).astype(BF16)
    k = r.standard_normal((prior + seq, D)).astype(BF16)
    v = r.standard_normal((prior + seq, D)).astype(BF16)
    q_scaled = (q.astype(np.float32) * D**-0.5).astype(BF16)
    wrong = _sliding_reference(q_scaled, k, v, prior, 4096)
    # random keys give diffuse attention, so a wrong window moves the output by about 0.27 (a correct kernel is within
    # 0.002 to 0.04 of its reference): well past ATOL, though less than the 3 x ATOL of the 2048-token check
    assert np.abs(out - wrong).max() > 2 * ATOL


# --------------------------------------------------------------------------------------------------
# KV-parallel kernel through the real wrapper (reuses the harness of test_segmented_cp_heads.py)
# --------------------------------------------------------------------------------------------------
_HEADS_FILE = pathlib.Path(__file__).resolve().parents[5] / "test" / "unit" / "test_segmented_cp_heads.py"


def _load_heads_harness():
    spec = importlib.util.spec_from_file_location("_cp_heads_harness", _HEADS_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (DCP group, q heads per rank, heads per kernel call): the served call is (8, 1, 4)
KVP_CASES = [(2, 1, 1), (4, 1, 2), (8, 1, 4)]


@pytest.mark.parametrize("prior_local", [0, 64], ids=["prior0", "prior64"])
@pytest.mark.parametrize("world,nh,heads", KVP_CASES, ids=[f"heads{c[2]}_dcp{c[0]}" for c in KVP_CASES])
@pytest.mark.parametrize("seq", TAILS)
def test_kvp_tail_chunk_matches_reference(monkeypatch, seq, world, nh, heads, prior_local):
    if not _HEADS_FILE.exists():
        pytest.skip(f"{_HEADS_FILE} not in this tree")
    H = _load_heads_harness()
    # the harness reads these module constants at call time; the table must cover the local prior, the chunk's own
    # blocks and one segment of look-ahead
    monkeypatch.setattr(H, "S", seq)
    monkeypatch.setattr(H, "NBLK", (prior_local + seq // world) // H.BS + seq // H.BS + 2)
    ranks = H._make_ranks(world, nh, prior_local)
    out, scale = H._kernel_outputs(monkeypatch, ranks, world, nh, prior_local)
    ref = H._reference(ranks, world, nh, prior_local, scale)
    for r in range(world):
        assert out[r].shape == ref[r].shape
        assert not np.isnan(out[r]).any(), f"rank {r}: NaN"
        np.testing.assert_allclose(out[r], ref[r], atol=0.05, rtol=0.05, err_msg=f"rank {r}")


# --------------------------------------------------------------------------------------------------
# routed-expert prefill kernel
# --------------------------------------------------------------------------------------------------
B = 256  # block size of the served call (moe._PREFILL_BLOCK)
EXPERTS_PER_TOKEN = 8  # the router's top_k; moe.py passes it to the mapping builder


def _moe_case(T, H, I, E, p, seed, pad_frac=0.0):
    """Inputs of one ``ergo_moe_cte_kernel`` call and the pieces the reference needs.

    ``p`` is the chance that a token picks a given local expert (served: 8 / 256 = 0.031). The last ``pad_frac`` of the
    rows are bucket padding and route nowhere. The block mapping follows ``_build_blockwise_mapping_torch``
    (tp_degree 1): tokens of an expert in ascending order, ``ceil(count / B)`` blocks per expert, N = a static bound."""
    import math

    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((T, H)) * 0.5).astype(BF16)
    mask = rng.random((T, E)) < p
    if pad_frac:
        mask[int(T * (1 - pad_frac)):] = False
    comb = (rng.uniform(0.5, 2.0, (T, E)).astype(np.float32) * mask).astype(BF16).astype(np.float32)
    up = rng.standard_normal((E, H, I)).astype(np.float32).astype(FP8)
    down = rng.standard_normal((E, I, H)).astype(np.float32).astype(FP8)
    up_scale = np.zeros((E, 2, I), np.float32)  # the kernel reads slot 1; Ergo has no gate
    up_scale[:, 1, :] = 2.0 ** -rng.integers(4, 7, (E, I))
    down_scale = (2.0 ** -rng.integers(3, 6, (E, 1, H))).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, (E, H)).astype(np.float32)
    total = T * min(EXPERTS_PER_TOKEN, E)
    n_blocks = min(math.ceil((total - (E - 1)) / B) + E - 1, total)
    counts = (comb != 0).sum(0)
    per_expert = -(-counts // B)
    cum = np.cumsum(per_expert)
    tok = -np.ones(n_blocks * B, np.int32)
    start = np.concatenate([[0], cum[:-1]]) * B
    for e in range(E):
        ids = np.nonzero(comb[:, e])[0]
        tok[start[e]: start[e] + len(ids)] = ids
    block_to_expert = (np.arange(n_blocks)[:, None] >= cum[None, :-1]).sum(1).astype(np.int32)
    cond = (tok.reshape(n_blocks, B) != -1).any(1).astype(np.int32)
    return dict(
        x=x, comb=comb, up=up, down=down, up_scale=up_scale, down_scale=down_scale, norm=norm, tok=tok,
        block_to_expert=block_to_expert, cond=np.concatenate([cond, np.zeros(2, np.int32)]),
        real_blocks=int(per_expert.sum()), n_blocks=n_blocks,
    )


def _moe_reference(c, eps=1e-6):
    x = c["x"].astype(np.float32)
    out = np.zeros(x.shape, np.float32)
    for e in range(c["comb"].shape[1]):
        ids = np.nonzero(c["comb"][:, e])[0]
        if not len(ids):
            continue
        h = np.maximum((x[ids] @ c["up"][e].astype(np.float32)) * c["up_scale"][e, 1], 0) ** 2
        y = (h @ c["down"][e].astype(np.float32)) * c["down_scale"][e, 0]
        y = y / np.sqrt((y * y).mean(-1, keepdims=True) + eps) * c["norm"][e]
        out[ids] += y * c["comb"][ids, e: e + 1]
    return out


def _run_moe(c):
    from ergo_neuron.kernels.moe_cte import ergo_moe_cte_kernel

    out = nki.simulate(ergo_moe_cte_kernel)(
        hidden_states=c["x"], expert_affinities_masked=c["comb"].reshape(-1, 1).astype(BF16),
        up_weight=c["up"], up_scale=c["up_scale"], down_weight=c["down"], down_scale=c["down_scale"],
        expert_norm=c["norm"], token_position_to_id=c["tok"], block_to_expert=c["block_to_expert"],
        conditions=c["cond"], block_size=B, num_static_block=0, eps=1e-6,
    )
    return np.asarray(out, np.float32)


MOE_TOL = 0.03  # of the largest reference value; measured 0.006 to 0.008


HOT = [0.6, 8 / 256, 8 / 256, 8 / 256]  # one hot local expert takes 60% of the tokens: a full first block and spill


@pytest.mark.parametrize(
    "p,pad_frac,spills",
    [(8 / 256, 0.0, False), (8 / 256, 0.25, False), (0.6, 0.0, True), (HOT, 0.0, True)],
    ids=["served_density", "served_density_padded", "dense_spill_blocks", "hot_expert"],
)
@pytest.mark.parametrize("T", TAILS)
def test_moe_cte_tail_chunk_matches_reference(T, p, pad_frac, spills):
    c = _moe_case(T, 1024, 512, 4, p, seed=T, pad_frac=pad_frac)
    if spills:
        assert c["real_blocks"] > 4  # an expert holds more than one block, and its first block is full (256 rows)
    out, ref = _run_moe(c), _moe_reference(c)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < MOE_TOL * np.abs(ref).max()
    if pad_frac:
        assert not out[int(T * (1 - pad_frac)):].any(), "a padding row received output"


def test_moe_cte_checker_rejects_a_wrong_routing_weight():
    c = _moe_case(512, 1024, 512, 4, 8 / 256, seed=512)
    out = _run_moe(c)
    wrong = dict(c)
    comb = c["comb"].copy()
    row, col = np.argwhere(comb != 0)[0]
    comb[row, col] *= 1.25
    wrong["comb"] = comb
    ref = _moe_reference(wrong)
    assert np.abs(out - ref).max() > 3 * MOE_TOL * np.abs(ref).max()


@pytest.mark.slow
@pytest.mark.parametrize("T", TAILS)
def test_moe_cte_tail_chunk_served_dimensions(T):
    """H 8192, I 4096, 4 local experts: the served shapes (about 40 s each on one core)."""
    c = _moe_case(T, 8192, 4096, 4, 8 / 256, seed=T, pad_frac=0.25)
    out, ref = _run_moe(c), _moe_reference(c)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < MOE_TOL * np.abs(ref).max()

# SPDX-License-Identifier: Apache-2.0
"""NKI CPU-simulator checks of the segmented prefill kernels, as asserts against an exact numpy reference.

These run the real kernels (``nki.multi_rank_simulate``) at the shapes the Ergo server uses: head dim 128, one
KV head, sliding window 512, block 16 / 32, KV-parallel (DCP) group of 8 with block-interleaved cache shards.
They replace the print-only scripts under ``scripts/nkisim``.

What the simulator can and cannot show: it runs the kernel instruction by instruction on the CPU with the same
index arithmetic, so a misread layout, a wrong block-size or prior-count case, a masked-but-read tile or a
wrong merge shows up. It does not show device compilation, device numerics or timing.

Tolerance. The kernels return BF16. The reference is float32 on the same BF16 / FP8 inputs. With O(1) outputs
(max |out| about 3) the BF16 rounding of the output and of the probabilities gives a max abs error of about
0.01 to 0.04. ``ATOL`` is 0.1: a layout or index bug moves the output by 5 to 10 (or to NaN), so the margin
to a bug is two orders of magnitude, and the self-check at the bottom shows the tolerance does reject a
wrong reference.

Known findings these tests pin (each is a strict xfail with its reason; when the cause is fixed the xfail
turns into a failure that says to remove the mark):

 1. KV-parallel kernel, block table with fewer rows than gathered heads. The library wrapper calls the
    inner kernel without ``num_q_heads``, so every gathered head is read as its own batch row and takes the
    block table of row ``head`` (rows past the table are skipped by the DMA and leave stale SBUF
    indices). With a [1, max_blocks] table only head 0 of each core is right; the other heads are NaN
    (prior > 0) or wrong (prior 0). With one table row per gathered head (rows = group size * Q heads
    per rank) BF16 matches the reference on every head.
 2. Packed-FP8 K cache in the KV-parallel kernel is right only when no prior block is read (prior 0 and one
    Q chunk). From the second chunk, or with any prior, the output is off by 5 to 10 although the values
    are identical to the BF16 run. This is the CPU reproduction of the device symptom "every prompt past
    the first 256 tokens gives a bad first token", and is why prefill reads a BF16 copy of the cache.
"""

import os
import time

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

import vllm_neuron.functional.attention.attention_segmented_cte as A  # noqa: E402
from nki.compiler.target import resolve_target, target_to_nc_version  # noqa: E402

BF16 = ml_dtypes.bfloat16
# Trn2 takes only the legacy e4m3 (the served path casts to it, UNSAFE_FP8FNCAST); trn3 takes the OCP e4m3fn.
FP8 = ml_dtypes.float8_e4m3fn if target_to_nc_version(resolve_target()) >= 4 else ml_dtypes.float8_e4m3
D = 128
ATOL = 0.1


# --------------------------------------------------------------------------------------------------
# exact references
# --------------------------------------------------------------------------------------------------
def _softmax_av(scores, v):
    scores = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    return p @ v


def _sliding_reference(q, k, v, prior, window):
    """q [S, D] (already scaled), k / v [prior + S, D]; query i is at position prior + i."""
    s = q.shape[0]
    total = prior + s
    scores = q.astype(np.float32) @ k[:total].astype(np.float32).T
    qpos = prior + np.arange(s)[:, None]
    kpos = np.arange(total)[None, :]
    visible = (kpos <= qpos) & (qpos - kpos < window)
    return _softmax_av(np.where(visible, scores, -np.inf), v[:total].astype(np.float32))


def _kvp_reference(q_heads, k_blocks, v_blocks, tables, prior_local, group):
    """Exact attention for KV-parallel shards.

    Rank r holds, as its local logical block j, the global block j * group + r (block-interleaved), so the
    global key order is rank-major inside each block row. ``q_heads`` is [heads, S, D]; query i sits at global
    position prior_local * group + i. Every key at a global position <= the query's is visible.
    """
    nblk = tables[0].shape[1]
    keys, vals = [], []
    for j in range(nblk):
        for r in range(group):
            phys = tables[r][0, j]
            keys.append(k_blocks[r][phys, 0].astype(np.float32))
            vals.append(v_blocks[r][phys, 0].astype(np.float32))
    keys, vals = np.concatenate(keys), np.concatenate(vals)
    kpos = np.arange(keys.shape[0])
    outs = []
    for q in q_heads:
        qpos = prior_local * group + np.arange(q.shape[0])
        scores = q.astype(np.float32) @ keys.T
        outs.append(_softmax_av(np.where(kpos[None, :] <= qpos[:, None], scores, -np.inf), vals))
    return np.stack(outs)  # [heads, S, D]


# --------------------------------------------------------------------------------------------------
# sliding-window prefill (single rank)
# --------------------------------------------------------------------------------------------------
SW, SW_SEG, SW_S = 512, 2048, 2048
_sliding_cache = {}


def _run_sliding(block, prior, rows=SW_S):
    """Sliding-window prefill kernel as the Ergo sliding layers call it: tp_q, tp_out, window 512, one Q
    head, one KV head, a padded block table that ends in stale block ids. Returns (kernel out, q, k, v)."""
    key = (block, prior, rows)
    if key in _sliding_cache:
        return _sliding_cache[key]
    scale = D**-0.5
    rng = np.random.default_rng(prior + 1)
    total = prior + rows
    q = rng.standard_normal((rows, D)).astype(BF16)
    k = rng.standard_normal((total, D)).astype(BF16)
    v = rng.standard_normal((total, D)).astype(BF16)

    used = -(-total // block)
    nblocks = used + 40
    lay = np.random.default_rng(block * 1000 + prior)
    phys = lay.permutation(np.arange(1, nblocks))[:used].astype(np.int32)
    # Every cache slot not written below holds random bytes, as a reused block would.
    kc = (lay.standard_normal((nblocks, 1, block, D)) * 3).astype(BF16)
    vc = (lay.standard_normal((nblocks, 1, block, D)) * 3).astype(BF16)
    for j in range(used):
        lo, hi = j * block, min(total, (j + 1) * block)
        kc[phys[j], 0, : hi - lo] = k[lo:hi]
        vc[phys[j], 0, : hi - lo] = v[lo:hi]
    stale = lay.integers(1, nblocks, size=8).astype(np.int32)
    table = np.concatenate([phys, stale]).reshape(1, used + 8)

    q_scaled = (q.astype(np.float32) * scale).astype(BF16)
    kw = dict(
        q=q_scaled.reshape(1, rows, D), k_cache=kc, v_cache=vc, block_tables=table,
        prior_tokens=np.full((1, 1), prior, np.int32), block_size=block, prior_seg_size=SW_SEG, scale=1.0,
        tp_q=True, tp_out=True, sliding_window=SW, sink=None, num_q_heads=1, k_scale=None, v_scale=None,
        allow_vector_exp=True,
    )
    if A._SEGMENTED_KERNEL_HAS_FP8_PACKED:
        kw["fp8_packed"] = False
    out = nki.multi_rank_simulate(A._attention_segmented_cte_jit, world_size=1, per_rank_inputs=[((), kw)])[0]
    out = np.asarray(out, np.float32).reshape(D, rows).T  # tp_out: [1, D, S]
    _sliding_cache[key] = (out, q_scaled, k, v)
    return _sliding_cache[key]


@pytest.mark.parametrize("prior", [0, 512, 2048])
@pytest.mark.parametrize("block", [16, 32])
def test_sliding_prefill_matches_reference(block, prior):
    out, q_scaled, k, v = _run_sliding(block, prior)
    ref = _sliding_reference(q_scaled, k, v, prior, SW)
    assert not np.isnan(out).any(), "NaN in the sliding-window output"
    err = np.abs(out - ref).max()
    assert err < ATOL, f"block {block} prior {prior}: max |kernel - reference| {err:.4g}"


@pytest.mark.parametrize("rows", [512, 1024])
@pytest.mark.parametrize("prior", [0, 2048])
def test_sliding_prefill_tail_chunk_matches_reference(rows, prior):
    """A prefill tail bucket (VLLM_NEURON_PREFILL_TAIL_BUCKETS): 512 or 1,024 query rows against the same
    2,048-token KV segment the full chunk uses (the segment size does not follow the row count)."""
    out, q_scaled, k, v = _run_sliding(32, prior, rows)
    ref = _sliding_reference(q_scaled, k, v, prior, SW)
    assert not np.isnan(out).any(), "NaN in the sliding-window output"
    err = np.abs(out - ref).max()
    assert err < ATOL, f"rows {rows} prior {prior}: max |kernel - reference| {err:.4g}"


@pytest.mark.parametrize("prior", [0, 512, 2048])
def test_sliding_block16_equals_block32(prior):
    """The same logical K/V in 16- and 32-token blocks must give the same output (the FP8 server's sliding
    layers use block 16, the BF16 server's block 32)."""
    out16 = _run_sliding(16, prior)[0]
    out32 = _run_sliding(32, prior)[0]
    assert np.abs(out16 - out32).max() < 0.02


def test_checker_rejects_wrong_reference():
    """Self-check: a reference with the wrong window (a sliding layer reading as global, or the reverse)
    differs from the kernel by more than 3 * ATOL, so the asserts above do catch a window error."""
    out, q_scaled, k, v = _run_sliding(32, 2048)
    wrong = _sliding_reference(q_scaled, k, v, 2048, 4096)
    assert np.abs(out - wrong).max() > 3 * ATOL


# --------------------------------------------------------------------------------------------------
# KV-parallel segmented prefill (DCP group, block-interleaved shards)
# --------------------------------------------------------------------------------------------------
BLOCK = 32


def _fp8_normal(rng, shape, std=2.0):
    return (rng.standard_normal(shape) * std).astype(np.float32).astype(FP8)


def _pack_k(k_std):
    """[nb, 1, B, D] -> packed FP8 [nb, 1, B // 2, D, 2]; slot (j, d, l) holds position 2j + l."""
    nb, h, b, d = k_std.shape
    return np.ascontiguousarray(k_std.reshape(nb, h, b // 2, 2, d).transpose(0, 1, 2, 4, 3))


class _Case:
    """Inputs and reference of one KV-parallel call, built once and run in BF16 and packed-FP8 form."""

    def __init__(self, group, prior, seq, heads_per_rank=1, table_rows=None, nblk=None):
        self.group, self.prior, self.seq, self.heads = group, prior, seq, heads_per_rank
        self.seg = A._get_cp_seg_size(seq)
        assert self.seg, f"no supported segment size divides {seq}"
        assert prior % BLOCK == 0, "the local prior count must be a multiple of the block size"
        # The kernel reads one segment of blocks past the prior; keep the table wide enough that nothing
        # it reads is padding.
        local_end = prior + seq // group
        self.nblk = nblk or (local_end // BLOCK + self.seg // BLOCK + 2)
        rows = table_rows if table_rows is not None else group * heads_per_rank
        rng = np.random.default_rng(1000 * group + prior + seq)
        nb = self.nblk + 1  # block 0 is the null block
        self.k_std, self.v, self.tables, self.q = [], [], [], []
        for _ in range(group):
            self.k_std.append(_fp8_normal(rng, (nb, 1, BLOCK, D)))
            self.v.append(_fp8_normal(rng, (nb, 1, BLOCK, D)))
            table = (rng.permutation(self.nblk) + 1).astype(np.int32).reshape(1, self.nblk)
            self.tables.append(table)
            self.q.append((rng.standard_normal((heads_per_rank, seq, D)) * D**-0.5).astype(BF16))
        self.rows = rows
        k_bf = [k.astype(np.float32).astype(BF16) for k in self.k_std]
        v_bf = [v.astype(np.float32).astype(BF16) for v in self.v]
        self.k_bf, self.v_bf = k_bf, v_bf
        q_all = np.concatenate(self.q)  # gathered head order: rank-major
        self.ref = _kvp_reference(q_all, k_bf, v_bf, self.tables, prior, group)  # [group * heads, S, D]

    def run(self, packed):
        group = self.group
        inputs = []
        ones = np.ones((128, 1), np.float32)
        for r in range(group):
            kw = dict(
                q=self.q[r], k_cache=_pack_k(self.k_std[r]) if packed else self.k_bf[r],
                v_cache=self.v[r] if packed else self.v_bf[r],
                block_tables=np.repeat(self.tables[r], self.rows, axis=0),
                kvp_q_offset=np.full((1, 1), self.prior * group, np.int32), replica_groups=tuple(range(group)),
                group_size=group, block_size=BLOCK, seg_size=self.seg, scale=1.0, global_q_offset=0, tp_out=True,
                sliding_window=0, kvp_rank_id=np.full((1, 1), r, np.int32), kvp_group_size=group, apc_mode=True,
                valid_num_prior_tokens=np.full((1, 1), self.prior, np.int32),
            )
            if packed:
                kw.update(fp8_packed=True, k_scale=ones, v_scale=ones)
            inputs.append(((), kw))
        fn = (
            A._attention_kv_parallel_segmented_cte_fp8_wrapper
            if packed
            else A._attention_kv_parallel_segmented_cte_wrapper
        )
        t0 = time.time()
        outs = nki.multi_rank_simulate(fn, world_size=group, per_rank_inputs=inputs)
        self.sim_seconds = time.time() - t0
        # rank r returns its own heads, [heads, D, S] (tp_out); stack in gathered-head order
        return np.concatenate(
            [np.asarray(o, np.float32).reshape(self.heads, D, self.seq).transpose(0, 2, 1) for o in outs]
        )


def _check_against_reference(case, out):
    nan = int(np.isnan(out).sum())
    assert nan == 0, f"{nan} NaN of {out.size} outputs"
    per_head = np.abs(out - case.ref).reshape(out.shape[0], -1).max(axis=1)
    assert per_head.max() < ATOL, f"max |kernel - reference| per head {np.round(per_head, 3).tolist()}"


@pytest.mark.parametrize(
    "group, prior, seq",
    [
        (2, 0, 512),
        (2, 64, 512),
        (4, 0, 1536),  # three chunks of 512: chunks 1 and 2 read the earlier chunks as prior
        (4, 64, 1536),
    ],
)
def test_kvp_bf16_matches_reference(group, prior, seq):
    case = _Case(group, prior, seq)
    _check_against_reference(case, case.run(packed=False))


def test_kvp_bf16_two_q_heads_per_rank():
    """Several gathered heads per core: group 2 x 2 heads, so head 1 of each core is not the first head."""
    case = _Case(2, 64, 512, heads_per_rank=2)
    _check_against_reference(case, case.run(packed=False))


def test_kvp_packed_fp8_matches_bf16_without_prior():
    """One chunk, no prior block read: packed FP8 reads the same values as the BF16 cache."""
    case = _Case(4, 0, 512)
    out8, outb = case.run(packed=True), case.run(packed=False)
    assert not np.isnan(out8).any()
    assert np.abs(out8 - outb).max() < ATOL
    _check_against_reference(case, out8)


@pytest.mark.xfail(
    strict=True,
    reason="library wrapper omits num_q_heads: heads past the first of a core read block-table row = head "
    "index; a [1, max_blocks] table gives NaN (prior > 0) or wrong values (prior 0) for them",
)
@pytest.mark.parametrize("prior", [0, 64])
def test_kvp_bf16_single_row_block_table(prior):
    case = _Case(4, prior, 512, table_rows=1)
    _check_against_reference(case, case.run(packed=False))


@pytest.mark.xfail(
    strict=True,
    reason="packed-FP8 K read in the KV-parallel kernel is wrong whenever a prior block is read "
    "(any prior, or chunk index >= 1); the BF16 read of the same values is right",
)
@pytest.mark.parametrize("group, prior, seq", [(2, 64, 512), (2, 0, 1536)])
def test_kvp_packed_fp8_with_prior_matches_bf16(group, prior, seq):
    case = _Case(group, prior, seq)
    out8, outb = case.run(packed=True), case.run(packed=False)
    assert not np.isnan(out8).any()
    assert np.abs(out8 - outb).max() < ATOL


def test_checker_rejects_wrong_prior_in_reference():
    """Self-check: a reference whose causal offset is one block off (a prior-count error) is rejected."""
    case = _Case(2, 64, 512)
    out = case.run(packed=False)
    wrong = _kvp_reference(np.concatenate(case.q), case.k_bf, case.v_bf, case.tables, 64 + BLOCK, 2)
    assert np.abs(out - wrong).max() > 3 * ATOL


# --------------------------------------------------------------------------------------------------
# served-like shape: group 8, block 32, several chunks, nonzero priors (minutes on a shared CPU)
# --------------------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("prior", [0, 256])
def test_kvp_group8_bf16_served_like(prior):
    case = _Case(8, prior, 1536)  # 3 chunks of 512; local prior 256 = 8 blocks, a multiple of the block
    _check_against_reference(case, case.run(packed=False))


@pytest.mark.slow
def test_kvp_group8_bf16_long_prior():
    case = _Case(8, 3840, 1024)  # 120 prior blocks per rank
    _check_against_reference(case, case.run(packed=False))

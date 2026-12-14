# SPDX-License-Identifier: Apache-2.0
"""Real compile path on CPU: our NKI kernels through neuronx-cc to BIR, run in BIRSim (no device).

``nki.simulate`` (see test_nki_sim_kernels.py) runs the kernel's Python on numpy. Here the kernel is compiled by
neuronx-cc for trn2 (LNC 2): allocation, scheduling, the DMA and matmul legality checks, and the compiler's
own instruction simulator (BIRSim) all run on the CPU. That catches what the numpy simulator cannot: a tile
shape or dtype the instruction does not accept, and a read of SBUF that nothing wrote (error NCC_ISIM019).
It still does not run on the device, so device numerics and timing stay a device question.

Opt-in. Each case takes a few seconds, but it needs a working neuronx-cc backend:
  * set ERGO_RUN_BIRSIM=1;
  * the backend binary ``walrus_driver`` links ``libarchive.so.13``; a distro image without it fails every
    compile (the test skips with the missing library named). Put the library on LD_LIBRARY_PATH.

The compile path takes the trn2 FP8 format ``float8_e4m3`` (largest finite value 240), not ``float8_e4m3fn``
(448) that the numpy simulator accepts; the FP8 cases here use ``float8_e4m3``.

Findings pinned here (strict xfail, with the compiler's own message as the reason):
 1. packed-FP8 K in the KV-parallel kernel with a prior block (prior > 0) is rejected by BIRSim: the prior K tile
    is copied into the FP8 K buffer before anything wrote it (fused_segmented_attention.py, the
    "fully-visible prior" copy). With no prior block the same call compiles and matches the reference. This is
    the compiled-path counterpart of the simulator xfail in test_nki_sim_kernels.py.
 2. sliding-window prefill with a 512-token chunk: BIRSim reports an uninitialised matmul read
    (attention_cte.py, NCC_ISIM019). 2048-token chunks, the served size, compile and match.
And one fact the numpy simulator gets differently: with a [1, max_blocks] block table and several gathered
heads per core, the KV-parallel kernel is right on the compiled path (each head after the first re-reads the
indices the first head left in the same SBUF tile) but NaN in ``nki.simulate``; see
test_kvp_one_row_block_table_is_right_on_compiled_path.
"""

import os
import shutil
import subprocess

import pytest

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
np = pytest.importorskip("numpy")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1"),
]


def _backend_missing_libs():
    try:
        import neuronxcc
    except ImportError:
        return "neuronxcc is not installed"
    walrus = os.path.join(os.path.dirname(neuronxcc.__file__), "starfish", "bin", "walrus_driver")
    if not os.path.exists(walrus) or shutil.which("ldd") is None:
        return None
    out = subprocess.run(["ldd", walrus], capture_output=True, text=True).stdout
    missing = [line.split()[0] for line in out.splitlines() if "not found" in line]
    return f"walrus_driver needs {', '.join(missing)}" if missing else None


_missing = _backend_missing_libs() if os.environ.get("ERGO_RUN_BIRSIM") == "1" else None
if _missing:
    pytest.skip(_missing, allow_module_level=True)

from nki.compiler._errors import NCCError  # noqa: E402
from nki.framework.compiled import StandaloneKernel  # noqa: E402

import vllm_neuron.functional.attention.attention_segmented_cte as A  # noqa: E402

BF16 = ml_dtypes.bfloat16
FP8_TRN2 = ml_dtypes.float8_e4m3
D, BLOCK, ATOL = 128, 32, 0.1


def _compile_and_run(func, **kwargs):
    return StandaloneKernel(func=func, target="trn2", _enable_simulation=True)(**kwargs)


def _softmax_av(scores, v):
    scores = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    return p @ v


def _paged(rows, block, seed, spare=8):
    """Scatter logical rows [n, D] into a paged cache in random physical order (same seed, same order).

    Returns (cache [blocks + 1, 1, block, D] with block 0 left empty, table [1, blocks])."""
    rng = np.random.default_rng(seed)
    nblk = -(-rows.shape[0] // block)
    phys = (rng.permutation(nblk + spare)[:nblk] + 1).astype(np.int32)
    cache = np.zeros((nblk + spare + 1, 1, block, D), rows.dtype)
    for j in range(nblk):
        part = rows[j * block:(j + 1) * block]
        cache[phys[j], 0, : part.shape[0]] = part
    return cache, phys.reshape(1, nblk)


def test_compile_path_runs_a_trivial_kernel():
    import nki.isa as nisa
    import nki.language as nl

    def add(a, b):
        out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
        ta = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
        tb = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
        tc = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ta, src=a)
        nisa.dma_copy(dst=tb, src=b)
        nisa.tensor_tensor(dst=tc, data1=ta, data2=tb, op=nl.add)
        nisa.dma_copy(dst=out, src=tc)
        return out

    rng = np.random.default_rng(0)
    a = rng.standard_normal((128, 64)).astype(np.float32)
    b = rng.standard_normal((128, 64)).astype(np.float32)
    out = np.asarray(_compile_and_run(add, a=a, b=b))
    assert np.abs(out - (a + b)).max() < 1e-5


# --------------------------------------------------------------------------------------------------
# sliding-window prefill
# --------------------------------------------------------------------------------------------------
def _sliding(seq, prior, block=BLOCK, window=512):
    rng = np.random.default_rng(3 + seq + prior)
    total = prior + seq
    q = rng.standard_normal((seq, D)).astype(BF16)
    k = rng.standard_normal((total, D)).astype(BF16)
    v = rng.standard_normal((total, D)).astype(BF16)
    kc, table = _paged(k, block, seed=seq + prior)
    vc, _ = _paged(v, block, seed=seq + prior)  # same physical blocks as k
    table = np.concatenate([table, np.zeros((1, 8), np.int32)], axis=1)
    qs = (q.astype(np.float32) * D**-0.5).astype(BF16).reshape(1, seq, D)
    kw = dict(
        q=qs, k_cache=kc, v_cache=vc, block_tables=table, prior_tokens=np.full((1, 1), prior, np.int32),
        block_size=block, prior_seg_size=seq, scale=1.0, tp_q=True, tp_out=True, sliding_window=window,
        sink=None, num_q_heads=1, k_scale=None, v_scale=None, allow_vector_exp=True,
    )
    if A._SEGMENTED_KERNEL_HAS_FP8_PACKED:
        kw["fp8_packed"] = False
    from nkilib.core.attention.attention_segmented_cte import attention_segmented_cte

    out = np.asarray(_compile_and_run(attention_segmented_cte, **kw), np.float32).reshape(D, seq).T
    scores = qs[0].astype(np.float32) @ k.astype(np.float32).T
    qpos = prior + np.arange(seq)[:, None]
    kpos = np.arange(total)[None, :]
    visible = (kpos <= qpos) & (qpos - kpos < window)
    ref = _softmax_av(np.where(visible, scores, -np.inf), v.astype(np.float32))
    return out, ref


@pytest.mark.parametrize("prior", [0, 512])
def test_sliding_prefill_compiles_and_matches_reference(prior):
    out, ref = _sliding(2048, prior)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < ATOL


@pytest.mark.xfail(
    strict=True,
    raises=NCCError,
    reason="BIRSim NCC_ISIM019: uninitialised matmul read in attention_cte.py for a 512-token sliding chunk",
)
def test_sliding_prefill_512_token_chunk():
    out, ref = _sliding(512, 0)
    assert np.abs(out - ref).max() < ATOL


# --------------------------------------------------------------------------------------------------
# KV-parallel kernel, group of one rank (the collectives run over a single rank)
# --------------------------------------------------------------------------------------------------
def _kvp_case(heads, rows, prior, seq, packed):
    seg = seq
    rng = np.random.default_rng(5)
    nblk = (prior + seq) // BLOCK + seg // BLOCK + 2
    dtype = FP8_TRN2 if packed else BF16
    gen = lambda: (rng.standard_normal((nblk * BLOCK, D)) * 2).astype(np.float32).astype(dtype)  # noqa: E731
    k, v = gen(), gen()
    phys = (rng.permutation(nblk) + 1).astype(np.int32)
    k_blocks = np.zeros((nblk + 1, 1, BLOCK, D), dtype)
    v_blocks = np.zeros((nblk + 1, 1, BLOCK, D), dtype)
    for j in range(nblk):
        k_blocks[phys[j], 0] = k[j * BLOCK:(j + 1) * BLOCK]
        v_blocks[phys[j], 0] = v[j * BLOCK:(j + 1) * BLOCK]
    q = (rng.standard_normal((heads, seq, D)) * D**-0.5).astype(BF16)
    kw = dict(
        q=q, block_tables=np.repeat(phys.reshape(1, nblk), rows, axis=0),
        kvp_q_offset=np.full((1, 1), prior, np.int32), replica_groups=(0,), group_size=1, block_size=BLOCK,
        seg_size=seg, scale=1.0, global_q_offset=0, tp_out=False, sliding_window=0,
        kvp_rank_id=np.zeros((1, 1), np.int32), kvp_group_size=1, apc_mode=True,
        valid_num_prior_tokens=np.full((1, 1), prior, np.int32),
    )
    if packed:
        packed_k = np.ascontiguousarray(
            k_blocks.reshape(nblk + 1, 1, BLOCK // 2, 2, D).transpose(0, 1, 2, 4, 3)
        )
        ones = np.ones((128, 1), np.float32)
        kw.update(k_cache=packed_k, v_cache=v_blocks, fp8_packed=True, k_scale=ones, v_scale=ones)
        func = A._attention_kv_parallel_segmented_cte_fp8_wrapper.func
    else:
        kw.update(k_cache=k_blocks, v_cache=v_blocks)
        func = A._attention_kv_parallel_segmented_cte_wrapper.func
    out = np.asarray(_compile_and_run(func, **kw), np.float32)  # [heads, S, D]
    kf, vf = k.astype(np.float32), v.astype(np.float32)
    qpos = prior + np.arange(seq)[:, None]
    kpos = np.arange(kf.shape[0])[None, :]
    ref = np.stack([
        _softmax_av(np.where(kpos <= qpos, qh.astype(np.float32) @ kf.T, -np.inf), vf) for qh in q
    ])
    return out, ref


@pytest.mark.parametrize("prior", [0, 64])
def test_kvp_bf16_one_table_row_per_head(prior):
    out, ref = _kvp_case(heads=4, rows=4, prior=prior, seq=1024, packed=False)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < ATOL


@pytest.mark.parametrize("prior", [0, 64])
def test_kvp_one_row_block_table_is_right_on_compiled_path(prior):
    """The compiled kernel with a [1, max_blocks] table and 8 gathered heads (4 per core at LNC 2) matches the
    reference on every head: head h reads table row h, which is past the table, the DMA skips it, and the tile
    keeps the indices of the first head. ``nki.simulate`` gives NaN for the same call (see
    test_kvp_bf16_single_row_block_table in test_nki_sim_kernels.py): it hands every allocation fresh,
    NaN-filled storage. The compiled result rests on that stale-tile reuse, so treat it as luck of the
    allocator, not a contract."""
    out, ref = _kvp_case(heads=8, rows=1, prior=prior, seq=1024, packed=False)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < ATOL


def test_kvp_packed_fp8_without_prior_compiles_and_matches_reference():
    out, ref = _kvp_case(heads=2, rows=2, prior=0, seq=1024, packed=True)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < ATOL


@pytest.mark.xfail(
    strict=True,
    raises=NCCError,
    reason="BIRSim NCC_ISIM019: packed-FP8 prior path copies a BF16-typed prior K tile that nothing wrote "
    "(fused_segmented_attention.py, fully-visible prior copy)",
)
def test_kvp_packed_fp8_with_prior_block():
    out, ref = _kvp_case(heads=2, rows=2, prior=64, seq=1024, packed=True)
    assert np.abs(out - ref).max() < ATOL

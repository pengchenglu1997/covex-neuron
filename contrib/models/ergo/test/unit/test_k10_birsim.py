# SPDX-License-Identifier: Apache-2.0
"""Prefill tail buckets 512 and 1024: do the kernels lower through neuronx-cc and run in BIRSim?

Same opt-in compile path as ``test_nki_birsim.py`` (ERGO_RUN_BIRSIM=1, ``libarchive.so.13`` for ``walrus_driver``,
ERGO_RUN_SLOW=1 for the slow marker). ``test_k10_tail_buckets.py`` has the simulator side of the same shapes.

Findings (compiler 2.29, nkilib of the vLLM 0.32 venv):
 1. KV-parallel attention (global layers): compiles and matches the reference at chunk 512, 1024 and 2048, prior 0
    and 64, 4 and 8 heads per call.
 2. Routed-expert prefill kernel at LNC 2, served dimensions (H 8192, I 4096, 4 local experts): compiles and matches the
    reference at T = 512, 1024 and 2048. The kernel is LNC-2 only (it indexes the second core's rows), so these runs use
    ``lnc=2``.
 3. Sliding-window prefill (3 of 4 layers): T = 1024 and 2048 compile and match at every prior, block 16 and 32,
    segment size 1024 or 2048, LNC 1 and 2. A chunk shorter than 1024 does not compile: BIRSim reports NCC_ISIM019, a
    matmul in ``attention_cte.py`` (the MM1 step, line 4194 of the installed file) reads SBUF that nothing wrote. It
    does not depend on the prior, the block size or the segment size. In a separate probe (not kept as a test) T = 640
    and 768 failed too and window 128, 256 and 1024 failed at T = 512, and T = 512 with no window compiled, so the
    trigger is a sliding window together with fewer than 1024 query rows. The strict xfails below pin this; when
    the library is fixed they turn into failures that say to remove the mark.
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
from test_k10_tail_buckets import MOE_TOL, _moe_case, _moe_reference  # noqa: E402
from test_nki_birsim import ATOL, D, _kvp_case, _paged, _softmax_av  # noqa: E402

BF16 = ml_dtypes.bfloat16
FP8_TRN2 = ml_dtypes.float8_e4m3
TAILS = [512, 1024]


def _compile_and_run(func, lnc=None, **kwargs):
    return StandaloneKernel(func=func, target="trn2", _enable_simulation=True, lnc=lnc)(**kwargs)


# --------------------------------------------------------------------------------------------------
# sliding-window prefill
# --------------------------------------------------------------------------------------------------
def _sliding(seq, prior, block, seg, lnc, window=512):
    from nkilib.core.attention.attention_segmented_cte import attention_segmented_cte

    rng = np.random.default_rng(3 + seq + prior)
    total = prior + seq
    q = rng.standard_normal((seq, D)).astype(BF16)
    k = rng.standard_normal((total, D)).astype(BF16)
    v = rng.standard_normal((total, D)).astype(BF16)
    kc, table = _paged(k, block, seed=seq + prior)
    vc, _ = _paged(v, block, seed=seq + prior)
    table = np.concatenate([table, np.zeros((1, 8), np.int32)], axis=1)
    qs = (q.astype(np.float32) * D**-0.5).astype(BF16).reshape(1, seq, D)
    kw = dict(
        q=qs, k_cache=kc, v_cache=vc, block_tables=table, prior_tokens=np.full((1, 1), prior, np.int32),
        block_size=block, prior_seg_size=seg, scale=1.0, tp_q=True, tp_out=True, sliding_window=window,
        sink=None, num_q_heads=1, k_scale=None, v_scale=None, allow_vector_exp=True,
    )
    if A._SEGMENTED_KERNEL_HAS_FP8_PACKED:
        kw["fp8_packed"] = False
    out = np.asarray(_compile_and_run(attention_segmented_cte, lnc=lnc, **kw), np.float32).reshape(D, seq).T
    scores = qs[0].astype(np.float32) @ k.astype(np.float32).T
    qpos = prior + np.arange(seq)[:, None]
    kpos = np.arange(total)[None, :]
    visible = (kpos <= qpos) & (qpos - kpos < window)
    return out, _softmax_av(np.where(visible, scores, -np.inf), v.astype(np.float32))


@pytest.mark.parametrize("lnc", [None, 2], ids=["lnc1", "lnc2"])
@pytest.mark.parametrize("seg", [1024, 2048])
@pytest.mark.parametrize("block", [16, 32])
@pytest.mark.parametrize("prior", [0, 512, 2048])
def test_sliding_1024_chunk_compiles_and_matches_reference(prior, block, seg, lnc):
    out, ref = _sliding(1024, prior, block, seg, lnc)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < ATOL


@pytest.mark.xfail(
    strict=True,
    raises=NCCError,
    reason="BIRSim NCC_ISIM019 in attention_cte.py (MM1 matmul reads unwritten SBUF): sliding window with a chunk "
    "of fewer than 1024 rows; independent of prior, block size, segment size and LNC",
)
@pytest.mark.parametrize("lnc", [None, 2], ids=["lnc1", "lnc2"])
@pytest.mark.parametrize("seg", [512, 2048])
@pytest.mark.parametrize("block", [16, 32])
@pytest.mark.parametrize("prior", [0, 512, 2048])
def test_sliding_512_chunk_does_not_compile(prior, block, seg, lnc):
    _sliding(512, prior, block, seg, lnc)


# --------------------------------------------------------------------------------------------------
# KV-parallel attention (global layers): group of one rank, rows = heads (what the wrapper builds)
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("prior", [0, 64])
@pytest.mark.parametrize("seq", TAILS)
def test_kvp_tail_chunk_compiles_and_matches_reference(seq, prior, heads):
    out, ref = _kvp_case(heads=heads, rows=heads, prior=prior, seq=seq, packed=False)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < ATOL


# --------------------------------------------------------------------------------------------------
# routed-expert prefill kernel, LNC 2
# --------------------------------------------------------------------------------------------------
def _moe_birsim(c):
    from ergo_neuron.kernels.moe_cte import ergo_moe_cte_kernel

    out = _compile_and_run(
        ergo_moe_cte_kernel.func, lnc=2,
        hidden_states=c["x"], expert_affinities_masked=c["comb"].reshape(-1, 1).astype(BF16),
        up_weight=c["up"].astype(np.float32).astype(FP8_TRN2), up_scale=c["up_scale"],
        down_weight=c["down"].astype(np.float32).astype(FP8_TRN2), down_scale=c["down_scale"],
        expert_norm=c["norm"], token_position_to_id=c["tok"], block_to_expert=c["block_to_expert"],
        conditions=c["cond"], block_size=256, num_static_block=0, eps=1e-6,
    )
    return np.asarray(out, np.float32)


@pytest.mark.parametrize("p", [8 / 256, [0.6, 8 / 256, 8 / 256, 8 / 256]], ids=["served_density", "hot_expert"])
@pytest.mark.parametrize("T", TAILS)
def test_moe_cte_tail_chunk_compiles_and_matches_reference(T, p):
    """The hot-expert case gives one expert a full 256-row block and a spill block."""
    c = _moe_case(T, 1024, 512, 4, p, seed=T, pad_frac=0.25 if not isinstance(p, list) else 0.0)
    if isinstance(p, list):
        assert c["real_blocks"] > 4
    out, ref = _moe_birsim(c), _moe_reference(c)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < MOE_TOL * np.abs(ref).max()


@pytest.mark.parametrize("T", [512, 1024, 2048])
def test_moe_cte_served_dimensions_compile_and_match_reference(T):
    """H 8192, I 4096, 4 local experts (about 15 s each); T = 2048 is the served bucket, as control."""
    c = _moe_case(T, 8192, 4096, 4, 8 / 256, seed=T, pad_frac=0.25)
    out, ref = _moe_birsim(c), _moe_reference(c)
    assert not np.isnan(out).any()
    assert np.abs(out - ref).max() < MOE_TOL * np.abs(ref).max()

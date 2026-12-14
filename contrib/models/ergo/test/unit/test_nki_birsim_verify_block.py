"""BIRSim run of nkilib attention_block_tkg (DCP all-to-all) at the served Ergo global-layer shapes, block verify layout.

Opt-in: ERGO_RUN_BIRSIM=1 (each case takes seconds to a minute and the 262144-slot cases allocate GBs of KV).
BIRSim lowers the kernel through the compiler's BIR verification and simulates it on the CPU, so it catches SBUF/PSUM/
stride/DMA limits that the plain simulator accepts. It does not time anything and it is not a device run. The collective
group is the 8 ranks of one DCP group; BIRSim here runs one rank, so the collective results are not checked: this test
asserts that the kernel lowers and runs to a finite output at each shape the chunk planner can produce.

Cases come from dcp_row_chunks(requests, 8, slots, s_active=S), the per-call request counts the model uses.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="set ERGO_RUN_BIRSIM=1 to run BIRSim")

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
ml_dtypes = pytest.importorskip("ml_dtypes")
pytest.importorskip("nki.framework.compiled")

import nki.collectives as ncc  # noqa: E402
from nki.framework.compiled import StandaloneKernel  # noqa: E402
from nkilib.core.utils.common_types import QuantizationType  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg_sharding import CPCollectiveMode  # noqa: E402

from vllm_neuron.functional import gen_dcp_verify_mask  # noqa: E402
from vllm_neuron.functional.attention.attention_decode_mask import maybe_transpose_mask_for_qk_swap  # noqa: E402

try:
    from ergo_neuron.model import dcp_row_chunks
except ImportError:  # run from the source tree
    from contrib.models.ergo.src.model import dcp_row_chunks

W, H, D, BLOCK = 8, 8192, 128, 32
BF16 = ml_dtypes.bfloat16


def _run(requests, S, slots, fp8=False):
    rng = np.random.default_rng(1)
    kvdt = ml_dtypes.float8_e4m3 if fp8 else BF16
    per_req = slots // BLOCK
    nb = 1 + requests * per_req
    kc = (rng.standard_normal((nb, BLOCK, D)) * 0.5).astype(np.float32).astype(kvdt)
    vc = (rng.standard_normal((nb, BLOCK, D)) * 0.5).astype(np.float32).astype(kvdt)
    table = (1 + np.arange(requests * per_req, dtype=np.int32)).reshape(requests, per_req)
    lf = torch.tensor([[slots // 2 + j for j in range(S)]] * requests, dtype=torch.float32)
    owner = torch.tensor((rng.random((requests, S)) < 1 / W).astype(np.float32))
    mask = gen_dcp_verify_mask(lf, owner, requests, W, S, slots, BLOCK)
    mask = maybe_transpose_mask_for_qk_swap(mask, d_head=D, is_fp8_kv=fp8)
    half = D // 2
    kw = dict(
        X=(rng.standard_normal((requests, S, H)) * 0.5).astype(BF16),
        X_hidden_dim_actual=H, rmsnorm_X_enabled=False, rmsnorm_X_eps=None, rmsnorm_X_gamma=None,
        W_qkv=(rng.standard_normal((H, 3 * D)) / H**0.5).astype(BF16), bias_qkv=None,
        quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None, input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=1e-6,
        rmsnorm_QK_pre_rope_W_Q=np.ones((1, D), BF16), rmsnorm_QK_pre_rope_W_K=np.ones((1, D), BF16),
        cos=np.ones((half, requests, S), BF16), sin=np.zeros((half, requests, S), BF16), rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=1e-6, rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False, active_blocks_table=table, K_cache=kc, V_cache=vc,
        attention_mask=mask.numpy(), sink=np.full((W, 1), -1e4, BF16), update_cache=False, kv_cache_update_idx=None,
        W_out=(rng.standard_normal((D, H)) / D**0.5).astype(BF16), bias_out=None,
        quantization_type_out=QuantizationType.NONE, weight_dequant_scale_out=None, input_dequant_scale_out=None,
        transposed_out=False, out_in_sb=False, softmax_scale=D**-0.5, CP=W,
        CP_replica_group=ncc.ReplicaGroup([list(range(W))]), CP_collective_mode=CPCollectiveMode.ALL_TO_ALL,
    )
    if fp8:
        kw.update(k_scale=np.ones((1, 1), np.float32), v_scale=np.ones((1, 1), np.float32))
    kernel = StandaloneKernel(func=getattr(attention_block_tkg, "func", attention_block_tkg), target="trn2",
                              _enable_simulation=True)
    out = kernel(**kw)
    out = np.asarray(out[0] if isinstance(out, (tuple, list)) else out, np.float32)
    return out


def _shapes(slots):
    seen = []
    for S in (4, 8):
        for n in (1, 2, 4, 8, 16, 32):
            for c in dcp_row_chunks(n, 8, slots, s_active=S):
                if (S, c) not in seen:
                    seen.append((S, c))
    return seen


@pytest.mark.parametrize("slots", [4096, 65536, 262144])
def test_block_verify_lowers_and_runs_at_every_planned_chunk(slots):
    for S, requests in _shapes(slots):
        out = _run(requests, S, slots)
        assert out.shape == (requests * S, H), (S, requests, out.shape)
        assert np.isfinite(out).all(), (S, requests)


@pytest.mark.parametrize("slots", [4096, 65536])
def test_block_verify_fp8_kv_lowers_and_runs_at_every_planned_chunk(slots):
    """FP8 KV cache (float8_e4m3, the NKI e4m3; the model's torch cache is e4m3fn, bytes handed over by the model): the
    kernel's FP8 path at the same planned shapes. It proves lowering and a finite output, not FP8 accuracy and not the
    legacy-e4m3 vs e4m3fn byte reinterpretation (that is the model's cache binding, checked on a device)."""
    for S, requests in _shapes(slots):
        out = _run(requests, S, slots, fp8=True)
        assert out.shape == (requests * S, H), (S, requests, out.shape)
        assert np.isfinite(out).all(), (S, requests)


def test_planner_would_exceed_one_tile_is_not_a_birsim_case():
    """The shapes above are exactly what the planner emits; a chunk it would not emit (32 requests x 8 tokens in one
    call) is the batch-tiled call whose CP statistics export fails (2026-12-12 trace), so it is not run."""
    assert (8, 32) not in _shapes(65536)

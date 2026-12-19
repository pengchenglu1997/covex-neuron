"""BIRSim run of nkilib attention_block_tkg (DCP all-to-all) for the flat decode call at the served global-layer shapes.

Opt-in: ERGO_RUN_BIRSIM=1. BIRSim lowers the kernel through the compiler's BIR verification and simulates it on the CPU, so it
catches SBUF / PSUM / stride / DMA limits that the plain simulator accepts (see test_nki_birsim_verify_block.py, the same
runner). It does not time anything and it is not a device run. BIRSim here runs one rank, so the collective results are not
checked: each case asserts that the flat call (prior mask on the chip from per-row filled slots, flash loop bound
``max_context_len``) lowers and runs to a finite output, for BF16 and for FP8 KV (plain and packed K), at the table widths
the server uses (65,536 local slots = 524,288 tokens at DCP 8, and 32,768) and at 1, 2, 4 and 8 rows per call. 16 rows or more with
the loop bound are NaN in the kernel (see test_nki_sim_decode_flat.py); the model splits such a batch into calls of 8 rows.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="set ERGO_RUN_BIRSIM=1 to run BIRSim")

np = pytest.importorskip("numpy")
ml_dtypes = pytest.importorskip("ml_dtypes")
pytest.importorskip("nki.framework.compiled")

import nki.collectives as ncc  # noqa: E402
from nki.framework.compiled import StandaloneKernel  # noqa: E402
from nkilib.core.utils.common_types import QuantizationType  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg_sharding import CPCollectiveMode  # noqa: E402

try:
    from ergo_neuron.model import dcp_row_chunks
except ImportError:  # run from the source tree
    from contrib.models.ergo.src.model import dcp_row_chunks

W, H, D, BLOCK = 8, 8192, 128, 32
BF16 = ml_dtypes.bfloat16


def _run(rows, slots, kv="bf16", bound=True):
    rng = np.random.default_rng(1)
    fp8 = kv != "bf16"
    kvdt = ml_dtypes.float8_e4m3 if fp8 else BF16
    per_req = slots // BLOCK
    nb = 1 + rows * per_req
    k_shape = (nb, BLOCK // 2, D, 2) if kv == "fp8_packed" else (nb, BLOCK, D)
    kc = (rng.standard_normal(k_shape) * 0.5).astype(np.float32).astype(kvdt)
    vc = (rng.standard_normal((nb, BLOCK, D)) * 0.5).astype(np.float32).astype(kvdt)
    table = (1 + np.arange(rows * per_req, dtype=np.int32)).reshape(rows, per_req)
    # rows of very different lengths: a quarter, a half, all, and none of the local slots
    fill = np.array([slots // 4, slots // 2, slots - BLOCK, 0], np.float32)
    lf = fill[np.arange(rows) % 4].reshape(rows, 1)
    owner = (rng.random((rows, 1)) < 1 / W).astype(np.float32)
    half = D // 2
    kw = dict(
        X=(rng.standard_normal((rows, 1, H)) * 0.5).astype(BF16),
        X_hidden_dim_actual=H, rmsnorm_X_enabled=False, rmsnorm_X_eps=None, rmsnorm_X_gamma=None,
        W_qkv=(rng.standard_normal((H, 3 * D)) / H**0.5).astype(BF16), bias_qkv=None,
        quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None, input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=1e-6,
        rmsnorm_QK_pre_rope_W_Q=np.ones((1, D), BF16), rmsnorm_QK_pre_rope_W_K=np.ones((1, D), BF16),
        cos=np.ones((half, rows, 1), BF16), sin=np.zeros((half, rows, 1), BF16), rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=1e-6, rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False, active_blocks_table=table, K_cache=kc, V_cache=vc,
        attention_mask=np.broadcast_to(owner.reshape(1, rows, 1, 1), (1, rows, W, 1)).astype(np.float32).copy(),
        pos_ids=lf, sink=np.full((W, 1), -1e4, BF16), update_cache=False, kv_cache_update_idx=None,
        W_out=(rng.standard_normal((D, H)) / D**0.5).astype(BF16), bias_out=None,
        quantization_type_out=QuantizationType.NONE, weight_dequant_scale_out=None, input_dequant_scale_out=None,
        transposed_out=False, out_in_sb=False, softmax_scale=D**-0.5, CP=W,
        CP_replica_group=ncc.ReplicaGroup([list(range(W))]), CP_collective_mode=CPCollectiveMode.ALL_TO_ALL,
    )
    if bound:
        kw["max_context_len"] = np.array([int(lf.max())], np.int32)
    if fp8:
        kw.update(k_scale=np.ones((1, 1), np.float32), v_scale=np.ones((1, 1), np.float32),
                  fp8_packed=kv == "fp8_packed")
    kernel = StandaloneKernel(func=getattr(attention_block_tkg, "func", attention_block_tkg), target="trn2",
                              _enable_simulation=True)
    out = kernel(**kw)
    return np.asarray(out[0] if isinstance(out, (tuple, list)) else out, np.float32)


def _shapes(slots):
    seen = []
    for n in (1, 2, 4, 8):
        for c in dcp_row_chunks(n, 8, slots):
            if c not in seen:
                seen.append(c)
    return seen


@pytest.mark.parametrize("slots", [32768, 65536])
@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_packed"])
def test_flat_call_lowers_and_runs_at_every_planned_row_count(slots, kv):
    for rows in _shapes(slots):
        out = _run(rows, slots, kv)
        assert out.shape == (rows, H), (rows, out.shape)
        assert np.isfinite(out).all(), (rows, kv)

# SPDX-License-Identifier: Apache-2.0
"""The two switches that take static DMA descriptors out of the prefill graph keep the values.

``VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE``: the real QKV kernel runs in the NKI CPU simulator at the served width
(8,192 hidden, one query head and one KV head of 128) with both ways to load the hidden states; the outputs must be equal
bit for bit. ``VLLM_NEURON_CP_SEG_MAX``: the KV-parallel attention kernel with the limited segment is checked against the
exact reference of ``test_nki_sim_kernels``. The simulator shows values, not device time or device memory.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

import test_nki_sim_kernels as SK  # noqa: E402

import vllm_neuron.functional.attention.attention_segmented_cte as A  # noqa: E402

BF16 = ml_dtypes.bfloat16
SEG_ENV = "VLLM_NEURON_CP_SEG_MAX"


def _qkv(dma_transpose, hidden, weights, gamma_q, gamma_k, cos, sin):
    from nkilib.core.utils.common_types import NormType

    from vllm_neuron.functional.attention import qkv as Q

    kw = dict(
        hidden=hidden, qkv_weights=weights, d_head=128, num_q_heads=1, num_kv_heads=1,
        cos_cache=cos, sin_cache=sin, fused_rope=True, use_dma_transpose=dma_transpose,
        qk_norm_pre_rope_q_norm=NormType.RMS_NORM, qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
        qk_norm_pre_rope_eps=1e-6, qk_norm_pre_rope_q_gamma=gamma_q, qk_norm_pre_rope_k_gamma=gamma_k,
    )
    out = nki.multi_rank_simulate(Q._torch_compatible_qkv_kernel, world_size=1, per_rank_inputs=[((), kw)])[0]
    return np.asarray(out[0] if isinstance(out, (tuple, list)) else out, np.float32)


@pytest.mark.parametrize("rows", [256, 512])
def test_qkv_gives_the_same_bits_with_both_transposes(rows):
    rng = np.random.default_rng(rows)
    hidden = (rng.standard_normal((1, rows, 8192))).astype(np.float32).astype(BF16)
    weights = (rng.standard_normal((8192, 384)) * 8192**-0.5).astype(np.float32).astype(BF16)
    gq, gk = ((1 + 0.1 * rng.standard_normal((1, 128))).astype(np.float32).astype(BF16) for _ in range(2))
    angle = np.arange(rows)[:, None] * 10000.0 ** (-np.arange(64) / 64)[None, :]
    angle = np.concatenate([angle, angle], axis=1)
    cos, sin = (f(angle)[None].astype(np.float32).astype(BF16) for f in (np.cos, np.sin))
    dma = _qkv(True, hidden, weights, gq, gk, cos, sin)
    pe = _qkv(False, hidden, weights, gq, gk, cos, sin)
    assert np.isfinite(dma).all() and np.abs(dma).max() > 0.1
    assert np.array_equal(dma, pe), f"max difference {np.abs(dma - pe).max()}"
    # self-check: the comparison sees two swapped rows of the input
    swapped = hidden.copy()
    swapped[:, [3, 4]] = swapped[:, [4, 3]]
    assert not np.array_equal(dma, _qkv(False, swapped, weights, gq, gk, cos, sin))


@pytest.mark.parametrize("limit, seq, want", [
    (None, 2048, 2048), ("0", 2048, 2048), ("1024", 2048, 1024), ("1500", 2048, 1024), ("512", 2048, 512),
    ("4096", 2048, 2048), ("1024", 1536, 512), ("100", 2048, 512), ("1024", 100, 0),
])
def test_the_limit_picks_the_largest_segment_under_it(monkeypatch, limit, seq, want):
    if limit is None:
        monkeypatch.delenv(SEG_ENV, raising=False)
    else:
        monkeypatch.setenv(SEG_ENV, limit)
    assert A._get_cp_seg_size(seq) == want


@pytest.mark.parametrize("limit, want", [("0", 2048), ("1024", 1024), ("100", 512)])
def test_the_limit_is_traced_by_torch_compile(monkeypatch, limit, want):
    """The kernel wrapper runs inside the compiled model: the choice must trace without a graph break."""
    import torch

    monkeypatch.setenv(SEG_ENV, limit)
    torch._dynamo.reset()
    fn = torch.compile(lambda x: x * A._get_cp_seg_size(x.shape[0]), backend="eager", fullgraph=True)
    assert fn(torch.ones(2048))[0].item() == want


@pytest.mark.parametrize("prior", [0, 64])
def test_a_limited_segment_matches_the_reference(monkeypatch, prior):
    """One chunk of 1,024 rows in two segments of 512 instead of one of 1,024: the same attention."""
    monkeypatch.delenv(SEG_ENV, raising=False)
    assert SK._Case(2, prior, 1024).seg == 1024
    monkeypatch.setenv(SEG_ENV, "512")
    case = SK._Case(2, prior, 1024)
    assert case.seg == 512
    SK._check_against_reference(case, case.run(packed=False))


@pytest.mark.slow
@pytest.mark.parametrize("prior", [0, 256])
def test_a_served_chunk_in_two_segments_matches_the_reference(monkeypatch, prior):
    """The served shape: group of 8, a 2,048-token chunk, segments of 1,024."""
    monkeypatch.setenv(SEG_ENV, "1024")
    case = SK._Case(8, prior, 2048)
    assert case.seg == 1024
    SK._check_against_reference(case, case.run(packed=False))

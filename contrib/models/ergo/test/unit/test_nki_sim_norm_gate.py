# SPDX-License-Identifier: Apache-2.0
"""NKI simulator parity tests for fused Ergo RMSNorm + ResidualGate kernels (kernels/norm_gate.py)."""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

from contrib.models.ergo.src.kernels.norm_gate import (  # noqa: E402
    ergo_post_norm_gate_kernel,
    ergo_post_norm_gate_pre_norm_kernel,
    ergo_rmsnorm_kernel,
)
from contrib.models.ergo.src.model import rms_norm_fp32  # noqa: E402

EPS = 1e-6


@pytest.mark.parametrize("T", [1, 4, 12, 16, 32, 64, 130])
@pytest.mark.parametrize("in_bf16,out_bf16", [(False, False), (False, True), (True, False)])
def test_ergo_rmsnorm_kernel_parity(T, in_bf16, out_bf16):
    H = 512
    g = torch.Generator().manual_seed(T * 17 + int(in_bf16) * 3 + int(out_bf16))
    x = torch.randn((T, H), generator=g, dtype=torch.bfloat16 if in_bf16 else torch.float32) * 2.0
    w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.5 + 1.0

    ref = rms_norm_fp32(x, w.squeeze(0), EPS)
    if out_bf16:
        ref = ref.to(torch.bfloat16)

    x_np = x.numpy() if not in_bf16 else x.to(torch.float32).numpy()  # simulator accepts bf16 via ml_dtypes or torch
    got = nki.simulate(ergo_rmsnorm_kernel)(x=x, weight=w, eps=EPS, out_bf16=out_bf16)
    got_t = torch.as_tensor(got)
    assert got_t.shape == ref.shape and got_t.dtype == ref.dtype
    atol = 2e-2 if out_bf16 else 1e-5
    torch.testing.assert_close(got_t, ref, rtol=1e-3 if out_bf16 else 1e-5, atol=atol)


@pytest.mark.parametrize("T", [1, 12, 32, 64, 130])
@pytest.mark.parametrize("branch_bf16", [False, True])
def test_ergo_post_norm_gate_kernel_parity(T, branch_bf16):
    H = 512
    g = torch.Generator().manual_seed(T * 31 + int(branch_bf16))
    branch = torch.randn((T, H), generator=g, dtype=torch.bfloat16 if branch_bf16 else torch.float32) * 1.5
    residual = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    post_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0
    gate_a = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))
    gate_b = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))

    ref = gate_a * rms_norm_fp32(branch, post_w.squeeze(0), EPS) + gate_b * residual
    got = nki.simulate(ergo_post_norm_gate_kernel)(
        branch=branch, residual=residual, post_w=post_w, gate_a=gate_a, gate_b=gate_b, eps=EPS
    )
    got_t = torch.as_tensor(got)
    assert got_t.shape == ref.shape and got_t.dtype == torch.float32
    torch.testing.assert_close(got_t, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("T", [1, 12, 32, 64, 130])
def test_ergo_post_norm_gate_pre_norm_kernel_parity(T):
    H = 512
    g = torch.Generator().manual_seed(T * 47)
    branch = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    residual = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    post_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0
    gate_a = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))
    gate_b = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))
    pre_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0

    ref_hidden = gate_a * rms_norm_fp32(branch, post_w.squeeze(0), EPS) + gate_b * residual
    ref_normed = rms_norm_fp32(ref_hidden, pre_w.squeeze(0), EPS).to(torch.bfloat16)

    got_hidden, got_normed = nki.simulate(ergo_post_norm_gate_pre_norm_kernel)(
        branch=branch,
        residual=residual,
        post_w=post_w,
        gate_a=gate_a,
        gate_b=gate_b,
        pre_w=pre_w,
        eps=EPS,
    )
    torch.testing.assert_close(torch.as_tensor(got_hidden), ref_hidden, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.as_tensor(got_normed), ref_normed, rtol=1e-2, atol=2e-2)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("T", [16, 2048])
def test_norm_gate_birsim_production_shape(T):
    from nki.framework.compiled import StandaloneKernel

    H = 8192
    rng = np.random.default_rng(700 + T)
    branch = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    residual = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    post_w = (rng.standard_normal((1, H)).astype(np.float32) * 0.3 + 1.0)
    gate_a = (1.0 / (1.0 + np.exp(-rng.standard_normal((1, H))))).astype(np.float32)
    gate_b = (1.0 / (1.0 + np.exp(-rng.standard_normal((1, H))))).astype(np.float32)
    pre_w = (rng.standard_normal((1, H)).astype(np.float32) * 0.3 + 1.0)

    got_h, got_n = StandaloneKernel(
        func=ergo_post_norm_gate_pre_norm_kernel.func, target="trn2", _enable_simulation=True, lnc=2
    )(branch=branch, residual=residual, post_w=post_w, gate_a=gate_a, gate_b=gate_b, pre_w=pre_w, eps=EPS)
    ref_h = torch.from_numpy(gate_a) * rms_norm_fp32(
        torch.from_numpy(branch), torch.from_numpy(post_w).squeeze(0), EPS
    ) + torch.from_numpy(gate_b) * torch.from_numpy(residual)
    ref_n = rms_norm_fp32(ref_h, torch.from_numpy(pre_w).squeeze(0), EPS).to(torch.bfloat16)
    torch.testing.assert_close(torch.from_numpy(np.asarray(got_h, np.float32).copy()), ref_h, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        torch.from_numpy(np.asarray(got_n, np.float32).copy()).to(torch.bfloat16), ref_n, rtol=1e-2, atol=2e-2
    )


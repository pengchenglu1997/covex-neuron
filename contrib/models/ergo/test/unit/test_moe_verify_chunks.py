"""Speculative verify steps (33 to 128 tokens) take the decode kernel in 32-token chunks, not the dense path (CPU).

The decode kernel takes at most 32 tokens. A verify step has num_seqs x (K + 1) tokens: with K = 7 the batch-8 and
batch-16 graphs have 64 and 128, which used to fall to the dense-masked reference (every local expert on every
token, FP8 weights cast on each call). Here the kernel is replaced by the reference on its own <= 32 tokens, so the
test checks the chunking and the routing choice, not the kernel's arithmetic.
"""

import types

import pytest
import torch
from ergo_neuron import moe as M

H, I, E = 16, 24, 4


def _fake_moe(seed=0):
    g = torch.Generator().manual_seed(seed)
    fp8 = torch.float8_e4m3fn
    m = types.SimpleNamespace(
        num_local=E,
        num_experts=E,
        top_k=2,
        scale=1.0,
        eps=1e-6,
        tp_group=types.SimpleNamespace(world_size=1),
        router_weight=torch.randn(H, E, generator=g),
        router_bias=torch.zeros(E),
        up_weight=(torch.randn(E, H, I, generator=g) * 0.5).to(fp8),
        up_scale=torch.ones(E, I),
        down_weight=(torch.randn(E, I, H, generator=g) * 0.5).to(fp8),
        down_scale=torch.ones(E, H),
        expert_norm=torch.ones(E, H),
        shared_up=torch.randn(H, I, generator=g, dtype=torch.bfloat16) * 0.1,
        shared_down=torch.randn(I, H, generator=g, dtype=torch.bfloat16) * 0.1,
        kernel_calls=[],
    )

    def kernel(x, comb):
        # Stands in for the NKI decode kernel: its hard limit, then the reference math.
        assert x.shape[0] <= M._TKG_MAX_T, f"decode kernel got {x.shape[0]} tokens"
        m.kernel_calls.append(x.shape[0])
        return M.ErgoMoE._routed_reference(m, x, comb)

    m._routed_tkg = kernel
    m._routed_tkg_chunks = lambda x, comb: M.ErgoMoE._routed_tkg_chunks(m, x, comb)
    m._routed_reference = lambda x, comb: M.ErgoMoE._routed_reference(m, x, comb)
    m._routed_blocksparse = lambda x, comb: pytest.fail(
        "block-sparse path for a verify step"
    )
    return m


@pytest.mark.parametrize("num_seqs", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("k", [3, 7, 8])
def test_every_verify_size_of_the_launch_buckets_takes_a_kernel_path(num_seqs, k):
    T = num_seqs * (k + 1)
    path = M.moe_path(T)
    assert path != "reference"
    assert path == ("tkg" if T <= 32 else "tkg_chunks" if T < 129 else "blocksparse")
    assert M.moe_path(T, reference=True) == "reference"


@pytest.mark.parametrize("T", [33, 36, 64, 100, 128])
def test_chunked_decode_kernel_equals_the_dense_reference(T):
    m = _fake_moe()
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g, dtype=torch.bfloat16)
    w, ids = M.route(x, m.router_weight, m.router_bias, m.top_k, m.scale)
    comb = M.dense_routing(w, ids, E)
    got = M.ErgoMoE._routed_tkg_chunks(m, x, comb)
    ref = M.ErgoMoE._routed_reference(m, x, comb)
    assert m.kernel_calls == [min(32, T - i) for i in range(0, T, 32)]
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_forward_sends_a_64_token_verify_step_to_the_chunked_kernel(monkeypatch):
    monkeypatch.setattr(M, "_REFERENCE", False)
    m = _fake_moe(1)
    x = torch.randn(
        64, H, generator=torch.Generator().manual_seed(5), dtype=torch.bfloat16
    )
    mask = torch.ones(64, dtype=torch.bool)
    mask[60:] = False  # bucket padding routes nowhere
    routed, _ = M.ErgoMoE.forward(m, x, mask)
    assert m.kernel_calls == [32, 32]
    w, ids = M.route(x, m.router_weight, m.router_bias, m.top_k, m.scale)
    comb = M.dense_routing(w * mask.unsqueeze(1).to(w.dtype), ids, E)
    torch.testing.assert_close(
        routed, M.ErgoMoE._routed_reference(m, x, comb), rtol=0, atol=0
    )
    assert routed[60:].abs().max() == 0

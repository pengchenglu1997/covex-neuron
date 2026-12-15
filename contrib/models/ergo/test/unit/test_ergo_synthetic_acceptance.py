# SPDX-License-Identifier: Apache-2.0
"""CPU test: Ergo's verify step honours speculative_config ``rejection_sample_method``
"synthetic" (``synthetic_acceptance_length`` / ``synthetic_acceptance_rates``).

The rejection sampler runs inside Ergo's traced forward. Before this option was wired
in, Ergo called it without rates, so a synthetic launch was accepted by vLLM's config
check and silently ran with real acceptance. These tests build ``ErgoForCausalLM``
through its own ``__init__`` under a vLLM speculative config (decoder body, LM head and
sampler stubbed) and count the tokens a verify step emits.
"""

import types

import ergo_neuron.model as ergo_model
import pytest
import torch
from ergo_neuron.model import ErgoForCausalLM
from torch import nn
from vllm.config.speculative import SpeculativeConfig

H, V = 16, 64


class _Body(nn.Module):
    """Decoder stub returning random hidden states for the T verify tokens."""

    def __init__(self, config):
        super().__init__()
        self.aux_hidden_state_layers = []
        self.layers = [None] * 64

    def forward(self, input_ids, positions, md, rank, is_decode):
        return torch.randn(input_ids.shape[0], H), None


def _patch_construction(monkeypatch, cfg):
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(ergo_model, "ErgoModel", _Body)
    monkeypatch.setattr(
        ergo_model,
        "get_tp_group",
        lambda: types.SimpleNamespace(
            world_size=1, rank_in_group=0, device_group=None, all_gather=lambda x, dim: x
        ),
    )
    monkeypatch.setattr(
        ergo_model,
        "neuron_nn",
        types.SimpleNamespace(
            ColumnParallelLinear=lambda i, o, bias, dtype, gather_output, tp_group: nn.Linear(
                i, o, bias=False
            )
        ),
    )
    monkeypatch.setattr(ergo_model, "set_weight_loader", lambda *a, **k: None)
    monkeypatch.setattr(ergo_model, "sharding_weight_loader", lambda **k: None)
    monkeypatch.setattr(
        ergo_model,
        "Sampler",
        lambda cfg, process_group=None: (
            lambda logits, params, logit_mask=None, tp_rank=None: logits.argmax(-1).to(
                torch.int32
            )
        ),
    )


def _build(monkeypatch, **spec):
    """``ErgoForCausalLM`` built by its own ``__init__`` under a speculative config."""
    cfg = types.SimpleNamespace(speculative_config=types.SimpleNamespace(**spec))
    _patch_construction(monkeypatch, cfg)
    config = types.SimpleNamespace(
        hidden_size=H,
        vocab_size=V,
        num_hidden_layers=64,  # ErgoForCausalLM checks len(layer_types) == num_hidden_layers
        layer_types=["full_attention"] * 64,
        torch_dtype=torch.float32,
        neuron_config=types.SimpleNamespace(
            on_device_sampling_config=object(), max_logprobs=0, debug_logits_dir=None
        ),
    )
    return ErgoForCausalLM(config)


def _synthetic(k, al):
    return dict(
        rejection_sample_method="synthetic",
        synthetic_acceptance_rates=SpeculativeConfig._resolve_synthetic_acceptance_rates(
            k, None, al
        ),
    )


def _verify_step(lm, batch, k, g):
    """One verify step of ``batch`` rows x ``k`` drafts whose ids never equal the
    target's argmax (V is 64, the draft is the argmax + 1 mod V). Returns the
    accepted-token matrix."""
    T = batch * (k + 1)
    md = {"layers.0.self_attn": {"max_query_len": k + 1, "decode_token_threshold": 16}}
    # Drafts are built from the argmax the LM head will give for `hidden`.
    hidden = torch.randn(T, H, generator=g)
    target = lm.lm_head(hidden).argmax(-1).view(batch, k + 1)
    drafts = ((target[:, :k] + 1) % V).reshape(-1).to(torch.int32)
    lm.model.forward = lambda *a, **kw: (hidden, None)
    meta = types.SimpleNamespace(
        draft_token_ids=drafts,
        cu_num_draft_tokens=torch.arange(1, batch + 1) * k,
        max_spec_len=k,
    )
    out = lm(
        torch.zeros(T, dtype=torch.int32),
        positions=torch.arange(T),
        attn_metadata=md,
        sampling_positions=torch.arange(T),
        spec_decode_metadata=meta,
        rank=0,
    )
    return out[0] if isinstance(out, tuple) else out


def _mean_al(lm, k, steps=150, batch=256):
    g = torch.Generator().manual_seed(11)
    torch.manual_seed(12)
    total = 0
    for _ in range(steps):
        out = _verify_step(lm, batch, k, g)
        total += (out != -1).sum().item()
    return total / (steps * batch)


def test_the_factory_class_declares_support():
    from ergo_neuron.factory import ErgoForCausalLM as Factory

    assert Factory.supports_synthetic_acceptance is True


def test_the_platform_check_accepts_the_registered_ergo_target():
    from vllm_neuron.vllm.platform import NeuronPlatform

    spec = types.SimpleNamespace(
        method="dspark",
        num_speculative_tokens=7,
        rejection_sample_method="synthetic",
        synthetic_acceptance_rates=SpeculativeConfig._resolve_synthetic_acceptance_rates(
            8, None, 4.07
        ),
        enable_adaptive_verification=False,
    )
    cfg = types.SimpleNamespace(
        speculative_config=spec,
        model_config=types.SimpleNamespace(architectures=["ErgoForCausalLM"]),
    )
    NeuronPlatform._fit_dspark_synthetic_acceptance(cfg)
    assert len(spec.synthetic_acceptance_rates) == 7


def test_init_reads_the_synthetic_rates_from_the_config(monkeypatch):
    lm = _build(monkeypatch, **_synthetic(7, 4.07))
    assert lm._synthetic_conditional_rates[:3] == [1.0, 1.0, 1.0]
    assert lm._synthetic_conditional_rates[3] == pytest.approx(0.07)
    assert lm._synthetic_conditional_rates[4:] == [0.0, 0.0, 0.0]
    assert _build(monkeypatch, rejection_sample_method="standard")._synthetic_conditional_rates is None
    with pytest.raises(ValueError, match="requires"):
        _build(monkeypatch, rejection_sample_method="synthetic", synthetic_acceptance_rates=None)


@pytest.mark.parametrize("k,al", [(3, 3.06), (7, 4.07)])
def test_verify_step_emits_the_golden_acceptance_length(monkeypatch, k, al):
    """Drafts never match the target, so real acceptance would be 1.0 token per row."""
    mean = _mean_al(_build(monkeypatch, **_synthetic(k, al)), k)
    assert abs(mean - al) < 0.02, mean


@pytest.mark.parametrize("k", [3, 7])
def test_option_off_is_real_acceptance(monkeypatch, k):
    lm = _build(monkeypatch, rejection_sample_method="standard")
    assert _mean_al(lm, k, steps=20) == 1.0  # every draft is wrong: only the target token

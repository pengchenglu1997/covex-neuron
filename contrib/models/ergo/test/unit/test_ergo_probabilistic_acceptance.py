# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests: ErgoForCausalLM honours speculative_config
``draft_sample_method="probabilistic"`` with both ``"standard"`` and ``"block"``
rejection sampling, while keeping default ``"greedy"`` + ``"standard"`` untouched.
"""

from __future__ import annotations

import types

import ergo_neuron.model as ergo_model
import pytest
import torch
from ergo_neuron.model import ErgoForCausalLM
from torch import nn

H, V = 16, 48


class _Body(nn.Module):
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
            world_size=1,
            rank_in_group=0,
            device_group=None,
            all_gather=lambda x, dim: x,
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
    cfg = types.SimpleNamespace(speculative_config=types.SimpleNamespace(**spec))
    _patch_construction(monkeypatch, cfg)
    config = types.SimpleNamespace(
        hidden_size=H,
        vocab_size=V,
        num_hidden_layers=64,
        layer_types=["full_attention"] * 64,
        torch_dtype=torch.float32,
        neuron_config=types.SimpleNamespace(
            on_device_sampling_config=object(),
            max_logprobs=0,
            debug_logits_dir=None,
        ),
    )
    return ErgoForCausalLM(config)


def test_ergo_factory_declares_probabilistic_acceptance_support():
    from ergo_neuron.factory import ErgoForCausalLM as Factory

    assert Factory.supports_probabilistic_acceptance is True


@pytest.mark.parametrize("rejection_method", ["standard", "block"])
def test_platform_accepts_ergo_for_probabilistic_and_block_modes(rejection_method):
    from vllm_neuron.vllm.platform import NeuronPlatform

    spec = types.SimpleNamespace(
        method="dspark",
        num_speculative_tokens=3,
        draft_sample_method="probabilistic",
        rejection_sample_method=rejection_method,
        enable_adaptive_verification=False,
    )
    cfg = types.SimpleNamespace(
        speculative_config=spec,
        model_config=types.SimpleNamespace(architectures=["ErgoForCausalLM"]),
    )
    NeuronPlatform._validate_dspark_probabilistic_acceptance(cfg)


def test_platform_rejects_invalid_probabilistic_combinations(monkeypatch):
    import vllm_neuron.model.registry as registry
    from vllm_neuron.vllm.platform import NeuronPlatform

    with pytest.raises(ValueError, match="draft_sample_method"):
        NeuronPlatform._validate_dspark_probabilistic_acceptance(
            types.SimpleNamespace(
                speculative_config=types.SimpleNamespace(
                    method="dspark",
                    draft_sample_method="invalid_mode",
                    rejection_sample_method="standard",
                    enable_adaptive_verification=False,
                ),
                model_config=types.SimpleNamespace(architectures=["ErgoForCausalLM"]),
            )
        )

    with pytest.raises(ValueError, match="enable_adaptive_verification"):
        NeuronPlatform._validate_dspark_probabilistic_acceptance(
            types.SimpleNamespace(
                speculative_config=types.SimpleNamespace(
                    method="dspark",
                    draft_sample_method="probabilistic",
                    rejection_sample_method="standard",
                    enable_adaptive_verification=True,
                ),
                model_config=types.SimpleNamespace(architectures=["ErgoForCausalLM"]),
            )
        )

    toy_cls = type("Toy", (), {"supports_probabilistic_acceptance": False})
    monkeypatch.setattr(registry, "get_models", lambda: [("ToyForCausalLM", toy_cls)])
    with pytest.raises(ValueError, match="supports_probabilistic_acceptance"):
        NeuronPlatform._validate_dspark_probabilistic_acceptance(
            types.SimpleNamespace(
                speculative_config=types.SimpleNamespace(
                    method="dspark",
                    draft_sample_method="probabilistic",
                    rejection_sample_method="standard",
                    enable_adaptive_verification=False,
                ),
                model_config=types.SimpleNamespace(architectures=["ToyForCausalLM"]),
            )
        )


@pytest.mark.parametrize("golden_al", [3.01, 3.06])
def test_inferencex_synthetic_throughput_override_with_probabilistic_drafting(
    monkeypatch, golden_al
):
    """InferenceX throughput runs keep draft_sample_method='probabilistic' from the eval
    recipe while injecting rejection_sample_method='synthetic' and synthetic_acceptance_length."""
    from vllm.config.speculative import SpeculativeConfig
    from vllm_neuron.vllm.platform import NeuronPlatform

    k = 3
    rates = SpeculativeConfig._resolve_synthetic_acceptance_rates(8, None, golden_al)
    spec = types.SimpleNamespace(
        method="dspark",
        num_speculative_tokens=k,
        draft_sample_method="probabilistic",
        rejection_sample_method="synthetic",
        synthetic_acceptance_rates=rates,
        enable_adaptive_verification=False,
    )
    cfg = types.SimpleNamespace(
        speculative_config=spec,
        model_config=types.SimpleNamespace(architectures=["ErgoForCausalLM"]),
    )
    NeuronPlatform._fit_dspark_synthetic_acceptance(cfg)
    NeuronPlatform._validate_dspark_probabilistic_acceptance(cfg)
    assert len(spec.synthetic_acceptance_rates) == k

    lm = _build(
        monkeypatch,
        draft_sample_method="probabilistic",
        rejection_sample_method="synthetic",
        synthetic_acceptance_rates=spec.synthetic_acceptance_rates,
    )
    assert lm._use_probabilistic_rejection is False
    assert lm._synthetic_conditional_rates is not None

    g = torch.Generator().manual_seed(41)
    torch.manual_seed(42)
    steps, batch = 150, 256
    total_tokens = batch * (k + 1)
    md = {"layers.0.self_attn": {"max_query_len": k + 1, "decode_token_threshold": 16}}
    emitted = 0
    for _ in range(steps):
        hidden = torch.randn(total_tokens, H, generator=g)
        lm.model.forward = lambda *a, _h=hidden, **kw: (_h, None)
        target = lm.lm_head(hidden).argmax(-1).view(batch, k + 1)
        # Disjoint drafts so real acceptance would emit 1.0 token/row.
        drafts = ((target[:, :k] + 1) % V).reshape(-1).to(torch.int32)
        meta = types.SimpleNamespace(
            draft_token_ids=drafts,
            cu_num_draft_tokens=torch.arange(1, batch + 1) * k,
            max_spec_len=k,
        )
        raw = lm(
            torch.zeros(total_tokens, dtype=torch.int32),
            positions=torch.arange(total_tokens),
            attn_metadata=md,
            sampling_positions=torch.arange(total_tokens),
            spec_decode_metadata=meta,
            rank=0,
        )
        out = raw[0] if isinstance(raw, tuple) else raw
        emitted += (out != -1).sum().item()
    mean_al = emitted / (steps * batch)
    assert abs(mean_al - golden_al) < 0.02, (mean_al, golden_al)


@pytest.mark.parametrize("rejection_method", ["standard", "block"])
def test_ergo_verify_step_accepts_all_drafts_when_draft_matches_target_probs(
    monkeypatch, rejection_method
):
    lm = _build(
        monkeypatch,
        draft_sample_method="probabilistic",
        rejection_sample_method=rejection_method,
    )
    assert lm._use_probabilistic_rejection is True
    g = torch.Generator().manual_seed(31)
    torch.manual_seed(32)
    batch, k = 32, 3
    total_tokens = batch * (k + 1)
    md = {"layers.0.self_attn": {"max_query_len": k + 1, "decode_token_threshold": 16}}
    hidden = torch.randn(total_tokens, H, generator=g)
    lm.model.forward = lambda *a, **kw: (hidden, None)
    logits = lm.lm_head(hidden).view(batch, k + 1, V)
    target_probs = torch.softmax(logits[:, :k, :], dim=-1)
    # Pick non-argmax drafts sampled from target_probs; greedy matching would reject most of them,
    # whereas p == q probabilistic verification must accept 100% (AL == K + 1).
    drafts = torch.multinomial(target_probs.reshape(-1, V), 1, generator=g).view(
        batch, k
    ).to(torch.int32)
    meta = types.SimpleNamespace(
        draft_token_ids=drafts.reshape(-1),
        cu_num_draft_tokens=torch.arange(1, batch + 1) * k,
        max_spec_len=k,
    )
    params = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float32).expand(
        total_tokens, 3
    )
    raw = lm(
        torch.zeros(total_tokens, dtype=torch.int32),
        positions=torch.arange(total_tokens),
        attn_metadata=md,
        sampling_positions=torch.arange(total_tokens),
        sampling_params=params,
        spec_decode_metadata=meta,
        rank=0,
        draft_probs=target_probs,
    )
    out = raw[0] if isinstance(raw, tuple) else raw
    assert (out != -1).all()
    assert torch.equal(out[:, :k], drafts)


def test_default_greedy_mode_keeps_existing_sampler_path(monkeypatch):
    lm = _build(monkeypatch, draft_sample_method="greedy", rejection_sample_method="standard")
    assert lm._use_probabilistic_rejection is False

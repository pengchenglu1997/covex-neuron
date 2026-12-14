# SPDX-License-Identifier: Apache-2.0
"""CPU tests: synthetic acceptance in the on-device rejection sampler.

vLLM's speculative_config option ``rejection_sample_method: "synthetic"`` with
``synthetic_acceptance_length`` (or ``synthetic_acceptance_rates``) pins how many
draft tokens a verify step accepts, for throughput runs. Upstream (vLLM 0.32
``v1/sample/rejection_sampler.py``, kernels ``rejection_greedy_sample_kernel``)
draws one uniform per draft position, accepts position i iff ``u < c_i`` with
``c_i = p_i / p_{i-1}`` from the unconditional rates ``p``, stops at the first
reject, and adds the bonus token if every draft was accepted. The tests below
compare ``rejection_sampler`` with the exact distribution of that rule, and with
a plain-python copy of it that draws per position.
"""

import math
import types

import pytest
import torch
from vllm.config.speculative import SpeculativeConfig
from vllm.v1.spec_decode.utils import unconditional_to_conditional_rates

from vllm_neuron.nn.rejection_sampler import (
    fit_synthetic_rates,
    rejection_sampler,
    resolve_synthetic_conditional_rates,
)

V = 1000


def _meta(batch, k, g, agree=False):
    """A verify step: ``batch`` rows of ``k`` drafts. Returns (metadata, target ids).

    Target ids sit in ``[0, V)``; drafts equal the target at every position when
    ``agree`` and differ at every position otherwise."""
    target = torch.randint(0, V, (batch * (k + 1),), generator=g, dtype=torch.int32)
    t = target.view(batch, k + 1)[:, :k]
    drafts = (t if agree else (t + 1) % V).reshape(-1).contiguous()
    meta = types.SimpleNamespace(
        draft_token_ids=drafts,
        cu_num_draft_tokens=torch.arange(1, batch + 1) * k,
        max_spec_len=k,
    )
    return meta, target


def _emitted(out):
    """Tokens emitted per row (accepted drafts + the boundary or bonus token)."""
    return (out != -1).sum(dim=1)


def _cond(rates):
    return unconditional_to_conditional_rates(list(rates))


def _pmf(rates, k):
    """P(n accepted drafts = j), j = 0..k, from unconditional rates (non-increasing)."""
    p = list(rates) + [0.0]
    return [(p[j - 1] if j else 1.0) - p[j] for j in range(k)] + [rates[k - 1]]


def _run(rates, k, steps=200, batch=256, seed=0, agree=False):
    """Accepted-draft counts of ``steps * batch`` rows; returns the histogram 0..k."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    hist = torch.zeros(k + 1)
    for _ in range(steps):
        meta, target = _meta(batch, k, g, agree)
        n = _emitted(rejection_sampler(meta, target, synthetic_conditional_rates=_cond(rates))) - 1
        hist += torch.bincount(n, minlength=k + 1).float()
    return hist / hist.sum()


@pytest.mark.parametrize(
    "k,al", [(3, 3.06), (3, 2.5), (3, 4.0), (7, 4.07), (7, 4.2), (7, 1.85), (7, 8.0)]
)
def test_acceptance_length_option_pins_mean_and_support(k, al):
    """The golden-length schedule: n is floor(AL-1) or floor(AL-1)+1, mean AL."""
    rates = SpeculativeConfig._resolve_synthetic_acceptance_rates(k, None, al)
    freq = _run(rates, k)
    want = torch.tensor(_pmf(rates, k))
    mean_al = 1 + (freq * torch.arange(k + 1)).sum().item()
    assert abs(mean_al - al) < 0.02, (mean_al, al)
    assert (freq - want).abs().max() < 0.01, (freq, want)
    lo = math.floor(al - 1)
    support = set(torch.nonzero(freq).flatten().tolist())
    assert support <= {lo, lo + 1}, support


@pytest.mark.parametrize(
    "k,rates",
    [
        (3, [0.9, 0.58, 0.3]),
        (7, [1.0, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1]),
        (7, [0.7, 0.7, 0.7, 0.35, 0.35, 0.0, 0.0]),
    ],
)
def test_explicit_rates_match_the_unconditional_rates(k, rates):
    """``synthetic_acceptance_rates``: P(all of the first i+1 drafts accepted) = p_i,
    for rates that are not a step function (conditional rates strictly inside (0, 1))."""
    freq = _run(rates, k)
    want = torch.tensor(_pmf(rates, k))
    assert (freq - want).abs().max() < 0.01, (freq, want)
    p_emp = [freq[i + 1 :].sum().item() for i in range(k)]
    assert max(abs(a - b) for a, b in zip(p_emp, rates)) < 0.01


def test_matches_upstream_per_position_loop():
    """Same accepted-count histogram as a plain-python copy of the upstream kernel
    (one coin per position, accept iff coin < conditional rate)."""
    k, rates = 7, [1.0, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1]
    c = _cond(rates)
    gen = torch.Generator().manual_seed(5)
    n_rows = 51200
    u = torch.rand((n_rows, k), generator=gen)
    hist = torch.zeros(k + 1)
    for row in u.tolist():
        n = 0
        for pos in range(k):
            if row[pos] < c[pos]:
                n += 1
            else:
                break
        hist[n] += 1
    ref = hist / hist.sum()
    ours = _run(rates, k)
    assert (ours - ref).abs().max() < 0.012, (ours, ref)


def test_old_single_coin_on_conditional_rates_fails_these_tests():
    """Power check: one coin per row compared with the *conditional* rates (the scheme
    before this change) accepts two drafts with probability min(c_0, c_1) = 0.644 for
    rates 0.9, 0.58, 0.3, not p_1 = 0.58. That is 6x the 0.01 tolerance of
    ``test_explicit_rates_match_the_unconditional_rates``, so the test can fail."""
    rates = [0.9, 0.58, 0.3]
    c = _cond(rates)
    old_p_two = min(c[:2])
    assert old_p_two == pytest.approx(0.58 / 0.9)
    assert abs(old_p_two - rates[1]) > 0.05


def test_synthetic_ignores_draft_target_agreement():
    """Drafts that all disagree with the target are still accepted per the rates,
    and drafts that all agree are still rejected per the rates."""
    k = 7
    rates = SpeculativeConfig._resolve_synthetic_acceptance_rates(k, None, 4.07)
    wrong = _run(rates, k, steps=40, agree=False)
    right = _run(rates, k, steps=40, agree=True)
    want = torch.tensor(_pmf(rates, k))
    assert (wrong - want).abs().max() < 0.03
    assert (right - want).abs().max() < 0.03


def test_accepted_positions_emit_the_drafts_and_the_boundary_the_target():
    k, g = 7, torch.Generator().manual_seed(1)
    meta, target = _meta(64, k, g)
    rates = SpeculativeConfig._resolve_synthetic_acceptance_rates(k, None, 4.07)
    out = rejection_sampler(meta, target, synthetic_conditional_rates=_cond(rates))
    drafts = meta.draft_token_ids.view(-1, k)
    t = target.view(-1, k + 1)
    for b in range(64):
        n = int(_emitted(out)[b]) - 1
        assert out[b, :n].tolist() == drafts[b, :n].tolist()
        assert out[b, n].item() == t[b, n].item()  # target at the boundary / bonus
        assert (out[b, n + 1 :] == -1).all()


def test_all_accepted_and_none_accepted_are_exact():
    k, g = 7, torch.Generator().manual_seed(2)
    meta, target = _meta(128, k, g)
    ones = _cond([1.0] * k)
    zeros = _cond([0.0] * k)
    for _ in range(20):
        assert (_emitted(rejection_sampler(meta, target, synthetic_conditional_rates=ones)) == k + 1).all()
        assert (_emitted(rejection_sampler(meta, target, synthetic_conditional_rates=zeros)) == 1).all()


def test_each_step_draws_fresh_coins():
    """One row over 400 steps at AL 4.07 takes both counts: the coin is not frozen
    (a frozen coin would give the same count every step)."""
    k = 7
    rates = SpeculativeConfig._resolve_synthetic_acceptance_rates(k, None, 4.5)
    g = torch.Generator().manual_seed(3)
    torch.manual_seed(3)
    seen = []
    for _ in range(400):
        meta, target = _meta(1, k, g)
        out = rejection_sampler(meta, target, synthetic_conditional_rates=_cond(rates))
        seen.append(int(_emitted(out)[0]) - 1)
    assert set(seen) == {3, 4}
    assert 0.35 < seen.count(4) / len(seen) < 0.65  # frac(AL - 1) = 0.5


@pytest.mark.parametrize("k", [3, 7])
def test_option_off_matches_a_plain_greedy_reference(k):
    """Without rates: accept the prefix on which draft == target, then the target; the
    bonus token when all k agree (the verifier before this change)."""
    g = torch.Generator().manual_seed(4)
    for _ in range(50):
        batch = 16
        meta, target = _meta(batch, k, g, agree=True)
        d = meta.draft_token_ids.view(batch, k).clone()
        for b in range(batch):  # break agreement at a random position (or none)
            cut = int(torch.randint(0, k + 2, (1,), generator=g))
            if cut < k:
                d[b, cut] = (d[b, cut] + 7) % V
        meta.draft_token_ids = d.reshape(-1)
        out = rejection_sampler(meta, target)
        t = target.view(batch, k + 1)
        for b in range(batch):
            exp = []
            for j in range(k):
                if d[b, j] == t[b, j]:
                    exp.append(int(d[b, j]))
                else:
                    exp.append(int(t[b, j]))
                    break
            else:
                exp.append(int(t[b, k]))
            exp += [-1] * (k + 1 - len(exp))
            assert out[b].tolist() == exp


def test_fit_synthetic_rates():
    five = [1.0, 1.0, 1.0, 0.07, 0.0, 0.0, 0.0, 0.0]
    assert fit_synthetic_rates(five, 7) == five[:7]
    assert fit_synthetic_rates(five, 8) == five
    with pytest.raises(ValueError, match="cannot be reached"):
        fit_synthetic_rates([1.0, 1.0, 1.0, 1.0, 0.5], 3)
    with pytest.raises(ValueError, match="per-position rates"):
        fit_synthetic_rates([1.0, 0.5], 3)


def test_sampler_cuts_longer_rates_to_the_step_and_refuses_unreachable_ones():
    """K was lowered after vLLM resolved the rates: the sampler fits them or fails."""
    g = torch.Generator().manual_seed(6)
    meta, target = _meta(8, 7, g)
    eight = SpeculativeConfig._resolve_synthetic_acceptance_rates(8, None, 4.07)
    out = rejection_sampler(meta, target, synthetic_conditional_rates=_cond(eight))
    assert out.shape == (8, 8)
    nine = SpeculativeConfig._resolve_synthetic_acceptance_rates(8, None, 8.5)
    with pytest.raises(ValueError, match="cannot be reached"):
        rejection_sampler(meta, target, synthetic_conditional_rates=_cond(nine))


# -- the rates the sampler reads from the vLLM config ---------------------------------


def _config(**spec):
    return types.SimpleNamespace(speculative_config=types.SimpleNamespace(**spec))


def _patch_config(monkeypatch, cfg):
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)


def test_resolve_reads_the_speculative_config(monkeypatch):
    rates = SpeculativeConfig._resolve_synthetic_acceptance_rates(7, None, 4.07)
    _patch_config(
        monkeypatch,
        _config(rejection_sample_method="synthetic", synthetic_acceptance_rates=rates),
    )
    got = resolve_synthetic_conditional_rates()
    assert got == pytest.approx(_cond(rates))
    assert got[:3] == [1.0, 1.0, 1.0] and got[3] == pytest.approx(0.07)
    _patch_config(monkeypatch, _config(rejection_sample_method="standard"))
    assert resolve_synthetic_conditional_rates() is None
    _patch_config(monkeypatch, None)
    assert resolve_synthetic_conditional_rates() is None
    _patch_config(
        monkeypatch,
        _config(rejection_sample_method="synthetic", synthetic_acceptance_rates=None),
    )
    with pytest.raises(ValueError, match="requires"):
        resolve_synthetic_conditional_rates()


# -- the platform check -----------------------------------------------------------------


def _platform_cfg(k, al=None, rates=None, target_ok=True, adaptive=False, method="synthetic"):
    from vllm_neuron.vllm.platform import NeuronPlatform  # noqa: F401

    resolved = (
        SpeculativeConfig._resolve_synthetic_acceptance_rates(8, rates, al)
        if method == "synthetic"
        else None
    )
    spec = types.SimpleNamespace(
        method="dspark",
        num_speculative_tokens=k,
        rejection_sample_method=method,
        synthetic_acceptance_rates=resolved,
        enable_adaptive_verification=adaptive,
    )
    return types.SimpleNamespace(
        speculative_config=spec,
        model_config=types.SimpleNamespace(architectures=["ToyForCausalLM"]),
    )


def _toy_models(monkeypatch, supported):
    import vllm_neuron.model.registry as registry

    cls = type("Toy", (), {"supports_synthetic_acceptance": supported})
    monkeypatch.setattr(registry, "get_models", lambda: [("ToyForCausalLM", cls)])


def test_platform_cuts_the_rates_to_the_lowered_k(monkeypatch):
    from vllm_neuron.vllm.platform import NeuronPlatform

    _toy_models(monkeypatch, True)
    cfg = _platform_cfg(7, al=4.07)  # rates resolved for K=8, then K lowered to 7
    NeuronPlatform._fit_dspark_synthetic_acceptance(cfg)
    assert cfg.speculative_config.synthetic_acceptance_rates == [1, 1, 1, pytest.approx(0.07), 0, 0, 0]


def test_platform_refuses_unreachable_adaptive_and_unsupported_targets(monkeypatch):
    from vllm_neuron.vllm.platform import NeuronPlatform

    _toy_models(monkeypatch, True)
    with pytest.raises(ValueError, match="cannot be reached"):
        NeuronPlatform._fit_dspark_synthetic_acceptance(_platform_cfg(7, al=8.6))
    with pytest.raises(ValueError, match="adaptive"):
        NeuronPlatform._fit_dspark_synthetic_acceptance(_platform_cfg(8, al=4.07, adaptive=True))
    _toy_models(monkeypatch, False)
    with pytest.raises(ValueError, match="real acceptance"):
        NeuronPlatform._fit_dspark_synthetic_acceptance(_platform_cfg(8, al=4.07))


def test_platform_leaves_a_real_acceptance_config_alone(monkeypatch):
    from vllm_neuron.vllm.platform import NeuronPlatform

    _toy_models(monkeypatch, False)  # would refuse a synthetic config
    cfg = _platform_cfg(8, method="standard")
    NeuronPlatform._fit_dspark_synthetic_acceptance(cfg)
    assert cfg.speculative_config.synthetic_acceptance_rates is None

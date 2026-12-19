# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_DECODE_OPT_LEVEL: decode graphs at their own neuronx-cc level, nothing else changed.

Checked on CPU, through the runner's own resolver and the libtorch scope the compiler reads:
 - switch unset or empty: the model answers "no override" (None) for every graph, so the options
   that reach the compiler are the same object as before (byte-identical arguments);
 - switch set: the plain decode graph gets the base list with only its -O token changed; prefill,
   the encoder, an untagged graph and every other tag still get None;
 - the level the base already has gives None (no second list to hash);
 - a wrong value raises, at model construction and at resolve time;
 - --optimization-level given: a warning that the switch has no effect;
 - switch on without it: one warning that names the NEFF cache directory (a shared directory may
   serve or overwrite NEFFs of another level);
 - the model's own __init__ runs the check (tests build the model, so removing the call fails).

Not exercised here: the runner's load_model (it finds the policy by getattr on the model or its
_orig_mod; the tests rebuild the state it leaves) and any compile.
"""

import logging
import os
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest

import ergo_neuron.decode_opt as D
import ergo_neuron.model as M
from libtorch_neuronx_lite.compile.compiler_args import (
    apply_platform_compiler_args,
    apply_scoped_compiler_args,
    scoped_compiler_args,
)
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

ENV = "VLLM_NEURON_DECODE_OPT_LEVEL"
# The list the runner builds for a native-route server at the default level (neuron_model_runner.py).
BASE = [
    "--auto-cast=none",
    "--verbose=35",
    "-O2",
    "--internal-hlo2tensorizer-options=--enable-annotate-fsdp-cc=false --experimental-unsafe-fp8e4m3fn-as-fp8e4m3",
    "--internal-backend-options=--enable-nested-dynamic-loop",
]
GRAPH_TYPES = ["decode", "prefill", "encoder", "jf", "spec_verify", None]


def _runner(base=BASE):
    """The state load_model leaves on the runner when the model has a policy and no explicit level."""
    return types.SimpleNamespace(
        _per_graph_compiler_args=True,
        _compiler_args_policy=M.ErgoForCausalLM.compiler_args_for.__get__(types.SimpleNamespace()),
        compile_options={"compiler_args": list(base)},
    )


def _resolve(runner, graph_type):
    return NeuronModelRunner.resolve_graph_compiler_args(runner, graph_type)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_off_gives_no_override_for_every_graph(monkeypatch, raw):
    if raw is not None:
        monkeypatch.setenv(ENV, raw)
    assert D.decode_opt_level() is None
    runner = _runner()
    for graph_type in GRAPH_TYPES:
        assert _resolve(runner, graph_type) is None


def test_off_leaves_the_compiler_options_untouched(monkeypatch):
    """No scope value -> apply_scoped_compiler_args returns the very same options object."""
    runner = _runner()
    options = dict(runner.compile_options)
    for graph_type in GRAPH_TYPES:
        with scoped_compiler_args(_resolve(runner, graph_type)):
            assert apply_scoped_compiler_args(options) is options


def test_on_changes_only_the_decode_graph(monkeypatch):
    monkeypatch.setenv(ENV, "3")
    runner = _runner()
    decode = _resolve(runner, "decode")
    assert decode == [a if a != "-O2" else "-O3" for a in BASE]
    assert runner.compile_options["compiler_args"] == BASE  # the base list itself is not edited
    for graph_type in ("prefill", "encoder", "jf", "spec_verify", None):
        assert _resolve(runner, graph_type) is None


def test_on_reaches_the_compiler_options_for_decode_only(monkeypatch):
    monkeypatch.setenv(ENV, "3")
    runner = _runner()
    options = dict(runner.compile_options)
    with scoped_compiler_args(_resolve(runner, "decode")):
        seen = apply_platform_compiler_args(apply_scoped_compiler_args(options))["compiler_args"]
    assert "-O3" in seen and "-O2" not in seen
    with scoped_compiler_args(_resolve(runner, "prefill")):
        seen = apply_scoped_compiler_args(options)
    assert seen is options and "-O2" in seen["compiler_args"]


@pytest.mark.parametrize("level", ["1", "2", "3"])
def test_each_level_sets_that_token(monkeypatch, level):
    monkeypatch.setenv(ENV, level)
    args = D.compiler_args_for("decode", ["-O1", "--x"] if level != "1" else ["-O3", "--x"])
    assert args == [f"-O{level}", "--x"]


def test_level_already_in_base_gives_none(monkeypatch):
    monkeypatch.setenv(ENV, "2")
    assert D.compiler_args_for("decode", BASE) is None


def test_base_without_a_level_token_gets_one(monkeypatch):
    monkeypatch.setenv(ENV, "3")
    assert D.compiler_args_for("decode", ["--auto-cast=none"]) == ["--auto-cast=none", "-O3"]


@pytest.mark.parametrize("raw", ["0", "4", "O3", "-O3", "--O3", "03", "3.0", "three", "2,3"])
def test_wrong_value_raises(monkeypatch, raw):
    monkeypatch.setenv(ENV, raw)
    with pytest.raises(ValueError, match=ENV):
        D.decode_opt_level()
    with pytest.raises(ValueError, match=ENV):
        _resolve(_runner(), "decode")


def test_surrounding_blanks_are_accepted(monkeypatch):
    monkeypatch.setenv(ENV, " 3\n")
    assert D.decode_opt_level() == 3


def test_construction_check_raises_on_a_typo_before_weights_load(monkeypatch):
    monkeypatch.setenv(ENV, "O3")
    with pytest.raises(ValueError, match=ENV):
        M.ErgoForCausalLM._log_decode_opt_level(types.SimpleNamespace())


def _engine_config(monkeypatch, explicit):
    import vllm.config as vc

    cfg = types.SimpleNamespace(_neuron_optimization_level_explicit=explicit)
    monkeypatch.setattr(vc, "get_current_vllm_config", lambda: cfg)


def test_explicit_optimization_level_is_reported_as_overriding_the_switch(monkeypatch, caplog):
    monkeypatch.setenv(ENV, "3")
    _engine_config(monkeypatch, explicit=True)
    with caplog.at_level(logging.INFO, logger=M.logger.name):
        M.ErgoForCausalLM._log_decode_opt_level(types.SimpleNamespace())
    warned = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and "no effect" in warned[0].getMessage()


def test_switch_on_without_explicit_level_warns_about_the_cache_directory(monkeypatch, caplog):
    monkeypatch.setenv(ENV, "3")
    monkeypatch.setenv("TORCH_NEURONX_NEFF_CACHE_DIR", "/some/o3/cache")
    _engine_config(monkeypatch, explicit=False)
    with caplog.at_level(logging.INFO, logger=M.logger.name):
        M.ErgoForCausalLM._log_decode_opt_level(types.SimpleNamespace())
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1
    assert "-O3" in warned[0] and "empty TORCH_NEURONX_NEFF_CACHE_DIR" in warned[0]
    assert "/some/o3/cache" in warned[0]


def test_warning_names_an_unset_cache_directory(monkeypatch, caplog):
    monkeypatch.setenv(ENV, "2")
    monkeypatch.delenv("TORCH_NEURONX_NEFF_CACHE_DIR", raising=False)
    _engine_config(monkeypatch, explicit=False)
    with caplog.at_level(logging.INFO, logger=M.logger.name):
        M.ErgoForCausalLM._log_decode_opt_level(types.SimpleNamespace())
    assert any("unset" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def _build_model(monkeypatch):
    """ErgoForCausalLM built by its own __init__ (decoder body, LM head and sampler stubbed)."""
    from test_ergo_synthetic_acceptance import _build

    return _build(monkeypatch, rejection_sample_method="standard")


def test_model_construction_refuses_a_typo_before_weights_load(monkeypatch):
    monkeypatch.setenv(ENV, "O3")
    with pytest.raises(ValueError, match=ENV):
        _build_model(monkeypatch)


def test_model_construction_with_the_switch_off_is_silent_and_exposes_the_policy(monkeypatch, caplog):
    with caplog.at_level(logging.DEBUG, logger=M.logger.name):
        lm = _build_model(monkeypatch)
    assert not [r for r in caplog.records if "decode graphs compile" in r.getMessage()]
    assert lm.compiler_args_for("decode", None, BASE) is None


def test_model_built_with_the_switch_on_gives_the_decode_override_and_the_warning(monkeypatch, caplog):
    monkeypatch.setenv(ENV, "3")
    _engine_config(monkeypatch, explicit=False)
    with caplog.at_level(logging.INFO, logger=M.logger.name):
        lm = _build_model(monkeypatch)
    assert any(r.levelno == logging.WARNING and "-O3" in r.getMessage() for r in caplog.records)
    assert lm.compiler_args_for("decode", None, BASE) == [a if a != "-O2" else "-O3" for a in BASE]
    assert lm.compiler_args_for("prefill", None, BASE) is None


def test_switch_off_logs_nothing(monkeypatch, caplog):
    _engine_config(monkeypatch, explicit=False)
    with caplog.at_level(logging.DEBUG, logger=M.logger.name):
        M.ErgoForCausalLM._log_decode_opt_level(types.SimpleNamespace())
    assert not caplog.records

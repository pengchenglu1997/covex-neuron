# SPDX-License-Identifier: Apache-2.0
"""CPU tests: registration, config parsing and the factory's checks (no Neuron hardware, no weights)."""

import logging

import pytest

from ergo_neuron import ARCHS
from ergo_neuron.config import ErgoConfig, ErgoHFConfig
from ergo_neuron.factory import validate

# Abbreviated Amazon-FMR/Ergo config.json (as released: MXFP4 quantization_config, local_attention_window).
HF_CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "hidden_size": 8192,
    "num_hidden_layers": 8,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "local_attention_window": 512,
    "global_attention_every_n_layers": 4,
    "quantization_config": {"quant_method": "mxfp4"},
}


def hf_config():
    return ErgoHFConfig(**HF_CONFIG)


def test_vllm_registry_knows_the_architecture():
    from vllm import ModelRegistry

    for arch in ARCHS:
        assert arch in ModelRegistry.get_supported_archs()


def test_neuron_model_list_once():
    import ergo_neuron
    from vllm_neuron.model import registry

    ergo_neuron.register()  # a second call must not add a second entry
    entries = [name for name, _ in registry.get_models() if name in ARCHS]
    assert sorted(entries) == sorted(ARCHS)


def test_autoconfig_resolves_ergo():
    from transformers import AutoConfig

    assert isinstance(AutoConfig.for_model("ergo"), ErgoHFConfig)


def test_quantization_config_is_kept_away_from_vllm():
    cfg = hf_config()
    assert getattr(cfg, "quantization_config", None) is None
    assert cfg.ergo_quantization == {"quant_method": "mxfp4"}
    cfg.quantization_config = {"quant_method": "mxfp4"}  # what vLLM does after loading config.json
    assert getattr(cfg, "quantization_config", None) is None


def test_layer_types_and_window():
    cfg = ErgoConfig.from_configs(hf_config())
    assert cfg.sliding_window == 512
    # every 4th layer is global
    assert [cfg.is_sliding(i) for i in range(8)] == [True, True, True, False] * 2
    assert cfg.is_dense(0) and not cfg.is_dense(1)


def test_from_configs_passes_the_cache_config_to_validate(monkeypatch):
    import types

    import vllm.config
    import vllm.distributed.parallel_state as parallel_state

    import ergo_neuron.factory as factory
    import ergo_neuron.model as model
    import vllm_neuron.utils.hardware_config as hardware_config

    cache_config = types.SimpleNamespace(
        cache_dtype="fp8_e4m3", kv_cache_dtype_skip_layers=["sliding_window"]
    )
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config",
        lambda: types.SimpleNamespace(cache_config=cache_config),
    )
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: types.SimpleNamespace(world_size=64))
    monkeypatch.setattr(parallel_state, "get_dcp_group", lambda: types.SimpleNamespace(world_size=8))
    monkeypatch.setattr(hardware_config, "get_logical_nc_config", lambda: 2)
    calls = []
    monkeypatch.setattr(factory, "validate", lambda *args, **kwargs: calls.append((args, kwargs)))
    sentinel = object()
    monkeypatch.setattr(
        model.ErgoForCausalLM, "from_configs", classmethod(lambda cls, hf, nc: sentinel)
    )
    neuron_config = types.SimpleNamespace(fp8_packed_kv=True)
    assert factory.ErgoForCausalLM.from_configs(hf_config(), neuron_config) is sentinel
    assert len(calls) == 1
    kwargs = calls[0][1]
    assert kwargs["kv_cache_dtype"] == "fp8_e4m3"
    assert kwargs["kv_cache_dtype_skip_layers"] == ["sliding_window"]
    assert (kwargs["tp"], kwargs["dcp"], kwargs["lnc"], kwargs["fp8_packed_kv"]) == (64, 8, 2, True)


def test_model_declares_per_layer_kv_cache_dtypes():
    # The runner takes the --kv-cache-dtype-skip-layers path only for a model that declares it.
    from ergo_neuron.model import ErgoForCausalLM

    assert ErgoForCausalLM.supports_kv_cache_dtype_skip_layers is True


def test_validated_configuration_passes(caplog):
    with caplog.at_level(logging.WARNING):
        validate(hf_config(), tp=64, dcp=8, kv_cache_dtype="auto")
    assert "untested" not in caplog.text


@pytest.mark.parametrize("kv", ["fp8", "fp8_e4m3"])
def test_packed_fp8_kv_cache_with_bf16_sliding_layers_passes(kv, caplog):
    with caplog.at_level(logging.WARNING):
        validate(
            hf_config(), tp=64, dcp=8, kv_cache_dtype=kv, fp8_packed_kv=True,
            kv_cache_dtype_skip_layers=["sliding_window"],
        )
    assert "untested" not in caplog.text


@pytest.mark.parametrize("kv", ["fp8", "fp8_e4m3"])
@pytest.mark.parametrize("skip", [[], ["3", "7"]])
def test_fp8_kv_cache_on_sliding_layers_is_refused(kv, skip):
    # All-layer FP8 (or skipping only some indices) would put sliding-window KV in FP8.
    with pytest.raises(ValueError, match="--kv-cache-dtype-skip-layers sliding_window"):
        validate(
            hf_config(), tp=64, dcp=8, kv_cache_dtype=kv, fp8_packed_kv=True,
            kv_cache_dtype_skip_layers=skip,
        )


@pytest.mark.parametrize("skip", [[], ["sliding_window"]])
def test_bf16_kv_cache_ignores_skip_layers(skip):
    validate(hf_config(), tp=64, dcp=8, kv_cache_dtype="auto", kv_cache_dtype_skip_layers=skip)


@pytest.mark.parametrize("kv", ["fp8", "fp8_e4m3"])
def test_non_packed_fp8_kv_cache_is_refused(kv):
    with pytest.raises(ValueError, match="fp8_packed_kv"):
        validate(hf_config(), tp=64, dcp=8, kv_cache_dtype=kv)


@pytest.mark.parametrize("kv", ["fp8_e5m2", "int8"])
def test_other_kv_cache_dtypes_are_refused(kv):
    with pytest.raises(ValueError, match="--kv-cache-dtype auto"):
        validate(hf_config(), tp=64, dcp=8, kv_cache_dtype=kv, fp8_packed_kv=True)


@pytest.mark.parametrize("tp", [4, 48, 128])
def test_tp_that_does_not_fit_is_refused(tp):
    with pytest.raises(ValueError, match="--tensor-parallel-size"):
        validate(hf_config(), tp=tp, dcp=1, kv_cache_dtype="auto")


def test_dcp_that_does_not_divide_the_kv_group_is_refused():
    with pytest.raises(ValueError, match="--decode-context-parallel-size"):
        validate(hf_config(), tp=64, dcp=3, kv_cache_dtype="auto")


def test_untested_split_warns(caplog):
    with caplog.at_level(logging.WARNING):
        validate(hf_config(), tp=64, dcp=1, kv_cache_dtype="bfloat16")
    assert "untested" in caplog.text


def test_lnc_other_than_2_is_refused():
    with pytest.raises(ValueError, match="NEURON_LOGICAL_NC_CONFIG=2"):
        validate(hf_config(), tp=64, dcp=8, kv_cache_dtype="auto", lnc=1)


def test_global_layer_0_is_refused():
    cfg = ErgoHFConfig(**{**HF_CONFIG, "global_attention_every_n_layers": 1})
    with pytest.raises(ValueError, match="layer 0"):
        validate(cfg, tp=64, dcp=8, kv_cache_dtype="auto")

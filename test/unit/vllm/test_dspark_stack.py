# SPDX-License-Identifier: Apache-2.0
"""DSpark on the served stack (``VLLM_NEURON_DSPARK_STACK``): the start-up checks, the drafter's prefill shape, the
compile-cache key.

With the switch off every check keeps refusing speculation, as before. With it on, DSpark and only DSpark gets through
the split KV pool check, the ``--kv-cache-dtype-skip-layers`` check and the packed-prefill check.

    VLLM_NEURON_CPU_MODE=1 pytest test/unit/vllm/test_dspark_stack.py
"""

from types import SimpleNamespace

import pytest
from test_kv_cache_dtype_skip_layers import platform_config, validate_platform
from test_prefill_pack_runner import check as check_pack
from test_prefill_pack_runner import runner as pack_runner
from test_split_kv_pool import vllm_config_for_split

from vllm_neuron.utils import dspark_stack
from vllm_neuron.vllm import inductor_cache
from vllm_neuron.vllm.patches import split_kv_pool_patch as sp
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

DSPARK = SimpleNamespace(method="dspark")
OTHER = [SimpleNamespace(method="eagle"), SimpleNamespace(method="dflash"), SimpleNamespace(method="mtp")]


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    monkeypatch.delenv(dspark_stack.ENV, raising=False)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(dspark_stack.ENV, "1")


# -- the switch ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value,want", [(None, False), ("", False), ("0", False), ("off", False), ("1", True),
                                        (" TRUE ", True), ("on", True)])
def test_switch_values(monkeypatch, value, want):
    if value is not None:
        monkeypatch.setenv(dspark_stack.ENV, value)
    assert dspark_stack.enabled() is want


def test_a_bad_value_is_refused(monkeypatch):
    monkeypatch.setenv(dspark_stack.ENV, "maybe")
    with pytest.raises(ValueError, match="must be 1 or 0"):
        dspark_stack.enabled()


def test_the_envs_entry_agrees(monkeypatch):
    from vllm_neuron import envs

    assert envs.VLLM_NEURON_DSPARK_STACK is False
    monkeypatch.setenv(dspark_stack.ENV, "1")
    assert envs.VLLM_NEURON_DSPARK_STACK is True


def test_covers_only_dspark_and_only_while_on(on):
    assert dspark_stack.covers(DSPARK)
    assert not dspark_stack.covers(None)
    assert not any(dspark_stack.covers(spec) for spec in OTHER)


def test_covers_nothing_while_off():
    assert not dspark_stack.covers(DSPARK)


# -- the split KV pool ------------------------------------------------------------------------------------------


def test_split_pool_refuses_speculation_while_off():
    with pytest.raises(ValueError, match="speculative") as e:
        sp.validate_split_pool_config(vllm_config_for_split(speculative_config=DSPARK))
    assert dspark_stack.ENV in str(e.value)  # the message names the way out


def test_split_pool_takes_dspark_with_the_switch(on):
    sp.validate_split_pool_config(vllm_config_for_split(speculative_config=DSPARK))


@pytest.mark.parametrize("spec", OTHER, ids=lambda s: s.method)
def test_split_pool_keeps_refusing_the_other_methods(on, spec):
    with pytest.raises(ValueError, match="speculative"):
        sp.validate_split_pool_config(vllm_config_for_split(speculative_config=spec))


def test_split_pool_with_dspark_still_checks_the_rest(on):
    """The switch lifts the speculation refusal only: another connector is still refused with DSpark."""
    other = SimpleNamespace(kv_connector="NixlConnector", kv_connector_extra_config={})
    with pytest.raises(ValueError, match="CPU offloading connector"):
        sp.validate_split_pool_config(vllm_config_for_split(speculative_config=DSPARK, kv_transfer_config=other))


# -- --kv-cache-dtype-skip-layers ----------------------------------------------------------------------------------


def test_skip_layers_refuse_speculation_while_off():
    with pytest.raises(ValueError, match="speculative decoding"):
        validate_platform(platform_config(speculative=DSPARK))


def test_skip_layers_take_dspark_with_the_switch(on):
    validate_platform(platform_config(speculative=DSPARK))


@pytest.mark.parametrize("spec", OTHER, ids=lambda s: s.method)
def test_skip_layers_keep_refusing_the_other_methods(on, spec):
    with pytest.raises(ValueError, match="speculative decoding"):
        validate_platform(platform_config(speculative=spec))


def test_skip_layers_with_dspark_still_check_the_rest(on):
    with pytest.raises(ValueError, match="'mp' executor"):
        validate_platform(platform_config(speculative=DSPARK, backend="uni"))


# -- packed prefill ------------------------------------------------------------------------------------------------


def test_packed_prefill_refuses_speculation_while_off():
    with pytest.raises(RuntimeError, match="speculative decoding"):
        check_pack(pack_runner(pack=2), speculative_config=DSPARK)


def test_packed_prefill_takes_dspark_with_the_switch(on):
    check_pack(pack_runner(pack=2), speculative_config=DSPARK)


@pytest.mark.parametrize("spec", OTHER, ids=lambda s: s.method)
def test_packed_prefill_keeps_refusing_the_other_methods(on, spec):
    with pytest.raises(RuntimeError, match="speculative decoding"):
        check_pack(pack_runner(pack=2), speculative_config=spec)


def test_packed_prefill_with_dspark_still_checks_the_rest(on):
    with pytest.raises(RuntimeError, match="DCP"):
        check_pack(pack_runner(pack=2), speculative_config=DSPARK, _dcp_size=1)
    with pytest.raises(RuntimeError, match="multimodal"):
        check_pack(pack_runner(pack=2), speculative_config=DSPARK, supports_mm_inputs=True)


# -- the drafter's prefill graph ---------------------------------------------------------------------------------


@pytest.mark.parametrize("pack,slots", [(1, 1), (2, 2), (8, 8)])
def test_drafter_prefill_graph_takes_one_slot_per_packed_request(pack, slots):
    """The warm-up of the drafter's prefill graph and a packed step build the same shape: the target's prefill graph
    has ``pack`` request slots, and the drafter reads one last row, one sampled token and one ring slot per slot."""
    assert NeuronModelRunner._drafter_prefill_slots(SimpleNamespace(_pack=pack)) == slots


def test_both_drafter_warmup_sites_use_it():
    import inspect

    source = inspect.getsource(NeuronModelRunner)
    assert source.count("num_reqs=self._drafter_prefill_slots()") == 2


# -- the compile-cache key -----------------------------------------------------------------------------------------


def test_the_switch_is_in_the_compile_cache_key_only_while_on(monkeypatch):
    monkeypatch.delenv(dspark_stack.ENV, raising=False)
    assert dspark_stack.ENV not in inductor_cache._model_graph_switches()
    monkeypatch.setenv(dspark_stack.ENV, "0")
    assert inductor_cache._model_graph_switches() == {}
    monkeypatch.setenv(dspark_stack.ENV, "1")
    assert inductor_cache._model_graph_switches()[dspark_stack.ENV] == "1"

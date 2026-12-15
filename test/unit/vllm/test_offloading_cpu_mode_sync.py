# SPDX-License-Identifier: Apache-2.0
"""``_device_synchronize`` after a host-to-device load: skipped in CPU mode, called on a device."""

from vllm_neuron import envs
from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as connector


def test_cpu_mode_does_not_call_the_device_synchronize(monkeypatch):
    calls = []
    monkeypatch.setattr(connector, "_NEURON_SYNCHRONIZE", lambda: calls.append(1))
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    assert envs.VLLM_NEURON_CPU_MODE
    connector._device_synchronize()
    assert calls == []


def test_device_mode_calls_the_device_synchronize(monkeypatch):
    calls = []
    monkeypatch.setattr(connector, "_NEURON_SYNCHRONIZE", lambda: calls.append(1))
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "0")
    assert not envs.VLLM_NEURON_CPU_MODE
    connector._device_synchronize()
    assert calls == [1]


def test_no_synchronize_function_is_a_no_op(monkeypatch):
    monkeypatch.setattr(connector, "_NEURON_SYNCHRONIZE", None)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "0")
    connector._device_synchronize()

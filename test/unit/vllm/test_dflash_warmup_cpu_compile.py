"""DFlash/DSpark warm-up under CPU compile: no device read-back of the (meta) draft outputs.

CPU compile traces on the meta device, so the draft outputs hold no data and ``Tensor.cpu()`` raises
"Cannot copy out of meta tensor". The warm-up waits for the device with ``.cpu()`` only when async
scheduling is on; that wait is skipped under ``VLLM_NEURON_CPU_COMPILE`` and nowhere else.
"""

import types

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.vllm.spec_decode.dflash import DFlashProposer


class _CountingTensor(torch.Tensor):
    """A real tensor that counts ``.cpu()`` calls."""

    reads = 0

    def cpu(self, *args, **kwargs):
        type(self).reads += 1
        return super().cpu(*args, **kwargs)


def _proposer(async_scheduling: bool, draft_output):
    p = object.__new__(DFlashProposer)
    p.model = object()
    p.vllm_config = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(async_scheduling=async_scheduling)
    )
    p._build_synthetic_inputs = lambda num_tokens, num_reqs, device=None, spec_rows=False: {}
    p.propose = lambda **kwargs: draft_output
    return p


def _counting(n: int = 2):
    _CountingTensor.reads = 0
    return [torch.ones(3).as_subclass(_CountingTensor) for _ in range(n)]


def test_default_path_still_waits_on_every_output(monkeypatch):
    """CPU compile off, async scheduling on: each tensor output is read back, as before."""
    monkeypatch.setattr(envs, "VLLM_NEURON_CPU_COMPILE", False, raising=False)
    outs = _counting(2)
    _proposer(True, outs + ["not a tensor"]).warmup(4, 1, None)
    assert _CountingTensor.reads == 2


def test_default_path_without_async_scheduling_reads_nothing(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_NEURON_CPU_COMPILE", False, raising=False)
    outs = _counting(2)
    _proposer(False, outs).warmup(4, 1, None)
    assert _CountingTensor.reads == 0


def test_default_path_meta_output_still_raises(monkeypatch):
    """The guard is the flag, not a blanket try/except: without it a meta output fails as before."""
    monkeypatch.setattr(envs, "VLLM_NEURON_CPU_COMPILE", False, raising=False)
    meta = torch.empty(3, device="meta")
    with pytest.raises(NotImplementedError, match="meta tensor"):
        _proposer(True, [meta]).warmup(4, 1, None)


def test_cpu_compile_skips_the_read_back(monkeypatch):
    """CPU compile on, async scheduling on, meta outputs: warm-up returns and reads nothing."""
    monkeypatch.setattr(envs, "VLLM_NEURON_CPU_COMPILE", True, raising=False)
    meta = torch.empty(3, device="meta")
    _proposer(True, [meta, meta]).warmup(4, 1, None)  # raises without the guard
    outs = _counting(2)
    _proposer(True, outs).warmup(4, 1, None)
    assert _CountingTensor.reads == 0

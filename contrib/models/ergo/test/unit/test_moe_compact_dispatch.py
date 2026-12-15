# SPDX-License-Identifier: Apache-2.0
"""Which routed-expert path ``ErgoMoE.forward`` takes with the row-compaction switch (``VLLM_NEURON_ERGO_MOE_COMPACT``).

Off: today's dispatch (1..32 decode kernel, 33..128 decode kernel on 32-row chunks, 129+ block-sparse prefill kernel, or the rows
kernel when its own switch is on). On: 33..256 rows go to the compaction path; 1..32 and above 256 keep their paths;
the compaction switch wins over the rows-kernel switch; the reference flag wins over both. Stub object, no kernels run.
"""

import os
from types import SimpleNamespace

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch

from ergo_neuron import moe as M


def _path(T, monkeypatch, compact, rows=False, reference=False):
    monkeypatch.setattr(M, "_COMPACT", compact)
    monkeypatch.setattr(M, "_ROWS_KERNEL", rows)
    monkeypatch.setattr(M, "_REFERENCE", reference)
    calls = []
    s = SimpleNamespace(
        router_weight=torch.randn(16, 8), router_bias=torch.zeros(8), top_k=2, scale=1.0, num_experts=8,
        tp_group=SimpleNamespace(world_size=1), shared_up=torch.randn(16, 4).to(torch.bfloat16),
        shared_down=torch.randn(4, 16).to(torch.bfloat16),
    )
    for name in ("tkg", "tkg_chunks", "tkg_rows", "compacted", "blocksparse", "reference"):
        setattr(s, f"_routed_{name}", lambda x, comb, _n=name: calls.append(_n) or torch.zeros(x.shape[0], 16))
    M.ErgoMoE.forward(s, torch.randn(T, 16).to(torch.bfloat16))
    assert len(calls) == 1
    return calls[0]


def test_switch_defaults_off():
    assert M._COMPACT is False or os.environ.get("VLLM_NEURON_ERGO_MOE_COMPACT") == "1"


@pytest.mark.parametrize("T,expect", [(1, "tkg"), (32, "tkg"), (33, "tkg_chunks"), (128, "tkg_chunks"),
                                      (129, "blocksparse"), (256, "blocksparse"), (257, "blocksparse")])
def test_switch_off_keeps_todays_dispatch(T, expect, monkeypatch):
    assert _path(T, monkeypatch, compact=False) == expect


@pytest.mark.parametrize("T,expect", [(1, "tkg"), (32, "tkg"), (33, "compacted"), (96, "compacted"), (129, "compacted"),
                                      (256, "compacted"), (257, "blocksparse"), (2048, "blocksparse")])
def test_switch_on_sends_33_to_256_rows_to_compaction(T, expect, monkeypatch):
    assert _path(T, monkeypatch, compact=True) == expect


def test_compaction_wins_over_the_rows_switch(monkeypatch):
    assert _path(64, monkeypatch, compact=True, rows=True) == "compacted"
    assert _path(64, monkeypatch, compact=False, rows=True) == "tkg_rows"


def test_reference_flag_wins(monkeypatch):
    assert _path(64, monkeypatch, compact=True, reference=True) == "reference"

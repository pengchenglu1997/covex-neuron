# SPDX-License-Identifier: Apache-2.0
"""Which routed-expert path ``ErgoMoE.forward`` takes for each row count, with the rows-kernel switch off and on.

The switch (``VLLM_NEURON_ERGO_MOE_ROWS_KERNEL``) must leave today's dispatch untouched when off: 1..32 decode
kernel, 33..128 decode kernel on 32-row chunks, 129+ block-sparse prefill kernel. When on, 33..256 go to the single-pass kernel and
the other sizes keep their paths. Stub object, no kernels run: this checks the routing of the call only.
"""

import os
from types import SimpleNamespace

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch

from ergo_neuron import moe as M


def _stub(calls):
    s = SimpleNamespace(
        router_weight=torch.randn(16, 8), router_bias=torch.zeros(8), top_k=2, scale=1.0, num_experts=8,
        tp_group=SimpleNamespace(world_size=1), shared_up=torch.randn(16, 4).to(torch.bfloat16), shared_down=torch.randn(4, 16).to(torch.bfloat16),
    )
    for name in ("tkg", "tkg_chunks", "tkg_rows", "blocksparse", "reference"):
        setattr(s, f"_routed_{name}", lambda x, comb, _n=name: calls.append(_n) or torch.zeros(x.shape[0], 16))
    return s


def _path(T, rows_kernel, monkeypatch):
    monkeypatch.setattr(M, "_ROWS_KERNEL", rows_kernel)
    monkeypatch.setattr(M, "_REFERENCE", False)
    calls = []
    M.ErgoMoE.forward(_stub(calls), torch.randn(T, 16).to(torch.bfloat16))
    assert len(calls) == 1
    return calls[0]


@pytest.mark.parametrize("T,expect", [(1, "tkg"), (32, "tkg"), (33, "tkg_chunks"), (128, "tkg_chunks"),
                                      (129, "blocksparse"), (256, "blocksparse"), (257, "blocksparse"), (2048, "blocksparse")])
def test_switch_off_keeps_todays_dispatch(T, expect, monkeypatch):
    assert _path(T, False, monkeypatch) == expect


@pytest.mark.parametrize("T,expect", [(1, "tkg"), (32, "tkg"), (33, "tkg_rows"), (96, "tkg_rows"), (128, "tkg_rows"),
                                      (129, "tkg_rows"), (256, "tkg_rows"), (257, "blocksparse"), (2048, "blocksparse")])
def test_switch_on_sends_33_to_256_rows_to_the_rows_kernel(T, expect, monkeypatch):
    assert _path(T, True, monkeypatch) == expect


def test_reference_flag_wins_over_the_switch(monkeypatch):
    monkeypatch.setattr(M, "_ROWS_KERNEL", True)
    monkeypatch.setattr(M, "_REFERENCE", True)
    calls = []
    M.ErgoMoE.forward(_stub(calls), torch.randn(64, 16).to(torch.bfloat16))
    assert calls == ["reference"]

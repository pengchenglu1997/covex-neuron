# SPDX-License-Identifier: Apache-2.0
"""FP8 global prefill: dequantize only the blocks of the request's block table.

The BF16 prefill copy converts the whole per-core pool each layer and chunk. With
VLLM_NEURON_ERGO_FP8_PREFILL_GATHER=1 (ergo_neuron.model._FP8_PREFILL_GATHER) it converts
index_select(table) instead and remaps the table to arange. Checked on CPU:
 - the attention output through the torch fallback of segmented_attention_cp is bit-identical to
   the whole-pool path, with a prior, padding entries on the null block and a prefix-hit table;
 - forward_prefill hands the kernel a pool of the table's size and the arange table;
 - the FP8 -> BF16 conversion runs on the gathered rows only (make_fx graph), not on the pool;
 - a table at least as large as the pool, and the switch off, keep the whole-pool path;
 - negative entries stay negative and the graph traces with torch.compile(fullgraph=True).
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

import ergo_neuron.attention as M
import vllm_neuron.functional as NF
from test_fp8_prefill_bf16 import BS, D, FP8, H, _attn, _fp8, _global_attn, _Group, _prefill

NB = 64


@pytest.fixture
def gather_on(monkeypatch):
    monkeypatch.setattr(M, "_FP8_PREFILL_GATHER", True)


def _attention(a, k, v, table, n, prior):
    kb, vb, tab = a._prefill_bf16_cache_for(k, v, table)
    g = torch.Generator().manual_seed(4)
    q = torch.randn(1, n, D, generator=g).to(torch.bfloat16)
    return NF.segmented_attention_cp(
        q=q, k_cache=kb, v_cache=vb, block_tables=tab, prior_tokens=torch.full((1, 1), prior),
        block_size=BS, cp_rank=torch.zeros(1, 1, dtype=torch.int32), cp_world_size=1,
        cp_kv_cache_interleave_size=BS, cp_group=_Group(), scale=D**-0.5, tp_q=True, tp_out=True,
    ), kb.shape[0], tab


@pytest.mark.parametrize("n,prior,scale", [(40, 0, 1.0), (300, 0, 1.0), (520, 96, 2.0)])
def test_gathered_attention_equals_whole_pool(monkeypatch, n, prior, scale):
    k, v = _fp8((NB, H, BS // 2, D, 2), 2), _fp8((NB, H, BS, D), 3)
    # Blocks scattered over the pool; the request's tail is padded with the null block 0.
    used = (prior + n + BS - 1) // BS
    g = torch.Generator().manual_seed(5)
    ids = (torch.randperm(NB - 1, generator=g)[:used] + 1).to(torch.int32)
    table = torch.cat([ids, torch.zeros(3, dtype=torch.int32)]).view(1, -1)
    assert table.numel() < NB
    a = _attn(scale)
    monkeypatch.setattr(M, "_FP8_PREFILL_GATHER", False)
    whole, rows_whole, tab_whole = _attention(a, k, v, table, n, prior)
    monkeypatch.setattr(M, "_FP8_PREFILL_GATHER", True)
    gathered, rows_gather, tab_gather = _attention(a, k, v, table, n, prior)
    assert rows_whole == NB and rows_gather == table.numel()
    assert torch.equal(tab_whole, table)
    assert torch.equal(tab_gather, torch.arange(table.numel(), dtype=torch.int32).view_as(table))
    assert torch.equal(whole, gathered)


def test_forward_prefill_passes_the_gathered_pool(monkeypatch, gather_on):
    a = _global_attn()
    seen = _prefill(a, monkeypatch)  # the table in _prefill is [[2, 3]]; the pool has 12 blocks
    assert seen["k_cache"].shape[0] == seen["v_cache"].shape[0] == 2
    assert torch.equal(seen["block_tables"], torch.tensor([[0, 1]]))
    assert seen["k_cache"].dtype == torch.bfloat16 and seen["fp8_packed"] is False
    whole_k, _ = a._prefill_bf16_cache(a.k_cache, a.v_cache)
    assert torch.equal(seen["k_cache"], whole_k[[2, 3]])  # the same rows, after the prefill's write


def test_conversion_runs_on_the_gathered_rows_only(gather_on):
    k, v = _fp8((NB, H, BS // 2, D, 2), 2), _fp8((NB, H, BS, D), 3)
    table = torch.tensor([[5, 9, 0]], dtype=torch.int32)
    a = _attn()
    gm = make_fx(lambda kk, vv, t: a._prefill_bf16_cache_for(kk, vv, t))(k, v, table)
    sel = [n for n in gm.graph.nodes if "index_select" in str(n.target)]
    conv = [n for n in gm.graph.nodes if "_to_copy" in str(n.target) and n.kwargs.get("dtype") == torch.bfloat16]
    assert len(sel) == 2 and len(conv) == 2
    for n in conv:  # every FP8 -> BF16 convert sees 3 blocks, never the 64 of the pool
        assert n.meta["val"].shape[0] == 3, n.meta["val"].shape


@pytest.mark.parametrize("n_table", [NB, NB + 5])
def test_table_as_large_as_the_pool_keeps_the_whole_pool(gather_on, n_table):
    k, v = _fp8((NB, H, BS // 2, D, 2), 2), _fp8((NB, H, BS, D), 3)
    table = torch.zeros(1, n_table, dtype=torch.int32)
    kb, vb, tab = _attn()._prefill_bf16_cache_for(k, v, table)
    assert kb.shape[0] == NB and tab is table


def test_switch_off_keeps_the_whole_pool(monkeypatch):
    monkeypatch.setattr(M, "_FP8_PREFILL_GATHER", False)
    k, v = _fp8((NB, H, BS // 2, D, 2), 2), _fp8((NB, H, BS, D), 3)
    table = torch.tensor([[5, 9]], dtype=torch.int32)
    kb, vb, tab = _attn()._prefill_bf16_cache_for(k, v, table)
    assert kb.shape[0] == NB and tab is table


def test_negative_entries_stay_negative_and_gather_row_zero(gather_on):
    k, v = _fp8((NB, H, BS // 2, D, 2), 2), _fp8((NB, H, BS, D), 3)
    table = torch.tensor([[7, -1, 9]], dtype=torch.int32)
    kb, vb, tab = _attn()._prefill_bf16_cache_for(k, v, table)
    assert tab.tolist() == [[0, -1, 2]] and tab.dtype == torch.int32
    whole_k, _ = _attn()._prefill_bf16_cache(k, v)
    assert torch.equal(kb[0], whole_k[7]) and torch.equal(kb[2], whole_k[9])


def test_traces_with_fullgraph(gather_on):
    k, v = _fp8((NB, H, BS // 2, D, 2), 2), _fp8((NB, H, BS, D), 3)
    table = torch.tensor([[5, 9, 0]], dtype=torch.int32)
    a = _attn()
    fn = torch.compile(lambda kk, vv, t: a._prefill_bf16_cache_for(kk, vv, t), backend="eager", fullgraph=True)
    kb, vb, tab = fn(k, v, table)
    ref = a._prefill_bf16_cache_for(k, v, table)
    assert torch.equal(kb, ref[0]) and torch.equal(vb, ref[1]) and torch.equal(tab, ref[2])

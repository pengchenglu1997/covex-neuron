# SPDX-License-Identifier: Apache-2.0
"""FP8 global KV: BF16 prefill read and the one-pass decode K write.

Device background (trn2, 2026-12-13): with the packed FP8 global cache, every prompt past the
first 256 tokens produced a degenerate first token, while prompts of 97-263 tokens (GSM8K) were
right and BF16 found every needle. Prefill of a global layer reads the cache through the
KV-parallel segmented kernel; ErgoAttention now hands it a BF16 standard-layout copy of the
cache (the BF16 kernel read), with the same values the packed-FP8 read dequantizes to.

Checked here on CPU:
 - the BF16 copy equals the un-swizzled FP8 cache converted to BF16 (divided by a scale != 1);
 - forward_prefill's DCP branch passes that copy, fp8_packed=False and no dequant scales to
   segmented_attention_cp, and the switch off restores the packed-FP8 call;
 - through the torch fallback of segmented_attention_cp, the BF16 copy and the packed FP8 cache
   give the same attention output;
 - the one-pass K write is byte-identical to the two-pass write for decode rows (distinct
   slots, plus padding and non-owned rows on block 0), through _write_kv on a uint8 carrier.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn as nn

import ergo_neuron.attention as M
import vllm_neuron.functional as NF
from ergo_neuron.model import ErgoAttention
from vllm_neuron.functional.attention.attention_segmented_cte import _decode_packed_to_unpacked

FP8 = torch.float8_e4m3fn
NB, H, BS, D = 12, 1, 32, 128
HID = 256


def _fp8(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * 4).clamp(-200, 200).to(FP8)


def _attn(scale=1.0):
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.dtype = torch.bfloat16
    a.k_scale_float = a.v_scale_float = scale
    return a


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_bf16_copy_is_the_unswizzled_dequantized_cache(scale):
    k = _fp8((NB, H, BS // 2, D, 2), 0)
    v = _fp8((NB, H, BS, D), 1)
    kb, vb = _attn(scale)._prefill_bf16_cache(k, v)
    assert kb.dtype == vb.dtype == torch.bfloat16
    assert tuple(kb.shape) == tuple(vb.shape) == (NB, H, BS, D)
    want_k = (_decode_packed_to_unpacked(k).to(torch.float32) / scale).to(torch.bfloat16)
    want_v = (v.to(torch.float32) / scale).to(torch.bfloat16)
    assert torch.equal(kb, want_k) and torch.equal(vb, want_v)
    # Position 2j is lane 0 and 2j + 1 lane 1 of slot j.
    assert torch.equal(kb[3, 0, 6], (k[3, 0, 3, :, 0].to(torch.float32) / scale).to(torch.bfloat16))
    assert torch.equal(kb[3, 0, 7], (k[3, 0, 3, :, 1].to(torch.float32) / scale).to(torch.bfloat16))


# -- forward_prefill hands the BF16 copy to segmented_attention_cp -------------------------


class _Group:
    """A one-rank DCP group: the collectives are identities."""

    ranks = [0]

    def __init__(self):
        self.rank_in_group_tensor = torch.zeros(1, dtype=torch.int32)

    def all_gather(self, x, dim=0):
        return x

    def reduce_scatter(self, x, dim=0):
        return x


def _global_attn():
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.layer_name = "layers.5.self_attn"
    a.head_dim, a.hidden_size, a.dtype = D, HID, torch.bfloat16
    a.scaling, a.eps = D**-0.5, 1e-6
    a.sliding_window = None
    a.world_size, a.tp_group = 1, None
    a.num_heads_per_rank = a.num_kv_groups = 1
    a.num_kv_heads_per_rank = 1
    a.q_size, a.kv_size = D, D
    a.qkv_split = [a.q_size, a.q_size + D]
    a.dcp_size, a.dcp_group = 2, _Group()  # > 1: the DCP branch
    g = torch.Generator().manual_seed(1)
    a.qkv_proj_weight = nn.Parameter((torch.randn(HID, 3 * D, generator=g) / 16).bfloat16())
    a.o_proj_weight = nn.Parameter((torch.randn(D, HID, generator=g) / 11).bfloat16())
    a.q_norm_weight = nn.Parameter(torch.ones(D, dtype=torch.bfloat16))
    a.k_norm_weight = nn.Parameter(torch.ones(D, dtype=torch.bfloat16))
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.k_scale_float = a.v_scale_float = 1.0
    a.k_dequant = a.v_dequant = torch.ones(128, 1)
    raw = torch.zeros(NB * 2 * BS * D, dtype=torch.uint8)
    t = torch.from_dlpack(raw).view(2, NB, H, BS, D)
    a._kv_view = (FP8, True)
    a.k_cache, a.v_cache = t[0].view(NB, H, BS // 2, D, 2), t[1]
    a.fp8_packed = True
    return a


def _prefill(a, monkeypatch):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        S = kw["q"].shape[1]
        return torch.zeros(kw["q"].shape[0], D, S, dtype=torch.bfloat16)

    monkeypatch.setattr(NF, "segmented_attention_cp", fake)
    T = 40
    h = torch.randn(T, HID, dtype=torch.bfloat16)
    cos, sin = torch.ones(T, D, dtype=torch.bfloat16), torch.zeros(T, D, dtype=torch.bfloat16)
    md = {"slot_mapping": torch.arange(T) + 2 * BS, "block_size": BS, "kv_segment_size": 2048,
          "block_table_tensor": torch.tensor([[2, 3]]), "cached_seq_len": torch.zeros(1, 1, dtype=torch.long)}
    a.forward_prefill(h, (cos, sin), {a.layer_name: md})
    return seen


def test_prefill_passes_the_bf16_copy(monkeypatch):
    a = _global_attn()
    seen = _prefill(a, monkeypatch)
    assert seen["fp8_packed"] is False and seen["k_scale"] is None and seen["v_scale"] is None
    assert seen["k_cache"].dtype == seen["v_cache"].dtype == torch.bfloat16
    kb, vb = a._prefill_bf16_cache(a.k_cache, a.v_cache)  # after the prefill's own write
    assert torch.equal(seen["k_cache"], kb) and torch.equal(seen["v_cache"], vb)
    assert seen["k_cache"].abs().sum() > 0, "the copy is taken after the prefill wrote its K"


def test_switch_off_restores_the_packed_fp8_call(monkeypatch):
    monkeypatch.setattr(M, "_FP8_PREFILL_BF16", False)
    a = _global_attn()
    seen = _prefill(a, monkeypatch)
    assert seen["fp8_packed"] is True
    assert seen["k_cache"].dtype == FP8 and seen["k_cache"].dim() == 5
    assert seen["k_scale"] is a.k_dequant and seen["v_scale"] is a.v_dequant


@pytest.mark.parametrize("n,prior", [(40, 0), (300, 0), (520, 96)])
def test_fallback_attention_same_for_bf16_copy_and_packed_fp8(n, prior):
    """The torch fallback dequantizes the packed cache itself; the BF16 copy must give its output."""
    nb = 40
    k = _fp8((nb, H, BS // 2, D, 2), 2)
    v = _fp8((nb, H, BS, D), 3)
    kb, vb = _attn()._prefill_bf16_cache(k, v)
    g = torch.Generator().manual_seed(4)
    q = torch.randn(1, n, D, generator=g).to(torch.bfloat16)
    table = torch.arange(1, nb).view(1, -1).to(torch.int32)
    common = dict(q=q, block_tables=table, prior_tokens=torch.full((1, 1), prior), block_size=BS,
                  cp_rank=torch.zeros(1, 1, dtype=torch.int32), cp_world_size=1, cp_kv_cache_interleave_size=BS,
                  cp_group=_Group(), scale=D**-0.5, tp_q=True, tp_out=True)
    out_fp8 = NF.segmented_attention_cp(k_cache=k, v_cache=v, fp8_packed=True,
                                        k_scale=torch.ones(128, 1), v_scale=torch.ones(128, 1), **common)
    out_bf16 = NF.segmented_attention_cp(k_cache=kb, v_cache=vb, fp8_packed=False, **common)
    assert out_fp8.shape == out_bf16.shape
    assert torch.allclose(out_fp8.float(), out_bf16.float(), atol=2e-2, rtol=2e-2), (
        (out_fp8.float() - out_bf16.float()).abs().max()
    )


# -- the one-pass decode K write -----------------------------------------------------------


def _decode_rows(n_req, seed):
    """One token per request in its own block (> 0), plus non-owned / padding rows on block 0."""
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randperm(NB - 1, generator=g)[:n_req] + 1
    pos = torch.randint(0, BS, (n_req,), generator=g)
    dead = torch.randint(0, 3, (1,), generator=g).item() + 1
    blocks = torch.cat([blocks, torch.zeros(dead, dtype=torch.long)])
    pos = torch.cat([pos, torch.zeros(dead, dtype=torch.long)])
    perm = torch.randperm(blocks.shape[0], generator=g)
    return blocks[perm], pos[perm]


@pytest.mark.parametrize("seed", range(40))
def test_one_pass_k_write_is_byte_identical(seed):
    n_req = 1 + seed % 9
    blocks, pos = _decode_rows(n_req, seed)
    heads = torch.zeros_like(blocks)
    g = torch.Generator().manual_seed(100 + seed)
    start = torch.randint(0, 256, (NB, H, BS // 2, D, 2), generator=g, dtype=torch.uint8)
    rows = torch.randint(0, 256, (blocks.shape[0], D), generator=g, dtype=torch.uint8)
    old, new = start.clone(), start.clone()
    M._write_packed_k_bytes(old, rows, blocks, heads, pos)
    M._write_packed_k_bytes_one_pass(new, rows, blocks, heads, pos)
    assert torch.equal(old, new)
    assert not torch.equal(old, start)


def _u8(packed=True):
    raw = torch.zeros(NB * 2 * BS * D, dtype=torch.uint8)
    t = torch.from_dlpack(raw).view(2, NB, H, BS, D)
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank, a.head_dim = H, D
    a._kv_view = (FP8, packed)
    a.k_cache, a.v_cache = t[0].view(NB, H, BS // 2, D, 2), t[1]
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.fp8_packed = packed
    return a, raw


def test_decode_steps_through_write_kv_match_the_two_pass_write():
    two, raw2 = _u8()
    one, raw1 = _u8()
    g = torch.Generator().manual_seed(7)
    # Three requests decoding token by token in blocks 2, 5, 9 (odd and even positions), one
    # padding row (-1) and the prefill of their first 5 tokens through the two-pass write.
    pre = torch.cat([torch.arange(5) + b * BS for b in (2, 5, 9)])
    k = torch.randn(1, pre.shape[0], D, generator=g).bfloat16()
    for a in (two, one):
        ErgoAttention._write_kv(a, k, k, pre, BS)
    for step in range(5, 14):
        slots = torch.tensor([2 * BS + step, -1, 5 * BS + step, 9 * BS + step])
        k = torch.randn(1, 4, D, generator=g).bfloat16()
        v = torch.randn(1, 4, D, generator=g).bfloat16()
        ErgoAttention._write_kv(two, k, v, slots, BS, False, one_row_per_slot=False)
        ErgoAttention._write_kv(one, k, v, slots, BS, False, one_row_per_slot=True)
        assert torch.equal(raw1, raw2), f"step {step}"
    assert raw1.any()


# -- the traced graphs (dynamo fullgraph, as the server compiles them) ----------------------


def test_prefill_with_the_bf16_copy_traces_fullgraph(monkeypatch):
    def fake(**kw):  # depends on the caches it is given, so the copy stays in the graph
        S = kw["q"].shape[1]
        c = kw["k_cache"].float().mean() + kw["v_cache"].float().mean()
        return (kw["q"].transpose(1, 2).float() * c).to(torch.bfloat16)

    monkeypatch.setattr(NF, "segmented_attention_cp", fake)
    a = _global_attn()
    T = 40
    h = torch.randn(T, HID, dtype=torch.bfloat16)
    cos, sin = torch.ones(T, D, dtype=torch.bfloat16), torch.zeros(T, D, dtype=torch.bfloat16)
    slot = torch.arange(T) + 2 * BS
    table = torch.tensor([[2, 3]], dtype=torch.int32)
    prior = torch.zeros(1, 1, dtype=torch.long)

    def run(h, cos, sin, slot, table, prior):
        md = {"slot_mapping": slot, "block_size": BS, "kv_segment_size": 2048,
              "block_table_tensor": table, "cached_seq_len": prior}
        return a.forward_prefill(h, (cos, sin), {a.layer_name: md})

    eager = run(h, cos, sin, slot, table, prior)
    a2 = _global_attn()
    a = a2
    traced = torch.compile(run, fullgraph=True, backend="aot_eager")(h, cos, sin, slot, table, prior)
    assert torch.allclose(eager.float(), traced.float(), atol=1e-2)


def test_one_pass_decode_write_traces_fullgraph():
    one, raw1 = _u8()
    two, raw2 = _u8()
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    k = torch.randn(1, 4, D).bfloat16()

    def write(a, k, slots, flag):
        ErgoAttention._write_kv(a, k, k, slots, BS, False, one_row_per_slot=flag)
        return a._k_store.sum(dtype=torch.int64)

    torch.compile(write, fullgraph=True, backend="aot_eager")(one, k, slots, True)
    write(two, k, slots, False)
    assert torch.equal(raw1, raw2)


# -- a plain FP8 cache on its own buffer (VLLM_NEURON_FP8_KV_CARRIER=separate_fp8) -------------


def _fp8_own():
    """The separate_fp8 binding: own uint8 bytes viewed as FP8 outside the graph, no carrier."""
    raw = torch.zeros(NB * 2 * BS * D, dtype=torch.uint8)
    t = raw.view(FP8).view(2, NB, H, BS, D)
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank, a.head_dim = H, D
    a._kv_view = None
    a.k_cache, a.v_cache = t[0].view(NB, H, BS // 2, D, 2), t[1]
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.fp8_packed = True
    return a, raw


@pytest.mark.parametrize("one_pass", [True, False])
def test_plain_fp8_cache_holds_the_bytes_of_the_uint8_carrier(one_pass, monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_ONE_PASS", one_pass)
    car, raw_c = _u8()
    own, raw_o = _fp8_own()
    assert own.k_cache.dtype == FP8 and own.v_cache.dtype == FP8
    g = torch.Generator().manual_seed(11)
    pre = torch.cat([torch.arange(5) + b * BS for b in (2, 5, 9)] + [torch.arange(3, 8) + 7 * BS])  # odd chunk start
    k = torch.randn(1, pre.shape[0], D, generator=g).bfloat16() * 3
    v = torch.randn(1, pre.shape[0], D, generator=g).bfloat16() * 3
    for a in (car, own):
        ErgoAttention._write_kv(a, k, v, pre, BS)
    assert torch.equal(raw_o, raw_c), "prefill rows"
    for step in range(5, 14):
        slots = torch.tensor([2 * BS + step, -1, 5 * BS + step, 9 * BS + step, 0])
        k = torch.randn(1, 5, D, generator=g).bfloat16() * 3
        v = torch.randn(1, 5, D, generator=g).bfloat16() * 3
        ErgoAttention._write_kv(car, k, v, slots, BS, False, one_row_per_slot=False)
        ErgoAttention._write_kv(own, k, v, slots, BS, False, one_row_per_slot=True)
        assert torch.equal(raw_o, raw_c), f"decode step {step}"
    assert raw_o.any()


def test_plain_fp8_decode_write_traces_fullgraph():
    own, raw_o = _fp8_own()
    car, raw_c = _u8()
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    k = torch.randn(1, 4, D).bfloat16()

    def write(a, k, slots):
        ErgoAttention._write_kv(a, k, k, slots, BS, False, one_row_per_slot=True)
        return k.sum()

    torch._dynamo.reset()
    torch.compile(write, fullgraph=True, backend="aot_eager")(own, k, slots)
    ErgoAttention._write_kv(car, k, k, slots, BS, False, one_row_per_slot=False)
    assert torch.equal(raw_o, raw_c)


def test_prefill_bf16_copy_of_a_plain_fp8_cache():
    own, _ = _fp8_own()
    g = torch.Generator().manual_seed(12)
    slots = torch.arange(40) + 3 * BS + 1
    k = torch.randn(1, 40, D, generator=g).bfloat16() * 2
    ErgoAttention._write_kv(own, k, k, slots, BS)
    own.k_scale_float = own.v_scale_float = 1.0
    own.dtype = torch.bfloat16
    kb, vb = own._prefill_bf16_cache(own.k_cache, own.v_cache)
    want = k[0].float().clamp(-448, 448).to(FP8).to(torch.bfloat16)
    assert torch.equal(kb[3, 0, 1:BS], want[: BS - 1]) and torch.equal(kb[4, 0, : 40 - (BS - 1)], want[BS - 1 :])
    assert torch.equal(vb[3, 0, 1:BS], want[: BS - 1])


# -- decode rows are clamped to the largest finite FP8 value before the cast ----------------------


@pytest.mark.parametrize("bind", ["u8", "own"])
@pytest.mark.parametrize("row_dtype", [torch.bfloat16, FP8])
def test_prescaled_decode_rows_saturate(bind, row_dtype, monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    a, raw = _u8() if bind == "u8" else _fp8_own()
    big = torch.tensor([300.0, -1000.0, 400.0, 12.5] * (D // 4))
    rows = big.to(row_dtype).view(1, 1, D) if row_dtype is not FP8 else big.to(FP8).view(1, 1, D)
    slots = torch.tensor([2 * BS + 3])
    ErgoAttention._write_kv(a, rows, rows, slots, BS, True, one_row_per_slot=True)
    lim = M.FP8_CLAMP_MAX
    want = rows.reshape(-1, D).float().clamp(-lim, lim).to(FP8).view(torch.uint8)
    t = raw.view(2, NB, H, BS, D)
    assert torch.equal(t[1, 2, 0, 3], want[0])  # V row
    k = t[0, 2, 0].view(BS // 2, D, 2)[1, :, 1]  # packed K: position 3 -> pair 1, lane 1
    assert torch.equal(k, want[0])


def test_prescaled_decode_clamp_off_keeps_the_old_cast(monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", False)
    a, raw = _fp8_own()
    rows = torch.full((1, 1, D), 300.0, dtype=torch.bfloat16)
    ErgoAttention._write_kv(a, rows, rows, torch.tensor([2 * BS + 3]), BS, True, one_row_per_slot=True)
    assert raw.view(2, NB, H, BS, D)[1, 2, 0, 3].eq(rows.to(FP8).view(torch.uint8)[0, 0]).all()

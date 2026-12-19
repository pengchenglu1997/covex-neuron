# SPDX-License-Identifier: Apache-2.0
"""FP8 global decode: the switches that cut the cost of the K/V cache write (all default off).

Each switch is output-neutral: the bytes written into the cache must equal the bytes of the
current path. Checked here on CPU, and each flag-on path under dynamo fullgraph:

 - VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW: the decode clamp without the float32 round trip;
 - VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX: the write indices once per step, not per layer;
 - VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER: a direct scatter of the new K bytes into their lane;
 - VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE (timing experiments only; output is wrong).
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn as nn

import ergo_neuron.attention as M
from ergo_neuron.model import ErgoAttention

FP8 = torch.float8_e4m3fn
NB, H, BS, D = 12, 1, 32, 128


def _u8():
    """A uint8-carrier packed FP8 layer; ``raw`` holds the K and V bytes."""
    raw = torch.zeros(NB * 2 * BS * D, dtype=torch.uint8)
    t = torch.from_dlpack(raw).view(2, NB, H, BS, D)
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank, a.head_dim = H, D
    a._kv_view = (FP8, True)
    a.k_cache, a.v_cache = t[0].view(NB, H, BS // 2, D, 2), t[1]
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.fp8_packed = True
    return a, raw


def _fp8_own():
    """The separate_fp8 binding: a plain FP8 cache on its own bytes, no carrier."""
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


LIMITS = (240.0, 448.0)


def _bytes(t):
    return t.to(FP8).view(torch.uint8)


def _nan_alike(b):
    """FP8 bytes with every e4m3fn NaN (0x7F, 0xFF) as 0x7F.

    A clamp of a NaN is a NaN, but which NaN (sign bit) is up to the clamp implementation:
    torch's BF16 clamp on CPU turns +NaN into -NaN for half of the BF16 NaN patterns, while its
    float32 clamp keeps the sign. Both bytes are NaN to every reader, so the byte-identity claim
    is for every input except the sign bit of a NaN result, which is compared as NaN == NaN.
    """
    return torch.where((b & 0x7F) == 0x7F, torch.full_like(b, 0x7F), b)


# -- Build 1: the narrow decode clamp ---------------------------------------------------------


@pytest.mark.parametrize("limit", LIMITS)
def test_narrow_clamp_all_256_fp8_bytes(limit):
    x = torch.arange(256, dtype=torch.uint8).view(FP8).view(1, 256)
    old = x.float().clamp(-limit, limit)
    new = M._clamp_rows_narrow(x, limit)
    assert new.dtype == FP8
    assert torch.equal(_bytes(old), new.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("limit", LIMITS)
def test_narrow_clamp_all_16_bit_patterns(dtype, limit):
    """Every bit pattern of the row dtype: finite, subnormal, above the limit, +-inf, every NaN."""
    x = torch.arange(-(2**15), 2**15, dtype=torch.int16).view(dtype).view(1, -1)
    old = _bytes(x.float().clamp(-limit, limit))
    new = _bytes(M._clamp_rows_narrow(x, limit))
    assert new.dtype == torch.uint8
    nan = x.isnan().view(1, -1)
    assert torch.equal(old[~nan], new[~nan])  # every non-NaN input: the same byte
    assert ((new[nan] & 0x7F) == 0x7F).all() and ((old[nan] & 0x7F) == 0x7F).all()  # NaN stays NaN
    assert torch.equal(_nan_alike(old), _nan_alike(new))
    # the cases the claim names are in the set
    assert x.isnan().any() and x.isinf().any() and (x.abs() > limit).any()


@pytest.mark.parametrize("limit", LIMITS)
def test_narrow_clamp_float32_random_and_special(limit):
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4096, generator=g) * torch.exp(torch.randn(4096, generator=g) * 3)
    x = torch.cat([x, torch.tensor([0.0, -0.0, limit, -limit, limit * 1.0001, 1e30, float("inf"), -float("inf"),
                                    float("nan"), -float("nan")])]).view(1, -1)
    assert torch.equal(
        _nan_alike(_bytes(x.float().clamp(-limit, limit))), _nan_alike(_bytes(M._clamp_rows_narrow(x, limit)))
    )


def test_narrow_clamp_unknown_limit_and_dtype_use_the_float32_path():
    x = torch.randn(1, 64).bfloat16() * 100
    assert torch.equal(M._clamp_rows_narrow(x, 100.0), x.float().clamp(-100.0, 100.0))  # unknown limit
    e5 = x.to(torch.float8_e5m2)
    assert torch.equal(M._clamp_rows_narrow(e5, 240.0), e5.float().clamp(-240.0, 240.0))  # other FP8 dtype


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("row_dtype", [torch.bfloat16, torch.float16, torch.float32, FP8])
def test_write_kv_with_narrow_clamp_writes_the_bytes_of_the_float32_clamp(plain, limit, row_dtype, monkeypatch):
    monkeypatch.setattr(M, "FP8_CLAMP_MAX", limit)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    g = torch.Generator().manual_seed(5)
    n = 6
    k = torch.randn(1, n, D, generator=g) * 150
    v = torch.randn(1, n, D, generator=g) * 150
    for t in (k, v):  # values above the limit, inf and NaN in rows that are live
        t[0, 0, :4] = torch.tensor([limit * 3, -limit * 3, float("inf"), -float("inf")])
        t[0, 1, :2] = torch.tensor([float("nan"), limit])
    if row_dtype == FP8:
        k, v = k.clamp(-448, 448).to(FP8), v.clamp(-448, 448).to(FP8)
        k.view(torch.uint8)[0, 2, :3] = torch.tensor([0x7F, 0xFF, 0x7E], dtype=torch.uint8)
    else:
        k, v = k.to(row_dtype), v.to(row_dtype)
    slots = torch.tensor([2 * BS + 6, 5 * BS + 9, 9 * BS + 3, -1, 0, 7 * BS + 12])
    raws = []
    for narrow in (False, True):
        monkeypatch.setattr(M, "_FP8_DECODE_CLAMP_NARROW", narrow)
        a, raw = (_fp8_own if plain else _u8)()
        ErgoAttention._write_kv(a, k, v, slots, BS, True, one_row_per_slot=True)
        raws.append(raw)
    assert torch.equal(_nan_alike(raws[0]), _nan_alike(raws[1]))
    assert raws[0].any()


def test_narrow_clamp_flag_off_is_the_float32_path(monkeypatch):
    """With the switch off the clamp branch is the old one: the rows go through float32."""
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP_NARROW", False)
    seen = []
    orig = M._clamp_rows_narrow
    monkeypatch.setattr(M, "_clamp_rows_narrow", lambda *a: seen.append(a) or orig(*a))
    a, _ = _u8()
    k = torch.randn(1, 2, D).bfloat16()
    ErgoAttention._write_kv(a, k, k, torch.tensor([2 * BS + 1, 2 * BS + 2]), BS, True, one_row_per_slot=True)
    assert not seen


def _op_count(fn, *args):
    from torch.fx.experimental.proxy_tensor import make_fx

    gm = make_fx(fn)(*args)
    return sum(1 for n in gm.graph.nodes if n.op == "call_function"), gm


def test_narrow_clamp_op_count_bf16_rows(monkeypatch):
    """Report: ops of the clamp + cast of one row tensor, float32 path vs narrow path (BF16 rows)."""
    x = torch.randn(1, D).bfloat16()
    old, _ = _op_count(lambda t: t.float().clamp(-240.0, 240.0).to(FP8), x)
    new, _ = _op_count(lambda t: M._clamp_rows_narrow(t, 240.0).to(FP8), x)
    print(f"clamp+cast ops per row tensor, bf16 rows: float32 path {old}, narrow {new}")
    assert new < old


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("row_dtype", [torch.bfloat16, FP8])
def test_narrow_clamp_write_traces_fullgraph(plain, row_dtype, monkeypatch):
    monkeypatch.setattr(M, "FP8_CLAMP_MAX", 240.0)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP_NARROW", True)
    mk = _fp8_own if plain else _u8
    a, raw = mk()
    ref, raw_ref = mk()
    k = (torch.randn(1, 4, D) * 200).to(row_dtype)
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])

    def write(a, k, slots):
        ErgoAttention._write_kv(a, k, k, slots, BS, True, one_row_per_slot=True)
        return k.view(torch.uint8).sum(dtype=torch.int64) if k.dtype == FP8 else k.sum()

    torch._dynamo.reset()
    torch.compile(write, fullgraph=True, backend="aot_eager")(a, k, slots)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP_NARROW", False)
    write(ref, k, slots)
    assert torch.equal(_nan_alike(raw), _nan_alike(raw_ref)) and raw.any()


# -- flag off: the graph of the unflagged path -------------------------------------------------


def _ref_write_kv_old(a, k, v, slot_mapping, block_size):
    """The decode write of 3f73e6c for a uint8-carrier packed FP8 layer, spelled out with its primitives."""
    k_flat = k.reshape(-1, D).float().clamp(-M.FP8_CLAMP_MAX, M.FP8_CLAMP_MAX)
    v_flat = v.reshape(-1, D).float().clamp(-M.FP8_CLAMP_MAX, M.FP8_CLAMP_MAX)
    num_blocks = a._k_store.shape[0]
    blocks, pos = M.paged_slot_indices(slot_mapping, block_size, num_blocks)
    heads = torch.arange(H, dtype=torch.long, device=k.device).repeat_interleave(slot_mapping.shape[0])
    index = (blocks.repeat(H), heads, pos.repeat(H))
    a._v_store.index_put_(index, v_flat.to(FP8).view(torch.uint8))
    M._write_packed_k_bytes_one_pass(a._k_store, k_flat.to(FP8).view(torch.uint8), *index)


def _targets(gm):
    return [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]


def test_flags_off_graph_is_the_old_write(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx

    for name in ("_FP8_DECODE_CLAMP_NARROW",):
        monkeypatch.setattr(M, name, False)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    monkeypatch.setattr(M, "_FP8_DECODE_ONE_PASS", True)
    k = torch.randn(1, 4, D).bfloat16()
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    a, _ = _u8()
    b, _ = _u8()
    new = make_fx(lambda k, s: ErgoAttention._write_kv(a, k, k, s, BS, True, one_row_per_slot=True))(k, slots)
    old = make_fx(lambda k, s: _ref_write_kv_old(b, k, k, s, BS))(k, slots)
    assert _targets(new) == _targets(old)
    # the decode entry point the layers call, with its md dict, is the same graph
    c, _ = _u8()
    entry = make_fx(lambda k, s: c._decode_write(k, k, {"slot_mapping": s}, s, BS, 1, True))(k, slots)
    assert _targets(entry) == _targets(old)


# -- Build 2: the write indices once per step --------------------------------------------------


def _random_slots(n, seed):
    """Slot mappings of one decode step: distinct live blocks, odd and even positions, plus
    block-0 rows (slots < BS), padding (-1) and out-of-range slots."""
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randperm(NB - 1, generator=g)[:n] + 1
    slots = blocks * BS + torch.randint(0, BS, (n,), generator=g)
    extra = torch.tensor([-1, 0, 5, NB * BS + 3, 31][: 1 + seed % 5])  # block 0 and padding rows
    slots = torch.cat([slots, extra])
    return slots[torch.randperm(slots.shape[0], generator=g)]


def _per_layer_indices(slots, nkh=H):
    """What ``_write_kv`` and the one-pass K write compute on their own, spelled out."""
    blocks, pos = M.paged_slot_indices(slots, BS, NB)
    heads = torch.arange(nkh, dtype=torch.long).repeat_interleave(slots.shape[0])
    blocks, pos = blocks.repeat(nkh), pos.repeat(nkh)
    zeros = torch.zeros_like(blocks)
    live = blocks > 0
    odd = pos % 2 == 1
    kidx = (torch.where(live, blocks, zeros), heads, torch.where(live, pos // 2, zeros))
    take = torch.stack((live & ~odd, live & odd), dim=1).unsqueeze(1)
    return blocks, heads, pos, live, odd, kidx, take


@pytest.mark.parametrize("nkh", [1, 2])
@pytest.mark.parametrize("seed", range(30))
def test_hoisted_indices_equal_the_per_layer_ones(seed, nkh):
    slots = _random_slots(1 + seed % 9, seed)
    b = M._decode_write_index(slots, BS, NB, nkh, slots.device)
    blocks, heads, pos, live, odd, kidx, take = _per_layer_indices(slots, nkh)
    assert torch.equal(b["blocks"], blocks) and torch.equal(b["heads"], heads)
    assert torch.equal(b["positions"], pos) and torch.equal(b["live"], live) and torch.equal(b["odd"], odd)
    assert torch.equal(b["take"], take)
    for got, want in zip(b["index"], (blocks, heads, pos)):
        assert torch.equal(got, want)
    for got, want in zip(b["kidx"], kidx):
        assert torch.equal(got, want)
    assert live.any() and (~live).any()


def test_hoisted_indices_cover_block_zero_and_both_parities():
    slots = torch.tensor([BS + 4, 2 * BS + 5, 0, -1, 5, NB * BS + 1])
    b = M._decode_write_index(slots, BS, NB, 1, slots.device)
    assert b["live"].tolist() == [True, True, False, False, False, False]
    assert b["odd"].tolist() == [False, True, False, False, True, False]
    assert b["take"][:, 0].tolist() == [[True, False], [False, True], [False, False], [False, False],
                                        [False, False], [False, False]]
    assert b["kidx"][0].tolist() == [1, 2, 0, 0, 0, 0] and b["kidx"][2].tolist() == [2, 2, 0, 0, 0, 0]


def _group_step(layers, md, k, v, slots):
    """What forward_decode does after the kernel, for every layer of a group sharing ``md``."""
    for a in layers:
        a._decode_write(k, v, md, slots, BS, 1, True)


def _md(slots):
    return {"slot_mapping": slots, "block_size": BS}


@pytest.mark.parametrize("make", [_u8, _fp8_own], ids=["u8_carrier", "plain_fp8"])
def test_hoisted_write_equals_the_per_layer_write(make, monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    runs = []
    for hoist in (False, True):
        monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", hoist)
        layers = [make() for _ in range(4)]
        g = torch.Generator().manual_seed(21)
        for step in range(40):
            slots = _random_slots(1 + step % 7, step)
            k = (torch.randn(1, slots.shape[0], D, generator=g) * 120).bfloat16()
            v = (torch.randn(1, slots.shape[0], D, generator=g) * 120).bfloat16()
            _group_step([a for a, _ in layers], _md(slots), k, v, slots)
        runs.append([raw.clone() for _, raw in layers])
    for off, on in zip(*runs):
        assert torch.equal(off, on)
        assert off.any()


def test_hoisted_index_is_built_once_per_group(monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", True)
    calls = []
    orig = M._decode_write_index
    monkeypatch.setattr(M, "_decode_write_index", lambda *a: calls.append(a) or orig(*a))
    layers = [_u8()[0] for _ in range(16)]
    slots = torch.tensor([2 * BS + 3, 5 * BS + 4, -1])
    k = torch.randn(1, 3, D).bfloat16()
    md = _md(slots)
    _group_step(layers, md, k, k, slots)
    assert len(calls) == 1
    # another KV cache group has its own metadata dict, so its own indices
    slots2 = torch.tensor([3 * BS + 1, -1, -1])
    _group_step(layers[:2], _md(slots2), k, k, slots2)
    assert len(calls) == 2
    assert M._WRITE_INDEX_KEY in md


def test_hoisting_is_off_by_default_and_for_non_fp8_layers(monkeypatch):
    assert M._FP8_DECODE_HOIST_INDEX is False
    monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", True)
    a, _ = _u8()
    md = {}
    k = torch.randn(1, 2, D).bfloat16()
    a._decode_write(k, k, md, torch.tensor([2 * BS + 1, 2 * BS + 2]), BS, 1, False)  # a BF16 layer's write
    assert M._WRITE_INDEX_KEY not in md


def test_write_op_counts_per_layer_with_and_without_hoisting(monkeypatch):
    """16 global layers of one group: graph size of the write section, per layer and in total."""
    from torch.fx.experimental.proxy_tensor import make_fx

    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    k = torch.randn(1, 4, D).bfloat16()
    counts = {}
    for hoist in (False, True):
        monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", hoist)
        for n_layers in (1, 2, 16):
            layers = [_u8()[0] for _ in range(n_layers)]
            gm = make_fx(lambda k, s: _group_step(layers, _md(s), k, k, s))(k, slots)
            counts[hoist, n_layers] = sum(1 for n in gm.graph.nodes if n.op == "call_function")
    off_per_layer = counts[False, 2] - counts[False, 1]
    on_per_layer = counts[True, 2] - counts[True, 1]
    print(f"write ops per global layer (make_fx call_function nodes): hoisting off {off_per_layer}, "
          f"on {on_per_layer} (first layer of a group {counts[True, 1]}); "
          f"16 layers: off {counts[False, 16]}, on {counts[True, 16]}")
    assert counts[False, 16] == 16 * off_per_layer
    assert counts[True, 16] == counts[True, 1] + 15 * on_per_layer
    assert on_per_layer < off_per_layer
    assert counts[True, 16] < counts[False, 16]


@pytest.mark.parametrize("make", [_u8, _fp8_own], ids=["u8_carrier", "plain_fp8"])
def test_hoisted_write_traces_fullgraph(make, monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    calls = []
    orig = M._decode_write_index
    monkeypatch.setattr(M, "_decode_write_index", lambda *a: calls.append(a) or orig(*a))
    monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", True)
    layers = [make() for _ in range(3)]
    ref = [make() for _ in range(3)]
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    k = (torch.randn(1, 4, D) * 100).bfloat16()

    def run(layers, k, s):
        _group_step(layers, _md(s), k, k, s)
        return k.sum()

    torch._dynamo.reset()
    torch.compile(run, fullgraph=True, backend="aot_eager")([a for a, _ in layers], k, slots)
    assert len(calls) == 1  # traced once for the three layers
    monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", False)
    run([a for a, _ in ref], k, slots)
    for (_, got), (_, want) in zip(layers, ref):
        assert torch.equal(got, want) and got.any()


# -- Build 3: lane scatter ---------------------------------------------------------------------


def _decode_rows_gt0(n_req, seed, dead):
    """One live row per request in its own block (> 0), random positions (odd and even), plus
    ``dead`` rows on block 0 (padding, non-owned rows), in random order."""
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randperm(NB - 1, generator=g)[:n_req] + 1
    pos = torch.randint(0, BS, (n_req,), generator=g)
    blocks = torch.cat([blocks, torch.zeros(dead, dtype=torch.long)])
    pos = torch.cat([pos, torch.randint(0, BS, (dead,), generator=g) * (seed % 2)])  # block-0 rows at any position
    perm = torch.randperm(blocks.shape[0], generator=g)
    return blocks[perm], pos[perm]


@pytest.mark.parametrize("seed", range(60))
def test_lane_scatter_k_write_equals_one_pass_for_blocks_above_zero(seed):
    n_req = 1 + seed % 9
    dead = seed % 4  # 0 .. 3 null-block rows
    blocks, pos = _decode_rows_gt0(n_req, seed, dead)
    heads = torch.zeros_like(blocks)
    g = torch.Generator().manual_seed(500 + seed)
    start = torch.randint(0, 256, (NB, H, BS // 2, D, 2), generator=g, dtype=torch.uint8)
    rows = torch.randint(0, 256, (blocks.shape[0], D), generator=g, dtype=torch.uint8)
    old, two, new = start.clone(), start.clone(), start.clone()
    M._write_packed_k_bytes_one_pass(old, rows, blocks, heads, pos)
    M._write_packed_k_bytes(two, rows, blocks, heads, pos)
    M._write_packed_k_bytes_lane_scatter(new, rows, blocks, heads, pos)
    assert torch.equal(old[1:], new[1:]) and torch.equal(two[1:], new[1:])
    assert not torch.equal(new[1:], start[1:])
    # block 0: the one-pass write leaves it as it was; the lane scatter zeroes lane 0 of slot 0
    # when a null-block row is present, and touches nothing else of block 0
    assert torch.equal(old[0], start[0])
    want = start[0].clone()
    if dead:
        want[:, 0, :, 0] = 0
    assert torch.equal(new[0], want)


def test_lane_scatter_keeps_the_other_lane_and_both_rows_of_one_slot():
    """Distinct requests never share a slot, but if two live rows do (lanes 0 and 1 of one slot), both stay."""
    start = torch.randint(0, 256, (NB, H, BS // 2, D, 2), dtype=torch.uint8, generator=torch.Generator().manual_seed(8))
    blocks = torch.tensor([3, 3, 5, 0])
    pos = torch.tensor([4, 5, 7, 0])  # block 3 slot 2 lanes 0 and 1; block 5 slot 3 lane 1
    heads = torch.zeros_like(blocks)
    rows = torch.randint(0, 256, (4, D), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    new, two = start.clone(), start.clone()
    M._write_packed_k_bytes_lane_scatter(new, rows, blocks, heads, pos)
    M._write_packed_k_bytes(two, rows, blocks, heads, pos)  # two parity passes: exact for shared slots
    assert torch.equal(new[1:], two[1:])
    assert torch.equal(new[3, 0, 2, :, 0], rows[0]) and torch.equal(new[3, 0, 2, :, 1], rows[1])
    assert torch.equal(new[5, 0, 3, :, 1], rows[2]) and torch.equal(new[5, 0, 3, :, 0], start[5, 0, 3, :, 0])


@pytest.mark.parametrize("hoist", [False, True])
def test_lane_scatter_k_write_with_hoisted_indices(hoist):
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0, 9 * BS + 31, 3])
    blocks, pos = M.paged_slot_indices(slots, BS, NB)
    heads = torch.zeros_like(blocks)
    rows = torch.randint(0, 256, (6, D), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    start = torch.randint(0, 256, (NB, H, BS // 2, D, 2), dtype=torch.uint8, generator=torch.Generator().manual_seed(2))
    a, b = start.clone(), start.clone()
    M._write_packed_k_bytes_lane_scatter(a, rows, blocks, heads, pos)
    pre = M._decode_write_index(slots, BS, NB, 1, slots.device) if hoist else None
    M._write_packed_k_bytes_lane_scatter(b, rows, blocks, heads, pos, pre=pre)
    assert torch.equal(a, b)


@pytest.mark.parametrize("make", [_u8, _fp8_own], ids=["u8_carrier", "plain_fp8"])
@pytest.mark.parametrize("hoist", [False, True])
def test_lane_scatter_write_kv_matches_the_one_pass_write(make, hoist, monkeypatch):
    """Through _write_kv, decode step by step on a cache that starts zeroed: every byte, block 0 included."""
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", hoist)
    runs = []
    for lane in (False, True):
        monkeypatch.setattr(M, "_FP8_DECODE_LANE_SCATTER", lane)
        layers = [make() for _ in range(3)]
        g = torch.Generator().manual_seed(33)
        for step in range(40):
            slots = _random_slots(1 + step % 7, step)
            k = (torch.randn(1, slots.shape[0], D, generator=g) * 120).bfloat16()
            v = (torch.randn(1, slots.shape[0], D, generator=g) * 120).bfloat16()
            _group_step([a for a, _ in layers], _md(slots), k, v, slots)
        runs.append([raw.clone() for _, raw in layers])
    for off, on in zip(*runs):
        assert torch.equal(off, on) and off.any()


def test_lane_scatter_needs_the_one_pass_switch(monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_LANE_SCATTER", True)
    monkeypatch.setattr(M, "_FP8_DECODE_ONE_PASS", False)
    seen = []
    monkeypatch.setattr(M, "_write_packed_k_bytes_lane_scatter", lambda *a, **k: seen.append(1))
    a, _ = _u8()
    k = torch.randn(1, 2, D).bfloat16()
    ErgoAttention._write_kv(a, k, k, torch.tensor([2 * BS + 1, 2 * BS + 2]), BS, True, one_row_per_slot=True)
    assert not seen  # the two-pass write ran


def test_lane_scatter_is_off_by_default_and_flag_off_graph_is_unchanged():
    assert M._FP8_DECODE_LANE_SCATTER is False  # the flag-off graph is checked in test_flags_off_graph_is_the_old_write


def test_lane_scatter_op_count(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx

    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    k = torch.randn(1, 4, D).bfloat16()
    n = {}
    for hoist, lane in ((False, False), (True, False), (False, True), (True, True)):
        monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", hoist)
        monkeypatch.setattr(M, "_FP8_DECODE_LANE_SCATTER", lane)
        per = []
        for layers in (1, 2):
            ls = [_u8()[0] for _ in range(layers)]
            gm = make_fx(lambda k, s: _group_step(ls, _md(s), k, k, s))(k, slots)
            per.append(sum(1 for x in gm.graph.nodes if x.op == "call_function"))
        n[hoist, lane] = (per[1] - per[0], per[0])
        gathers = [x for x in gm.graph.nodes if x.op == "call_function" and "index.Tensor" in str(x.target)]
        n[hoist, lane] += (len(gathers),)
    print("write ops per layer (marginal layer, first layer, gathers in 2 layers) by (hoist, lane scatter): " + str(n))
    assert n[False, True][0] < n[False, False][0]  # fewer ops per layer
    assert n[True, True][0] <= n[True, False][0]
    assert n[False, True][2] == n[True, True][2] == 0 and n[False, False][2] == 2  # no K gather any more


@pytest.mark.parametrize("make", [_u8, _fp8_own], ids=["u8_carrier", "plain_fp8"])
@pytest.mark.parametrize("hoist", [False, True])
def test_lane_scatter_write_traces_fullgraph(make, hoist, monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", hoist)
    monkeypatch.setattr(M, "_FP8_DECODE_LANE_SCATTER", True)
    layers = [make() for _ in range(2)]
    ref = [make() for _ in range(2)]
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    k = (torch.randn(1, 4, D) * 100).bfloat16()

    def run(layers, k, s):
        _group_step(layers, _md(s), k, k, s)
        return k.sum()

    torch._dynamo.reset()
    torch.compile(run, fullgraph=True, backend="aot_eager")([a for a, _ in layers], k, slots)
    monkeypatch.setattr(M, "_FP8_DECODE_LANE_SCATTER", False)
    monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", False)
    run([a for a, _ in ref], k, slots)
    for (_, got), (_, want) in zip(layers, ref):
        assert torch.equal(got, want) and got.any()


# -- Build 4: diagnostic skip of the KV write (timing experiments only) -----------------------

SKIP = "VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE"
ALLOW = "VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT"


def test_diag_skip_is_off_by_default():
    assert M._DIAG_SKIP_KV_WRITE is False
    assert M._diag_skip_kv_write({}) is False
    assert M._diag_skip_kv_write({SKIP: "0"}) is False
    assert M._diag_skip_kv_write({ALLOW: "1"}) is False  # the permission alone changes nothing


def test_diag_skip_refuses_without_the_second_variable():
    for env in ({SKIP: "1"}, {SKIP: "1", ALLOW: "0"}, {SKIP: "1", ALLOW: ""}):
        with pytest.raises(RuntimeError) as e:
            M._diag_skip_kv_write(env)
        assert SKIP in str(e.value) and ALLOW in str(e.value) and "Refusing to start" in str(e.value)


def test_diag_skip_with_both_variables_warns_loudly(caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger=M.logger.name):
        assert M._diag_skip_kv_write({SKIP: "1", ALLOW: "1"}) is True
    text = "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "WRONG OUTPUT" in text and "SKIPPED" in text and SKIP in text
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) >= 4


def _import_model(env_extra):
    """Import ergo_neuron.model in a fresh interpreter with the given switches (the server's start)."""
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in (SKIP, ALLOW)}
    env.update(env_extra)
    code = "import logging; logging.basicConfig(level=logging.WARNING); import ergo_neuron.model; import ergo_neuron.attention as m; print('SKIP=%s' % m._DIAG_SKIP_KV_WRITE)"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


def test_server_start_refuses_and_warns():
    refused = _import_model({SKIP: "1"})
    assert refused.returncode != 0 and "Refusing to start" in refused.stderr
    allowed = _import_model({SKIP: "1", ALLOW: "1"})
    assert allowed.returncode == 0, allowed.stderr[-2000:]
    assert "SKIP=True" in allowed.stdout and "WRONG OUTPUT" in allowed.stdout + allowed.stderr
    normal = _import_model({})
    assert normal.returncode == 0 and "SKIP=False" in normal.stdout and "WRONG OUTPUT" not in normal.stdout + normal.stderr


@pytest.mark.parametrize("make", [_u8, _fp8_own], ids=["u8_carrier", "plain_fp8"])
def test_diag_skip_leaves_the_cache_of_a_global_layer_untouched(make, monkeypatch):
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    slots = torch.tensor([2 * BS + 7, 5 * BS + 4, 3 * BS + 1])
    k = (torch.randn(1, 3, D) * 50).bfloat16()
    for hoist in (False, True):
        monkeypatch.setattr(M, "_FP8_DECODE_HOIST_INDEX", hoist)
        monkeypatch.setattr(M, "_DIAG_SKIP_KV_WRITE", False)
        written, raw_w = make()
        written.sliding_window = None
        written._decode_write(k, k, _md(slots), slots, BS, 1, True)
        assert raw_w.any()  # flag off: the write happens
        monkeypatch.setattr(M, "_DIAG_SKIP_KV_WRITE", True)
        glob, raw_g = make()
        glob.sliding_window = None
        glob._decode_write(k, k, _md(slots), slots, BS, 1, True)
        assert not raw_g.any()  # global layer: no K and no V write
        md = _md(slots)
        glob._decode_write(k, k, md, slots, BS, 1, True)
        assert M._WRITE_INDEX_KEY not in md  # and the indices are not even built
        sliding, raw_s = make()
        sliding.sliding_window = 128
        sliding._decode_write(k, k, _md(slots), slots, BS, 1, True)
        assert torch.equal(raw_s, raw_w)  # a sliding layer still writes
        assert raw_s.any()


@pytest.mark.parametrize("make", [_u8, _fp8_own], ids=["u8_carrier", "plain_fp8"])
def test_diag_skip_traces_fullgraph(make, monkeypatch):
    monkeypatch.setattr(M, "_DIAG_SKIP_KV_WRITE", True)
    layers = [make() for _ in range(2)]
    for a, _ in layers:
        a.sliding_window = None
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    k = (torch.randn(1, 4, D) * 100).bfloat16()

    def run(layers, k, s):
        _group_step(layers, _md(s), k, k, s)
        return k.sum()

    torch._dynamo.reset()
    torch.compile(run, fullgraph=True, backend="aot_eager")([a for a, _ in layers], k, slots)
    for _, raw in layers:
        assert not raw.any()

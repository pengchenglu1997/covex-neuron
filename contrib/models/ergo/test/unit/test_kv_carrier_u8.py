# SPDX-License-Identifier: Apache-2.0
"""FP8 global KV bound as a uint8 carrier (--kv-cache-dtype-skip-layers sliding_window).

The runner binds the FP8 layer as uint8 over a second storage object of the bytes the BF16
sliding layers use (vllm_neuron/vllm/worker/neuron_model_runner.py, _byte_alias_with_own_storage),
and ErgoAttention reinterprets it as FP8 with a same-width bitcast. Device background: the
BF16 carrier of 1590dfa / 3f5818a fails to compile once the cache has 2,048 or more blocks
(neuronx-cc, "free_dims should have >=1 indices"), while a uint8 -> FP8 view passed read, write
and the NKI decode at 16,384 and 65,536 blocks (probe, 12-12).

Checked here on CPU, with the model's own _write_kv, k_cache / v_cache, forward_prefill and the
cache handling of forward_decode:
 - the bytes written equal the direct FP8 binding's (both packed and plain K), across calls;
 - the two graph inputs of one buffer (uint8 FP8 layer, BF16 sliding layer) write their own
   blocks and keep each other's, in an in-place write-back like the Neuron post-AOT pass;
 - no traced graph contains a width-changing dtype view of any tensor (the BF16 carrier's
   graphs do, which the detector test shows), and the cache is bitcast only on the read;
 - no freshly quantized K or V reaches a float conversion in the same graph without passing
   through the cache.
"""

import math
import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn as nn
from torch._dynamo.backends.common import aot_autograd

import vllm_neuron.functional as NF
from ergo_neuron.model import ErgoAttention

FP8 = torch.float8_e4m3fn
NB, H, BS, D = 12, 1, 32, 128
HID = 256
VIEW_DTYPE = torch.ops.aten.view.dtype
COPY_ = torch.ops.aten.copy_.default
CACHE_BYTES = NB * H * BS * D  # one K or V half of the cache


def _mk(k, v, view, packed, scale=1.0):
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank = H
    a.head_dim = D
    a._kv_view = view
    a.k_cache = k
    a.v_cache = v
    a.k_scale = torch.full((1, 1), scale, dtype=torch.bfloat16)
    a.v_scale = torch.full((1, 1), scale, dtype=torch.bfloat16)
    a.fp8_packed = k.dim() == v.dim() + 1 if view is None else packed
    return a


def _raw():
    return torch.zeros(NB * 2 * BS * D, dtype=torch.int8)


def u8_attn(raw, packed=True, scale=1.0):
    """What the runner binds: uint8 slices over their own storage object of the raw bytes."""
    t = torch.from_dlpack(raw.view(torch.uint8)).view(2, NB, H, BS, D)
    a = _mk(t[0].view(NB, H, BS // 2, D, 2) if packed else t[0], t[1], (FP8, packed), packed, scale)
    a.fp8_packed = a.k_cache.dim() == a.v_cache.dim() + 1  # what bind_kv_cache computes
    assert a.fp8_packed == packed
    return a


def direct_attn(raw, packed=True, scale=1.0):
    t = raw.view(FP8).view(2, NB, H, BS, D)
    return _mk(t[0].view(NB, H, BS // 2, D, 2) if packed else t[0], t[1], None, packed, scale)


def sliding_attn(raw):
    """The BF16 sliding layer over the same bytes (block 16)."""
    t = raw.view(torch.bfloat16).view(2, NB, H, 16, D)
    return _mk(t[0], t[1], None, False)


def _slots(block, start, n, block_size=BS):
    return torch.arange(start, start + n) + block * block_size


def _write(a, k, v, slots, block_size=BS, prescaled=False):
    ErgoAttention._write_kv(a, k.unsqueeze(0), v.unsqueeze(0), slots, block_size, prescaled)


# -- eager: layout and bytes -------------------------------------------------------------


@pytest.mark.parametrize("packed", [True, False])
def test_u8_carrier_reinterprets_the_same_bytes(packed):
    raw = _raw()
    direct = raw.view(FP8).view(2, NB, H, BS, D)
    a = u8_attn(raw, packed)
    k, v = a.k_cache, a.v_cache
    assert k.dtype == v.dtype == FP8
    assert tuple(v.shape) == (NB, H, BS, D)
    assert tuple(k.shape) == ((NB, H, BS // 2, D, 2) if packed else (NB, H, BS, D))
    vals = torch.randn(NB, H, BS, D).clamp(-200, 200).to(FP8)
    v.copy_(vals)
    assert torch.equal(direct[1].view(torch.uint8), vals.view(torch.uint8))
    kk = torch.randn(k.shape).clamp(-200, 200).to(FP8)
    k.copy_(kk)
    want = direct[0].view(k.shape) if packed else direct[0]
    assert torch.equal(want.view(torch.uint8), kk.view(torch.uint8))
    # Reads alias the stored bytes (a view, not a copy).
    assert k.untyped_storage().data_ptr() == a._k_store.untyped_storage().data_ptr()


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_write_bytes_equal_direct(packed, scale):
    torch.manual_seed(0)
    rd, ru = _raw(), _raw()
    d, u = direct_attn(rd, packed, scale), u8_attn(ru, packed, scale)
    pad = torch.tensor([-1, -1])
    steps = [
        torch.cat([_slots(3, 0, 21), pad]),
        torch.cat([_slots(3, 21, 11), _slots(5, 0, 9)]),
        _slots(5, 9, 1),
        _slots(5, 10, 1),
        torch.cat([pad[:1], _slots(7, 30, 2), pad[:1]]),
    ]
    for s in steps:
        k = torch.randn(s.shape[0], D, dtype=torch.bfloat16) * 3
        v = torch.randn(s.shape[0], D, dtype=torch.bfloat16) * 3
        _write(d, k, v, s)
        _write(u, k, v, s)
        assert torch.equal(rd, ru), "uint8 carrier write landed on other bytes than the direct FP8 write"
    assert rd.view(torch.uint8).any()
    assert torch.equal(u.k_cache.view(torch.uint8), d.k_cache.view(torch.uint8))
    assert torch.equal(u.v_cache.view(torch.uint8), d.v_cache.view(torch.uint8))


def test_packed_lanes_are_position_parity_bytes():
    """Position 2j of a block is lane 0 and 2j+1 lane 1 of the packed slot."""
    ru = _raw()
    u = u8_attn(ru, True)
    k = torch.zeros(2, D, dtype=torch.bfloat16)
    k[0], k[1] = 1.0, -2.0  # positions 4 and 5 of block 3
    _write(u, k, torch.zeros(2, D, dtype=torch.bfloat16), _slots(3, 4, 2))
    slot = u._k_store[3, 0, 2]  # [D, 2]
    one = torch.tensor([1.0]).to(FP8).view(torch.uint8)
    m2 = torch.tensor([-2.0]).to(FP8).view(torch.uint8)
    assert (slot[:, 0] == one).all() and (slot[:, 1] == m2).all()


# -- the write path under AOT, with an in-place write-back ---------------------------------


class _InPlace:
    """aot_autograd fw_compiler that runs the graph as the Neuron post-AOT pass shapes it.

    Every aten.copy_(graph_input, src) becomes an extra output aliased to that input, and
    the call writes back only the bytes that changed: the device scatters in place into the
    aliased buffer, it does not rewrite the whole tensor. (aot_eager writes whole tensors
    back, which would restore stale bytes of the other dtype's blocks, so it cannot model
    two mutated inputs over the same bytes.)
    """

    def __init__(self):
        self.gm = None
        self.aliases = []
        self.user_outputs = 0

    def __call__(self, gm, example_inputs):
        graph = gm.graph
        placeholders = [n for n in graph.nodes if n.op == "placeholder"]
        out = graph.output_node()
        outs = list(out.args[0])
        self.user_outputs = len(outs)
        extra = []
        for n in list(graph.nodes):
            if n.op == "call_function" and n.target == COPY_ and n.args[0] in placeholders:
                self.aliases.append((placeholders.index(n.args[0]), len(outs) + len(extra)))
                extra.append(n.args[1])
                graph.erase_node(n)
        out.args = (tuple(outs + extra),)
        graph.lint()
        gm.recompile()
        self.gm = gm
        n_user = self.user_outputs

        def run(args):
            before = {i: args[i].detach().view(torch.uint8).clone() for i, _ in self.aliases}
            res = gm(*args)
            for in_idx, out_idx in self.aliases:
                dst = args[in_idx].view(torch.uint8)
                src = res[out_idx].contiguous().view(torch.uint8)
                changed = src != before[in_idx]
                dst[changed] = src[changed]
            return res[:n_user]

        run._boxed_call = True
        return run


def _compile(module):
    nl = _InPlace()
    torch._dynamo.reset()
    comp = torch.compile(
        module,
        backend=aot_autograd(fw_compiler=nl, keep_inference_input_mutations=True),
        fullgraph=True,
    )
    return comp, nl


class _Write(nn.Module):
    def __init__(self, fp8_layer, sliding_layer=None):
        super().__init__()
        self.a, self.s = fp8_layer, sliding_layer

    def forward(self, slot, kn, vn, slot_s, ks, vs):
        self.a._write_kv(kn, vn, slot, BS)
        if self.s is not None:
            self.s._write_kv(ks, vs, slot_s, 16)
        return slot.sum()


def _steps():
    g = torch.Generator().manual_seed(0)
    # An odd start (slot 33 = position 1 of block 1) so pairs straddle two calls, and a
    # padding slot (block 0), as prefill chunks and DCP non-owners produce.
    fp8 = [
        (torch.tensor([33, 34, 35, 36, 0]), torch.randn(5, H, D, generator=g).bfloat16()),
        (torch.tensor([37, 64 + 5, 64 + 4, 0, 40]), torch.randn(5, H, D, generator=g).bfloat16()),
    ]
    # Sliding writes go to blocks 8..10 (block 16): other bytes than the FP8 layer's 1, 2, 3.
    sl = [
        (torch.tensor([8 * 16 + 2, 8 * 16 + 3, 9 * 16 + 15, 0, 10 * 16]), torch.randn(5, H, D, generator=g).bfloat16()),
        (torch.tensor([8 * 16 + 4, 9 * 16, 0, 0, 10 * 16 + 1]), torch.randn(5, H, D, generator=g).bfloat16()),
    ]
    return list(zip(fp8, sl))


@pytest.mark.parametrize("packed", [True, False])
def test_two_calls_with_a_bf16_neighbour_match_eager_and_direct(packed):
    """One buffer, two graph inputs of different dtypes (uint8 FP8 layer, BF16 sliding layer),
    both mutated in one graph: each writes its own blocks, bytes persist across two calls and
    equal the eager direct-FP8 + BF16 result."""
    raw_u, raw_d = _raw(), _raw()
    comp, _ = _compile(_Write(u8_attn(raw_u, packed), sliding_attn(raw_u)))
    ref = _Write(direct_attn(raw_d, packed), sliding_attn(raw_d))
    for (slot, kv), (slot_s, kv_s) in _steps():
        comp(slot, kv, kv * 2, slot_s, kv_s, kv_s * 2)
        ref(slot, kv, kv * 2, slot_s, kv_s, kv_s * 2)
        # Block 0 is the null block both layers write their padding slots to (scratch).
        halves = lambda r: r.view(2, NB, -1)[:, 1:]  # noqa: E731
        assert torch.equal(halves(raw_u), halves(raw_d))
    assert int((halves(raw_u) != 0).sum()) > 0


# -- graph structure ----------------------------------------------------------------------


def _bytes(val):
    return val.numel() * val.element_size()


def _dtype_views(gm):
    """(node, input tensor meta, output tensor meta) of every aten.view.dtype node."""
    return [
        (n, n.args[0].meta["val"], n.meta["val"])
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target == VIEW_DTYPE
    ]


def _same_width(inp, out):
    return inp.element_size() == out.element_size() and inp.shape == out.shape


@pytest.mark.parametrize("packed", [True, False])
def test_write_graph_has_no_cache_sized_view_and_only_same_width_bitcasts(packed):
    raw = _raw()
    comp, nl = _compile(_Write(u8_attn(raw, packed)))
    slot, kv = _steps()[0][0]
    comp(slot, kv, kv, slot, kv, kv)
    views = _dtype_views(nl.gm)
    assert views, "the rows are bitcast fp8 -> uint8"
    for n, i, o in views:
        assert _bytes(i) < CACHE_BYTES, f"cache-sized dtype view {n.name} in the write graph"
        assert _same_width(i, o), f"width-changing view {n.name}: {i.dtype}{tuple(i.shape)} -> {o.dtype}{tuple(o.shape)}"
    # Only the aliased write-backs (K and V, each the bound uint8 input) are cache-sized outputs.
    inputs = [n for n in nl.gm.graph.nodes if n.op == "placeholder"]
    outs = list(nl.gm.graph.output_node().args[0])
    assert len(outs) == nl.user_outputs + len(nl.aliases) == 1 + 2
    for in_idx, out_idx in nl.aliases:
        assert outs[out_idx].meta["val"].dtype == torch.uint8 == inputs[in_idx].meta["val"].dtype
        assert outs[out_idx].meta["val"].shape == inputs[in_idx].meta["val"].shape


class _Read(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.a = attn

    def forward(self, x):
        return self.a.k_cache.clone(), self.a.v_cache.clone()


@pytest.mark.parametrize("packed", [True, False])
def test_read_is_two_same_width_bitcasts_with_no_reshape_after(packed):
    raw = _raw()
    direct = direct_attn(raw, packed)
    comp, nl = _compile(_Read(u8_attn(raw, packed)))
    k, v = comp(torch.zeros(1))
    assert k.dtype == v.dtype == FP8
    assert k.shape == direct.k_cache.shape and v.shape == direct.v_cache.shape
    views = _dtype_views(nl.gm)
    assert len(views) == 2  # K and V, nothing else
    shape_ops = {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
    }
    for n, i, o in views:
        assert i.dtype == torch.uint8 and o.dtype == FP8 and _same_width(i, o)
        frontier, seen = list(n.users), []
        while frontier:
            u = frontier.pop()
            seen.append(u.target)
            if u.target == torch.ops.aten.detach.default:
                frontier.extend(u.users)
        assert not shape_ops & set(seen), [str(t) for t in seen]


# The model's own prefill, and the cache handling of its decode, traced end to end ----------


def _real_attn(sliding):
    """A real ErgoAttention (one rank, one Q head) with random weights, bound to a uint8 or
    BF16 carrier by the caller."""
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.layer_name = "layers.3.self_attn"
    a.head_dim, a.hidden_size, a.dtype = D, HID, torch.bfloat16
    a.scaling, a.eps = D**-0.5, 1e-6
    a.sliding_window = 512 if sliding else None
    a.world_size, a.tp_group = 1, None
    a.num_heads_per_rank = a.num_kv_groups = 1
    a.num_kv_heads_per_rank = 1
    a.q_size, a.kv_size = D, D
    a.qkv_split = [a.q_size, a.q_size + D]
    a.dcp_size, a.dcp_group = 1, None
    g = torch.Generator().manual_seed(1)
    a.qkv_proj_weight = nn.Parameter((torch.randn(HID, 3 * D, generator=g) / 16).bfloat16())
    a.o_proj_weight = nn.Parameter((torch.randn(D, HID, generator=g) / 11).bfloat16())
    a.q_norm_weight = nn.Parameter(torch.ones(D, dtype=torch.bfloat16))
    a.k_norm_weight = nn.Parameter(torch.ones(D, dtype=torch.bfloat16))
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.k_scale_float = a.v_scale_float = 1.0
    a.k_dequant = a.v_dequant = torch.ones(128, 1)
    a._kv_view = None
    return a


def _bind(a, raw, mode, packed):
    if mode == "uint8":
        t = torch.from_dlpack(raw.view(torch.uint8)).view(2, NB, H, BS, D)
        k, v = (t[0].view(NB, H, BS // 2, D, 2) if packed else t[0]), t[1]
    else:
        t = raw.view(torch.bfloat16).view(2, NB, H, BS // 2, D)
        k, v = t[0], t[1]
    a._kv_view = (FP8, packed)
    a.k_cache, a.v_cache = k, v
    a.fp8_packed = a.k_cache.dim() == a.v_cache.dim() + 1
    return a


class _Prefill(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a

    def forward(self, h, cos, sin, slot, table, prior):
        md = {
            "slot_mapping": slot, "block_size": BS, "kv_segment_size": 2048,
            "block_table_tensor": table, "cached_seq_len": prior,
        }
        return self.a.forward_prefill(h, (cos, sin), {self.a.layer_name: md})


class _Decode(nn.Module):
    """forward_decode's cache handling around NF.attention_decode, then its write."""

    def __init__(self, a):
        super().__init__()
        self.a = a

    def forward(self, X, Wq, Wo, table, pos, slot):
        a = self.a
        ones = torch.ones(1, D, dtype=torch.bfloat16)
        kc, vc = a.k_cache, a.v_cache
        if kc.dim() == (5 if a.fp8_packed else 4):
            kc = kc.squeeze(1)
        if vc.dim() == 4:
            vc = vc.squeeze(1)
        out, k_new, v_new = NF.attention_decode(
            X=X, X_hidden_dim_actual=HID, rmsnorm_X_enabled=False, W_qkv=Wq, bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=1e-6,
            rmsnorm_QK_pre_rope_W_Q=ones, rmsnorm_QK_pre_rope_W_K=ones,
            rmsnorm_QK_post_rope_enabled=False, cos=None, sin=None, rope_contiguous_layout=True,
            K_cache_transposed=False, active_blocks_table=table, K_cache=kc, V_cache=vc,
            pos_ids=pos, softmax_scale=1.0 / math.sqrt(D), update_cache=False,
            W_out=Wo, bias_out=None, transposed_out=False, out_in_sb=False,
            k_scale=a.k_scale, v_scale=a.v_scale, fp8_packed=a.fp8_packed,
        )
        b = X.shape[0]
        a._write_kv(k_new.permute(1, 2, 0).reshape(b, D), v_new.reshape(b, D), slot, BS, prescaled=True)
        return out


def _trace(module, *args):
    got = {}

    def fw(gm, example_inputs):
        got["gm"] = gm
        return gm.forward

    torch._dynamo.reset()
    comp = torch.compile(
        module,
        backend=aot_autograd(fw_compiler=fw, keep_inference_input_mutations=True),
        fullgraph=True,
    )
    comp(*args)
    return got["gm"]


def _prefill_gm(mode, packed, sliding):
    a = _bind(_real_attn(sliding), _raw(), mode, packed)
    tokens = 16
    return _trace(
        _Prefill(a),
        torch.randn(tokens, HID).bfloat16(), torch.ones(tokens, D).bfloat16(),
        torch.zeros(tokens, D).bfloat16(), torch.arange(32, 32 + tokens),
        torch.tensor([[1, 2, 3]], dtype=torch.int32), torch.tensor([0], dtype=torch.int32),
    )


def _decode_gm(mode, packed):
    a = _bind(_real_attn(False), _raw(), mode, packed)
    b = 2
    g = torch.Generator().manual_seed(2)
    return _trace(
        _Decode(a),
        torch.randn(b, 1, HID, generator=g).bfloat16(),
        (torch.randn(HID, 3 * D, generator=g) / 16).bfloat16(),
        (torch.randn(D, HID, generator=g) / 11).bfloat16(),
        torch.tensor([[2, 4, 6, 8], [3, 5, 7, 9]], dtype=torch.int32),
        torch.tensor([45.0, 70.0]).view(b, 1),
        torch.tensor([2 * BS + 13, 5 * BS + 6]),
    )


def _serving_graphs(mode, packed):
    return {
        "prefill sliding": _prefill_gm(mode, packed, True),
        "prefill global": _prefill_gm(mode, packed, False),
        "decode": _decode_gm(mode, packed),
    }


@pytest.mark.parametrize("packed", [True, False])
def test_serving_graphs_have_only_same_width_bitcasts_and_two_cache_reads(packed):
    for label, gm in _serving_graphs("uint8", packed).items():
        views = _dtype_views(gm)
        assert views, label
        for n, i, o in views:
            assert _same_width(i, o), (
                f"{label}: width-changing view {n.name} {i.dtype}{tuple(i.shape)} -> {o.dtype}{tuple(o.shape)}"
            )
        big = [n.name for n, i, o in views if _bytes(i) >= CACHE_BYTES]
        assert len(big) == 2, (label, big)  # the K and the V read, nothing cache sized else


def test_detector_flags_the_bf16_carrier_graphs():
    """The check above is not vacuous: the BF16 carrier (3f5818a) narrows bf16 -> fp8 on the
    cache in every graph."""
    for label, gm in _serving_graphs("bf16", True).items():
        wide = [n.name for n, i, o in _dtype_views(gm) if _bytes(i) >= CACHE_BYTES and not _same_width(i, o)]
        assert wide, label


_PASS_THROUGH = {
    torch.ops.aten.view.default, torch.ops.aten.reshape.default, torch.ops.aten._unsafe_view.default,
    torch.ops.aten.unsqueeze.default, torch.ops.aten.squeeze.dim, torch.ops.aten.expand.default,
    torch.ops.aten.permute.default, torch.ops.aten.transpose.int, torch.ops.aten.clone.default,
    torch.ops.aten.detach.default, torch.ops.aten.contiguous.default, torch.ops.aten.slice.Tensor,
    torch.ops.aten.select.int, VIEW_DTYPE,
}


def _fresh_fp8_conversions(gm):
    """Float conversions whose input is a freshly quantized value (bf16 -> fp8 cast) reached only
    through layout ops, i.e. without going through the cache (index_put / gather)."""
    to_copy = torch.ops.aten._to_copy.default
    bad = []
    for n in gm.graph.nodes:
        if n.op != "call_function" or n.target != to_copy:
            continue
        out = n.meta["val"]
        src = n.args[0]
        if not out.dtype.is_floating_point or out.dtype in (FP8, torch.uint8):
            continue
        frontier, seen = [src], set()
        while frontier:
            x = frontier.pop()
            if x in seen or not hasattr(x, "target"):
                continue
            seen.add(x)
            if x.target == to_copy and x.meta["val"].dtype == FP8:
                bad.append((n.name, x.name))
            if x.target in _PASS_THROUGH:
                frontier.extend(a for a in x.args if hasattr(a, "target"))
    return bad


@pytest.mark.parametrize("mode", ["uint8", "bf16"])
@pytest.mark.parametrize("packed", [True, False])
def test_no_fresh_fp8_value_is_converted_to_float_in_the_same_graph(packed, mode, monkeypatch):
    """On the device bf16 -> fp8 -> f32 in one graph is fused and skips the fp8 rounding (12-12
    probe), so the model must never feed a freshly quantized K or V to a float conversion. Its
    quantized rows go to the cache only (index_put_); everything else reads the cache.

    The decode kernel is replaced by an opaque stub: NF.attention_decode's torch fallback (CPU
    mode only; step 7b of _torch_attention_decode_impl) quantizes the active K and V and widens
    them with k_fp8.to(X.dtype) in the same graph, which the NKI kernel on the device does not."""
    if mode == "bf16" and not packed:
        # The BF16 carrier's unpacked decode write bitcasts K_new rows with last-dim stride
        # B * S (permute + reshape), which torch refuses; Ergo's FP8 KV is packed anyway.
        pytest.skip("legacy BF16 carrier, unpacked K")

    def opaque_decode(**kw):
        x = kw["X"]
        b, s, _ = x.shape
        k_new = x[:, :, :D].permute(2, 0, 1).contiguous()  # [D, B, S]
        v_new = x[:, :, D : 2 * D].reshape(b, 1, s, D)
        return x * 1, k_new, v_new

    monkeypatch.setattr(NF, "attention_decode", opaque_decode)
    graphs = {
        "prefill sliding": _prefill_gm(mode, packed, True),
        "prefill global": _prefill_gm(mode, packed, False),
        "decode": _decode_gm(mode, packed),
    }
    for label, gm in graphs.items():
        assert _fresh_fp8_conversions(gm) == [], label
    # The detector sees the fallback's conversion when the real decode is traced.
    monkeypatch.undo()
    assert _fresh_fp8_conversions(_decode_gm(mode, packed))


# -- why the second storage object ---------------------------------------------------------


def _two_dtype_step(gk, gv, sk, sv, idx, kv, s):
    gk.index_put_((idx,), kv)
    gv.index_put_((idx,), kv)
    sk.index_put_((idx,), s)
    sv.index_put_((idx,), s)
    return sk.float().sum()


def _aot_eager_two_dtypes(g, sl):
    idx = torch.tensor([1, 4])
    kv = torch.randint(0, 255, (2, H, BS, D), dtype=torch.uint8)
    s = torch.randn(2, H, BS // 2, D).to(torch.bfloat16)
    torch._dynamo.reset()
    compiled = torch.compile(_two_dtype_step, backend="aot_eager", fullgraph=True)
    compiled(g[0], g[1], sl[0], sl[1], idx, kv, s)


def test_uint8_view_of_the_same_storage_object_hits_the_device_error():
    """A uint8 view does not get around AOTAutograd's check: it groups graph inputs by storage
    object and refuses mutated, overlapping inputs of different dtypes. Same-width does not
    matter, so the runner needs a second storage object for the FP8 layer."""
    raw = _raw()
    g = raw.view(torch.uint8).view(2, NB, H, BS, D)
    sl = raw.view(torch.bfloat16).view(2, NB, H, 16, D)
    assert g.untyped_storage()._cdata == sl.untyped_storage()._cdata
    with pytest.raises(Exception, match="views with different dtypes"):
        _aot_eager_two_dtypes(g, sl)


def test_uint8_alias_with_its_own_storage_object_is_accepted():
    raw = _raw()
    g = torch.from_dlpack(raw.view(torch.uint8)).view(2, NB, H, BS, D)
    sl = raw.view(torch.bfloat16).view(2, NB, H, 16, D)
    assert g.untyped_storage()._cdata != sl.untyped_storage()._cdata
    assert g.untyped_storage().data_ptr() == sl.untyped_storage().data_ptr()
    _aot_eager_two_dtypes(g, sl)  # no error (the stale whole-tensor write-back is aot_eager's)

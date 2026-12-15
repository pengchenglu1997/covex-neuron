"""The traced graph of an FP8 layer bound as a BF16 carrier (device failure 12-12).

First device run of 1590dfa: garbage tokens from the first request and, under load,
"Failed to allocate DEVICE memory" with every FP8 NEFF carrying ~0.8 GiB more scratch
and decode ~4.6x slower than BF16. The write path bitcast the WHOLE cache bf16 -> fp8
-> bf16 around every index_put_ (8 aten.view.dtype nodes per layer, all cache sized).

These tests trace the model's own _write_kv with aot_autograd (the Neuron native
backend's AOT settings), run the graph the way the Neuron post-AOT pass does (each
copy_ onto a graph input becomes an aliased output that is written back), and check
 - the KV bytes persist across two calls and equal the direct FP8 binding's;
 - the write path has no cache-sized aten.view.dtype and no cache-sized extra output;
 - the read property is one add-dim/last-dim bitcast with no reshape after it.
"""

import pytest
import torch
import torch.nn as nn
from torch._dynamo.backends.common import aot_autograd

from ergo_neuron.model import ErgoAttention

FP8 = torch.float8_e4m3fn
NB, H, BS, D = 6, 1, 32, 128
VIEW_DTYPE = torch.ops.aten.view.dtype
COPY_ = torch.ops.aten.copy_.default


def _attn(k, v, view, packed):
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a._kv_view = view
    a.k_cache = k
    a.v_cache = v
    a.fp8_packed = packed
    a.num_kv_heads_per_rank = H
    a.head_dim = D
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    return a


def _carrier(raw, packed):
    c = raw.view(torch.bfloat16).view(2, NB, H, BS // 2, D)
    return _attn(c[0], c[1], (FP8, packed), packed)


def _direct(raw, packed):
    t = raw.view(FP8).view(2, NB, H, BS, D)
    return _attn(t[0].view(NB, H, BS // 2, D, 2) if packed else t[0], t[1], None, packed)


class _Write(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.a = attn

    def forward(self, slot, kn, vn):
        self.a._write_kv(kn, vn, slot, BS)
        return slot.sum()


class _Read(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.a = attn

    def forward(self, x):
        return self.a.k_cache.clone(), self.a.v_cache.clone()


class _NeuronLike:
    """aot_autograd fw_compiler that runs the graph as the Neuron post-AOT pass shapes it.

    Every aten.copy_(graph_input, src) is erased and src becomes an extra output that
    aliases that input; the call then writes each aliased output back into its input
    (the NEFF's input_output_alias).
    """

    def __init__(self):
        self.gm = None
        self.aliases = []  # (input index, output index)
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
            res = gm(*args)
            for in_idx, out_idx in self.aliases:
                args[in_idx].copy_(res[out_idx])
            return res[:n_user]

        run._boxed_call = True
        return run


def _compile(module):
    nl = _NeuronLike()
    torch._dynamo.reset()
    comp = torch.compile(
        module,
        backend=aot_autograd(fw_compiler=nl, keep_inference_input_mutations=True),
        fullgraph=True,
    )
    return comp, nl


def _steps():
    g = torch.Generator().manual_seed(0)
    # An odd start (slot 33 = position 1 of block 1) so pairs straddle two calls, and a
    # padding slot (block 0), as prefill chunks and DCP non-owners produce.
    return [
        (torch.tensor([33, 34, 35, 36, 0]), torch.randn(5, H, D, generator=g).bfloat16()),
        (torch.tensor([37, 64 + 5, 64 + 4, 0, 40]), torch.randn(5, H, D, generator=g).bfloat16()),
    ]


@pytest.mark.parametrize("packed", [True, False])
def test_write_persists_across_two_calls_and_matches_direct_fp8(packed):
    raw_c = torch.zeros(2 * NB * H * BS * D, dtype=torch.int8)
    raw_d = raw_c.clone()
    comp, _ = _compile(_Write(_carrier(raw_c, packed)))
    direct = _Write(_direct(raw_d, packed))
    for slot, kv in _steps():
        comp(slot, kv, kv * 2)
        direct(slot, kv, kv * 2)
        assert torch.equal(raw_c, raw_d)
    assert int((raw_c != 0).sum()) > 0


@pytest.mark.parametrize("packed", [True, False])
def test_write_graph_has_no_cache_sized_bitcast_or_output(packed):
    raw = torch.zeros(2 * NB * H * BS * D, dtype=torch.int8)
    attn = _carrier(raw, packed)
    comp, nl = _compile(_Write(attn))
    slot, kv = _steps()[0]
    comp(slot, kv, kv)
    half_bytes = NB * H * BS * D  # one K or V half of the cache, in bytes

    def nbytes(t):
        return t.numel() * t.element_size()

    big_views = []
    for n in nl.gm.graph.nodes:
        if n.op == "call_function" and n.target == VIEW_DTYPE:
            vals = [n.meta["val"]] + [a.meta["val"] for a in n.args if hasattr(a, "meta")]
            if any(nbytes(v) >= half_bytes for v in vals):
                big_views.append(n.name)
    assert big_views == [], f"cache-sized dtype views in the write graph: {big_views}"

    # Only the aliased write-backs (K and V, each the bound bf16 input) may be cache
    # sized outputs; no other output exists beyond the user's.
    inputs = [n for n in nl.gm.graph.nodes if n.op == "placeholder"]
    outs = list(nl.gm.graph.output_node().args[0])
    assert len(outs) == nl.user_outputs + len(nl.aliases)
    for in_idx, out_idx in nl.aliases:
        assert outs[out_idx].meta["val"].dtype == torch.bfloat16 == inputs[in_idx].meta["val"].dtype
        assert outs[out_idx].meta["val"].shape == inputs[in_idx].meta["val"].shape


@pytest.mark.parametrize("packed", [True, False])
def test_read_is_one_bitcast_with_no_reshape_after_it(packed):
    raw = torch.zeros(2 * NB * H * BS * D, dtype=torch.int8)
    direct = _direct(raw, packed)
    comp, nl = _compile(_Read(_carrier(raw, packed)))
    k, v = comp(torch.zeros(1))
    assert k.dtype == v.dtype == FP8
    assert k.shape == direct.k_cache.shape and v.shape == direct.v_cache.shape
    bitcasts = [n for n in nl.gm.graph.nodes if n.op == "call_function" and n.target == VIEW_DTYPE]
    assert len(bitcasts) == 2  # K and V, nothing else
    for n in bitcasts:
        # (dynamo/AOT insert a detach after view.dtype; no view/reshape/squeeze may follow)
        shape_ops = {
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten._unsafe_view.default,
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.squeeze.dim,
        }
        frontier, seen = list(n.users), []
        while frontier:
            u = frontier.pop()
            seen.append(u.target)
            if u.target == torch.ops.aten.detach.default:
                frontier.extend(u.users)
        assert not shape_ops & set(seen), [str(t) for t in seen]
        assert torch.ops.aten.clone.default in seen

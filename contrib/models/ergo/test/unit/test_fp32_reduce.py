# SPDX-License-Identifier: Apache-2.0
"""FP32 accumulation of the cross-chip TP/EP reductions (ergo_neuron/reduce.py).

POLICY.md (MODELS.md): chip-to-chip reductions are "BF16 input, FP32 accumulation". The Neuron
collectives add in the dtype of the tensor they are given, so the layers upcast the BF16 partial
before the collective and downcast the sum after it (switch VLLM_NEURON_ERGO_FP32_REDUCE).

Checked here on CPU, with a simulated 64-rank group whose collective adds in the dtype of the
tensor it receives, one rank after another, rounding every add (what a BF16 collective does if
it keeps no wider accumulator; the real add order and width of the device collective are not
known, which is why FP32 is stated in the graph):
 - the FP32 path equals the float32 sum rounded once, bit for bit; the BF16 path does not
   (a negative control shows the check can fail), and has the larger error on random data;
 - all_reduce and reduce_scatter; a communicator that returns None, in place or out of place;
 - the routed expert partial of the MoE layer enters the collective unrounded (FP32 from the
   kernel to the residual add), and rounding it first gives another result;
 - which collectives of the Ergo layer (attention o_proj prefill and decode, dense layer, MoE
   routed + shared) see FP32 tensors under each mode and phase;
 - the mode off restores the call of the build before this change (BF16 tensor, in place);
 - a dynamo fullgraph eager trace of the changed functions: the graph holds one FP32 collective
   per reduction, with the cast before it and the cast back after it.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn as nn

import ergo_neuron.model as M
import ergo_neuron.reduce as R
import vllm_neuron.functional as NF
from ergo_neuron.model import ErgoDecoderLayer, ErgoRMSNorm

BF16, F32 = torch.bfloat16, torch.float32
W = 64  # TP world of the served Ergo
BIG, SMALL = 1024.0, 3.5  # scripts/coll_acc_pattern.py: 1024 + 3.5 rounds back to 1024 in BF16


def _set_mode(monkeypatch, mode):
    monkeypatch.setattr(R, "_MODE", mode)


def _pattern(cols, rows=1):
    """[W, rows, cols] BF16 partials: column j has BIG on rank j % W, SMALL elsewhere."""
    x = torch.full((W, rows, cols), SMALL, dtype=F32)
    j = torch.arange(cols)
    for r in range(W):
        x[r][:, (j % W) == r] = BIG
    return x.to(BF16)


class SimGroup:
    """Rank 0 of a W-rank group. ``partials`` are all ranks' tensors (rank 0 is the caller's own).

    The collective adds rank after rank in the dtype it is given, rounding every add.
    ``returns``: "same" (like vLLM's device communicator: in place, input returned), "new"
    (out of place, new tensor returned) or "none" (in place, nothing returned).
    """

    def __init__(self, partials, returns="same"):
        self.partials = partials
        self.returns = returns
        self.seen = []  # (op, dtype, shape) of every collective call

    def _sum(self, dtype):
        acc = self.partials[0].to(dtype)
        for p in self.partials[1:]:
            acc = acc + p.to(dtype)  # one rounded add per rank, in the collective's dtype
        return acc

    def all_reduce(self, x):
        self.seen.append(("all_reduce", x.dtype, tuple(x.shape)))
        total = self._sum(x.dtype)
        if self.returns == "new":
            return total
        x.copy_(total)
        return x if self.returns == "same" else None

    def reduce_scatter(self, x, dim=0):
        self.seen.append(("reduce_scatter", x.dtype, tuple(x.shape)))
        total = self._sum(x.dtype)
        return total.chunk(W, dim=dim)[0].contiguous()

    def all_gather(self, x, dim=0):
        return torch.cat([x] * 2, dim=dim)  # layer tests use world 2 for token shards


def _oracle(partials):
    """float32 sum of the BF16 partials, rounded once to BF16."""
    return partials.float().sum(0).to(BF16)


# -- the arithmetic ------------------------------------------------------------------------


@pytest.mark.parametrize("returns", ["same", "new", "none"])
def test_all_reduce_fp32_equals_one_rounding_and_bf16_does_not(monkeypatch, returns):
    p = _pattern(cols=256)
    want = _oracle(p)
    _set_mode(monkeypatch, "all")
    g = SimGroup(p, returns)
    got = R.all_reduce(g, p[0].clone(), is_decode=True)
    assert got.dtype == BF16 and torch.equal(got, want)
    assert g.seen == [("all_reduce", F32, (1, 256))]
    # negative control: the same inputs through the BF16 collective lose the small terms
    _set_mode(monkeypatch, "off")
    g = SimGroup(p)
    bad = R.all_reduce(g, p[0].clone(), is_decode=True)
    assert bad.dtype == BF16 and g.seen == [("all_reduce", BF16, (1, 256))]
    assert not torch.equal(bad, want)
    assert (bad != want).float().mean() > 0.5, "the pattern must hit most columns"


def test_reduce_scatter_fp32_equals_one_rounding_and_bf16_does_not(monkeypatch):
    p = _pattern(cols=128, rows=W)  # scatter dim 0: one row per rank
    want = _oracle(p).chunk(W, 0)[0]
    _set_mode(monkeypatch, "all")
    g = SimGroup(p)
    got = R.reduce_scatter(g, p[0].clone(), is_decode=False, dim=0)
    assert got.dtype == BF16 and torch.equal(got, want)
    assert g.seen == [("reduce_scatter", F32, (W, 128))]
    _set_mode(monkeypatch, "off")
    g = SimGroup(p)
    bad = R.reduce_scatter(g, p[0].clone(), is_decode=False, dim=0)
    assert g.seen == [("reduce_scatter", BF16, (W, 128))] and not torch.equal(bad, want)


def test_random_partials_fp32_is_within_one_ulp_and_beats_bf16(monkeypatch):
    g_ = torch.Generator().manual_seed(0)
    p = (torch.randn(W, 64, 512, generator=g_) * 3).to(BF16)
    exact = p.double().sum(0)
    ulp = torch.finfo(BF16).eps * exact.abs().clamp_min(1e-30)  # BF16 spacing is eps * 2^e
    err = {}
    for mode in ("all", "off"):
        _set_mode(monkeypatch, mode)
        out = R.all_reduce(SimGroup(p), p[0].clone(), is_decode=True)
        err[mode] = (out.double() - exact).abs()
        if mode == "all":
            assert torch.equal(out, _oracle(p))
    assert (err["all"] <= ulp).all(), "one BF16 rounding of the sum"
    assert err["all"].mean() < 0.5 * err["off"].mean()


def test_fp32_input_and_off_mode_keep_the_old_call(monkeypatch):
    p = _pattern(64)
    # off: the BF16 tensor goes in, in place, and the same tensor comes back
    _set_mode(monkeypatch, "off")
    x = p[0].clone()
    g = SimGroup(p)
    assert R.all_reduce(g, x, is_decode=False) is x
    assert g.seen[0][1] == BF16
    # an FP32 tensor (embedding path) is never cast
    _set_mode(monkeypatch, "all")
    xf = p[0].float().clone()
    g = SimGroup(p)
    out = R.all_reduce(g, xf, is_decode=True)
    assert out.dtype == F32 and g.seen[0][1] == F32


def test_bad_mode_is_refused(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_REDUCE", "fp16")
    import importlib

    with pytest.raises(ValueError):
        importlib.reload(R)
    monkeypatch.delenv("VLLM_NEURON_ERGO_FP32_REDUCE")
    importlib.reload(R)
    assert R._MODE == "all"


# -- which collectives of the Ergo layer see FP32 --------------------------------------------

HID = 128


class _TP:
    """world 2 group that records dtypes; sums by doubling (value is irrelevant here)."""

    world_size = 2

    def __init__(self):
        self.seen = []
        self.shapes = []

    def all_gather(self, x, dim=0):
        return torch.cat([x, x], dim=dim)

    def reduce_scatter(self, x, dim=0):
        self.seen.append(("reduce_scatter", x.dtype))
        self.shapes.append(tuple(x.shape))
        return x.chunk(2, dim=dim)[0].contiguous()

    def all_reduce(self, x):
        self.seen.append(("all_reduce", x.dtype))
        self.shapes.append(tuple(x.shape))
        return x


def _layer(dense):
    lyr = ErgoDecoderLayer.__new__(ErgoDecoderLayer)
    nn.Module.__init__(lyr)
    lyr.dtype, lyr.world_size, lyr.dense, lyr.tp_group = BF16, 2, dense, _TP()
    if dense:
        lyr.mlp = lambda x: torch.ones_like(x)
    else:
        mlp = nn.Module()
        mlp.forward = lambda x, mask=None: (torch.ones_like(x).float(), torch.ones_like(x).float())
        mlp.shared_norm = ErgoRMSNorm(HID, 1e-6)
        lyr.mlp = mlp
    return lyr


@pytest.mark.parametrize("dense", [True, False], ids=["dense_layer0", "moe"])
@pytest.mark.parametrize(
    "mode,is_decode,expect",
    [
        ("all", False, F32), ("all", True, F32),
        ("prefill", False, F32), ("prefill", True, BF16),
        ("off", False, BF16), ("off", True, BF16),
    ],
)
def test_ffn_collective_dtype(monkeypatch, dense, mode, is_decode, expect):
    _set_mode(monkeypatch, mode)
    lyr = _layer(dense)
    x = torch.randn(8, HID).to(BF16)
    out = lyr._ffn(x, is_decode)
    op = "all_reduce" if is_decode else "reduce_scatter"
    # Decode MoE sends shared then routed in two 1x-hidden Mesh collectives (overlapped);
    # dense layer-0 sends 1x-hidden; prefill MoE (with _PREFILL_SPLIT_REDUCE=False) sends joined 2x-hidden.
    split_decode_moe = is_decode and not dense
    n_ops = 2 if split_decode_moe else 1
    width = HID if (dense or split_decode_moe) else 2 * HID
    assert lyr.tp_group.seen == [(op, expect)] * n_ops
    assert out.dtype == F32 and out.shape[-1] == HID
    rows = 8 if is_decode else 16  # prefill gathers the token shards of the 2 simulated ranks
    assert lyr.tp_group.shapes == [(rows, width)] * n_ops


class _RecTP(_TP):
    """Keeps every tensor each collective receives."""

    def __init__(self):
        super().__init__()
        self.sent_list = []

    def all_reduce(self, x):
        self.sent = x.clone()
        self.sent_list.append(self.sent)
        return super().all_reduce(x)

    def reduce_scatter(self, x, dim=0):
        self.sent = x.clone()
        self.sent_list.append(self.sent)
        return super().reduce_scatter(x, dim)


@pytest.mark.parametrize("is_decode", [True, False], ids=["decode", "prefill"])
@pytest.mark.parametrize("mode", ["all", "prefill", "off"])
def test_routed_partial_enters_the_collective_unrounded(monkeypatch, mode, is_decode):
    _set_mode(monkeypatch, mode)
    lyr = _layer(dense=False)
    lyr.tp_group = _RecTP()
    rows = 8 if is_decode else 16
    g = torch.Generator().manual_seed(3)
    routed = torch.randn(rows, HID, generator=g)  # FP32 values BF16 cannot hold
    shared = torch.randn(rows, HID, generator=g).to(BF16)
    assert not torch.equal(routed.to(BF16).float(), routed)
    lyr.mlp.forward = lambda x, mask=None: (routed, shared)
    out = lyr._ffn(torch.randn(8, HID).to(BF16), is_decode)

    fp32 = mode == "all" or (mode == "prefill" and not is_decode)
    if is_decode:
        assert len(lyr.tp_group.sent_list) == 2
        sent_shared, sent_routed = lyr.tp_group.sent_list
    else:
        sent_routed, sent_shared = lyr.tp_group.sent.chunk(2, dim=-1)
    want = routed if fp32 else routed.to(BF16)
    assert sent_routed.dtype == want.dtype and torch.equal(sent_routed, want)
    assert torch.equal(sent_shared.float(), shared.float())
    # and it leaves the layer unrounded: routed + norm(shared), both FP32
    norm = lyr.mlp.shared_norm(shared[:8].float())
    assert torch.equal(out, want[:8].float() + norm)
    assert torch.equal(out, routed.to(BF16)[:8].float() + norm) == (not fp32), "rounding first must show"


def test_attention_o_proj_collectives(monkeypatch):
    """forward_prefill's reduce_scatter and forward_decode's all_reduce."""
    from test_fp8_prefill_bf16 import _global_attn, _prefill  # same fixtures as the FP8 KV tests

    for mode, want_pre, want_dec in [("all", F32, F32), ("prefill", F32, BF16), ("off", BF16, BF16)]:
        _set_mode(monkeypatch, mode)
        a = _global_attn()
        a.world_size, a.tp_group = 2, _TP()
        _prefill(a, monkeypatch)
        assert a.tp_group.seen == [("reduce_scatter", want_pre)], mode

        # decode: the kernel is replaced by a stub returning the BF16 partial o_proj output
        a = _global_attn()
        a.world_size, a.tp_group = 2, _TP()
        a.dcp_size, a.dcp_group = 1, None
        a.fp8_packed, a._kv_view = False, None
        a.k_cache = torch.zeros(12, 1, 32, 128, dtype=BF16)
        a.v_cache = torch.zeros(12, 1, 32, 128, dtype=BF16)
        a.k_scale = a.v_scale = None
        B = 2
        seen_out = {}

        def stub(**kw):
            seen_out["x"] = torch.ones(B, HID, dtype=BF16)
            return seen_out["x"], torch.zeros(128, B, 1, dtype=BF16), torch.zeros(B, 1, 1, 128, dtype=BF16)

        monkeypatch.setattr(NF, "attention_decode", stub)
        md = {"slot_mapping": torch.arange(B) + 64, "block_size": 32,
              "block_table_tensor": torch.tensor([[2, 3], [4, 5]])}
        cos = torch.ones(B, 128, dtype=BF16)
        sin = torch.zeros(B, 128, dtype=BF16)
        out = a.forward_decode(torch.randn(B, HID).to(BF16), torch.arange(B), (cos, sin), {a.layer_name: md})
        assert a.tp_group.seen == [("all_reduce", want_dec)], mode
        assert out.dtype == BF16 and out.shape == (B, HID)


# -- dynamo fullgraph eager trace --------------------------------------------------------------

_LIB = torch.library.Library("ergo_fp32red_test", "DEF")
_LIB.define("coll(Tensor x) -> Tensor")
_LIB.impl("coll", lambda x: x * 2, "CompositeExplicitAutograd")  # stands for the W-rank sum


class _OpGroup:
    """Group whose collectives are one custom op each, so the traced graph shows their dtype."""

    def all_reduce(self, x):
        return torch.ops.ergo_fp32red_test.coll(x)

    def reduce_scatter(self, x, dim=0):
        return torch.ops.ergo_fp32red_test.coll(x)


def _trace(fn, *args):
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    out = torch.compile(fn, backend=backend, fullgraph=True)(*args)
    assert len(graphs) == 1
    return out, graphs[0]


def _collective_nodes(gm):
    return [n for n in gm.graph.nodes
            if n.op == "call_function" and "ergo_fp32red_test" in str(n.target)]


@pytest.mark.parametrize("op", ["all_reduce", "reduce_scatter"])
def test_dynamo_fullgraph_trace_has_fp32_collective(monkeypatch, op):
    _set_mode(monkeypatch, "all")
    g = _OpGroup()
    fn = (lambda x: R.all_reduce(g, x, True)) if op == "all_reduce" else (lambda x: R.reduce_scatter(g, x, False))
    x = torch.randn(4, 16).to(BF16)
    out, gm = _trace(fn, x)
    nodes = _collective_nodes(gm)
    assert len(nodes) == 1
    (arg,) = nodes[0].args
    assert arg.meta["example_value"].dtype == F32, "the collective input is FP32"
    assert nodes[0].meta["example_value"].dtype == F32
    assert out.dtype == BF16 and torch.equal(out, (x.float() * 2).to(BF16))
    # the cast after the collective is the last node before the output
    to_nodes = [n for n in gm.graph.nodes if n.op == "call_method" and n.target == "to"]
    assert any(n.args[0] is nodes[0] for n in to_nodes), "downcast reads the collective output"
    # off: the collective sees the BF16 tensor and no cast is traced around it
    _set_mode(monkeypatch, "off")
    torch._dynamo.reset()
    _, gm = _trace(fn, x)
    (arg,) = _collective_nodes(gm)[0].args
    assert arg.meta["example_value"].dtype == BF16


@pytest.mark.parametrize("is_decode", [True, False], ids=["decode", "prefill"])
@pytest.mark.parametrize("mode", ["all", "prefill", "off"])
def test_two_collectives_give_the_joined_result(monkeypatch, mode, is_decode):
    """Split collectives (always on for decode to stay on Mesh <=1.05 MB and overlap shared with
    routed; controlled by VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE in prefill) produce the exact
    same result as a joined collective, in the same dtype."""
    import ergo_neuron.model as M

    _set_mode(monkeypatch, mode)
    rows = 8 if is_decode else 16
    g = torch.Generator().manual_seed(3)
    routed, shared = torch.randn(rows, HID, generator=g), torch.randn(rows, HID, generator=g).to(BF16)
    x = torch.randn(8, HID, generator=g).to(BF16)
    outs, groups = [], []
    for split in (False, True):
        monkeypatch.setattr(M, "_PREFILL_SPLIT_REDUCE", split)
        lyr = _layer(dense=False)
        lyr.mlp.forward = lambda x, mask=None: (routed, shared)
        outs.append(lyr._ffn(x, is_decode))
        groups.append(lyr.tp_group)
    assert torch.equal(outs[0], outs[1]) and outs[1].dtype == F32
    joined, split = groups
    if is_decode:
        assert joined.shapes == [(rows, HID)] * 2
        assert split.shapes == [(rows, HID)] * 2
    else:
        assert joined.shapes == [(rows, 2 * HID)]
        assert split.shapes == [(rows, HID)] * 2
    assert {t for _, t in split.seen} == {t for _, t in joined.seen}


def test_dynamo_fullgraph_trace_of_the_layer_ffn(monkeypatch):
    """The MoE _ffn traces as one graph: decode emits two overlapped FP32 collectives (shared then
    routed, each 1x hidden), prefill with _PREFILL_SPLIT_REDUCE=False emits one joined collective."""
    _set_mode(monkeypatch, "all")
    lyr = _layer(dense=False)
    lyr.tp_group = _OpGroup()
    lyr.tp_group.all_gather = lambda x, dim=0: torch.cat([x, x], dim=dim)
    x = torch.randn(8, HID).to(BF16)
    for is_decode in (True, False):
        torch._dynamo.reset()
        out, gm = _trace(lambda t, d=is_decode: lyr._ffn(t, d), x)
        nodes = _collective_nodes(gm)
        if is_decode:
            assert len(nodes) == 2
            assert all(n.args[0].meta["example_value"].dtype == F32 for n in nodes)
            assert all(n.args[0].meta["example_value"].shape[-1] == HID for n in nodes)
        else:
            assert len(nodes) == 1 and nodes[0].args[0].meta["example_value"].dtype == F32
            assert nodes[0].args[0].meta["example_value"].shape[-1] == 2 * HID
        assert out.dtype == F32


# -- the run-log line ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,pre,dec", [("all", "fp32", "fp32"), ("prefill", "fp32", "bf16"), ("off", "bf16", "bf16")]
)
def test_run_log_line_names_the_dtypes(monkeypatch, mode, pre, dec):
    _set_mode(monkeypatch, mode)
    line = R.describe(64, 64, 1)
    assert f"prefill reduce_scatter={pre}, decode all_reduce={dec}" in line
    assert "64 attention o_proj + 1 dense-MLP + 63 MoE" in line
    assert "no cross-chip" in R.describe(1, 64, 1)

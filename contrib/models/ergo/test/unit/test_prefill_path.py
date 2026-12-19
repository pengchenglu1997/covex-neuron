# SPDX-License-Identifier: Apache-2.0
"""Two switches of the prefill chunk, both off by default (CPU, random weights).

VLLM_NEURON_ERGO_HEAD_ROWS: a prefill chunk split over the cores gathers only the rows it
samples before the LM head (each core fills the rows of its own shard, zeros elsewhere, one
sum over cores), instead of an all-gather of the whole chunk followed by an index_select.
The rows are identical: the sum adds one value to exact zeros.

VLLM_NEURON_ERGO_ROUTE_LOCAL: a prefill MoE layer routes the rows of its own shard (router
matmul, sigmoid, top-k) and gathers weights and ids, instead of routing every row on every
core. Rows are routed independently and the dtypes are unchanged (FP32 logits from BF16
operands, weights rounded to BF16 as before), so the routing, and the layer output, are
identical.

Part of the plan that does not exist in this code: the prefill MoE block is already 256 rows
(``_PREFILL_BLOCK``, and the kernel takes a multiple of 256), so there is nothing to widen.
A chunk with no sampled row still runs a head on its padded sampling positions: the graph
shape is fixed, so skipping it would be a new graph.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import threading
import types

import ergo_neuron.config as C
import ergo_neuron.model as M
import ergo_neuron.moe as moe_mod
import pytest
import torch
from ergo_neuron.model import ErgoDecoderLayer, ErgoForCausalLM, ErgoModel
from ergo_neuron.moe import ErgoMoE
from torch import nn

F32, BF16 = torch.float32, torch.bfloat16
W, N, H, V = 4, 16, 32, 48  # cores, rows per core, hidden, vocab
T = W * N


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    monkeypatch.delenv(C.HEAD_ROWS_ENV, raising=False)
    monkeypatch.delenv(C.ROUTE_LOCAL_ENV, raising=False)


# -- the switches -------------------------------------------------------------------------


@pytest.mark.parametrize("value, on", [(None, False), ("", False), ("0", False), ("1", True), (" TRUE ", True)])
def test_switch_values(monkeypatch, value, on):
    for env, fn in ((C.HEAD_ROWS_ENV, C.head_rows), (C.ROUTE_LOCAL_ENV, C.route_local)):
        if value is not None:
            monkeypatch.setenv(env, value)
        assert fn() is on


@pytest.mark.parametrize("env", [C.HEAD_ROWS_ENV, C.ROUTE_LOCAL_ENV])
def test_bad_value_is_refused(monkeypatch, env):
    monkeypatch.setenv(env, "maybe")
    with pytest.raises(ValueError, match="must be 1 or 0"):
        (C.head_rows if env == C.HEAD_ROWS_ENV else C.route_local)()


def _fingerprint(monkeypatch, **env):
    import vllm_neuron.vllm.inductor_cache as IC

    for name in (C.HEAD_ROWS_ENV, C.ROUTE_LOCAL_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for name, value in dict(
        _collect_buckets={"b": [1]}, _kv_cache_sizing={}, _prefix_match_unit=128,
        _platform_target="trn2", _compiler_options={}, _versions={}, _neff_cache_dir="",
    ).items():
        monkeypatch.setattr(IC, name, lambda *a, _v=value, **k: _v)
    inputs = IC.build_fingerprint_inputs(types.SimpleNamespace(compute_hash=lambda: "h"), None)
    return inputs, IC.compute_fingerprint(inputs)


def test_compile_cache_key_follows_both_switches_and_the_default_is_unchanged():
    mp = pytest.MonkeyPatch()
    try:
        base_inputs, base = _fingerprint(mp)
        assert "model_switches" not in base_inputs
        assert _fingerprint(mp, **{C.HEAD_ROWS_ENV: "0"})[1] == base
        head_inputs, head = _fingerprint(mp, **{C.HEAD_ROWS_ENV: "1"})
        route_inputs, route = _fingerprint(mp, **{C.ROUTE_LOCAL_ENV: "true"})
        assert head_inputs["model_switches"] == {C.HEAD_ROWS_ENV: "1"}
        assert route_inputs["model_switches"] == {C.ROUTE_LOCAL_ENV: "1"}
        assert len({base, head, route}) == 3
        both = _fingerprint(mp, **{C.HEAD_ROWS_ENV: "1", C.ROUTE_LOCAL_ENV: "1"})[1]
        assert both not in (base, head, route)
    finally:
        mp.undo()


# -- a world of W cores run as threads ---------------------------------------------------------


class _Comm:
    def __init__(self, world):
        self.world, self.barrier, self.buf = world, threading.Barrier(world), [None] * world
        self.calls = []  # (op, shape) of rank 0

    def exchange(self, rank, x):
        self.buf[rank] = x
        self.barrier.wait()
        parts = list(self.buf)
        self.barrier.wait()
        return parts


class _Group:
    def __init__(self, comm, rank):
        self.comm, self.rank_in_group, self.world_size = comm, rank, comm.world

    def all_gather(self, x, dim=0):
        if self.rank_in_group == 0:
            self.comm.calls.append(("all_gather", tuple(x.shape)))
        return torch.cat(self.comm.exchange(self.rank_in_group, x), dim=dim)

    def all_reduce(self, x):
        if self.rank_in_group == 0:
            self.comm.calls.append(("all_reduce", tuple(x.shape)))
        parts = self.comm.exchange(self.rank_in_group, x.clone())
        out = parts[0].clone()
        for p in parts[1:]:
            out = out + p
        return out  # out of place


def _world(fn):
    """Run ``fn(rank, group)`` on W threads; returns (per-rank results, rank 0's collective calls)."""
    comm, out, err = _Comm(W), [None] * W, []

    def run(rank):
        try:
            out[rank] = fn(rank, _Group(comm, rank))
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            comm.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(W)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if err:
        raise err[0]
    return out, comm.calls


# -- part 1: the head ----------------------------------------------------------------------------


class _Layer(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.self_attn = types.SimpleNamespace(layer_name=f"layers.{i}.self_attn")

    def forward(self, h, positions, pe, md, is_decode, token_mask):
        return h * 1.5 + 0.25


class _Embed(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, ids, scatter_tokens=False, rank=None):
        x = self.table[ids]
        return x.chunk(W, dim=0)[int(rank)] if scatter_tokens else x


def _lm(group, table, head):
    body = ErgoModel.__new__(ErgoModel)
    nn.Module.__init__(body)
    body.config = types.SimpleNamespace(torch_dtype=F32)
    body.tp_group, body.world_size = group, W
    body.embed_tokens = _Embed(table)
    body.layers = nn.ModuleList([_Layer(0)])
    body.norm = nn.Identity()
    body.rotary_emb = lambda positions, dtype: None
    body.aux_hidden_state_layers = []
    lm = ErgoForCausalLM.__new__(ErgoForCausalLM)
    nn.Module.__init__(lm)
    lm.config = types.SimpleNamespace(torch_dtype=F32, vocab_size=V)
    lm.model, lm.world_size, lm.tp_group = body, W, group
    lm.lm_head = head
    lm.on_device_sampling_config = None
    lm._gather_logits = False
    return lm


def _logits(monkeypatch, positions, switch, is_decode=False, rows=T):
    g = torch.Generator().manual_seed(3)
    table = torch.randn(64, H, generator=g)
    ids = torch.randint(0, 64, (rows,), generator=g)
    head = nn.Linear(H, V, bias=False)
    head.weight.data.copy_(torch.randn(V, H, generator=g))
    if switch:
        monkeypatch.setenv(C.HEAD_ROWS_ENV, "1")
    md = {"layers.0.self_attn": {
        "max_query_len": 100 if not is_decode else 1, "decode_token_threshold": 16, "slot_mapping": torch.ones(rows),
    }}

    def run(rank, group):
        lm = _lm(group, table, head)
        return lm(ids, positions=torch.arange(rows), attn_metadata=md, sampling_positions=positions,
                  rank=torch.tensor([rank]))

    return _world(run)


# sampled rows at the start, the middle and the end of the chunk, a core's own boundary, a repeat
CASES = {
    "start": [0],
    "middle": [T // 2 + 3],
    "end": [T - 1],
    "three": [0, T // 2 + 3, T - 1],
    "boundaries": [N - 1, N, 2 * N - 1, 2 * N],
    "repeat_and_unsorted": [T - 1, 5, 5, 0, 37],
    "padded_with_zero": [20, 0, 0, 0],  # the runner pads unused slots
    "none_sampled_all_padding": [0, 0, 0, 0],
    "empty": [],
}


@pytest.mark.parametrize("name", list(CASES))
def test_head_rows_equal_the_old_path(monkeypatch, name):
    pos = torch.tensor(CASES[name], dtype=torch.int32)
    old, old_calls = _logits(monkeypatch, pos, switch=False)
    new, new_calls = _logits(monkeypatch, pos, switch=True)
    for r in range(W):
        assert new[r].shape == (len(pos), V)
        assert torch.equal(new[r], old[r]), name
        assert torch.equal(new[r], new[0])
    # the old path gathers the whole chunk, the new one sums only the sampled rows
    assert old_calls == [("all_gather", (N, H))]  # each core sends its shard
    assert new_calls == [("all_reduce", (len(pos), H))]


def test_head_rows_with_the_switch_off_is_the_old_graph(monkeypatch):
    """Off: the model is called as before (five arguments, so a stub with the old signature works)."""
    seen = {}

    class Body(nn.Module):
        aux_hidden_state_layers: list = []

        def forward(self, input_ids, positions, md, rank, is_decode):
            seen["called"] = True
            return torch.randn(T, H), None

    lm = _lm(types.SimpleNamespace(world_size=W), torch.zeros(1, H), nn.Linear(H, V, bias=False))
    lm.model = Body()
    md = {"layers.0.self_attn": {"max_query_len": 100, "decode_token_threshold": 16}}
    out = lm(torch.zeros(T, dtype=torch.long), positions=torch.arange(T), attn_metadata=md,
             sampling_positions=torch.tensor([1, 2]), rank=torch.tensor([0]))
    assert seen and out.shape == (2, V)


def test_many_sampled_rows_keep_the_whole_gather(monkeypatch):
    pos = torch.arange(T // 2 + 1, dtype=torch.int32)  # more than half the chunk
    old, _ = _logits(monkeypatch, pos, switch=False)
    new, calls = _logits(monkeypatch, pos, switch=True)
    assert calls == [("all_gather", (N, H))]
    assert all(torch.equal(a, b) for a, b in zip(old, new))


def test_decode_is_untouched_by_the_switch(monkeypatch):
    pos = torch.tensor([1, 3], dtype=torch.int32)
    # decode keeps tokens on every core: no gather, no sum
    out, calls = _logits(monkeypatch, pos, switch=True, is_decode=True, rows=4)
    assert calls == [] and out[0].shape == (2, V)


def test_gather_sampled_rows_ignores_garbage_on_other_cores():
    """A NaN in a row nobody sampled, or in a row another core owns, must not reach the result."""
    g = torch.Generator().manual_seed(5)
    full = torch.randn(T, H, generator=g)
    full[7] = float("nan")  # core 0's row, not sampled
    pos = torch.tensor([N + 2, 2 * N + 5], dtype=torch.int32)

    def run(rank, group):
        return M.gather_sampled_rows(group, full[rank * N : (rank + 1) * N].clone(), pos, torch.tensor([rank]))

    out, _ = _world(run)
    for o in out:
        assert torch.equal(o, full.index_select(0, pos.long()))


# -- part 2: routing on the core's own rows ------------------------------------------------------

E, K, HM = 16, 4, 64


def _moe(seed=0):
    g = torch.Generator().manual_seed(seed)
    m = ErgoMoE.__new__(ErgoMoE)
    nn.Module.__init__(m)
    m.tp_group = types.SimpleNamespace(world_size=1)  # every expert on this stand-in core
    m.num_experts = m.num_local = E
    m.top_k, m.scale, m.eps = K, 2.5, 1e-6
    m.router_weight = nn.Parameter(torch.randn(HM, E, generator=g).to(BF16))
    m.router_bias = nn.Parameter(torch.randn(E, generator=g) * 0.1)
    I = 32
    m.up_weight = torch.randn(E, HM, I, generator=g).to(BF16)
    m.up_scale = torch.ones(E, I)
    m.down_weight = torch.randn(E, I, HM, generator=g).to(BF16)
    m.down_scale = torch.ones(E, HM)
    m.expert_norm = torch.ones(E, HM)
    m.shared_up = nn.Parameter(torch.randn(HM, 8, generator=g).to(BF16))
    m.shared_down = nn.Parameter(torch.randn(8, HM, generator=g).to(BF16))
    m.shared_norm_weight = nn.Parameter(torch.ones(HM))
    return m


def test_route_rows_packs_the_routing_exactly():
    m = _moe()
    x = torch.randn(24, HM).to(BF16)
    w, ids = moe_mod.route(x, m.router_weight, m.router_bias, K, m.scale)
    packed = m.route_rows(x)
    assert packed.dtype is F32 and packed.shape == (24, 2 * K)
    assert torch.equal(packed[:, :K], w)
    assert torch.equal(packed[:, K:].to(torch.int64), ids)


def _layer(m, locals_x):
    lyr = ErgoDecoderLayer.__new__(ErgoDecoderLayer)
    nn.Module.__init__(lyr)
    lyr.dtype, lyr.world_size, lyr.dense, lyr.mlp = BF16, W, False, m
    calls = []

    class Group:
        world_size = W

        def all_gather(self, x, dim=0):
            calls.append(("all_gather", tuple(x.shape)))
            if x.shape[-1] == HM:
                return torch.cat(locals_x, dim=dim)
            return torch.cat([m.route_rows(xi) for xi in locals_x], dim=dim)  # what the other cores send

    lyr.tp_group = Group()
    lyr._calls = calls
    return lyr


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_local_routing_gives_the_same_layer_output(monkeypatch, seed, masked):
    monkeypatch.setattr(moe_mod, "_REFERENCE", True)  # torch experts: the test is about the routing
    monkeypatch.setattr(M._reduce, "reduce_scatter", lambda group, x, is_decode, dim=0: x.chunk(W, dim=dim)[1])
    m = _moe(seed)
    g = torch.Generator().manual_seed(100 + seed)
    locals_x = [torch.randn(N, HM, generator=g).to(BF16) for _ in range(W)]
    mask = None
    if masked:
        mask = torch.ones(T, dtype=torch.bool)
        mask[T - 5 :] = False  # bucket padding
        mask[N + 3] = False
    lyr = _layer(m, locals_x)
    off = lyr._ffn(locals_x[1], False, mask)
    assert lyr._calls == [("all_gather", (N, HM))]
    monkeypatch.setenv(C.ROUTE_LOCAL_ENV, "1")
    lyr = _layer(m, locals_x)
    on = lyr._ffn(locals_x[1], False, mask)
    # one small gather of the routing (weights and ids), then the activations as before
    assert lyr._calls == [("all_gather", (N, 2 * K)), ("all_gather", (N, HM))]
    assert on.dtype is F32 and torch.equal(on, off)


def test_local_routing_is_only_for_split_prefill_moe_layers(monkeypatch):
    monkeypatch.setenv(C.ROUTE_LOCAL_ENV, "1")
    monkeypatch.setattr(moe_mod, "_REFERENCE", True)
    m = _moe()
    x = torch.randn(N, HM).to(BF16)
    lyr = _layer(m, [x] * W)
    monkeypatch.setattr(M._reduce, "all_reduce", lambda group, x, is_decode: x)
    lyr._ffn(x, True)  # decode: tokens on every core, nothing to gather
    assert lyr._calls == []
    lyr.dense = True
    lyr.mlp = nn.Identity()
    monkeypatch.setattr(M._reduce, "reduce_scatter", lambda group, x, is_decode, dim=0: x[:N])
    lyr._ffn(x, False)  # the dense layer has no router
    assert lyr._calls == [("all_gather", (N, HM))]


def test_a_routing_that_differs_changes_the_output(monkeypatch):
    """Negative control: the equality above can fail (a changed id changes the layer output)."""
    monkeypatch.setattr(moe_mod, "_REFERENCE", True)
    m = _moe()
    x = torch.randn(T, HM).to(BF16)
    packed = m.route_rows(x)
    bad = packed.clone()
    bad[:, K] = (bad[:, K] + 1) % E
    ok = m(x, None, packed)[0]
    assert not torch.equal(ok, m(x, None, bad)[0])
    assert torch.equal(ok, m(x)[0])

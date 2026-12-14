# SPDX-License-Identifier: Apache-2.0
"""CPU test: Ergo returns the auxiliary hidden states a DSpark drafter reads.

``ErgoModel`` captures the residual stream entering each layer named in
``aux_hidden_state_layers`` (BF16), gathers it over TP after a sequence-parallel
prefill, and ``ErgoForCausalLM`` returns it in the tuple shapes the V1 runner
parses. Decoder layers are stubs here: layer i adds i + 1 to the stream, so the
stream entering layer i is ``embed + i * (i + 1) / 2``.
"""

import threading
import types

import ergo_neuron.model as ergo_model
import pytest
import torch
from ergo_neuron.model import ErgoForCausalLM, ErgoModel
from torch import nn

H, V, L = 16, 64, 8


class _AddLayer(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        self.self_attn = types.SimpleNamespace(layer_name=f"layers.{i}.self_attn")

    def forward(self, h, positions, pe, md, is_decode, token_mask):
        return h + (self.i + 1)


class _Embed(nn.Module):
    """Vocab lookup; under sequence parallelism returns this rank's token chunk."""

    def __init__(self, table, world):
        super().__init__()
        self.table, self.world = table, world

    def forward(self, ids, scatter_tokens=False, rank=None):
        x = self.table[ids]
        return x.chunk(self.world, dim=0)[rank] if scatter_tokens else x


class _Comm:
    def __init__(self, world):
        self.world, self.barrier, self.buf = (
            world,
            threading.Barrier(world),
            [None] * world,
        )

    def all_gather(self, rank, x, dim):
        self.buf[rank] = x
        self.barrier.wait()
        out = torch.cat(list(self.buf), dim=dim)
        self.barrier.wait()
        return out


class _Group:
    def __init__(self, comm, rank):
        self.comm, self.rank_in_group, self.world_size = comm, rank, comm.world

    def all_gather(self, x, dim=0):
        return self.comm.all_gather(self.rank_in_group, x, dim)


def _model(group, table, aux_layers):
    m = ErgoModel.__new__(ErgoModel)
    nn.Module.__init__(m)
    m.config = types.SimpleNamespace(torch_dtype=torch.bfloat16)
    m.tp_group, m.world_size = group, group.world_size
    m.embed_tokens = _Embed(table, group.world_size)
    m.layers = nn.ModuleList([_AddLayer(i) for i in range(L)])
    m.norm = nn.Identity()
    m.rotary_emb = lambda positions, dtype: None
    m.aux_hidden_state_layers = list(aux_layers)
    return m


def _expected_aux(table, ids, layers):
    x = table[ids]
    return torch.cat([(x + i * (i + 1) / 2).to(torch.bfloat16) for i in layers], dim=-1)


@pytest.mark.parametrize("layers", [[2, 5, 7], [0], []])
def test_aux_is_the_stream_entering_each_named_layer(layers):
    table = torch.randn(V, H)
    ids = torch.tensor([3, 9, 1, 40, 7])
    m = _model(_Group(_Comm(1), 0), table, layers)
    hidden, aux = m(ids, torch.arange(5), None, 0, True)
    torch.testing.assert_close(hidden, table[ids] + L * (L + 1) / 2)
    if not layers:
        assert aux is None
        return
    assert aux.dtype == torch.bfloat16 and aux.shape == (5, H * len(layers))
    torch.testing.assert_close(aux, _expected_aux(table, ids, layers))


def test_sequence_parallel_prefill_gathers_aux_for_all_tokens():
    world, layers = 2, [1, 4, 6]
    table = torch.randn(V, H)
    ids = torch.tensor([5, 2, 60, 11, 0, 33, 17, 8])
    comm, out = _Comm(world), [None] * world

    def run(rank):
        m = _model(_Group(comm, rank), table, layers)
        out[rank] = m(ids, torch.arange(len(ids)), None, rank, False)

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for hidden, aux in out:
        torch.testing.assert_close(hidden, table[ids] + L * (L + 1) / 2)
        torch.testing.assert_close(aux, _expected_aux(table, ids, layers))


# -- ErgoForCausalLM return shapes ---------------------------------------------


class _StubBody(nn.Module):
    def __init__(self, T, aux_layers):
        super().__init__()
        self.T = T
        self.aux_hidden_state_layers = list(aux_layers)
        self.layers = [None] * 64

    def forward(self, input_ids, positions, md, rank, is_decode):
        aux = (
            torch.ones(self.T, 2 * H, dtype=torch.bfloat16)
            if self.aux_hidden_state_layers
            else None
        )
        return torch.randn(self.T, H), aux


def _lm(T, aux_layers, ods):
    lm = ErgoForCausalLM.__new__(ErgoForCausalLM)
    nn.Module.__init__(lm)
    lm.config = types.SimpleNamespace(torch_dtype=torch.float32, vocab_size=V)
    lm.model = _StubBody(T, aux_layers)
    lm.world_size = 1
    lm.tp_group = types.SimpleNamespace(all_gather=lambda x, dim: x)
    lm.lm_head = nn.Linear(H, V, bias=False)
    lm.on_device_sampling_config = object() if ods else None
    lm._gather_logits = False
    lm._synthetic_conditional_rates = None
    lm.sampler = lambda logits, params, logit_mask=None, tp_rank=None: logits.argmax(
        -1
    ).to(torch.int32)
    return lm


def _run(lm, T, spec=None, mql=1):
    md = {"layers.0.self_attn": {"max_query_len": mql, "decode_token_threshold": 16}}
    return lm(
        torch.zeros(T, dtype=torch.int32),
        positions=torch.arange(T),
        attn_metadata=md,
        sampling_positions=torch.arange(T),
        spec_decode_metadata=spec,
        rank=0,
    )


def test_get_aux_layers_defaults_and_set():
    lm = _lm(4, [], ods=True)
    assert lm.get_eagle3_aux_hidden_state_layers() == (2, 32, 61)
    lm.set_aux_hidden_state_layers((2, 17, 32, 47, 62))
    assert lm.model.aux_hidden_state_layers == [2, 17, 32, 47, 62]
    assert lm.get_eagle3_aux_hidden_state_layers() == (2, 17, 32, 47, 62)


@pytest.mark.parametrize("aux_layers", [[], [2, 17]])
def test_return_shapes_match_the_runner(monkeypatch, aux_layers):
    has_aux = bool(aux_layers)
    # Without on-device sampling: logits, plus aux when set.
    out = _run(_lm(4, aux_layers, ods=False), 4)
    assert (isinstance(out, tuple) and len(out) == 2) is has_aux
    # With on-device sampling, no verify block.
    out = _run(_lm(4, aux_layers, ods=True), 4)
    assert len(out) == (3 if has_aux else 2)
    if has_aux:
        assert out[1].shape == (4, 2 * H)
    # Verify step: the decorator appends the last accepted token.
    accepted = torch.tensor([[5, 6, -1], [7, 8, 9]], dtype=torch.int32)
    import vllm_neuron.nn.rejection_sampler as rs

    monkeypatch.setattr(rs, "rejection_sampler", lambda md, sampled, **kw: accepted)
    out = _run(_lm(6, aux_layers, ods=True), 6, spec=object(), mql=3)
    assert isinstance(out, tuple) and len(out) == (4 if has_aux else 2)
    assert out[0] is accepted
    assert out[-1].tolist() == [6, 9]


def test_ergo_is_an_aux_state_target():
    from vllm.model_executor.models.interfaces import supports_eagle3

    assert supports_eagle3(_lm(1, [], ods=True))
    assert getattr(ergo_model.ErgoForCausalLM, "_async_spec_decoded", False)

# SPDX-License-Identifier: Apache-2.0
"""Embedding table dtype (VLLM_NEURON_ERGO_EMBED_DTYPE, ergo_neuron/config.py ``embed_dtype``).

The published Ergo precision policy: embedding "BF16 or FP32 (native FP32)"; LM head weights
"must match native (BF16)"; chip-to-chip reductions "BF16 input, FP32 accumulation". The switch
stores the vocabulary embedding table in BF16 instead of FP32 and leaves everything else alone.
Checked on CPU against the real ``ErgoModel`` / ``VocabDimShardedEmbedding`` code (decoder layers
stubbed):

 - unset or ``fp32``: the table is FP32 and the output is the exact FP32 lookup, as before;
 - ``bf16``: the table is BF16 (half the bytes: 128 -> 64 MiB per rank at TP 64, V 262144,
   H 8192), the model still hands FP32 hidden states to the layers, and they equal the lookup
   of the checkpoint rounded once to BF16 (a negative control shows the two modes do differ);
 - the cross-rank sum of the embedding is FP32 in both modes (the lookup is cast up before the
   collective, reduce_scatter and all_reduce alike), over 64 ranks it adds exact zeros to one
   nonzero row, and the public ``embed_input_ids`` returns FP32 in both modes;
 - the checkpoint loader casts the FP32 checkpoint tensor to the BF16 parameter;
 - the LM head stays BF16 in both modes; a bad value is refused;
 - the converted-weight cache of one mode is never read by the other (default tag unchanged);
 - the compile-cache fingerprint changes with the switch and is unchanged while it is unset.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pathlib
import queue
import types

import pytest
import torch
from torch import nn

import ergo_neuron.config as C
import ergo_neuron.model as M
import vllm_neuron.nn.embedding as E
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import get_weight_loader

BF16, F32 = torch.bfloat16, torch.float32
V, H = 256, 32
FULL_V, FULL_H, TP = 262144, 8192, 64  # the served Ergo


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv(C.EMBED_DTYPE_ENV, raising=False)
    monkeypatch.delenv("VLLM_NEURON_ERGO_SHARD_CACHE", raising=False)


class _Layer(nn.Module):
    def __init__(self, *a, **k):
        super().__init__()
        self.self_attn = types.SimpleNamespace(layer_name="layers.0.self_attn")
        self.seen = []

    def forward(self, h, positions, pe, md, is_decode, token_mask):
        self.seen.append(h.dtype)  # what the first layer receives
        return h


def _model(monkeypatch, mode):
    """The real ErgoModel with stub layers, one rank (no process group)."""
    if mode is not None:
        monkeypatch.setenv(C.EMBED_DTYPE_ENV, mode)
    monkeypatch.setattr(M, "get_tp_group", lambda: types.SimpleNamespace(world_size=1, device_group=None))
    monkeypatch.setattr(M, "ErgoDecoderLayer", _Layer)
    monkeypatch.setattr(M, "ErgoRMSNorm", lambda *a, **k: nn.Identity())
    monkeypatch.setattr(M, "ErgoRotaryEmbedding", lambda cfg: (lambda positions, dtype: None))
    monkeypatch.setattr(M._reduce, "describe", lambda *a: "stub")
    cfg = types.SimpleNamespace(
        vocab_size=V, hidden_size=H, num_hidden_layers=1, rms_norm_eps=1e-6,
        num_dense_blocks=1, torch_dtype=BF16,
    )
    return M.ErgoModel(cfg)


def _checkpoint_table():
    g = torch.Generator().manual_seed(7)
    return torch.randn(V, H, generator=g, dtype=F32) * 0.37  # not BF16-representable


IDS = torch.tensor([0, 5, 17, 255, 100, 5])


# -- the switch ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, dtype",
    [(None, F32), ("", F32), ("fp32", F32), ("FP32", F32), ("bf16", BF16), (" BF16 ", BF16), ("bfloat16", BF16)],
)
def test_embed_dtype_values(monkeypatch, value, dtype):
    if value is not None:
        monkeypatch.setenv(C.EMBED_DTYPE_ENV, value)
    assert C.embed_dtype() is dtype


@pytest.mark.parametrize("bad", ["fp16", "int8", "fp8", "1", "true"])
def test_bad_value_is_refused(monkeypatch, bad):
    monkeypatch.setenv(C.EMBED_DTYPE_ENV, bad)
    with pytest.raises(ValueError, match="must be fp32 or bf16"):
        C.embed_dtype()


def test_default_table_is_fp32_and_output_is_the_exact_lookup(monkeypatch):
    m = _model(monkeypatch, None)
    assert m.embed_tokens.weight.dtype is F32
    table = _checkpoint_table()
    m.embed_tokens.weight.data.copy_(table)
    h, _ = m(IDS, torch.arange(len(IDS)), None, None, True)
    assert m.layers[0].seen == [F32]
    assert torch.equal(h, table[IDS])


def test_bf16_table_is_half_the_bytes_and_the_layers_still_get_fp32(monkeypatch):
    m32 = _model(monkeypatch, "fp32")
    m16 = _model(monkeypatch, "bf16")
    assert m16.embed_tokens.weight.dtype is BF16
    w32, w16 = m32.embed_tokens.weight, m16.embed_tokens.weight
    assert w16.shape == w32.shape
    assert w16.numel() * w16.element_size() * 2 == w32.numel() * w32.element_size()
    table = _checkpoint_table()
    m16.embed_tokens.weight.data.copy_(table)  # a copy_ into BF16 rounds once, like the loader
    h, _ = m16(IDS, torch.arange(len(IDS)), None, None, True)
    assert m16.layers[0].seen == [F32]  # the stream into the layers is FP32 in both modes
    assert h.dtype is F32
    assert torch.equal(h, table.to(BF16).float()[IDS])
    # negative control: the check can fail. The FP32 lookup differs from the BF16 one,
    # by at most one BF16 rounding (half an ulp, 2^-9 relative).
    exact = table[IDS]
    assert not torch.equal(h, exact)
    assert ((h - exact).abs() <= exact.abs() * 2.0**-8).all()


def test_per_rank_bytes_at_the_served_shape(monkeypatch):
    mib = lambda dt: FULL_V * FULL_H * torch.empty((), dtype=dt).element_size() / TP / 2**20
    assert mib(C.embed_dtype()) == 128.0  # default FP32
    monkeypatch.setenv(C.EMBED_DTYPE_ENV, "bf16")
    assert mib(C.embed_dtype()) == 64.0


def test_lm_head_is_bf16_in_both_modes():
    src = pathlib.Path(M.__file__).read_text(encoding="utf-8")
    head = src[src.index("self.lm_head = neuron_nn.ColumnParallelLinear("):][:400]
    assert "dtype=config.torch_dtype" in head  # BF16, not tied to the embedding switch
    assert "embed_dtype" not in head


# -- vocabulary-sharded sum -----------------------------------------------------------------


def _sharded(monkeypatch, world, rank):
    fake_dist = types.SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda g: world,
        get_rank=lambda g: rank,
        group=types.SimpleNamespace(WORLD=object()),
        ReduceOp=types.SimpleNamespace(SUM="sum"),
    )
    monkeypatch.setattr(E, "dist", fake_dist)
    return E.VocabDimShardedEmbedding(V, H, dtype=BF16, reduce_dtype=F32)  # as ErgoModel builds it


def test_the_model_builds_its_embedding_with_an_fp32_sum_in_both_modes(monkeypatch):
    for mode in (None, "fp32", "bf16"):
        assert _model(monkeypatch, mode).embed_tokens.reduce_dtype is F32


def test_sharded_sum_over_64_ranks_is_fp32_and_exact(monkeypatch):
    table = _checkpoint_table().to(BF16)
    ids = torch.tensor([0, 3, 4, 255, 128, 77, 3, 200])
    parts = []
    for rank in range(TP):
        mod = _sharded(monkeypatch, TP, rank)
        mod._native = True
        n = mod.vocab_size_per_rank
        mod.weight.data.zero_()
        mod.weight.data[: mod.actual_vocab_size_per_rank] = table[rank * n : rank * n + mod.actual_vocab_size_per_rank]
        monkeypatch.setattr(E, "all_reduce", lambda x, reduceOp, group: x)  # keep this rank's partial
        parts.append(mod(ids, scatter_tokens=False, rank=torch.tensor([rank])))
    assert all(p.dtype is F32 for p in parts)  # the values entering the collective are FP32
    acc = parts[0]
    for p in parts[1:]:
        acc = acc + p  # FP32 adds
    assert acc.dtype is F32
    assert torch.equal(acc, table[ids].float())  # the one nonzero row, unchanged


@pytest.mark.parametrize("scatter", [False, True])
def test_the_collective_carries_fp32_whatever_the_table_dtype(monkeypatch, scatter):
    seen = []
    monkeypatch.setattr(E, "all_reduce", lambda x, reduceOp, group: seen.append(x.dtype) or x)
    monkeypatch.setattr(E, "reduce_scatter_tensor", lambda x, op, scatter_dim, group: seen.append(x.dtype) or x)
    ids = torch.arange(TP)  # 64 tokens: divisible by tp for the scatter
    for table_dtype in (BF16, F32):
        mod = _sharded(monkeypatch, TP, 3)
        mod.weight.data = mod.weight.data.to(table_dtype)
        mod._native = True
        out = mod(ids, scatter_tokens=scatter, rank=torch.tensor([3]))
        assert out.dtype is F32
    assert seen == [F32, F32]


def test_public_embed_input_ids_is_fp32_in_both_modes(monkeypatch):
    from ergo_neuron.factory import ErgoForCausalLM as Factory

    for mode in (None, "bf16"):
        m = _model(monkeypatch, mode)
        m.embed_tokens.weight.data.copy_(_checkpoint_table())
        holder = types.SimpleNamespace(_model=types.SimpleNamespace(model=m))
        out = Factory.embed_input_ids(holder, IDS)
        assert out.dtype is F32 and out.shape == (len(IDS), H)


# -- the compile-cache fingerprint ------------------------------------------------------------


def _fingerprint(monkeypatch, mode):
    import vllm_neuron.vllm.inductor_cache as IC

    if mode is None:
        monkeypatch.delenv(C.EMBED_DTYPE_ENV, raising=False)
    else:
        monkeypatch.setenv(C.EMBED_DTYPE_ENV, mode)
    for name, value in dict(
        _collect_buckets={"b": [1]}, _kv_cache_sizing={}, _prefix_match_unit=128,
        _platform_target="trn2", _compiler_options={}, _versions={}, _neff_cache_dir="",
    ).items():
        monkeypatch.setattr(IC, name, lambda *a, _v=value, **k: _v)
    inputs = IC.build_fingerprint_inputs(types.SimpleNamespace(compute_hash=lambda: "h"), None)
    return inputs, IC.compute_fingerprint(inputs)


def test_fingerprint_follows_the_embedding_switch_and_the_default_is_unchanged(monkeypatch):
    base_inputs, base = _fingerprint(monkeypatch, None)
    assert "model_switches" not in base_inputs  # the key set of a run that does not use the switch
    for same in ("", "fp32", "FP32", "float32"):
        assert _fingerprint(monkeypatch, same)[1] == base
    bf_inputs, bf = _fingerprint(monkeypatch, "bf16")
    assert bf_inputs["model_switches"] == {C.EMBED_DTYPE_ENV: "bf16"}
    assert bf != base
    assert _fingerprint(monkeypatch, " BFloat16 ")[1] == bf  # the spellings the switch accepts agree


# -- loading and the converted-weight cache --------------------------------------------------


class _Slice:
    """What safetensors' ``get_slice`` returns: a shape and indexing by slices."""

    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, idx):
        return self.t[idx]


@pytest.mark.parametrize("rank", [0, 2, 3])
def test_loader_casts_the_fp32_checkpoint_tensor_to_the_bf16_parameter(monkeypatch, rank):
    mod = _sharded(monkeypatch, 4, rank)  # a BF16 table, vocabulary-sharded over 4 ranks
    param = mod.weight
    ckpt = _checkpoint_table()
    stub = types.SimpleNamespace(_get_slice=lambda key: _Slice(ckpt))
    q = queue.Queue()
    SafetensorsCheckpoint._process_param(
        stub, "model.embed_tokens.weight", ["tok_embeddings.weight"], get_weight_loader(param), rank, param.dtype, q
    )
    name, tensor = q.get_nowait()
    n = mod.vocab_size_per_rank
    assert tensor.dtype is BF16 and tensor.shape == param.shape == (n, H)
    assert torch.equal(tensor, ckpt[rank * n : (rank + 1) * n].to(BF16))
    assert not torch.equal(tensor.float(), ckpt[rank * n : (rank + 1) * n])  # the cast did round


def _tag(monkeypatch, tmp_path, mode):
    monkeypatch.setenv("VLLM_NEURON_ERGO_SHARD_CACHE", str(tmp_path))
    m = _model(monkeypatch, mode)
    self = types.SimpleNamespace(world_size=64, rank=3, model=m)
    return pathlib.Path(M.ErgoForCausalLM._shard_cache_path(self, str(tmp_path))).parent.name


def test_shard_cache_of_one_mode_is_not_read_by_the_other(monkeypatch, tmp_path):
    t32, t16 = _tag(monkeypatch, tmp_path, None), _tag(monkeypatch, tmp_path, "bf16")
    assert t32 != t16
    assert "embbf16" in t16 and "embbf16" not in t32
    assert t32 == _tag(monkeypatch, tmp_path, "fp32")  # the default tag is what earlier builds wrote
    assert t32.replace("_embbf16", "") == t16.replace("_embbf16", "")


def test_readme_names_the_switch():
    readme = pathlib.Path(M.__file__).resolve().parents[1] / "README.md"
    assert C.EMBED_DTYPE_ENV in readme.read_text(encoding="utf-8")

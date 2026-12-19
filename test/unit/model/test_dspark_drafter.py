# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the DSpark drafter matches a plain-torch reference of vLLM's qwen3_dspark
math, and speculative greedy decoding through DSparkProposer equals plain greedy.

The reference below is written from vLLM 0.32 ``qwen3_dspark.py`` / ``qwen3_dflash.py``
and the DSpark speculator (``sample_from_anchor``), not from the module under test:
it recomputes every draft from the full token history, with full attention
over the context in the window, a causal query block ``[anchor, mask x (K-1)]``
and greedy sequential Markov sampling. The drafter instead keeps its K/V in a
ring that it fills step by step. Small random weights, one TP rank, FP32.
"""

import contextlib
import inspect
import json
import types

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.qwen3 import dflash_model, dspark_model
from vllm_neuron.model.qwen3 import model as qwen3_model
from vllm_neuron.model.qwen3.dspark_model import (
    RING_EMPTY,
    DSparkQwen3ForCausalLM,
    dspark_ring_window,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

V, H, I, L, NH, NKV, HD, NAUX, R = 96, 64, 96, 2, 4, 2, 16, 2, 8
K = 4  # block_size = drafts per step
MASK = 3
EPS = 1e-6
THETA = 10000.0


class _OneRank:
    world_size, rank_in_group, device_group = 1, 0, None
    rank_in_group_tensor = torch.tensor([0], dtype=torch.int32)

    def all_reduce(self, x):
        return x


@pytest.fixture(autouse=True)
def one_rank(monkeypatch):
    for mod in (qwen3_model, dflash_model, dspark_model):
        monkeypatch.setattr(mod, "get_tp_group", lambda: _OneRank())


def _hf_config(window, slots):
    return {
        "architectures": ["DSparkDraftModel"],
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": L,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "rms_norm_eps": EPS,
        "rope_theta": THETA,
        "torch_dtype": torch.float32,
        "block_size": K,
        "sliding_window": 64,
        "dflash_config": {
            "mask_token_id": MASK,
            "target_layer_ids": [0, 1],
            "markov_rank": R,
        },
        "dspark_window": window,
        "dspark_ring_slots": slots,
    }


def _checkpoint(seed):
    g = torch.Generator().manual_seed(seed)

    def w(*shape, scale=None):
        return torch.randn(*shape, generator=g) * (
            scale if scale else shape[-1] ** -0.5
        )

    t = {
        "fc.weight": w(H, NAUX * H),
        "hidden_norm.weight": 1 + 0.1 * w(H, scale=1),
        "norm.weight": 1 + 0.1 * w(H, scale=1),
        "markov_head.markov_w1.weight": w(V, R, scale=1.0),
        "markov_head.markov_w2.weight": w(V, R),
        # Shipped in the checkpoint; this drafter does not load it.
        "confidence_head.proj.weight": w(1, H + R),
        "confidence_head.proj.bias": w(1, scale=1),
    }
    for i in range(L):
        p = f"layers.{i}"
        t[f"{p}.self_attn.q_proj.weight"] = w(NH * HD, H)
        t[f"{p}.self_attn.k_proj.weight"] = w(NKV * HD, H)
        t[f"{p}.self_attn.v_proj.weight"] = w(NKV * HD, H)
        t[f"{p}.self_attn.o_proj.weight"] = w(H, NH * HD)
        t[f"{p}.self_attn.q_norm.weight"] = 1 + 0.1 * w(HD, scale=1)
        t[f"{p}.self_attn.k_norm.weight"] = 1 + 0.1 * w(HD, scale=1)
        t[f"{p}.mlp.gate_proj.weight"] = w(I, H)
        t[f"{p}.mlp.up_proj.weight"] = w(I, H)
        t[f"{p}.mlp.down_proj.weight"] = w(H, I)
        t[f"{p}.input_layernorm.weight"] = 1 + 0.1 * w(H, scale=1)
        t[f"{p}.post_attention_layernorm.weight"] = 1 + 0.1 * w(H, scale=1)
    return {k: v.contiguous() for k, v in t.items()}


def _target(seed):
    g = torch.Generator().manual_seed(seed + 1)
    lm_head = neuron_nn.ColumnParallelLinear(H, V, bias=False, dtype=torch.float32)
    with torch.no_grad():
        lm_head.weight.copy_(torch.randn(V, H, generator=g) * H**-0.5)
    embed = types.SimpleNamespace(
        weight=torch.nn.Parameter(torch.randn(V, H, generator=g))
    )
    return types.SimpleNamespace(
        model=types.SimpleNamespace(embed_tokens=embed), lm_head=lm_head
    )


def _drafter(tmp_path, ckpt, target, window, slots):
    tmp_path.mkdir(parents=True, exist_ok=True)
    save_file(ckpt, str(tmp_path / "model.safetensors"))
    m = DSparkQwen3ForCausalLM.from_configs(
        _hf_config(window, slots), start_layer_idx=0
    )
    result = SafetensorsCheckpoint(str(tmp_path)).load_sharded(
        0, 1, m, m.checkpoint_mappings(), torch.device("cpu"), strict=False
    )
    m.assign_checkpoint(result, torch.device("cpu"))
    m.alias_target_head(target)
    m.model.allocate_ring(torch.device("cpu"))
    m.num_speculative_tokens = K
    m._return_logits = True
    return m


# -- reference ------------------------------------------------------------------


def _rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def _rope(x, pos):  # x [T, heads, HD]
    inv = 1.0 / THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD)
    f = pos.float()[:, None] * inv[None, :]
    emb = torch.cat([f, f], dim=-1)[:, None, :]
    rot = torch.cat([-x[..., HD // 2 :], x[..., : HD // 2]], dim=-1)
    return x * emb.cos() + rot * emb.sin()


def reference(ck, target, history, anchor, anchor_pos, window, k=K):
    """Base logits [k, V] and greedy drafts [k] for one request (k <= block_size).

    ``history`` maps each context position (< anchor_pos) to its aux states.
    """
    ctx_pos = torch.tensor(sorted(history), dtype=torch.long)
    ctx = (
        torch.stack([history[int(p)] for p in ctx_pos])
        if len(ctx_pos)
        else torch.zeros(0, NAUX * H)
    )
    ctx = _rms(ctx @ ck["fc.weight"].T, ck["hidden_norm.weight"])
    q_pos = anchor_pos + torch.arange(k)
    emb = target.model.embed_tokens.weight
    x = emb[torch.tensor([anchor] + [MASK] * (k - 1))]
    g = NH // NKV
    for i in range(L):
        p = f"layers.{i}"
        h = _rms(x, ck[f"{p}.input_layernorm.weight"])
        q = _rms(
            (h @ ck[f"{p}.self_attn.q_proj.weight"].T).view(k, NH, HD),
            ck[f"{p}.self_attn.q_norm.weight"],
        )
        kb = _rms(
            (h @ ck[f"{p}.self_attn.k_proj.weight"].T).view(k, NKV, HD),
            ck[f"{p}.self_attn.k_norm.weight"],
        )
        vb = (h @ ck[f"{p}.self_attn.v_proj.weight"].T).view(k, NKV, HD)
        kc = _rms(
            (ctx @ ck[f"{p}.self_attn.k_proj.weight"].T).view(-1, NKV, HD),
            ck[f"{p}.self_attn.k_norm.weight"],
        )
        vc = (ctx @ ck[f"{p}.self_attn.v_proj.weight"].T).view(-1, NKV, HD)
        q, kb, kc = _rope(q, q_pos), _rope(kb, q_pos), _rope(kc, ctx_pos)
        keys, vals = torch.cat([kc, kb]), torch.cat([vc, vb])
        key_pos = torch.cat([ctx_pos, q_pos])
        out = torch.zeros(k, NH, HD)
        for j in range(k):
            see = (key_pos <= q_pos[j]) & (key_pos > q_pos[j] - window)
            for hh in range(NH):
                s = (keys[see, hh // g] @ q[j, hh]) * HD**-0.5
                out[j, hh] = torch.softmax(s, 0) @ vals[see, hh // g]
        x = x + out.reshape(k, NH * HD) @ ck[f"{p}.self_attn.o_proj.weight"].T
        h = _rms(x, ck[f"{p}.post_attention_layernorm.weight"])
        mlp = torch.nn.functional.silu(h @ ck[f"{p}.mlp.gate_proj.weight"].T) * (
            h @ ck[f"{p}.mlp.up_proj.weight"].T
        )
        x = x + mlp @ ck[f"{p}.mlp.down_proj.weight"].T
    base = _rms(x, ck["norm.weight"]) @ target.lm_head.weight.T
    drafts, prev = [], anchor
    for i in range(k):
        bias = (
            ck["markov_head.markov_w2.weight"]
            @ ck["markov_head.markov_w1.weight"][prev]
        )
        prev = int(torch.argmax(base[i] + bias))
        drafts.append(prev)
    return base, drafts


# -- driving the drafter like the runner ----------------------------------------


class _Req:
    def __init__(self, slot, prompt_len, seed, cached=0):
        """``cached`` leading prompt tokens come from the prefix cache: the target
        computes no hidden states for them, so the drafter has no context there."""
        self.slot = slot
        self.g = torch.Generator().manual_seed(seed)
        self.history = {}
        self.rows = [
            (p, torch.randn(NAUX * H, generator=self.g))
            for p in range(cached, prompt_len)
        ]
        self.raw = [
            int(torch.randint(5, V, (1,), generator=self.g))
        ]  # sampled after prefill
        self.anchor_pos = prompt_len

    def verify(self, drafts, accept):
        """Next step's rows: the anchor and K drafts; ``accept`` drafts accepted."""
        anchor = self.raw[-1]
        tokens = [anchor] + drafts
        self.rows = [
            (self.anchor_pos + j, torch.randn(NAUX * H, generator=self.g))
            for j in range(len(drafts) + 1)
        ]
        bonus = int(torch.randint(5, V, (1,), generator=self.g))
        self.raw = tokens[1 : accept + 1] + [bonus] + [-1] * (len(drafts) - accept)
        self.verify_accept = accept

    @property
    def anchor(self):
        return [t for t in self.raw if t != -1][-1]


def _step(m, reqs, pad_rows=2, verify=False):
    pos, aux, last = [], [], []
    for r in reqs:
        for p, a in r.rows:
            pos.append(p)
            aux.append(a)
        last.append(len(pos) - 1)
    g = torch.Generator().manual_seed(99)
    for _ in range(pad_rows):  # bucket padding: garbage that must not reach any ring
        pos.append(3)
        aux.append(100 * torch.randn(NAUX * H, generator=g))
    raw = torch.tensor([r.raw for r in reqs], dtype=torch.int32)
    out, drafts, base = m(
        target_positions=torch.tensor(pos),
        target_hidden_states=torch.stack(aux),
        last_token_indices=torch.tensor(last),
        attn_metadata={},
        raw_sampled_token_ids=raw,
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=torch.full(
            (len(reqs),), raw.shape[1] - 1, dtype=torch.int32
        )
        if verify
        else None,
        ring_slots=torch.tensor([r.slot for r in reqs], dtype=torch.int32),
    )
    # What the target has now really seen: rows up to and including the last accepted.
    for r in reqs:
        n_ctx = len(r.rows) if not verify else r.verify_accept + 1
        for p, a in r.rows[:n_ctx]:
            r.history[p] = a
        if verify:
            r.anchor_pos = r.rows[0][0] + r.verify_accept + 1
    return out, drafts, base


@pytest.mark.parametrize("window,k", [(8, K), (64, K), (8, 2), (64, 3)])
def test_drafter_matches_reference_across_steps(tmp_path, window, k):
    """``k`` drafts per step, at most the block size (the K = 3 of a first device run
    against a block of 8 is the k < K case)."""
    ck, target = _checkpoint(0), _target(0)
    m = _drafter(tmp_path, ck, target, window=window, slots=3)
    m.num_speculative_tokens = k
    # Request 0 has a prompt longer than the ring at window 8 (ring = 8 + 4).
    reqs = [_Req(slot=2, prompt_len=20, seed=1), _Req(slot=0, prompt_len=5, seed=2)]
    accepts = [[min(a, k) for a in row] for row in [[2, 0], [4, 1], [0, 3]]]
    for step in range(len(accepts) + 1):
        verify = step > 0
        out, drafts, base = _step(m, reqs, verify=verify)
        for b, r in enumerate(reqs):
            ref_base, ref_drafts = reference(
                ck, target, r.history, r.anchor, r.anchor_pos, window, k
            )
            torch.testing.assert_close(base[b], ref_base, atol=2e-4, rtol=2e-4)
            assert drafts[b].tolist() == ref_drafts, f"step {step} request {b}"
            assert out[b, 0].item() == r.anchor
        if step < len(accepts):
            for b, (r, a) in enumerate(zip(reqs, accepts[step])):
                r.verify(drafts[b].tolist(), a)


@pytest.mark.parametrize("ods,grouped", [(False, 0), (True, 0), (False, 1), (True, 1)])
def test_drafter_matches_reference_on_four_tp_ranks(tmp_path, ods, grouped):
    """Four ranks over gloo: one query head and one replicated KV head per rank (as
    Ergo-dspark's 64 / 8 heads at TP 64), vocabulary-sharded LM head and Markov
    head, with and without on-device (distributed) greedy sampling. Each rank
    checks every draft of a prefill and three verify steps against the reference;
    see ``dspark_tp_worker.py``. ``grouped``: the ring slots are split over the two
    replicas of each KV head (``VLLM_NEURON_DSPARK_GROUP_RING=1``)."""
    import os
    import subprocess
    import sys

    world = 4
    save_file(_checkpoint(21), str(tmp_path / "model.safetensors"))
    worker = os.path.join(os.path.dirname(__file__), "dspark_tp_worker.py")
    # The worker runs as a script, so only its own directory is on its sys.path. Hand it the package root of the
    # vllm_neuron under test (a source checkout is not installed) and the parent's own path entries.
    import vllm_neuron

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(vllm_neuron.__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [pkg_root] + [p for p in sys.path if p] + [p for p in [env.get("PYTHONPATH")] if p]
    )
    procs = [
        subprocess.Popen(
            [sys.executable, worker, str(r), str(world), str(tmp_path), str(int(ods)), str(grouped)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for r in range(world)
    ]
    logs = [p.communicate(timeout=300)[0] for p in procs]
    for r, (p, log) in enumerate(zip(procs, logs)):
        assert p.returncode == 0, f"rank {r} failed:\n{log[-3000:]}"
    outs = [(tmp_path / f"rank{r}.txt").read_text().splitlines() for r in range(world)]
    for r, (status, _) in enumerate(outs):
        assert status == "ok", f"rank {r}: {status}"
    assert len({drafts for _, drafts in outs}) == 1  # every rank drafts the same


class _Rank(_OneRank):
    def __init__(self, rank, world):
        self.rank_in_group, self.world_size = rank, world
        self.rank_in_group_tensor = torch.tensor([rank], dtype=torch.int32)


def _grouped_model(monkeypatch, rank, world, slots, stamped=True):
    group = _Rank(rank, world)
    if not stamped:
        group.rank_in_group_tensor = None
    monkeypatch.setenv("VLLM_NEURON_DSPARK_GROUP_RING", "1")
    for mod in (qwen3_model, dflash_model, dspark_model):
        monkeypatch.setattr(mod, "get_tp_group", lambda: group)
    with torch.device("meta"):
        return DSparkQwen3ForCausalLM.from_configs(_hf_config(8, slots), start_layer_idx=0).model


@pytest.mark.parametrize("stamped", [True, False])
@pytest.mark.parametrize("batch", [[0, 1, 2, 3, 4], [4, 2, 0, 5, 5], [1], [5, 5], [3, 5, 0]])
def test_every_request_is_computed_by_exactly_one_replica(monkeypatch, batch, stamped):
    """World 4, 2 KV heads: ranks 0 and 1 share a KV head. Slot 5 is the scratch slot (padding rows)."""
    owners = [0] * len(batch)
    for rank in (0, 1):
        b = _grouped_model(monkeypatch, rank, 4, slots=5, stamped=stamped)
        assert (b.ring_groups, b.num_local_slots) == (2, 3)
        got = b._local_rows(torch.tensor(batch, dtype=torch.int32))
        n = max(2, min(len(batch), 3))  # one request still gets two rows, the second unused
        assert got["rows"].shape == got["slots"].shape == (n,)  # fixed size: one graph for every batch
        for row, slot in enumerate(batch):
            j = int(got["back"][row])
            if slot < 5 and slot % 2 == rank:
                owners[row] += 1
                assert int(got["rows"][j]) == row and int(got["slots"][j]) == slot // 2
            else:
                assert j == n  # the zero row
        used = {int(j) for j in got["back"] if j < n}
        assert all(int(got["slots"][j]) == 3 for j in range(n) if j not in used)  # unused rows write to scratch
    assert owners == [int(s < 5) for s in batch]


@pytest.mark.parametrize("rank", [0, 1])
def test_one_slot_per_replica_still_has_two_rows(monkeypatch, rank):
    """Two slots over two replicas: each rank holds one. The compiler needs at least two local rows."""
    b = _grouped_model(monkeypatch, rank, 4, slots=2)
    assert (b.ring_groups, b.num_local_slots) == (2, 1)
    got = b._local_rows(torch.tensor([1, 0, 2, 2], dtype=torch.int32))
    assert got["rows"].tolist() == [1 - rank, 0]
    assert got["slots"].tolist() == [0, 1]  # the unused row points at the scratch row
    assert got["back"].tolist() == [2 if rank == 0 else 0, 0 if rank == 0 else 2, 2, 2]


def test_group_ring_needs_replicated_kv_heads(monkeypatch, caplog):
    """Two ranks for two KV heads: nothing is replicated, the switch changes nothing."""
    b = _grouped_model(monkeypatch, 0, 2, slots=5)
    assert (b.ring_groups, b.num_local_slots) == (1, 5)
    assert b.layers[0].self_attn.num_attention_heads_per_rank == 2


def test_group_ring_memory_at_the_shipped_sizes(monkeypatch):
    """64 ranks, 8 KV heads, 32 slots, window 32,768: 5 ring rows per core instead of 33."""
    group = _Rank(9, 64)
    for mod in (qwen3_model, dflash_model, dspark_model):
        monkeypatch.setattr(mod, "get_tp_group", lambda: group)
    cfg = dict(_hf_config(32768, 32), num_attention_heads=64, num_key_value_heads=8, head_dim=128, hidden_size=8192,
               intermediate_size=16384, num_hidden_layers=5, block_size=8, torch_dtype=torch.bfloat16)
    size = {}
    for on in ("0", "1"):
        monkeypatch.setenv("VLLM_NEURON_DSPARK_GROUP_RING", on)
        with torch.device("meta"):
            b = DSparkQwen3ForCausalLM.from_configs(dict(cfg), start_layer_idx=0).model
        b.allocate_ring(torch.device("meta"))
        attn = b.layers[0].self_attn
        size[on] = (b.ring_bytes(), 5 * (attn.qkv_proj_weight.nbytes + attn.o_proj_weight.nbytes), b.ring_pos.shape[0])
    assert size["0"][2] == 33 and size["1"][2] == 5
    assert size["0"][0] == 2_773_242_912 and size["1"][0] == 2_773_242_912 * 5 // 33
    assert size["1"][1] - size["0"][1] == 5 * 2 * 8192 * 7 * 128 * 2  # 7 more query heads, in and out, BF16


def test_reused_slot_does_not_read_the_previous_request(tmp_path):
    """A request that starts after a prefix-cache hit stores no context for the
    cached positions; the previous owner's rows there must not be read."""
    ck, target = _checkpoint(3), _target(3)
    m = _drafter(tmp_path, ck, target, window=64, slots=1)
    _step(m, [_Req(slot=0, prompt_len=30, seed=4)])
    m.model.free_slot(0)
    fresh = _Req(slot=0, prompt_len=6, seed=5, cached=2)
    _, drafts, base = _step(m, [fresh])
    ref_base, ref_drafts = reference(ck, target, fresh.history, fresh.anchor, 6, 64)
    torch.testing.assert_close(base[0], ref_base, atol=2e-4, rtol=2e-4)
    assert drafts[0].tolist() == ref_drafts


class _NeuronLikeRing(torch.Tensor):
    """The ring as the Neuron device treats it: an in-place op on a view of it fails
    (as on trn2 12-13: "Can't call ReserveSpace on shared storage"); a copy to the
    host is an ordinary tensor. With ``refuse_copy`` the whole-buffer copy_ fails too."""

    refuse_copy = False

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "")
        self = args[0] if args and isinstance(args[0], torch.Tensor) else None
        if self is not None and isinstance(self, _NeuronLikeRing):
            in_place = name == "__setitem__" or (name.endswith("_") and not name.startswith("_"))
            if in_place and self._base is not None:
                raise RuntimeError("Can't call ReserveSpace on shared storage.")
            if name == "copy_" and cls.refuse_copy:
                raise RuntimeError("copy_ refused (test)")
            if name == "to":
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **kwargs).as_subclass(torch.Tensor)
        return super().__torch_function__(func, types, args, kwargs)


def _as_neuron_like(t):
    """The ring as its own base tensor (as allocate_ring makes it), not a view: as_subclass would alias it."""
    ring = torch.Tensor._make_subclass(_NeuronLikeRing, t.detach().clone())
    assert ring._base is None
    return ring


def _ring_after_two_requests(tmp_path):
    ck, target = _checkpoint(3), _target(3)
    m = _drafter(tmp_path, ck, target, window=64, slots=2)
    _step(m, [_Req(slot=0, prompt_len=30, seed=4), _Req(slot=1, prompt_len=20, seed=6)])
    before = m.model.ring_pos.clone()
    assert (before[0] != RING_EMPTY).any() and (before[1] != RING_EMPTY).any()
    return m, before


def test_free_slot_writes_no_view_of_the_ring(tmp_path):
    """free_slot runs eagerly on the device ring; it must clear the slot without an
    in-place op on a view of it, and leave the other slots as they were."""
    m, before = _ring_after_two_requests(tmp_path)
    ring = _as_neuron_like(m.model.ring_pos)
    m.model.ring_pos = ring
    m.model.free_slot(0)
    assert m.model.ring_pos is ring  # written back into the same buffer
    after = m.model.ring_pos.as_subclass(torch.Tensor)
    assert (after[0] == RING_EMPTY).all()
    torch.testing.assert_close(after[1:], before[1:], rtol=0, atol=0)


def test_free_slot_replaces_the_buffer_when_the_copy_is_refused(tmp_path, monkeypatch):
    m, before = _ring_after_two_requests(tmp_path)
    monkeypatch.setattr(_NeuronLikeRing, "refuse_copy", True)
    m.model.ring_pos = _as_neuron_like(m.model.ring_pos)
    m.model.free_slot(1)
    after = m.model.ring_pos.as_subclass(torch.Tensor)
    assert (after[1] == RING_EMPTY).all()
    torch.testing.assert_close(after[0], before[0], rtol=0, atol=0)
    assert "ring_pos" in dict(m.model.named_buffers())  # still a buffer, counted in the KV budget


def test_vocab_lookups_take_the_rank_tensor(tmp_path, monkeypatch):
    """Both vocab-sharded lookups (token embedding, Markov w1) get the stamped rank tensor, not the per-rank Python
    ints, so the traced draft graph is the same on every TP rank."""
    from vllm_neuron.nn.embedding import VocabDimShardedEmbedding

    seen = []
    forward = VocabDimShardedEmbedding.forward

    def spy(self, input, scatter_tokens=True, rank=None):
        seen.append(rank)
        return forward(self, input, scatter_tokens=scatter_tokens, rank=rank)

    monkeypatch.setattr(VocabDimShardedEmbedding, "forward", spy)
    ck, target = _checkpoint(3), _target(3)
    m = _drafter(tmp_path, ck, target, window=64, slots=1)
    _step(m, [_Req(0, 9, seed=4)])
    assert len(seen) >= 1 + K  # the prefill/query embeddings and K Markov lookups
    assert all(isinstance(r, torch.Tensor) and r.shape == (1,) for r in seen), seen


def test_markov_head_changes_the_drafts(tmp_path):
    """Guard against a silently dropped Markov term: zeroing it changes the drafts."""
    ck, target = _checkpoint(6), _target(6)
    ck_flat = dict(ck)
    ck_flat["markov_head.markov_w2.weight"] = torch.zeros_like(
        ck["markov_head.markov_w2.weight"]
    )
    a = _step(_drafter(tmp_path / "a", ck, target, 64, 1), [_Req(0, 9, seed=7)])[1]
    b = _step(_drafter(tmp_path / "b", ck_flat, target, 64, 1), [_Req(0, 9, seed=7)])[1]
    assert a.tolist() != b.tolist()


def test_checkpoint_with_an_unmapped_tensor_is_refused(tmp_path):
    ck = _checkpoint(8)
    ck["layers.0.self_attn.sinks"] = torch.zeros(NH)
    with pytest.raises(ValueError, match="does not map"):
        _drafter(tmp_path, ck, _target(8), 64, 1)


# -- end to end through DSparkProposer and the on-device rejection sampler ----------


def _proposer(m, slots, monkeypatch):
    """A DSparkProposer around an already loaded drafter (the ring window is the
    drafter's own; the proposer's only matters when it builds the drafter)."""
    from vllm_neuron.vllm.spec_decode import dflash as dflash_mod
    from vllm_neuron.vllm.spec_decode.dspark import DSparkProposer

    monkeypatch.setattr(
        dflash_mod, "model_forward_context", lambda cfg: contextlib.nullcontext()
    )
    hf = types.SimpleNamespace(block_size=K, sliding_window=64)
    cfg = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(
            method="dspark",
            num_speculative_tokens=K,
            model="toy-dspark",
            draft_model_config=types.SimpleNamespace(hf_config=hf),
        ),
        scheduler_config=types.SimpleNamespace(
            max_num_seqs=slots, async_scheduling=False
        ),
    )
    p = DSparkProposer(cfg, torch.device("cpu"), on_device_sampling=False)
    p.model = m
    return p


def _spec_vs_plain(
    tmp_path, monkeypatch, force_accept=None, corrupt=False, bypass_verifier=False, k=K
):
    """Run speculative decoding of three requests (one ring slot each, so the batch is
    at max_num_seqs) against the plain greedy sequences.

    ``force_accept=a`` replaces the drafter's drafts with oracle drafts: the target's
    own next ``a`` tokens, then a wrong one, so every step must accept exactly ``a``
    drafts. ``corrupt`` shifts every draft token by one. ``bypass_verifier`` accepts
    the drafts without comparing them with the target (a broken verifier).

    Returns ``(seqs, greedy, accept_lens, stats)``: the decoded and the plain
    sequences per request, the accept length of every row of every step, and the
    :class:`SpecStepStats` the run recorded."""
    from vllm_neuron.nn.rejection_sampler import rejection_sampler
    from vllm_neuron.vllm.spec_decode.step_stats import SpecStepStats

    window, new_tokens = 8, 22
    ck, target = _checkpoint(11), _target(11)
    m = _drafter(tmp_path, ck, target, window=window, slots=3)
    p = _proposer(m, 3, monkeypatch)
    m.num_speculative_tokens = p.num_speculative_tokens = k
    g = torch.Generator().manual_seed(12)
    aux_tok, aux_pos = (
        torch.randn(V, NAUX * H, generator=g),
        torch.randn(128, NAUX * H, generator=g),
    )

    def aux(tok, pos):
        return aux_tok[tok] + aux_pos[pos]

    def target_next(seq):  # the target's greedy token after seq
        hist = {p_: aux(t, p_) for p_, t in enumerate(seq[:-1])}
        return reference(ck, target, hist, seq[-1], len(seq) - 1, window)[1][0]

    prompts = {
        "a": [7, 30, 12, 9, 50, 41, 8, 8, 17, 66, 23, 5, 90],
        "b": [14, 3, 77, 21, 60, 33],
        "c": [2, 88, 19, 40, 40, 71, 11, 6, 52],
    }
    greedy = {}
    for rid, prompt in prompts.items():
        seq = list(prompt)
        while len(seq) < len(prompt) + new_tokens:
            seq.append(target_next(seq))
        greedy[rid] = seq

    def oracle_draft(seq, accept):
        """The target's next ``accept`` tokens after ``seq``, then wrong tokens."""
        cur, out = list(seq), []
        for _ in range(accept):
            out.append(target_next(cur))
            cur.append(out[-1])
        wrong = (target_next(cur) + 1) % V  # never the target's token at that position
        return out + [wrong] * (k - accept)

    accept_lens, stats = [], SpecStepStats(k)
    rids = list(prompts)
    n = len(rids)
    seqs = {r: list(prompts[r]) for r in rids}
    # Prefill: the target sees each prompt and samples one token.
    rows = {r: list(enumerate(seqs[r])) for r in rids}  # (position, token) fed next
    raw = {r: [target_next(seqs[r])] for r in rids}
    for r in rids:
        seqs[r].append(raw[r][0])
    step = 0
    while min(len(seqs[r]) - len(prompts[r]) for r in rids) < new_tokens:
        # vLLM's input_batch reorders requests between steps; rotate the batch so
        # a slot that followed the row instead of the request would be caught.
        order = rids[step % n :] + rids[: step % n]
        flat = [pt for r in order for pt in rows[r]]
        last = torch.tensor([len(x) for x in (rows[r] for r in order)]).cumsum(0) - 1
        flat += [(0, 0)] * (-len(flat) % n)  # bucket padding, as the runner pads
        _, drafts = p.propose(
            target_token_ids=torch.tensor([t for _, t in flat]),
            target_positions=torch.tensor([i for i, _ in flat]),
            target_hidden_states=torch.stack([aux(t, i) for i, t in flat]),
            last_token_indices=last,
            attn_metadata={"unused": True},
            raw_sampled_token_ids=torch.tensor(
                [raw[r] for r in order], dtype=torch.int32
            ),
            cur_num_draft_tokens=None
            if step == 0
            else torch.full((n,), k, dtype=torch.int32),
            req_ids=order,
        )
        if force_accept is not None or corrupt:
            drafts = drafts.clone()
            for b, r in enumerate(order):
                if force_accept is not None:
                    drafts[b] = torch.tensor(oracle_draft(seqs[r], force_accept))
                else:
                    drafts[b] = (drafts[b] + 1) % V
        # Verify: each request's block [anchor, drafts] through the target.
        outs = []
        for b, r in enumerate(order):
            d = drafts[b].tolist()
            base = len(seqs[r]) - 1
            rows[r] = [(base + j, t) for j, t in enumerate([seqs[r][-1]] + d)]
            outs += [target_next(seqs[r] + d[:j]) for j in range(k + 1)]
        meta = types.SimpleNamespace(
            draft_token_ids=drafts.reshape(-1).to(torch.int32),
            cu_num_draft_tokens=torch.arange(1, n + 1) * k,
            max_spec_len=k,
        )
        if bypass_verifier:  # every draft taken as right, then the last target output
            accepted = torch.tensor(
                [
                    drafts[b].tolist() + [outs[b * (k + 1) + k]]
                    for b in range(n)
                ],
                dtype=torch.int32,
            )
        else:
            accepted = rejection_sampler(meta, torch.tensor(outs, dtype=torch.int32))
        step_emitted = []
        for b, r in enumerate(order):
            raw[r] = accepted[b].tolist()
            emitted = [t for t in raw[r] if t != -1]
            if force_accept is not None:
                assert len(emitted) == force_accept + 1, (
                    f"forced accept length {force_accept}, got {len(emitted) - 1} "
                    f"for {r} at step {step}: {raw[r]}"
                )
            elif not (corrupt or bypass_verifier):
                assert len(emitted) >= 2, (
                    f"first draft rejected for {r} at step {step}: {raw[r]}"
                )
            seqs[r] += emitted
            accept_lens.append(len(emitted) - 1)
            step_emitted.append(emitted)
        stats.record_step([k] * n, step_emitted)
        step += 1
    p.release_requests(rids)
    assert sorted(p._free_slots) == [0, 1, 2]
    return seqs, greedy, accept_lens, stats


def _assert_matches_plain(seqs, greedy):
    for r, want in greedy.items():
        assert seqs[r][: len(want)] == want, f"request {r} differs from plain greedy"


def test_speculative_greedy_equals_plain_greedy(tmp_path, monkeypatch):
    """Spec decoding through DSparkProposer and ``rejection_sampler`` emits the plain
    greedy sequence. The toy target predicts the token the reference drafter puts
    first, so with correct context, anchors and positions the first draft of every
    step is accepted; one wrong offset would make it miss."""
    seqs, greedy, accept_lens, _ = _spec_vs_plain(tmp_path, monkeypatch)
    _assert_matches_plain(seqs, greedy)
    assert min(accept_lens) >= 1


@pytest.mark.parametrize("accept", range(K + 1))
def test_oracle_drafts_force_every_accept_length(tmp_path, monkeypatch, accept):
    """Drafts that copy the target's own next tokens for ``accept`` positions and are
    wrong after: every row of every step accepts exactly ``accept`` drafts, emits
    ``accept + 1`` tokens, and the sequence is still the plain greedy one."""
    seqs, greedy, accept_lens, stats = _spec_vs_plain(
        tmp_path, monkeypatch, force_accept=accept
    )
    _assert_matches_plain(seqs, greedy)
    assert set(accept_lens) == {accept}
    assert stats.accept_hist[accept] == len(accept_lens)
    assert sum(stats.accept_hist) == len(accept_lens)
    assert stats.mean_accept_length == accept


def test_corrupted_drafts_pass_through_the_real_verifier(tmp_path, monkeypatch):
    """Every draft shifted by one token: the verifier rejects all of them and the text
    is still the plain greedy one (one token per row and step)."""
    seqs, greedy, accept_lens, stats = _spec_vs_plain(
        tmp_path, monkeypatch, corrupt=True
    )
    _assert_matches_plain(seqs, greedy)
    assert set(accept_lens) == {0}
    assert stats.mean_accept_length == 0


def test_corrupted_drafts_with_the_verifier_bypassed_are_detected(
    tmp_path, monkeypatch
):
    """The same corruption with a verifier that accepts every draft: the equality
    check of the tests above must fail. This is what shows those tests can fail."""
    seqs, greedy, accept_lens, _ = _spec_vs_plain(
        tmp_path, monkeypatch, corrupt=True, bypass_verifier=True
    )
    assert set(accept_lens) == {K}
    with pytest.raises(AssertionError, match="differs from plain greedy"):
        _assert_matches_plain(seqs, greedy)


def test_no_row_goes_unspeculated_at_max_num_seqs_concurrency(tmp_path, monkeypatch):
    """Three requests on three ring slots (max_num_seqs = 3), all decoding: every row of
    every step carries K drafts, so the not-speculated counter reads 0%."""
    _, _, _, stats = _spec_vs_plain(tmp_path, monkeypatch)
    assert stats.steps > 0 and stats.decode_rows == 3 * stats.steps
    assert stats.unspeculated_rows == 0 and stats.unspeculated_pct == 0.0


def test_spec_step_stats_counts_unspeculated_rows_and_the_histogram(caplog):
    from vllm_neuron.vllm.spec_decode.step_stats import SpecStepStats

    s = SpecStepStats(3)
    assert s.unspeculated_pct == 0.0 and s.mean_accept_length is None
    # 4 decode rows: two with 3 drafts (accept 3 and 0), two without.
    s.record_step([3, 0, 3, 0], [[1, 2, 3, 4], [9], [5], [7]])
    assert (s.steps, s.decode_rows, s.unspeculated_rows) == (1, 4, 2)
    assert s.unspeculated_pct == 50.0
    assert s.accept_hist == [1, 0, 0, 1] and s.mean_accept_length == 1.5
    with pytest.raises(ValueError, match="emitted rows"):
        s.record_step([3], [[1], [2]])
    with pytest.raises(ValueError, match="drafts emitted"):
        s.record_step([2], [[1, 2, 3, 4]])  # more tokens than drafts + 1
    with caplog.at_level("INFO", logger="vllm_neuron.vllm.spec_decode.step_stats"):
        s.log_every(0)
        s.log_every(2)  # steps == 1: not yet
        assert not caplog.records
        s.log_every(1)
    assert "not_speculated=2 (50.0%)" in caplog.text
    assert "accept_hist(0..3)=[1, 0, 0, 1]" in caplog.text


def _stats_runner(NeuronModelRunner, computed, prompts):
    """A stand-in runner for _note_spec_stats: rows a, b, c, d in batch order, with the
    runner's own _is_decode_row and sampler-output parser bound to it."""
    ids = ["a", "b", "c", "d"]
    runner = types.SimpleNamespace(
        drafter=types.SimpleNamespace(num_speculative_tokens=3),
        input_batch=types.SimpleNamespace(
            req_ids=ids,
            req_id_to_index={r: i for i, r in enumerate(ids)},
            num_computed_tokens_cpu=np.array(computed),
            vocab_size=96,
        ),
        requests={r: types.SimpleNamespace(num_prompt_tokens=p) for r, p in zip(ids, prompts)},
    )
    for name in ("_parse_rejection_sampling_output", "_is_decode_row"):
        setattr(runner, name, getattr(NeuronModelRunner, name).__get__(runner))
    return runner


def test_spec_stats_are_off_by_default_and_record_nothing(monkeypatch):
    from vllm_neuron import envs
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    monkeypatch.delenv("VLLM_NEURON_SPEC_STATS_EVERY", raising=False)
    assert envs.VLLM_NEURON_SPEC_STATS_EVERY == 0
    runner = _stats_runner(NeuronModelRunner, [10, 20, 0, 30], [10, 10, 10, 10])
    sched = types.SimpleNamespace(
        num_scheduled_tokens={"a": 4, "b": 4}, scheduled_spec_decode_tokens={"a": [1, 2, 3]}
    )
    NeuronModelRunner._note_spec_stats(runner, sched, None, torch.zeros(4, 4, dtype=torch.long))
    assert not hasattr(runner, "_spec_stats")  # the hook returned before recording anything
    monkeypatch.setenv("VLLM_NEURON_SPEC_STATS_EVERY", "50")
    assert envs.VLLM_NEURON_SPEC_STATS_EVERY == 50


def test_runner_spec_stats_count_decode_rows_only(monkeypatch, caplog):
    """The runner hook: a prefill row (including the last prefill chunk) is not a decode
    row; a decode row scheduled without drafts counts as not speculated; accept lengths
    come from the sampler output of the rows in batch order."""
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    monkeypatch.setenv("VLLM_NEURON_SPEC_STATS_EVERY", "1")
    # a, b, d: decode (prompt fully computed); c: last prefill chunk (5 of 10 done, 5 scheduled)
    runner = _stats_runner(NeuronModelRunner, [10, 20, 5, 30], [10, 10, 10, 10])
    sched = types.SimpleNamespace(
        num_scheduled_tokens={"d": 1, "a": 4, "b": 4, "c": 5},
        scheduled_spec_decode_tokens={"a": [1, 2, 3], "b": [4, 5, 6]},
    )
    raw = torch.tensor(
        [[7, 8, 9, 10], [7, -1, -1, -1], [5, 5, 5, 5], [11, -1, -1, -1]]
    )
    with caplog.at_level("INFO"):
        NeuronModelRunner._note_spec_stats(runner, sched, None, raw)
    s = runner._spec_stats
    assert (s.decode_rows, s.unspeculated_rows) == (3, 1)  # a, b, d; c is prefill
    assert s.accept_hist == [1, 0, 0, 1]  # a accepted 3, b accepted 0
    assert "not_speculated=1 (33.3%)" in caplog.text


@pytest.mark.parametrize(
    "requested,max_num_seqs,want",
    [(None, 32, 7), (None, 28, 8), (None, 1, 8), (3, 32, 3), (8, 64, 3)],
)
def test_platform_fits_dspark_drafts_to_256_verify_rows(requested, max_num_seqs, want):
    from vllm_neuron.vllm.platform import NeuronPlatform

    spec = types.SimpleNamespace(
        method="dspark",
        num_speculative_tokens=8 if requested is None else requested,
        draft_model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(block_size=8)
        ),
    )
    cfg = types.SimpleNamespace(
        speculative_config=spec,
        scheduler_config=types.SimpleNamespace(max_num_seqs=max_num_seqs),
    )
    NeuronPlatform._fit_dspark_draft_length(cfg)
    assert spec.num_speculative_tokens == want
    assert max_num_seqs * (want + 1) <= 256


def test_dspark_draft_length_refuses_impossible_settings():
    from vllm_neuron.vllm.spec_decode.dspark import dspark_num_speculative_tokens

    with pytest.raises(ValueError, match="exceeds the checkpoint block_size"):
        dspark_num_speculative_tokens(9, 8, 4)
    with pytest.raises(ValueError, match="no room"):
        dspark_num_speculative_tokens(None, 8, 200)


def test_ring_slots_follow_requests_and_are_reused_after_release(tmp_path, monkeypatch):
    m = _drafter(tmp_path, _checkpoint(13), _target(13), window=8, slots=2)
    p = _proposer(m, 2, monkeypatch)
    cleared = []
    monkeypatch.setattr(m.model, "free_slot", cleared.append)
    assert p.ring_slots(["x", "y"], 3, torch.device("cpu")).tolist() == [0, 1, 2]
    assert p.ring_slots(["y", "x"], 2, torch.device("cpu")).tolist() == [1, 0]
    assert p.ring_slots(None, 2, torch.device("cpu")).tolist() == [2, 2]  # warmup
    with pytest.raises(RuntimeError, match="no free ring slot"):
        p.ring_slots(["x", "y", "z"], 3, torch.device("cpu"))
    p.release_requests(["x", "never-seen"])
    assert p.ring_slots(["z", "y"], 2, torch.device("cpu")).tolist() == [0, 1]
    assert cleared == [0, 1, 0]  # every new owner starts from a cleared slot


def test_preempted_requests_give_their_slot_back(tmp_path, monkeypatch):
    """A preempted request leaves the batch unfinished; its slot must go back, or a newer request finds no slot."""
    m = _drafter(tmp_path, _checkpoint(14), _target(14), window=8, slots=2)
    p = _proposer(m, 2, monkeypatch)
    cpu = torch.device("cpu")
    assert p.ring_slots(["x", "y"], 2, cpu).tolist() == [0, 1]
    out = types.SimpleNamespace(finished_req_ids=set(), preempted_req_ids={"x"})
    p.release_for_step(out)
    assert p.ring_slots(["y", "z"], 2, cpu).tolist() == [1, 0]
    # Resumed later: it takes a slot again once one is free.
    p.release_for_step(
        types.SimpleNamespace(finished_req_ids={"y"}, preempted_req_ids=None)
    )
    assert p.ring_slots(["z", "x"], 2, cpu).tolist() == [0, 1]


def test_requests_that_end_in_one_step_give_slots_back_in_slot_order(tmp_path, monkeypatch):
    """Every worker process keeps its own slot table. A set of strings iterates in another order in each process, so a
    release in set order makes the tables differ, and the split ring then reads one request from two requests' slots.
    Sixteen requests end together: set order equals slot order by chance once in 16! runs."""
    m = _drafter(tmp_path, _checkpoint(16), _target(16), window=8, slots=16)
    p = _proposer(m, 16, monkeypatch)
    cpu = torch.device("cpu")
    first = [f"chatcmpl-{i}" for i in range(16)]
    assert p.ring_slots(first, 16, cpu).tolist() == list(range(16))
    p.release_for_step(
        types.SimpleNamespace(
            finished_req_ids=set(first[:9]), preempted_req_ids=set(first[9:])
        )
    )
    later = [f"cmpl-{i}" for i in range(16)]
    assert p.ring_slots(later, 16, cpu).tolist() == list(range(16))


def test_draft_metric_names_dspark_and_its_k(tmp_path, monkeypatch):
    m = _drafter(tmp_path, _checkpoint(15), _target(15), window=8, slots=1)
    p = _proposer(m, 1, monkeypatch)
    p.num_speculative_tokens = 3
    assert p._metric_bucket_name(8) == "dspark_k3"


# The fields of Amazon-FMR/Ergo-dspark's config.json that the covex code reads.
ERGO_DSPARK_CONFIG = {
    "architectures": ["Qwen3DSparkModel"],  # vLLM rewrites DSparkDraftModel + qwen3
    "block_size": 8,
    "dflash_config": {
        "markov_rank": 256,
        "mask_token_id": 4,
        "projector_type": "dspark",
        "target_layer_ids": [1, 16, 31, 46, 61],
    },
    "draft_vocab_size": 262144,
    "vocab_size": 262144,
    "hidden_size": 8192,
    "head_dim": 128,
    "intermediate_size": 16384,
    "num_attention_heads": 64,
    "num_hidden_layers": 5,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000,
    "sliding_window": 32768,
    "markov_rank": 256,
    "torch_dtype": torch.bfloat16,
}


def test_the_shipped_ergo_dspark_config_builds_the_drafter():
    from vllm_neuron.vllm.spec_decode.dflash import (
        dflash_aux_hidden_state_layers,
        dflash_checkpoint_block_size,
    )

    hf = types.SimpleNamespace(**ERGO_DSPARK_CONFIG)
    assert dflash_checkpoint_block_size(hf) == 8
    # Ergo has 64 layers; aux capture is the stream entering layer id + 1.
    assert dflash_aux_hidden_state_layers(hf, 64) == (2, 17, 32, 47, 62)
    assert dspark_ring_window(hf, 4096) == 4096
    with torch.device("meta"):
        m = DSparkQwen3ForCausalLM.from_configs(
            dict(ERGO_DSPARK_CONFIG, dspark_window=4096, dspark_ring_slots=32),
            start_layer_idx=64,
        )
    c = m.model.config
    assert (c.block_size, c.mask_token_id, c.markov_rank) == (8, 4, 256)
    assert m.model.ring_len == 4096 + 8 and m.model.num_slots == 32
    params = dict(m.named_parameters())
    assert params["model.fc.weight"].shape == (8192, 5 * 8192)
    assert params["markov_w1.weight"].shape == (262144, 256)
    assert params["markov_w2.weight"].shape == (262144, 256)


def test_ring_and_fused_kv_weight_are_counted_in_the_kv_budget():
    """The worker subtracts the drafter's parameters and buffers from the KV budget; the ring must be among them."""
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    with torch.device("meta"):
        m = DSparkQwen3ForCausalLM.from_configs(
            dict(ERGO_DSPARK_CONFIG, dspark_window=4096, dspark_ring_slots=32),
            start_layer_idx=64,
        )
    b = m.model
    b.allocate_ring(torch.device("meta"))
    # Ergo-dspark at TP 1 here (8 KV heads); at TP 64 it is 1 head per rank, 8x less.
    rows = 33 * (4096 + 8)
    ring = 2 * 5 * rows * 8 * 128 * 2 + rows * 4
    assert b.ring_bytes() == ring
    fused = b._fused_kv_weight.nbytes
    assert fused == 5 * 2 * 8 * 128 * 8192 * 2
    assert sum(t.nbytes for t in m.buffers()) == ring + fused
    assert not [k for k in m.state_dict() if "ring" in k or "fused_kv" in k]
    target = torch.nn.Linear(4, 4, device="meta")
    worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            model=target, drafter=types.SimpleNamespace(model=m)
        )
    )
    params = sum(p.nbytes for p in m.parameters()) + sum(
        p.nbytes for p in target.parameters()
    )
    assert NeuronWorker._get_byte_used_from_model(worker) == params + ring + fused


def test_ring_window_is_the_requested_one_capped_by_the_trained_one():
    cfg = types.SimpleNamespace(sliding_window=32768)
    assert dspark_ring_window(cfg, 4096) == 4096
    assert dspark_ring_window(cfg, None) == 32768
    assert dspark_ring_window(cfg, 65536) == 32768


def test_context_gate_pauses_speculation_only_when_set(monkeypatch):
    from vllm_neuron import envs
    from vllm_neuron.vllm.spec_decode.dspark import spec_context_gate

    monkeypatch.delenv("VLLM_NEURON_SPEC_MAX_CONTEXT", raising=False)
    assert envs.VLLM_NEURON_SPEC_MAX_CONTEXT == 0  # default: off
    assert not spec_context_gate(500_000, envs.VLLM_NEURON_SPEC_MAX_CONTEXT)
    monkeypatch.setenv("VLLM_NEURON_SPEC_MAX_CONTEXT", "65536")
    limit = envs.VLLM_NEURON_SPEC_MAX_CONTEXT
    assert limit == 65536
    assert not spec_context_gate(65535, limit) and spec_context_gate(65536, limit)
    with pytest.raises(ValueError, match="VLLM_NEURON_SPEC_MAX_CONTEXT"):
        spec_context_gate(10, -1)


def test_runner_skips_proposal_through_the_context_gate():
    """The gate sits in the runner's existing skip_propose decision (the near-max_model_len path), so a gated batch
    decodes with the one-token graphs that path already uses."""
    import inspect

    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    src = inspect.getsource(NeuronModelRunner)
    assert (
        "over_ctx = spec_context_gate(max_position, envs.VLLM_NEURON_SPEC_MAX_CONTEXT)"
        in src
    )
    assert "skip_propose = over_ctx or max_position >= spec_decode_limit" in src


@pytest.mark.parametrize("bad", [0, -1, -4096])
def test_ring_window_of_zero_or_less_is_refused(bad):
    with pytest.raises(
        ValueError, match="VLLM_NEURON_DSPARK_WINDOW must be a positive"
    ):
        dspark_ring_window(types.SimpleNamespace(sliding_window=32768), bad)


# -- the served draft window (promotion gate: 32,768, draft KV dtype recorded) ----------


def test_window_env_unset_is_the_shipped_window_and_4096_is_the_switch(monkeypatch):
    from vllm_neuron import envs

    cfg = types.SimpleNamespace(sliding_window=32768)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_WINDOW", raising=False)
    assert envs.VLLM_NEURON_DSPARK_WINDOW is None
    assert dspark_ring_window(cfg, envs.VLLM_NEURON_DSPARK_WINDOW) == 32768
    monkeypatch.setenv("VLLM_NEURON_DSPARK_WINDOW", "")
    assert envs.VLLM_NEURON_DSPARK_WINDOW is None
    monkeypatch.setenv("VLLM_NEURON_DSPARK_WINDOW", "4096")
    assert envs.VLLM_NEURON_DSPARK_WINDOW == 4096
    assert dspark_ring_window(cfg, envs.VLLM_NEURON_DSPARK_WINDOW) == 4096
    monkeypatch.setenv("VLLM_NEURON_DSPARK_WINDOW", "0")
    with pytest.raises(ValueError, match="must be a positive"):
        dspark_ring_window(cfg, envs.VLLM_NEURON_DSPARK_WINDOW)


def _meta_backbone(window, slots):
    with torch.device("meta"):
        m = DSparkQwen3ForCausalLM.from_configs(
            dict(ERGO_DSPARK_CONFIG, dspark_window=window, dspark_ring_slots=slots),
            start_layer_idx=64,
        )
    m.model.allocate_ring(torch.device("meta"))
    return m.model


@pytest.mark.parametrize("requested,window,meets", [(None, 32768, True), (4096, 4096, False)])
def test_window_record_names_window_dtype_and_ring(requested, window, meets):
    from vllm_neuron.model.qwen3.dspark_model import dspark_window_record

    hf = types.SimpleNamespace(**ERGO_DSPARK_CONFIG)
    b = _meta_backbone(dspark_ring_window(hf, requested), 32)
    rec = dspark_window_record(hf, requested, b.window, 32, b)
    assert rec["effective_window"] == window
    assert rec["shipped_window"] == 32768
    assert rec["meets_shipped_window"] is meets
    assert rec["window_source"] == ("env" if requested else "checkpoint")
    assert rec["ring_len"] == window + 8 and rec["ring_slots"] == 32
    assert rec["draft_kv_dtype"] == "bfloat16" == rec["draft_weight_dtype"]
    assert rec["ring_bytes_per_core"] == b.ring_bytes() > 0
    json.dumps(rec)  # the proposer logs it as JSON


def test_window_record_reads_the_dtype_off_the_ring_not_the_config():
    """A ring that is not BF16 must show in the record (the gate line is BF16 draft KV)."""
    from vllm_neuron.model.qwen3.dspark_model import dspark_window_record

    hf = types.SimpleNamespace(**ERGO_DSPARK_CONFIG)
    b = _meta_backbone(32768, 2)
    b.k_ring_0 = torch.zeros(1, dtype=torch.float32, device="meta")
    assert dspark_window_record(hf, None, 32768, 2, b)["draft_kv_dtype"] == "float32"


def test_proposer_logs_the_window_record_and_warns_below_the_shipped_window():
    from vllm_neuron.vllm.spec_decode import dspark as mod

    src = inspect.getsource(mod.DSparkProposer.compile_and_load_draft_model)
    assert 'logger.info("DSPARK_WINDOW_RECORD %s"' in src
    assert 'record["meets_shipped_window"]' in src and "logger.warning" in src


# -- draft embedding and LM head alias before the load (VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD) ----------------


def _load_on_meta(tmp_path, alias_first):
    """The runner's order: build on meta, load the checkpoint, assign it. ``alias_first`` moves the alias
    in front of the load; the later alias (the runner always calls it) follows in both cases."""
    ckpt, target = _checkpoint(5), _target(5)
    tmp_path.mkdir(parents=True, exist_ok=True)
    save_file(ckpt, str(tmp_path / "model.safetensors"))
    with torch.device("meta"):
        m = DSparkQwen3ForCausalLM.from_configs(_hf_config(8, 4), start_layer_idx=0)
    if alias_first:
        m.alias_target_head(target)
    result = SafetensorsCheckpoint(str(tmp_path)).load_sharded(
        0, 1, m, m.checkpoint_mappings(), torch.device("cpu"), strict=False
    )
    m.assign_checkpoint(result, torch.device("cpu"))
    m.alias_target_head(target)
    return m, target


@pytest.mark.parametrize("alias_first, placeholders", [(False, 2), (True, 0)])
def test_alias_before_load_allocates_no_vocabulary_placeholder(
    tmp_path, monkeypatch, alias_first, placeholders
):
    """Stock order: the load allocates a table for the embedding and one for the LM head, which the alias
    then drops (they exist while the KV cache is sized). Alias first: neither is allocated."""
    made = []
    real = torch.empty_like

    def spy(t, *a, **kw):
        if tuple(t.shape) == (V, H):
            made.append(tuple(t.shape))
        return real(t, *a, **kw)

    monkeypatch.setattr(torch, "empty_like", spy)
    m, target = _load_on_meta(tmp_path, alias_first)
    assert len(made) == placeholders
    # Either way the drafter ends on the target's own tensors.
    assert m.model.embed_tokens.weight is target.model.embed_tokens.weight
    assert m.lm_head.weight is target.lm_head.weight


def test_proposer_aliases_before_the_load_only_with_the_switch(monkeypatch):
    from vllm_neuron.vllm.spec_decode import dflash as dflash_mod

    calls = []

    class _Stop(Exception):
        pass

    class FakeModel(torch.nn.Module):
        def alias_target_head(self, target):
            calls.append(("alias", target))

        def load_weights(self, *a, **kw):
            calls.append(("load",))
            raise _Stop

    class FakeCls:
        @staticmethod
        def from_configs(**kw):
            return FakeModel()

    monkeypatch.setattr(dflash_mod, "get_models", lambda: [("Fake", FakeCls)])
    proposer = object.__new__(dflash_mod.DFlashProposer)
    proposer.draft_model_config = types.SimpleNamespace(
        architecture="Fake", hf_config=types.SimpleNamespace(hidden_size=8)
    )
    proposer.on_device_sampling = False
    proposer.num_speculative_tokens = 3
    proposer.speculative_config = types.SimpleNamespace(model="draft")
    proposer.device = torch.device("cpu")
    proposer.vllm_config = types.SimpleNamespace(
        load_config=types.SimpleNamespace(download_dir=None)
    )
    target = object()

    def run(**kw):
        calls.clear()
        with pytest.raises(_Stop):
            proposer.compile_and_load_draft_model(0, 8, None, **kw)
        return [c[0] for c in calls]

    monkeypatch.delenv("VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD", raising=False)
    assert run(target_model=target) == ["load"]
    monkeypatch.setenv("VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD", "1")
    assert run(target_model=target) == ["alias", "load"]
    assert calls[0][1] is target
    assert run() == ["load"]  # no target handed over: nothing to alias
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("accept", [0, 1, 3])
def test_a_server_with_fewer_drafts_than_the_block_still_emits_plain_greedy(
    tmp_path, monkeypatch, k, accept
):
    """The K table gives a busier server a smaller K than the drafter's block (here 4). Oracle drafts that are
    right for ``accept`` positions and wrong after (capped at ``k``): every step accepts exactly that many, and the
    sequence is the plain greedy one."""
    accept = min(accept, k)
    seqs, greedy, accept_lens, _ = _spec_vs_plain(
        tmp_path, monkeypatch, force_accept=accept, k=k
    )
    _assert_matches_plain(seqs, greedy)
    assert set(accept_lens) == {accept}


def test_the_equality_check_sees_a_broken_verifier_at_a_smaller_k(tmp_path, monkeypatch):
    """The planted fault at k = 2: drafts taken without comparing them with the target must fail the check."""
    seqs, greedy, accept_lens, _ = _spec_vs_plain(
        tmp_path, monkeypatch, corrupt=True, bypass_verifier=True, k=2
    )
    assert set(accept_lens) == {2}
    with pytest.raises(AssertionError, match="differs from plain greedy"):
        _assert_matches_plain(seqs, greedy)


# -- a packed prefill chunk (VLLM_NEURON_PREFILL_PACK) --------------------------------------------------------------


def _packed_prefill(m, reqs, slots, pad_rows=3):
    """One prefill chunk of several requests, laid out as the runner does: the rows of the requests one after
    another, the padding rows last, the sampled rows padded to ``slots`` by repeating the last real row, and the
    ring slot of an empty request slot the scratch slot. Returns (drafts [slots, K], base logits)."""
    n = len(reqs)
    pos, aux, last = [], [], []
    for r in reqs:
        for p, a in r.rows:
            pos.append(p)
            aux.append(a)
        last.append(len(pos) - 1)
    g = torch.Generator().manual_seed(98)
    for _ in range(pad_rows):  # bucket padding: garbage that must not reach any ring
        pos.append(3)
        aux.append(100 * torch.randn(NAUX * H, generator=g))
    last += [last[-1]] * (slots - n)
    raw = torch.tensor([r.raw for r in reqs] + [reqs[-1].raw] * (slots - n), dtype=torch.int32)
    ring_slots = [r.slot for r in reqs] + [m.model.scratch_slot] * (slots - n)
    out, drafts, base = m(
        target_positions=torch.tensor(pos),
        target_hidden_states=torch.stack(aux),
        last_token_indices=torch.tensor(last),
        attn_metadata={},
        raw_sampled_token_ids=raw,
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=None,
        ring_slots=torch.tensor(ring_slots, dtype=torch.int32),
    )
    for r in reqs:
        for p, a in r.rows:
            r.history[p] = a
    return drafts, base


def _same_requests():
    """Three requests that a chunk may carry: a prompt longer than the ring (it wraps), a short one, and one whose
    first 4 tokens came from the prefix cache (the target computed no states for them)."""
    return [
        _Req(slot=2, prompt_len=20, seed=11),
        _Req(slot=0, prompt_len=5, seed=12),
        _Req(slot=1, prompt_len=9, seed=13, cached=4),
    ]


@pytest.mark.parametrize("slots", [3, 5])
def test_a_packed_prefill_chunk_fills_the_ring_of_every_request(tmp_path, slots):
    """The ring after one packed chunk equals the ring after the same requests prefilled one at a time, the drafts
    equal the reference built from what the target computed, and the next verify step still matches the reference.
    ``slots`` 5 leaves two request slots empty (their ring slot is scratch)."""
    ck, target = _checkpoint(31), _target(31)
    window = 8  # ring of 12 rows: the 20-token prompt wraps it
    packed = _drafter(tmp_path / "packed", ck, target, window=window, slots=3)
    single = _drafter(tmp_path / "single", ck, target, window=window, slots=3)
    reqs, twin = _same_requests(), _same_requests()
    drafts, base = _packed_prefill(packed, reqs, slots)
    for r in twin:
        _step(single, [r])
    for b, r in enumerate(reqs):
        ref_base, ref_drafts = reference(ck, target, r.history, r.anchor, r.anchor_pos, window)
        torch.testing.assert_close(base[b], ref_base, atol=2e-4, rtol=2e-4)
        assert drafts[b].tolist() == ref_drafts, f"request {b}"
    for slot in range(3):  # every real slot, K and V of every layer, and the stored positions
        assert torch.equal(packed.model.ring_pos[slot], single.model.ring_pos[slot]), f"positions of slot {slot}"
        for layer in range(L):
            for name in ("k_ring", "v_ring"):
                a, b = getattr(packed.model, name)[layer][slot], getattr(single.model, name)[layer][slot]
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5, msg=f"{name} layer {layer} slot {slot}")
    # the prefix-cache hit left its first 4 positions empty, the others are filled
    cached_slot = reqs[2].slot
    held = {int(p) for p in packed.model.ring_pos[cached_slot] if p != RING_EMPTY}
    # (the drafter's own block rows sit after the context, so the ring holds those positions too)
    assert not held & set(range(4)) and set(range(4, 9)) <= held
    # a verify step of the three requests, drafts accepted in part, still matches the reference
    for r, accept in zip(reqs, (2, 0, 3)):
        r.verify(drafts[reqs.index(r)].tolist(), accept)
    out, drafts2, base2 = _step(packed, reqs, verify=True)
    for b, r in enumerate(reqs):
        ref_base, ref_drafts = reference(ck, target, r.history, r.anchor, r.anchor_pos, window)
        torch.testing.assert_close(base2[b], ref_base, atol=2e-4, rtol=2e-4)
        assert drafts2[b].tolist() == ref_drafts, f"verify, request {b}"


def test_padding_rows_and_empty_slots_of_a_packed_chunk_write_no_real_slot(tmp_path):
    ck, target = _checkpoint(32), _target(32)
    m = _drafter(tmp_path, ck, target, window=8, slots=3)
    before = m.model.ring_pos.clone()
    reqs = [_Req(slot=0, prompt_len=6, seed=21), _Req(slot=1, prompt_len=7, seed=22)]
    _packed_prefill(m, reqs, slots=4, pad_rows=5)
    assert torch.equal(m.model.ring_pos[2], before[2]), "the unused real slot was written"
    assert set(range(6)) <= {int(p) for p in m.model.ring_pos[0] if p != RING_EMPTY}
    assert set(range(7)) <= {int(p) for p in m.model.ring_pos[1] if p != RING_EMPTY}

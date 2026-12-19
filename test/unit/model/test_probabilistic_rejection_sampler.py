# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for vocab-sharded probabilistic DSpark drafting and
speculative rejection sampling ("standard" Leviathan et al. 2023 and
"block" Sun et al. 2024).
"""

from __future__ import annotations

import socket
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

import vllm_neuron.nn as neuron_nn
import vllm_neuron.vllm.inductor_cache as IC
from vllm_neuron.model.qwen3 import dflash_model, dspark_model
from vllm_neuron.model.qwen3 import model as qwen3_model
from vllm_neuron.model.qwen3.dspark_model import DSparkQwen3ForCausalLM
from vllm_neuron.nn.rejection_sampler import (
    draft_sample_step,
    probabilistic_rejection_sampler,
    resolve_spec_sampling_mode,
    sample_vocab_sharded_probs,
    vocab_sharded_softmax,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _meta(drafts_2d: torch.Tensor):
    batch, k = drafts_2d.shape
    return types.SimpleNamespace(
        draft_token_ids=drafts_2d.reshape(-1).to(torch.int32).contiguous(),
        cu_num_draft_tokens=torch.arange(
            1, batch + 1, device=drafts_2d.device, dtype=torch.int64
        )
        * k,
        max_spec_len=k,
    )


# -- 1. Multi-process distributed tests (identical per-rank RNG seeds) ---------


def _shard_noise_worker(rank: int, world_size: int, port: int, out_q) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        # Both ranks intentionally share the exact same RNG seed (as Neuron TP workers do).
        torch.manual_seed(2026)
        n = 40000
        # Shard 0 holds [0.45, 0.05], Shard 1 holds [0.05, 0.45].
        # Naive distributed Gumbel with identical per-shard RNG noise collapses
        # the 5% tokens (1 and 2) to 0%; two-level inverse-CDF preserves all four.
        local_row = (
            torch.tensor([[0.45, 0.05]], dtype=torch.float32)
            if rank == 0
            else torch.tensor([[0.05, 0.45]], dtype=torch.float32)
        )
        probs_local = local_row.expand(n, 2).contiguous()
        samples = sample_vocab_sharded_probs(probs_local, process_group=dist.group.WORLD)
        out_q.put((rank, samples.tolist()))
    finally:
        dist.destroy_process_group()


def test_multiprocess_vocab_sharded_sampling_preserves_distribution_under_shared_seed():
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(_shard_noise_worker, args=(2, port, q), nprocs=2, join=True)
    results = dict([q.get(), q.get()])
    assert results[0] == results[1], "TP ranks disagreed on sampled token IDs"
    s = torch.tensor(results[0], dtype=torch.long)
    freqs = torch.bincount(s, minlength=4).float() / s.numel()
    want = torch.tensor([0.45, 0.05, 0.05, 0.45])
    assert (freqs - want).abs().max().item() < 0.01, (freqs.tolist(), want.tolist())


def _tp_verify_worker(
    rank: int,
    world_size: int,
    port: int,
    rejection_method: str,
    full_draft_logits: torch.Tensor,
    full_target_logits: torch.Tensor,
    params: torch.Tensor,
    out_q,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        pg = dist.group.WORLD
        torch.manual_seed(777)
        batch, k, full_v = full_draft_logits.shape
        v_local = full_v // world_size
        lo, hi = rank * v_local, (rank + 1) * v_local
        rank_t = torch.tensor([rank], dtype=torch.int32)

        draft_ids_cols = []
        q_cols = []
        req_temps = params.view(batch, k + 1, 3)[:, 0, 2]
        for i in range(k):
            tok_i, q_i = draft_sample_step(
                full_draft_logits[:, i, lo:hi].contiguous(),
                temperature=req_temps,
                process_group=pg,
                tp_rank=rank_t,
            )
            draft_ids_cols.append(tok_i)
            q_cols.append(q_i)
        drafts_2d = torch.stack(draft_ids_cols, dim=1)
        q_local_3d = torch.stack(q_cols, dim=1)
        meta = _meta(drafts_2d)

        accepted = probabilistic_rejection_sampler(
            meta,
            full_target_logits[:, lo:hi].contiguous(),
            sampling_params=params,
            draft_probs=q_local_3d,
            rejection_method=rejection_method,
            process_group=pg,
            tp_rank=rank_t,
            max_top_k=v_local,
        )
        out_q.put((rank, drafts_2d.tolist(), accepted.tolist()))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rejection_method", ["standard", "block"])
def test_multiprocess_tp4_ranks_emit_identical_accepted_tokens(rejection_method):
    g = torch.Generator().manual_seed(99)
    batch, k, full_v = 12, 3, 32
    full_draft_logits = torch.randn(batch, k, full_v, generator=g)
    full_target_logits = torch.randn(batch * (k + 1), full_v, generator=g)
    # Mix greedy (row 0), top-p (rows 1..7), and top-k (rows 8..11) requests.
    req_params = torch.tensor(
        [[0.0, 1.0, 0.0]]
        + [[0.0, 0.9, 1.0]] * 7
        + [[4.0, 1.0, 0.8]] * 4,
        dtype=torch.float32,
    )
    params = req_params.repeat_interleave(k + 1, dim=0)

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(
        _tp_verify_worker,
        args=(
            4,
            port,
            rejection_method,
            full_draft_logits,
            full_target_logits,
            params,
            q,
        ),
        nprocs=4,
        join=True,
    )
    by_rank = {}
    for _ in range(4):
        r, dr, acc = q.get()
        by_rank[r] = (dr, acc)
    for r in range(1, 4):
        assert by_rank[r][0] == by_rank[0][0], f"rank {r} draft tokens diverged"
        assert by_rank[r][1] == by_rank[0][1], f"rank {r} accepted tokens diverged"


def _tp_topp_1024_worker(
    rank: int,
    world_size: int,
    port: int,
    full_logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    out_q,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        v_local = full_logits.shape[-1] // world_size
        lo, hi = rank * v_local, (rank + 1) * v_local
        probs_local, shard_probs = vocab_sharded_softmax(
            full_logits[:, lo:hi].contiguous(),
            temperature=1.0,
            process_group=dist.group.WORLD,
            top_k=top_k,
            top_p=top_p,
            tp_rank=torch.tensor([rank], dtype=torch.int32),
            max_top_k=256,
        )
        out_q.put((rank, probs_local, shard_probs))
    finally:
        dist.destroy_process_group()


def test_multiprocess_distributed_top_p_matches_full_vocab_above_256_tokens():
    """Regression test: distributed top_p=0.99 over V=1024 near-flat logits (where ~1012
    tokens exceed the old max_top_k=256 cap) retains the exact same nucleus count and
    probabilities as single-rank full-vocab top_p."""
    g = torch.Generator().manual_seed(123)
    near_flat = torch.randn(1, 1024, generator=g, dtype=torch.float32) * 0.25
    all_tied = torch.full((1, 1024), 1.5, dtype=torch.float32)
    topk_and_topp = torch.randn(1, 1024, generator=g, dtype=torch.float32) * 0.4
    full_logits = torch.cat([near_flat, all_tied, topk_and_topp], dim=0)
    top_k = torch.tensor([-1, -1, 600], dtype=torch.int32)
    top_p = torch.tensor([0.99, 0.99, 0.99], dtype=torch.float32)

    ref_probs, _ = vocab_sharded_softmax(
        full_logits, temperature=1.0, process_group=None, top_k=top_k, top_p=top_p
    )
    ref_counts = (ref_probs > 0.0).sum(dim=-1).tolist()
    assert 256 < ref_counts[0] < 1024, ref_counts

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(
        _tp_topp_1024_worker,
        args=(4, port, full_logits, top_k, top_p, q),
        nprocs=4,
        join=True,
    )
    pieces = dict(q.get() for _ in range(4))
    got_probs = torch.cat([pieces[r][0] for r in range(4)], dim=1)
    got_counts = (got_probs > 0.0).sum(dim=-1).tolist()
    assert got_counts == ref_counts, (got_counts, ref_counts)
    assert torch.allclose(got_probs, ref_probs, atol=1e-6)


# -- 2. Joint 3-token trajectory unbiasedness for standard and block -----------


def _autoregressive_joint_test(rejection_method: str) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Generate 3-token sequences from a Markov target chain p(y_t | y_{<t}) via
    iterative speculative decoding with a distinct proposal q(y_t | y_{<t}), and
    compare the empirical joint distribution over V^3 (64 sequences) against the
    exact analytical target joint distribution."""
    v, seq_len, k = 4, 3, 3
    g = torch.Generator().manual_seed(42)
    # Context-dependent logits for every prefix of length 0, 1, 2, 3.
    target_table = {}
    draft_table = {}
    for length in range(seq_len + 1):
        num_prefixes = v**length
        for idx in range(num_prefixes):
            prefix = []
            tmp = idx
            for _ in range(length):
                prefix.append(tmp % v)
                tmp //= v
            key = tuple(prefix)
            target_table[key] = torch.randn(v, generator=g) * 1.1
            draft_table[key] = torch.randn(v, generator=g) * 0.9

    # Exact joint probability of all 64 length-3 trajectories under target_table.
    exact_joint = torch.zeros(v**seq_len, dtype=torch.float64)
    p0 = torch.softmax(target_table[()].double(), dim=-1)
    for a in range(v):
        p1 = torch.softmax(target_table[(a,)].double(), dim=-1)
        for b in range(v):
            p2 = torch.softmax(target_table[(a, b)].double(), dim=-1)
            for c in range(v):
                exact_joint[a * v * v + b * v + c] = p0[a] * p1[b] * p2[c]

    torch.manual_seed(31415)
    num_trials = 24000
    batch = 600
    counts = torch.zeros(v**seq_len, dtype=torch.float64)
    total_emitted = 0
    total_steps = 0

    for _ in range(num_trials // batch):
        seqs: list[list[int]] = [[] for _ in range(batch)]
        while any(len(s) < seq_len for s in seqs):
            active = [i for i, s in enumerate(seqs) if len(s) < seq_len]
            b_act = len(active)
            drafts = torch.zeros((b_act, k), dtype=torch.int32)
            q_probs = torch.zeros((b_act, k, v), dtype=torch.float32)
            t_logits = torch.zeros((b_act * (k + 1), v), dtype=torch.float32)

            for row_i, seq_i in enumerate(active):
                cur = list(seqs[seq_i])
                for step_j in range(k):
                    key = tuple(cur[:seq_len]) if len(cur) <= seq_len else ()
                    d_log = draft_table.get(key, draft_table[()])
                    q_j = torch.softmax(d_log, dim=-1)
                    q_probs[row_i, step_j] = q_j
                    tok = int(torch.multinomial(q_j, 1).item())
                    drafts[row_i, step_j] = tok
                    t_log = target_table.get(key, target_table[()])
                    t_logits[row_i * (k + 1) + step_j] = t_log
                    cur.append(tok)
                b_key = tuple(cur[:seq_len]) if len(cur) <= seq_len else ()
                t_logits[row_i * (k + 1) + k] = target_table.get(b_key, target_table[()])

            out = probabilistic_rejection_sampler(
                _meta(drafts),
                t_logits,
                draft_probs=q_probs,
                rejection_method=rejection_method,
            )
            for row_i, seq_i in enumerate(active):
                emitted = [int(x) for x in out[row_i].tolist() if x != -1]
                total_emitted += len(emitted)
                total_steps += 1
                seqs[seq_i].extend(emitted)

        for s in seqs:
            a, b, c = s[0], s[1], s[2]
            counts[a * v * v + b * v + c] += 1.0

    emp_joint = counts / counts.sum()
    return emp_joint, exact_joint, total_emitted / total_steps


def test_standard_and_block_verification_preserve_exact_joint_target_distribution():
    emp_std, exact_std, al_std = _autoregressive_joint_test("standard")
    emp_blk, exact_blk, al_blk = _autoregressive_joint_test("block")
    assert (emp_std - exact_std).abs().max().item() < 0.012, (emp_std, exact_std)
    assert (emp_blk - exact_blk).abs().max().item() < 0.012, (emp_blk, exact_blk)
    # Block verification guarantees expected acceptance length >= standard rejection.
    assert al_blk >= al_std - 0.02, (al_blk, al_std)


@pytest.mark.parametrize("rejection_method", ["standard", "block"])
def test_identical_draft_and_target_distributions_accept_every_draft(rejection_method):
    g = torch.Generator().manual_seed(17)
    batch, k, v = 64, 4, 48
    logits = torch.randn(batch, k + 1, v, generator=g)
    probs, _ = vocab_sharded_softmax(logits[:, :k, :].reshape(-1, v))
    q_probs = probs.view(batch, k, v)
    drafts = torch.multinomial(probs, 1, generator=g).view(batch, k).to(torch.int32)
    out = probabilistic_rejection_sampler(
        _meta(drafts),
        logits.reshape(-1, v),
        draft_probs=q_probs,
        rejection_method=rejection_method,
    )
    assert (out != -1).all(), "p == q must accept 100% of drafts and emit bonus"
    assert torch.equal(out[:, :k], drafts)


def test_k1_block_verification_equals_k1_standard_verification():
    g = torch.Generator().manual_seed(23)
    batch, v = 128, 32
    logits = torch.randn(batch * 2, v, generator=g)
    d_logits = torch.randn(batch, 1, v, generator=g)
    q_probs = torch.softmax(d_logits, dim=-1)
    drafts = torch.randint(0, v, (batch, 1), generator=g, dtype=torch.int32)
    u_acc = torch.rand((batch, 1), generator=g).clamp_min(1e-6)
    u_res = torch.rand(batch, generator=g)
    u_bon = torch.rand(batch, generator=g)

    out_std = probabilistic_rejection_sampler(
        _meta(drafts),
        logits,
        draft_probs=q_probs,
        rejection_method="standard",
        accept_coins=u_acc,
        resample_coins=u_res,
        bonus_coins=u_bon,
    )
    out_blk = probabilistic_rejection_sampler(
        _meta(drafts),
        logits,
        draft_probs=q_probs,
        rejection_method="block",
        accept_coins=u_acc,
        resample_coins=u_res,
        bonus_coins=u_bon,
    )
    assert torch.equal(out_std, out_blk)


# -- 3. DSpark drafter probabilistic ring & compile-cache fingerprint ----------


class _OneRank:
    world_size, rank_in_group, device_group = 1, 0, None
    rank_in_group_tensor = torch.tensor([0], dtype=torch.int32)

    def all_reduce(self, x):
        return x


def test_dspark_drafter_populates_probabilistic_ring_and_leaves_greedy_none(
    tmp_path, monkeypatch
):
    for mod in (qwen3_model, dflash_model, dspark_model):
        monkeypatch.setattr(mod, "get_tp_group", lambda: _OneRank())

    v, h, inter, layers, nh, nkv, hd, naux, r, k = 32, 32, 48, 1, 2, 1, 16, 2, 4, 3
    g = torch.Generator().manual_seed(5)

    def w(*shape):
        return (torch.randn(*shape, generator=g) * (shape[-1] ** -0.5)).contiguous()

    ckpt = {
        "fc.weight": w(h, naux * h),
        "hidden_norm.weight": torch.ones(h),
        "norm.weight": torch.ones(h),
        "markov_head.markov_w1.weight": w(v, r),
        "markov_head.markov_w2.weight": w(v, r),
        "layers.0.self_attn.q_proj.weight": w(nh * hd, h),
        "layers.0.self_attn.k_proj.weight": w(nkv * hd, h),
        "layers.0.self_attn.v_proj.weight": w(nkv * hd, h),
        "layers.0.self_attn.o_proj.weight": w(h, nh * hd),
        "layers.0.self_attn.q_norm.weight": torch.ones(hd),
        "layers.0.self_attn.k_norm.weight": torch.ones(hd),
        "layers.0.mlp.gate_proj.weight": w(inter, h),
        "layers.0.mlp.up_proj.weight": w(inter, h),
        "layers.0.mlp.down_proj.weight": w(h, inter),
        "layers.0.input_layernorm.weight": torch.ones(h),
        "layers.0.post_attention_layernorm.weight": torch.ones(h),
    }
    save_file(ckpt, str(tmp_path / "model.safetensors"))
    lm_head = neuron_nn.ColumnParallelLinear(h, v, bias=False, dtype=torch.float32)
    with torch.no_grad():
        lm_head.weight.copy_(w(v, h))
    target = types.SimpleNamespace(
        model=types.SimpleNamespace(
            embed_tokens=types.SimpleNamespace(weight=torch.nn.Parameter(w(v, h)))
        ),
        lm_head=lm_head,
    )

    def build(method: str, scale=None):
        hf = {
            "architectures": ["DSparkDraftModel"],
            "vocab_size": v,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "torch_dtype": torch.float32,
            "block_size": k,
            "sliding_window": 32,
            "dflash_config": {
                "mask_token_id": 2,
                "target_layer_ids": [0, 1],
                "markov_rank": r,
            },
            "dspark_window": 32,
            "dspark_ring_slots": 4,
            "dspark_draft_sample_method": method,
            "dspark_draft_temperature_scale": scale,
        }
        m = DSparkQwen3ForCausalLM.from_configs(hf, start_layer_idx=0)
        res = SafetensorsCheckpoint(str(tmp_path)).load_sharded(
            0, 1, m, m.checkpoint_mappings(), torch.device("cpu"), strict=False
        )
        m.assign_checkpoint(res, torch.device("cpu"))
        m.alias_target_head(target)
        m.num_speculative_tokens = k
        m.model.allocate_ring(torch.device("cpu"))
        m.allocate_draft_probs_ring(torch.device("cpu"))
        return m

    greedy_m = build("greedy")
    assert greedy_m.draft_probs_ring is None

    prob_m = build("probabilistic", scale=0.8)
    assert prob_m.draft_probs_ring is not None
    assert prob_m.draft_probs_ring.shape == (5, k, v)

    torch.manual_seed(101)
    out, drafts = prob_m(
        target_positions=torch.tensor([0, 1, 2, 0, 1]),
        target_hidden_states=torch.randn(5, naux * h, generator=g),
        last_token_indices=torch.tensor([2, 4]),
        attn_metadata={},
        raw_sampled_token_ids=torch.tensor([[5], [7]], dtype=torch.int32),
        prev_sampled_token_ids=torch.zeros((2, k + 1), dtype=torch.int32),
        prev_num_draft_tokens=torch.zeros(2, dtype=torch.int32),
        req_indices_per_token=torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32),
        cur_num_draft_tokens=torch.full((2,), k, dtype=torch.int32),
        ring_slots=torch.tensor([1, 3], dtype=torch.int32),
        draft_temperatures=torch.tensor([1.0, 0.0], dtype=torch.float32),
    )
    assert out.shape == (2, k + 1) and drafts.shape == (2, k)
    slot1_probs = prob_m.draft_probs_ring[1]
    slot3_probs = prob_m.draft_probs_ring[3]
    assert torch.allclose(slot1_probs.sum(dim=-1), torch.ones(k), atol=1e-5)
    # Slot 3 ran with temperature 0.0 -> exact one-hot vectors at the drafted tokens.
    assert torch.allclose(slot3_probs.sum(dim=-1), torch.ones(k), atol=1e-6)
    assert torch.equal(slot3_probs.argmax(dim=-1).to(torch.int32), drafts[1])


def test_compile_cache_fingerprint_keys_spec_sampling_modes(monkeypatch):
    for attr, value in (
        ("_collect_buckets", {}),
        ("_kv_cache_sizing", {}),
        ("_prefix_match_unit", None),
        ("_platform_target", "trn2"),
        ("_compiler_options", {}),
        ("_versions", {}),
        ("_neff_cache_dir", ""),
        ("_model_graph_switches", {}),
    ):
        monkeypatch.setattr(IC, attr, lambda *a, _v=value, **k: dict(_v) if isinstance(_v, dict) else _v)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_K_TABLE", raising=False)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_ROWS", raising=False)

    def fp(**spec_kw):
        spec = types.SimpleNamespace(method="dspark", num_speculative_tokens=3, **spec_kw)
        cfg = types.SimpleNamespace(compute_hash=lambda: "base_h", speculative_config=spec)
        inputs = IC.build_fingerprint_inputs(cfg, None)
        return inputs, IC.compute_fingerprint(inputs)

    base_in, base_fp = fp()
    assert "model_switches" not in base_in

    _, prob_std_fp = fp(draft_sample_method="probabilistic", rejection_sample_method="standard")
    _, prob_blk_fp = fp(draft_sample_method="probabilistic", rejection_sample_method="block")
    _, prob_scaled_fp = fp(
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
        draft_temperature_scale=0.7,
    )
    _, syn_a_fp = fp(
        rejection_sample_method="synthetic",
        synthetic_acceptance_rates=[1.0, 1.0, 0.06],
    )
    _, syn_b_fp = fp(
        rejection_sample_method="synthetic",
        synthetic_acceptance_rates=[1.0, 0.5, 0.0],
    )

    seen = {base_fp, prob_std_fp, prob_blk_fp, prob_scaled_fp, syn_a_fp, syn_b_fp}
    assert len(seen) == 6


def test_resolve_spec_sampling_mode_reads_ambient_config(monkeypatch):
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    assert resolve_spec_sampling_mode() == ("greedy", "standard", None)

    cfg = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(
            draft_sample_method="probabilistic",
            rejection_sample_method="block",
            draft_temperature_scale=0.85,
        )
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)
    assert resolve_spec_sampling_mode() == ("probabilistic", "block", 0.85)

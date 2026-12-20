# SPDX-License-Identifier: Apache-2.0
"""CPU test: a speculative verify block on a DCP-sharded global layer equals token-by-token decode.

A verify step feeds S tokens per request. On the global layers Ergo runs them as
B * S one-token rows (``ErgoAttention.forward_decode``): the block's K/V are
written first, then every row reads its own prior tokens. Here two DCP ranks run
in two threads of one process, with in-process collectives, through the torch
fallback of ``attention_decode``. The reference feeds the same tokens one decode
step at a time.
"""

import threading
import types

import ergo_neuron.attention as attention_mod
import ergo_neuron.model as ergo_model
import numpy as np
import pytest
import torch
from ergo_neuron.model import ErgoAttention

from vllm_neuron.vllm.worker.neuron_slot_mapping import compute_slot_mapping_cpu

W = 2  # DCP ranks (= TP ranks here: one Q head each, one KV head shared)
H, D, BLOCK = 256, 128, 32
TABLE = 4  # blocks per request: 4 x 32 = 128 local slots, a multiple of P_MAX
NUM_BLOCKS = 24


class _Comm:
    """Collectives across W threads: every rank posts its tensor, then all read."""

    def __init__(self, world):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.buf = [None] * world

    def exchange(self, rank, x):
        # A copy: the caller may reduce in place into the tensor it posted (the FP32 reduction posts a float32
        # tensor, and Tensor.float() of a float32 tensor is the same storage), and a slower rank still reads
        # the posted tensors after the barrier.
        self.buf[rank] = x.detach().clone()
        self.barrier.wait()
        out = list(self.buf)
        self.barrier.wait()
        return out


class _Group:
    def __init__(self, comm, rank):
        self.comm, self.rank_in_group = comm, rank
        self.world_size = comm.world
        self.rank_in_group_tensor = torch.tensor([rank], dtype=torch.int32)
        self.ranks = tuple(range(comm.world))

    def all_gather(self, x, dim=0):
        return torch.cat(self.comm.exchange(self.rank_in_group, x), dim=dim)

    def reduce_scatter(self, x, dim=0):
        total = torch.stack(self.comm.exchange(self.rank_in_group, x.float())).sum(0)
        return (
            total.chunk(self.world_size, dim=dim)[self.rank_in_group]
            .to(x.dtype)
            .contiguous()
        )

    def all_reduce(self, x):
        total = torch.stack(self.comm.exchange(self.rank_in_group, x.float())).sum(0)
        x.copy_(total.to(x.dtype))
        return x


_local = threading.local()


@pytest.fixture
def per_thread_groups(monkeypatch):
    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(ergo_model, "get_tp_group", lambda: _local.group)
    monkeypatch.setattr(attention_mod, "get_tp_group", lambda: _local.group)
    monkeypatch.setattr(ps, "get_dcp_group", lambda: _local.group)


def _config(world, window):
    return types.SimpleNamespace(
        head_dim=D,
        hidden_size=H,
        torch_dtype=torch.bfloat16,
        rms_norm_eps=1e-6,
        num_attention_heads=world,
        num_key_value_heads=1,
        sliding_window=window or 512,
        is_sliding=lambda i: window is not None,
        rope_theta=1_000_000.0,
    )


def _weights(seed, world):
    g = torch.Generator().manual_seed(seed)
    wq = torch.randn(world, H, D, generator=g) / H**0.5  # one Q head per rank
    wk = torch.randn(H, D, generator=g) / H**0.5
    wv = torch.randn(H, D, generator=g) / H**0.5
    wo = torch.randn(world, D, H, generator=g) / D**0.5
    qn = 1 + 0.1 * torch.randn(D, generator=g)
    kn = 1 + 0.1 * torch.randn(D, generator=g)
    return wq, wk, wv, wo, qn, kn


def _slots(positions, req, table, rank, world):
    out = np.zeros(len(positions), dtype=np.int64)
    compute_slot_mapping_cpu(
        table.numpy(),
        out,
        np.asarray(positions, dtype=np.int64),
        np.asarray(req, dtype=np.int64),
        BLOCK,
        cp_world_size=world,
        cp_rank=rank,
        cp_kv_cache_interleave_size=BLOCK,
    )
    return torch.from_numpy(out)


def _metadata(attn, slots, table):
    return {
        attn.layer_name: {
            "slot_mapping": slots,
            "block_size": BLOCK,
            "block_table_tensor": table,
        }
    }


def _rank(rank, comm, case, results):
    _local.group = _Group(comm, rank)
    priors, S, table, prior_kv, block_x, seed, world, window = case
    wq, wk, wv, wo, qn, kn = _weights(seed, world)
    B = len(priors)
    rope = ergo_model.ErgoRotaryEmbedding(_config(world, window))
    rope.materialize()

    def fresh():
        attn = ErgoAttention(_config(world, window), layer_idx=3)
        # Sliding layers are never DCP-sharded; global ones shard over the whole group.
        assert (
            attn.dcp_size == (1 if window else world) and attn.num_heads_per_rank == 1
        )
        attn.qkv_proj_weight = torch.nn.Parameter(
            torch.cat([wq[rank], wk, wv], 1).to(torch.bfloat16)
        )
        attn.o_proj_weight = torch.nn.Parameter(wo[rank].to(torch.bfloat16))
        attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
        attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
        attn.k_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=torch.bfloat16)
        attn.v_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=torch.bfloat16)
        for b, n in enumerate(
            priors
        ):  # prior tokens, DCP-sharded like the runner writes them
            k, v = prior_kv[b]
            attn._write_kv(
                k, v, _slots(range(n), [b] * n, table, rank, attn.dcp_size), BLOCK
            )
        return attn

    def run(attn, x, pos, req):
        cos, sin = rope(
            torch.tensor(pos), torch.bfloat16
        )  # global layers replace it by identity
        md = _metadata(attn, _slots(pos, req, table, rank, attn.dcp_size), table)
        return attn.forward_decode(
            x, torch.tensor(pos, dtype=torch.int32), (cos, sin), md
        )

    # Reference: S plain decode steps of one token per request.
    ref = fresh()
    ref_out = []
    for j in range(S):
        pos = [n + j for n in priors]
        ref_out.append(run(ref, block_x[:, j].contiguous(), pos, list(range(B))))
    ref_out = torch.stack(ref_out, 1).reshape(B * S, H)

    # Verify: one step of B x S tokens in (request, offset) order.
    rows = fresh()
    pos = [n + j for n in priors for j in range(S)]
    req = [b for b in range(B) for _ in range(S)]
    rows_out = run(rows, block_x.reshape(B * S, H), pos, req)
    results[rank] = (ref_out, rows_out, ref, rows)


def _case(priors, S, seed=0, world=W, window=None):
    g = torch.Generator().manual_seed(seed + 100)
    table = torch.zeros(len(priors), TABLE, dtype=torch.int32)
    for b in range(len(priors)):
        table[b] = torch.arange(
            1 + b * TABLE, 1 + (b + 1) * TABLE
        )  # block 0 stays the null block
    prior_kv = [
        (
            (torch.randn(n, D, generator=g)).to(torch.bfloat16),
            torch.randn(n, D, generator=g).to(torch.bfloat16),
        )
        for n in priors
    ]
    block_x = torch.randn(len(priors), S, H, generator=g).to(torch.bfloat16)
    return priors, S, table, prior_kv, block_x, seed, world, window


def _run_ranks(case):
    world = case[6]
    comm, results = _Comm(world), [None] * world
    errors = []

    def target(r):
        try:
            _rank(r, comm, case, results)
        except BaseException as e:  # surface thread failures in the test
            errors.append(e)
            comm.barrier.abort()

    threads = [threading.Thread(target=target, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


@pytest.mark.parametrize(
    "priors,S",
    [
        (
            [30, 61, 100],
            9,
        ),  # blocks cross a rank boundary (32) and a virtual-block boundary (64)
        ([0, 5], 9),  # a rank that holds no prior token yet
        ([64], 2),
        ([45, 77, 3, 90], 8),
    ],
)
def test_verify_rows_equal_token_by_token_decode(per_thread_groups, priors, S):
    results = _run_ranks(_case(priors, S))
    for rank, (ref_out, rows_out, ref, rows) in enumerate(results):
        assert torch.isfinite(rows_out.float()).all()
        torch.testing.assert_close(
            rows_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2
        )
        # Same cache contents: each block token landed once, on its owner rank.
        assert torch.equal(rows.k_cache[1:], ref.k_cache[1:]), (
            f"K cache differs on rank {rank}"
        )
        assert torch.equal(rows.v_cache[1:], ref.v_cache[1:]), (
            f"V cache differs on rank {rank}"
        )


@pytest.mark.parametrize(
    "priors,S", [([30, 61, 100], 9), ([0, 70], 9), ([45, 77, 3, 90], 8)]
)
def test_sliding_layer_verify_block_equals_token_by_token_decode(
    per_thread_groups, priors, S
):
    """The sliding-window layers are not DCP-sharded and take the block as S tokens in one row."""
    ((ref_out, block_out, ref, block),) = _run_ranks(
        _case(priors, S, world=1, window=48)
    )
    assert torch.isfinite(block_out.float()).all()
    torch.testing.assert_close(block_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(block.k_cache[1:], ref.k_cache[1:])
    assert torch.equal(block.v_cache[1:], ref.v_cache[1:])


@pytest.mark.parametrize("limit", [4, 6])
def test_verify_rows_in_kernel_sized_chunks_equal_token_by_token_decode(per_thread_groups, monkeypatch, limit):
    """On device one DCP kernel call takes the row counts of dcp_row_chunks (at most 64 for Ergo); a verify step with
    more rows runs in chunks. Here the limit is 4 or 6 rows, so 4 requests x 8 tokens run as 8 or 6 calls (the last
    one shorter), and the result must still equal token-by-token decode."""
    monkeypatch.setattr(
        attention_mod, "dcp_row_chunks",
        lambda rows, q_heads, s_prior, s_active=1: [limit] * (rows // limit) + ([rows % limit] if rows % limit else []),
    )
    calls = []
    real = ergo_model.NF.attention_decode

    def spy(*a, **kw):
        calls.append(kw["X"].shape[0])
        assert kw["attention_mask"] is None or kw["attention_mask"].shape[1] == kw["X"].shape[0]
        assert kw["active_blocks_table"].shape[0] == kw["X"].shape[0] == kw["cos"].shape[1]
        return real(*a, **kw)

    monkeypatch.setattr(ergo_model.NF, "attention_decode", spy)
    results = _run_ranks(_case([45, 77, 3, 90], 8))
    assert max(calls) <= limit
    chunks = [min(limit, 32 - i) for i in range(0, 32, limit)]
    assert calls.count(chunks[-1]) >= W  # the short last chunk ran on every rank
    for ref_out, rows_out, ref, rows in results:
        torch.testing.assert_close(rows_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(rows.k_cache[1:], ref.k_cache[1:])


def test_rows_read_earlier_block_tokens(per_thread_groups):
    """Changing token 0 of a block changes the output of its later rows: they attend to it."""
    priors, S = [40], 4
    case = _case(priors, S, seed=3)
    base = _run_ranks(case)[0][1]
    x = case[4].clone()
    x[0, 0] = -x[0, 0]
    changed = _run_ranks(case[:4] + (x,) + case[5:])[0][1]
    for j in range(1, S):
        assert not torch.allclose(base[j].float(), changed[j].float(), atol=1e-3)


@pytest.mark.parametrize(
    "method,arch,allowed",
    [
        ("dspark", "ErgoForCausalLM", True),
        ("dflash", "ErgoForCausalLM", False),  # DFlash's verify path is not row-based
        ("eagle3", "ErgoForCausalLM", False),
        (
            "dspark",
            "LlamaForCausalLM",
            False,
        ),  # its DCP decode takes one token per request
    ],
)
def test_platform_allows_dcp_speculation_only_for_row_verify(method, arch, allowed):
    from vllm_neuron.vllm.platform import NeuronPlatform

    cfg = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(method=method),
        model_config=types.SimpleNamespace(architectures=[arch]),
    )
    assert NeuronPlatform._dcp_spec_allowed(cfg) is allowed


def _dcp_server_config(method, async_scheduling, dcp=8):
    ns = types.SimpleNamespace
    return ns(
        speculative_config=ns(method=method) if method else None,
        model_config=ns(
            architectures=["ErgoForCausalLM"],
            get_total_num_kv_heads=lambda: 8,
            hf_config=ns(num_attention_heads=64),
        ),
        parallel_config=ns(
            decode_context_parallel_size=dcp,
            tensor_parallel_size=64,
            cp_kv_cache_interleave_size=32,
        ),
        cache_config=ns(block_size=32),
        scheduler_config=ns(
            long_prefill_token_threshold=0, async_scheduling=async_scheduling
        ),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize(
    "method,dcp,before,after",
    [
        ("dspark", 8, True, True),  # async draft correction now handles DCP for DSpark row-verify models
        ("dspark", 8, False, False),
        (None, 8, True, True),  # plain DCP decode keeps async scheduling
        ("dspark", 1, True, True),  # no DCP: the check does not run
    ],
)
def test_platform_turns_async_off_for_dspark_with_dcp(method, dcp, before, after):
    from vllm_neuron.vllm.platform import NeuronPlatform

    cfg = _dcp_server_config(method, before, dcp=dcp)
    NeuronPlatform._validate_dcp_config(cfg)
    assert cfg.scheduler_config.async_scheduling is after

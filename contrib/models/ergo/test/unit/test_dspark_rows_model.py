# SPDX-License-Identifier: Apache-2.0
"""CPU test: a verify step of rows of unequal length per request equals token-by-token decode.

With ``VLLM_NEURON_DSPARK_ROWS`` a verify step is a flat run of rows, request after request, each request with its own
number of tokens (its last token and its drafts), one row for each padding request slot and padding rows after them.
The attention metadata names the request slot of every row (``verify_row_req``); the layer reads each row as a
one-token row of its request. Here the global layers run on two DCP ranks (threads of one process) and the
sliding-window layer on one rank, through the torch fallback of ``attention_decode``, as in
``test_dspark_verify_rows.py``. The reference feeds the same tokens one decode step at a time.
"""

import threading

import ergo_neuron.model as ergo_model
import pytest
import torch
from ergo_neuron.model import ErgoAttention
from test_dspark_verify_rows import (  # noqa: F401  (the harness of the equal-length test)
    BLOCK,
    D,
    H,
    NUM_BLOCKS,
    TABLE,
    _Comm,
    _Group,
    _config,
    _local,
    _metadata,
    _slots,
    _weights,
    per_thread_groups,
)


def _case(priors, sizes, seed=0, world=2, window=None, pad_tail=3, order=None):
    """priors[i] cached tokens and sizes[i] new tokens for request i; one more (empty) request slot pads the batch."""
    g = torch.Generator().manual_seed(seed + 100)
    B = len(priors)
    table = torch.zeros(B + 1, TABLE, dtype=torch.int32)  # the last slot is the padding request: null blocks
    for b in range(B):
        table[b] = torch.arange(1 + b * TABLE, 1 + (b + 1) * TABLE)
    prior_kv = [
        (torch.randn(n, D, generator=g).to(torch.bfloat16), torch.randn(n, D, generator=g).to(torch.bfloat16))
        for n in priors
    ]
    xs = [torch.randn(s, H, generator=g).to(torch.bfloat16) for s in sizes]
    return dict(
        priors=priors, sizes=sizes, table=table, prior_kv=prior_kv, xs=xs, seed=seed, world=world, window=window,
        pad_tail=pad_tail,
    )


def _rank(rank, comm, case, results):
    _local.group = _Group(comm, rank)
    priors, sizes, table, prior_kv, xs = case["priors"], case["sizes"], case["table"], case["prior_kv"], case["xs"]
    world, window = case["world"], case["window"]
    wq, wk, wv, wo, qn, kn = _weights(case["seed"], world)
    B = len(priors)
    rope = ergo_model.ErgoRotaryEmbedding(_config(world, window))
    rope.materialize()

    def fresh():
        attn = ErgoAttention(_config(world, window), layer_idx=3)
        assert attn.dcp_size == (1 if window else world) and attn.num_heads_per_rank == 1
        attn.qkv_proj_weight = torch.nn.Parameter(torch.cat([wq[rank], wk, wv], 1).to(torch.bfloat16))
        attn.o_proj_weight = torch.nn.Parameter(wo[rank].to(torch.bfloat16))
        attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
        attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
        attn.k_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=torch.bfloat16)
        attn.v_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=torch.bfloat16)
        for b, n in enumerate(priors):
            k, v = prior_kv[b]
            attn._write_kv(k, v, _slots(range(n), [b] * n, table, rank, attn.dcp_size), BLOCK)
        return attn

    def run_rows(attn, x, pos, slots, row_req):
        cos, sin = rope(torch.tensor(pos), torch.bfloat16)  # global layers replace it by identity
        md = _metadata(attn, slots, table)
        md[attn.layer_name]["verify_row_req"] = row_req
        return attn.forward_decode(x, torch.tensor(pos, dtype=torch.int32), (cos, sin), md)

    # Reference: token-by-token decode; at step j the requests that still have a token j decode one row each.
    ref = fresh()
    ref_rows = [[None] * s for s in sizes]
    for j in range(max(sizes)):
        live = [b for b in range(B) if j < sizes[b]]
        pos = [priors[b] + j for b in live]
        cos, sin = rope(torch.tensor(pos), torch.bfloat16)
        sub_table = table[live]
        slots = _slots(pos, list(range(len(live))), sub_table, rank, ref.dcp_size)
        md = _metadata(ref, slots, sub_table)
        out = ref.forward_decode(
            torch.stack([xs[b][j] for b in live]), torch.tensor(pos, dtype=torch.int32), (cos, sin), md
        )
        for i, b in enumerate(live):
            ref_rows[b][j] = out[i]

    # Rows: one flat step, request after request, then one row for the padding slot, then padding rows.
    rows = fresh()
    pos, req, flat = [], [], []
    for b in range(B):
        for j in range(sizes[b]):
            pos.append(priors[b] + j)
            req.append(b)
            flat.append(xs[b][j])
    live_rows = len(pos)
    tail = 1 + case["pad_tail"]  # the padding slot's row and the padding rows
    pos += [0] * tail
    req += [B] * tail
    flat += [torch.zeros(H, dtype=torch.bfloat16)] * tail
    slots = _slots(pos[:live_rows], req[:live_rows], table, rank, rows.dcp_size)
    slots = torch.cat([slots, torch.zeros(tail, dtype=torch.int64)])  # padding rows write to the null block
    out = run_rows(rows, torch.stack(flat), pos, slots, torch.tensor(req, dtype=torch.int64))
    results[rank] = (ref_rows, out[:live_rows], ref, rows, sizes)


def _run(case):
    world = case["world"]
    comm, results, errors = _Comm(world), [None] * world, []

    def target(r):
        try:
            _rank(r, comm, case, results)
        except BaseException as e:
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


def _flat_ref(ref_rows):
    return torch.stack([r for per in ref_rows for r in per])


@pytest.mark.parametrize(
    "priors,sizes",
    [
        ([30, 61, 100], [3, 1, 8]),  # blocks cross a rank boundary (32) and a virtual-block boundary (64)
        ([0, 5], [1, 8]),  # a rank that holds no prior token yet
        ([64, 40, 9, 77], [1, 1, 1, 1]),  # plain decode rows in a row step
        ([45, 77, 3, 90], [8, 2, 5, 1]),
    ],
)
def test_ragged_rows_on_global_layers_equal_token_by_token_decode(per_thread_groups, priors, sizes):
    for rank, (ref_rows, out, ref, rows, _) in enumerate(_run(_case(priors, sizes))):
        assert torch.isfinite(out.float()).all()
        torch.testing.assert_close(out.float(), _flat_ref(ref_rows).float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(rows.k_cache[1:], ref.k_cache[1:]), f"K cache differs on rank {rank}"
        assert torch.equal(rows.v_cache[1:], ref.v_cache[1:]), f"V cache differs on rank {rank}"


@pytest.mark.parametrize("priors,sizes", [([30, 61, 100], [3, 1, 8]), ([0, 70], [8, 2]), ([45, 77, 3, 90], [1, 5, 8, 2])])
def test_ragged_rows_on_sliding_layers_equal_token_by_token_decode(per_thread_groups, priors, sizes):
    ((ref_rows, out, ref, rows, _),) = _run(_case(priors, sizes, world=1, window=48))
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), _flat_ref(ref_rows).float(), atol=2e-2, rtol=2e-2)
    # The K the rows wrote (norm, then rotation) is the K the decode kernel wrote; V is exact.
    torch.testing.assert_close(rows.k_cache[1:].float(), ref.k_cache[1:].float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(rows.v_cache[1:], ref.v_cache[1:])


def test_a_row_reads_the_earlier_rows_of_its_own_request_only(per_thread_groups):
    """Changing the first token of request 0 changes its later rows and leaves request 1 alone."""
    case = _case([40, 50], [4, 3], seed=3)
    base = _run(case)[0][1]  # the rows of rank 0: request 0 holds rows 0..3, request 1 rows 4..6
    x0 = case["xs"][0].clone()
    x0[0] = -x0[0]
    changed = _run({**case, "xs": [x0, case["xs"][1]]})[0][1]
    for j in range(1, 4):
        assert not torch.allclose(base[j].float(), changed[j].float(), atol=1e-3)
    torch.testing.assert_close(base[4:].float(), changed[4:].float())


def test_pad_rows_write_nothing(per_thread_groups):
    """The padding rows (position 0, null slot) leave the cache as the live rows left it."""
    one = _run(_case([30, 61], [2, 3], pad_tail=0))
    many = _run(_case([30, 61], [2, 3], pad_tail=9))
    for (_, _, _, rows_a, _), (_, _, _, rows_b, _) in zip(one, many):
        assert torch.equal(rows_a.k_cache[1:], rows_b.k_cache[1:])
        assert torch.equal(rows_a.v_cache[1:], rows_b.v_cache[1:])

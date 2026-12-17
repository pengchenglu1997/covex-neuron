# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_ERGO_DECODE_FLAT, CPU, random weights: plain decode with one graph for every context length.

Off (the default) the global layers build a full prior mask for the context bucket and hand it to the kernel. On, each
row's filled-slot count and owner gate go to the kernel (mask built on the chip) together with a loop bound, and the
runner drops the context buckets, so a decode graph exists per batch size only.

Here: two DCP ranks in two threads of one process (the harness of test_dspark_verify_rows.py), the torch fallback of
``attention_decode``. It shows that the model code around the kernel is right (the owner gate, the filled counts, the
bound, the chunking, the runner switch). The kernel itself, with its loop bound, is checked in test_nki_sim_decode_flat.py.
"""

import types

import ergo_neuron.attention as attention_mod
import ergo_neuron.config as C
import ergo_neuron.model as ergo_model
import pytest
import torch
from ergo_neuron.model import ErgoAttention
from test_dspark_verify_rows import (  # noqa: F401  (fixture and harness of the rows test)
    BLOCK,
    D,
    H,
    NUM_BLOCKS,
    TABLE,
    W,
    _case,
    _Comm,
    _config,
    _Group,
    _local,
    _metadata,
    _run_ranks,
    _slots,
    _weights,
    per_thread_groups,
)


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    monkeypatch.delenv(C.DECODE_FLAT_ENV, raising=False)


def _decode_rank(rank, comm, case, results, wide_table=None):
    """One plain decode step (one token per request) on one rank; returns the output and the kernel call kwargs."""
    _local.group = _Group(comm, rank)
    priors, _S, table, prior_kv, block_x, seed, world, window = case
    wq, wk, wv, wo, qn, kn = _weights(seed, world)
    B = len(priors)
    rope = ergo_model.ErgoRotaryEmbedding(_config(world, window))
    rope.materialize()
    attn = ErgoAttention(_config(world, window), layer_idx=3)
    attn.qkv_proj_weight = torch.nn.Parameter(torch.cat([wq[rank], wk, wv], 1).to(torch.bfloat16))
    attn.o_proj_weight = torch.nn.Parameter(wo[rank].to(torch.bfloat16))
    attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
    attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
    attn.k_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=torch.bfloat16)
    for b, n in enumerate(priors):
        if n:
            k, v = prior_kv[b]
            attn._write_kv(k, v, _slots(range(n), [b] * n, table, rank, attn.dcp_size), BLOCK)
    run_table = table if wide_table is None else wide_table
    pos = list(priors)
    cos, sin = rope(torch.tensor(pos), torch.bfloat16)
    md = _metadata(attn, _slots(pos, list(range(B)), table, rank, attn.dcp_size), run_table)
    _local.calls = []  # the spy (installed once by _run) records into the calling rank's list
    out = attn.forward_decode(block_x[:, 0].contiguous(), torch.tensor(pos, dtype=torch.int32), (cos, sin), md)
    results[rank] = (out, _local.calls, attn)


def _run(case, wide_table=None):
    import threading

    comm, results, errors = _Comm(W), [None] * W, []
    real = ergo_model.NF.attention_decode

    def spy(*a, **kw):
        _local.calls.append({k: kw.get(k) for k in ("attention_mask", "pos_ids", "max_context_len",
                                                     "dcp_active_owner", "fp8_fused_mask_allowed")})
        return real(*a, **kw)

    ergo_model.NF.attention_decode = spy

    def target(r):
        try:
            _decode_rank(r, comm, case, results, wide_table)
        except BaseException as e:  # noqa: BLE001 - surface thread failures
            errors.append(e)
            comm.barrier.abort()

    threads = [threading.Thread(target=target, args=(r,)) for r in range(W)]
    try:
        [t.start() for t in threads]
        [t.join() for t in threads]
    finally:
        ergo_model.NF.attention_decode = real
    if errors:
        raise errors[0]
    return results


PRIORS = [
    [30, 61, 100],  # rows of different lengths; blocks cross a rank boundary (32) and a virtual-block boundary (64)
    [0, 5],  # a prior of 0, and a rank that holds nothing yet
    [64],  # the prior ends on the stride (2 ranks x 32)
    [127, 128, 129],  # just below, at and above 128 tokens: the table holds 256 (a bucket edge of this small table)
    [45, 77, 3, 90],
]


@pytest.mark.parametrize("priors", PRIORS)
def test_flat_output_equals_old_output(per_thread_groups, monkeypatch, priors):
    case = _case(priors, 1)
    old = _run(case)
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    flat = _run(case)
    for rank in range(W):
        assert torch.isfinite(flat[rank][0].float()).all()
        torch.testing.assert_close(flat[rank][0].float(), old[rank][0].float(), atol=2e-2, rtol=2e-2)
        # The token is written to the same slots. Block 0 is the null block: every row a rank does not own goes to its
        # first slot, several rows at once, so which one stays there changes from run to run. Nothing reads it.
        assert torch.equal(flat[rank][2].k_cache[1:], old[rank][2].k_cache[1:])
        assert torch.equal(flat[rank][2].v_cache[1:], old[rank][2].v_cache[1:])


def test_off_by_default_keeps_the_old_call(per_thread_groups):
    (call,) = _run(_case([30, 61], 1))[0][1]
    assert call["pos_ids"] is None and call["attention_mask"] is not None
    assert call["max_context_len"] is None and call["dcp_active_owner"] is None
    assert not call["fp8_fused_mask_allowed"]


def test_on_hands_the_kernel_counts_and_owner_not_a_mask(per_thread_groups, monkeypatch):
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    priors = [30, 61, 100]
    results = _run(_case(priors, 1))
    for rank in range(W):
        (call,) = results[rank][1]
        assert call["attention_mask"] is None
        # filled slots and owner of each row, by hand: blocks of 32 dealt over 2 ranks (stride 64)
        want_lf = [(n // 64) * 32 + min(max(n % 64 - rank * 32, 0), 32) for n in priors]
        want_owner = [float((n % 64) // 32 == rank) for n in priors]
        assert call["pos_ids"].view(-1).tolist() == want_lf
        assert call["dcp_active_owner"].view(-1).tolist() == want_owner
        assert call["fp8_fused_mask_allowed"] is True
        assert call["max_context_len"] is None  # a table of 128 slots is one flash tile: nothing to bound


def test_loop_bound_is_the_same_on_both_ranks_and_covers_every_row(per_thread_groups, monkeypatch):
    """With a table wider than one round of flash tiles (32,768 slots) the model passes the loop bound. It must be equal on the
    ranks and at least every row's filled slots on every rank. Padding columns of the table point to the null block."""
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    priors = [30, 61, 100]
    case = _case(priors, 1)
    wide = torch.zeros(len(priors), 1024, dtype=torch.int32)
    wide[:, :TABLE] = case[2]
    results = _run(case, wide_table=wide)
    bounds = [r[1][0]["max_context_len"] for r in results]
    assert all(b is not None and b.dtype == torch.int32 and b.shape == (1,) for b in bounds)
    assert bounds[0].item() == bounds[1].item() == 64  # ceil(100 / 64) blocks x 32 slots
    for rank in range(W):
        assert bounds[rank].item() >= results[rank][1][0]["pos_ids"].max().item()
    # the answer does not depend on how many null columns the table has
    narrow = _run(case)
    for rank in range(W):
        torch.testing.assert_close(results[rank][0].float(), narrow[rank][0].float(), atol=2e-2, rtol=2e-2)


def test_large_batch_with_the_bound_runs_in_calls_of_few_rows(per_thread_groups, monkeypatch):
    """A call with too many query rows gives NaN with the loop bound (kernel finding, see the constant in attention.py), so the
    model splits the batch. The limits are lowered here (4 rows x 2 heads gathered at 2 ranks = 8 query rows, limit 6, calls of
    2 rows). The output, and the K / V the step writes, must equal the unsplit old path."""
    monkeypatch.setattr(attention_mod, "_BOUND_Q_ROWS_LIMIT", 6)
    monkeypatch.setattr(attention_mod, "_BOUND_CALL_ROWS", 2)
    priors = [30, 61, 100, 7]
    case = _case(priors, 1)
    old = _run(case)
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    wide = torch.zeros(len(priors), 1024, dtype=torch.int32)
    wide[:, :TABLE] = case[2]
    flat = _run(case, wide_table=wide)
    for rank in range(W):
        calls = flat[rank][1]
        assert len(calls) == 2 and all(c["max_context_len"] is not None for c in calls)
        torch.testing.assert_close(flat[rank][0].float(), old[rank][0].float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(flat[rank][2].k_cache, old[rank][2].k_cache)
        assert torch.equal(flat[rank][2].v_cache, old[rank][2].v_cache)
    # at the real limits the same batch is one call
    monkeypatch.setattr(attention_mod, "_BOUND_Q_ROWS_LIMIT", 128)
    monkeypatch.setattr(attention_mod, "_BOUND_CALL_ROWS", 8)
    assert len(_run(case, wide_table=wide)[0][1]) == 1


def test_table_that_is_not_a_whole_number_of_tiles_gets_no_bound(per_thread_groups, monkeypatch):
    """The kernel refuses a bound when the table is not a whole number of flash tiles; the model then runs every tile."""
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    case = _case([30, 61], 1)
    wide = torch.zeros(2, 384, dtype=torch.int32)  # 12,288 slots
    wide[:, :TABLE] = case[2]
    assert _run(case, wide_table=wide)[0][1][0]["max_context_len"] is None


def test_verify_rows_with_flat_equal_token_by_token_decode(per_thread_groups, monkeypatch):
    """A verify block run as one-token rows takes the flat call too."""
    from test_dspark_verify_rows import _case as rows_case

    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    for rank_result in _run_ranks(rows_case([30, 61, 100], 9)):
        ref_out, rows_out, ref, rows = rank_result
        torch.testing.assert_close(rows_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(rows.k_cache[1:], ref.k_cache[1:])


# -- runner and cache key -------------------------------------------------------------------


@pytest.mark.parametrize("value,on", [(None, False), ("", False), ("0", False), ("1", True), (" TRUE ", True)])
def test_switch_values(monkeypatch, value, on):
    if value is not None:
        monkeypatch.setenv(C.DECODE_FLAT_ENV, value)
    assert C.decode_flat() is on
    from vllm_neuron.utils.bucket_utils import flat_decode_requested

    assert flat_decode_requested() is on


def test_bad_value_is_refused(monkeypatch):
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "maybe")
    with pytest.raises(ValueError, match="must be 1 or 0"):
        C.decode_flat()


def test_runner_drops_the_context_buckets_only_while_on(monkeypatch):
    from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2 as R

    runner = types.SimpleNamespace(max_model_len=524288)
    assert R._resolve_decode_context_length_buckets(runner, [65536, 262144]) == [65536, 262144]
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    assert R._resolve_decode_context_length_buckets(runner, [65536, 262144]) is None


def test_worker_compiles_one_graph_per_batch_size_when_the_buckets_are_dropped():
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker as Wk

    def targets(buckets):
        cfg = types.SimpleNamespace(num_seqs_buckets=[1, 2, 4, 8, 16, 32], decode_context_length_buckets=buckets)
        worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(neuron_config=cfg, max_model_len=524288))
        return Wk._decode_compile_targets(worker)

    assert len(targets([65536, 262144])) == 18  # today: 6 batch sizes x 3 context buckets
    assert targets(None) == [(b, 524288) for b in (1, 2, 4, 8, 16, 32)]


def test_switch_is_in_the_compile_cache_key(monkeypatch):
    import vllm_neuron.vllm.inductor_cache as IC

    monkeypatch.delenv(C.DECODE_FLAT_ENV, raising=False)
    assert IC._model_graph_switches() == {}
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "0")
    assert IC._model_graph_switches() == {}
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    assert IC._model_graph_switches() == {C.DECODE_FLAT_ENV: "1"}

# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_ERGO_DECODE_EXACT, CPU: the work list, the torch contract of the kernel, the merge, and the model path.

With the switch on (it needs ``VLLM_NEURON_ERGO_DECODE_FLAT=1``) the global layers of a decode step run our own attention
over each row's own pages. Here, with random weights and two DCP ranks in two threads (the harness of
test_dspark_verify_rows.py):

* the work list the kernel loops over is rebuilt by hand and compared (items per row, the pool row of every partition);
* the torch version of the kernel's contract equals a dense numpy attention, for BF16, FP8 and packed-FP8 pools;
* the new token joins only the owner rank's partial, and the merge over a group equals one softmax over all keys;
* a decode step with the switch on gives the output and the cache bytes of the step with it off, and the library
  attention kernel is not called; a layer the kernel does not fit keeps the library call.

The kernel itself is in test_nki_sim_decode_exact.py (simulator) and test_nki_birsim_decode_exact.py (BIRSim).
"""

import threading
import types

import ergo_neuron.config as C
import ergo_neuron.decode_exact as DE
import ergo_neuron.model as ergo_model
import numpy as np
import pytest
import torch
from test_decode_flat import _run as _run_flat
from test_dspark_verify_rows import (  # noqa: F401  (fixture and harness of the rows test)
    BLOCK,
    W,
    _case,
    _Comm,
    _Group,
    per_thread_groups,
)


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    monkeypatch.delenv(C.DECODE_FLAT_ENV, raising=False)
    monkeypatch.delenv(C.DECODE_EXACT_ENV, raising=False)


# -- the work list -------------------------------------------------------------------------------


def _expected_kidx(table, filled, block, packed, n_prg, nil, ns):
    """The pool row each partition reads, from the definition (slot -> page -> row), one slot at a time."""
    lanes = 2 if packed else 1
    rpp = block // lanes
    out = np.zeros((n_prg, table.shape[0], nil, 128, ns), np.int64)
    for p in range(n_prg):
        for b in range(table.shape[0]):
            last_page = max(int(filled[b]) - 1, 0) // block
            for li in range(nil):
                gi = li * n_prg + p  # global item of the row
                for s in range(ns):
                    first_slot = gi * 512 + s * 128 * lanes
                    for q in range(128):
                        slot = first_slot + q * lanes  # first token of this partition's row
                        page = min(slot // block, last_page)  # pages past the last filled one read as it
                        pool_page = table[b, page]
                        out[p, b, li, q, s] = pool_page * rpp + (slot % block) // lanes
    return out


@pytest.mark.parametrize("block,packed", [(32, False), (16, False), (64, False), (32, True), (16, True)])
@pytest.mark.parametrize("n_prg", [1, 2])
def test_work_list_matches_the_definition(block, packed, n_prg):
    g = torch.Generator().manual_seed(3)
    t = 3000 // block + 5  # not a whole number of items: the table is padded with page 0
    table = torch.randint(1, 500, (3, t), generator=g, dtype=torch.int32)
    filled = torch.tensor([0, 511, t * block])
    kidx, trips = DE.work_list(table, filled, block, packed, n_prg)
    nil, ns = kidx.shape[2], kidx.shape[4]
    assert kidx.shape == (n_prg, 3, nil, 128, ns) and kidx.dtype == torch.int32
    want = _expected_kidx(table.numpy(), filled.numpy(), block, packed, n_prg, nil, ns)
    items = [-(-int(n) // 512) for n in filled]
    rpp = block // 2 if packed else block  # pool rows per page
    for p in range(n_prg):
        for b in range(3):
            assert int(trips[p, b]) == -(-items[b] // n_prg), (p, b)  # every core runs every round
            last_page = (max(int(filled[b]) - 1, 0)) // block
            for li in range(int(trips[p, b])):
                if li * n_prg + p < items[b]:  # a real item: the pool rows of the definition
                    np.testing.assert_array_equal(kidx[p, b, li].numpy(), want[p, b, li])
                else:  # a round past the core's last item: only the row's own last page is read
                    assert (kidx[p, b, li].numpy() // rpp == int(table[b, last_page])).all(), (p, b, li)


def test_work_list_runs_exactly_the_items_a_row_fills():
    table = torch.arange(1, 1 + 4 * 64, dtype=torch.int32).view(4, 64)  # 64 pages x 32 = 2048 slots
    for fill in (0, 1, 511, 512, 513, 1024, 1025, 2048):
        _, trips = DE.work_list(table, torch.full((4,), fill), 32, False, 2)
        assert int(trips[0, 0]) == -(-(-(-fill // 512)) // 2), fill
    # the two programs run the same rounds: 3 items -> 2 rounds each (the second core's last round is masked)
    _, trips = DE.work_list(table, torch.tensor([1025] * 4), 32, False, 2)
    assert trips[:, 0].tolist() == [2, 2]
    _, trips = DE.work_list(table, torch.tensor([512] * 4), 32, False, 2)
    assert trips[:, 0].tolist() == [1, 1]


# -- the torch contract of the kernel -------------------------------------------------------------


def _dense(q, keys, vals):
    """softmax attention of q [H, D] over keys / vals [n, D] in float64 -> (o unnormalised w.r.t. m, m, l)."""
    s = (q.astype(np.float64) @ keys.astype(np.float64).T)
    m = np.maximum(s.max(-1), DE.M_INIT) if len(keys) else np.full(q.shape[0], DE.M_INIT)
    p = np.exp(s - m[:, None])
    return p @ vals.astype(np.float64), m, p.sum(-1)


@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_packed"])
def test_partial_torch_equals_dense_attention(kv):
    g = torch.Generator().manual_seed(5)
    block, nb, t, hd = 32, 40, 12, 128
    filled = [0, 1, 31, 32, 33, 100, 12 * 32]
    b = len(filled)
    dt = torch.bfloat16 if kv == "bf16" else torch.float8_e4m3fn
    kp = (torch.randn(nb, block, hd, generator=g) * 0.5).to(dt)
    vp = torch.randn(nb, block, hd, generator=g).to(dt)
    table = torch.stack([torch.randperm(nb - 1, generator=g)[:t] + 1 for _ in range(b)]).to(torch.int32)
    q = (torch.randn(b, 8, hd, generator=g) * 0.3).to(torch.bfloat16)
    kin = kp
    if kv == "fp8_packed":
        from vllm_neuron.functional.attention.attention_decode import _swizzle_packed_k

        kin = _swizzle_packed_k(kp)
    o, m, l = DE.partial_torch(q, kin, vp, table, torch.tensor(filled), block, kv == "fp8_packed")
    for i, n in enumerate(filled):
        slots = np.arange(n)
        pages = table[i].numpy()[slots // block]
        keys = kp.float().numpy()[pages, slots % block]
        vals = vp.float().numpy()[pages, slots % block]
        ro, rm, rl = _dense(q[i].float().numpy(), keys, vals)
        np.testing.assert_allclose(m[i].numpy(), rm, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(l[i].numpy(), rl, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(o[i].numpy(), ro, rtol=1e-4, atol=1e-5)
    assert (l[0] == 0).all() and (o[0] == 0).all() and (m[0] == DE.M_INIT).all()  # a row with no key


def test_partial_torch_ignores_slots_past_the_fill():
    """Pages past the fill, and slots of the last page past it, may hold anything finite (a stale request's keys)."""
    g = torch.Generator().manual_seed(6)
    block, nb, hd = 32, 8, 128
    kp = torch.randn(nb, block, hd, generator=g).to(torch.bfloat16)
    vp = torch.randn(nb, block, hd, generator=g).to(torch.bfloat16)
    table = torch.arange(1, 5, dtype=torch.int32).view(1, 4)
    q = torch.randn(1, 8, hd, generator=g).to(torch.bfloat16)
    base = DE.partial_torch(q, kp, vp, table, torch.tensor([40]), block, False)
    kp2, vp2 = kp.clone(), vp.clone()
    kp2[2, 8:], vp2[2, 8:] = 1e4, -1e4  # slots 40.. of the row
    kp2[3:], vp2[3:] = 1e4, -1e4
    other = DE.partial_torch(q, kp2, vp2, table, torch.tensor([40]), block, False)
    for a, c in zip(base, other):
        torch.testing.assert_close(a, c)


# -- the new token and the merge --------------------------------------------------------------------


def test_new_token_joins_the_owner_rank_only():
    g = torch.Generator().manual_seed(7)
    b, h, d = 3, 8, 128
    o = torch.randn(b, h, d, generator=g)
    m = torch.randn(b, h, generator=g)
    l = torch.rand(b, h, generator=g) + 1
    score, v = torch.randn(b, h, generator=g), torch.randn(b, d, generator=g)
    for owned in (0.0, 1.0):
        o2, m2, l2 = DE.add_new_token(o, m, l, score, v, torch.full((b,), owned))
        # normalised result: (o + e v) / (l + e) with e = exp(score - m) on the owner, unchanged otherwise
        e = torch.exp(score - m) * owned
        want = (o + e.unsqueeze(-1) * v.unsqueeze(1)) / (l + e).unsqueeze(-1)
        got = o2 / l2.unsqueeze(-1)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
        assert torch.equal(m2, torch.maximum(m, score)) if owned else torch.equal(m2, m)


def test_merge_over_a_group_equals_one_softmax():
    """Three ranks hold different key sets; the merged, normalised output is the softmax over all of them."""
    world, b, d = 4, 2, 128
    heads = world  # one head per rank after the scatter
    g = torch.Generator().manual_seed(8)
    q = torch.randn(b, heads, d, generator=g)
    keys = [torch.randn(b, n, d, generator=g) for n in (50, 0, 7, 120)]  # a rank with no key
    vals = [torch.randn(b, n, d, generator=g) for n in (50, 0, 7, 120)]
    comm, results, errors = _Comm(world), [None] * world, []

    def run(r):
        try:
            ergo_group = _Group(comm, r)
            s = torch.einsum("bhd,bnd->bhn", q, keys[r]) if keys[r].shape[1] else torch.zeros(b, heads, 0)
            m = torch.clamp(s.amax(-1), min=DE.M_INIT) if s.shape[-1] else torch.full((b, heads), DE.M_INIT)
            p = torch.exp(s - m.unsqueeze(-1))
            o = torch.einsum("bhn,bnd->bhd", p, vals[r]) if s.shape[-1] else torch.zeros(b, heads, d)
            results[r] = DE.merge_group(o, m, p.sum(-1), ergo_group, world)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            comm.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        raise errors[0]
    allk, allv = torch.cat(keys, 1), torch.cat(vals, 1)
    want = torch.softmax(torch.einsum("bhd,bnd->bhn", q, allk), -1) @ allv  # [b, heads, d]
    for r in range(world):
        assert results[r].shape == (b, 1, d)
        torch.testing.assert_close(results[r][:, 0].float(), want[:, r], atol=3e-2, rtol=3e-2)


# -- the model path -------------------------------------------------------------------------------

PRIORS = [
    [30, 61, 100],  # rows of different lengths; blocks cross a rank boundary (32) and a virtual-block boundary (64)
    [0, 5],  # a prior of 0, and a rank that holds nothing yet
    [64],  # the prior ends on the stride (2 ranks x 32)
    [127, 128, 129],  # just below, at and above the table's 128 slots
    [45, 77, 3, 90],
]


@pytest.mark.parametrize("priors", PRIORS)
def test_exact_step_equals_the_library_step(per_thread_groups, monkeypatch, priors):
    case = _case(priors, 1)
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    old = _run_flat(case)
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "1")
    new = _run_flat(case)
    for rank in range(W):
        out, calls, attn = new[rank]
        assert calls == [], "the library attention kernel must not be called"
        assert torch.isfinite(out.float()).all()
        torch.testing.assert_close(out.float(), old[rank][0].float(), atol=3e-2, rtol=3e-2)
        # the new token is written to the same slot (the rows differ only by the rounding of the projection)
        # block 0 is the null block: the ranks that do not own the slot write there, and nothing reads it (a run-to-run
        # difference was seen there), so it is left out of the comparison
        torch.testing.assert_close(attn.k_cache[1:].float(), old[rank][2].k_cache[1:].float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(attn.v_cache[1:].float(), old[rank][2].v_cache[1:].float(), atol=2e-2, rtol=2e-2)
        written = (attn.k_cache[1:] != 0).any(-1) != (old[rank][2].k_cache[1:] != 0).any(-1)
        assert not written.any(), "the same slots are written"


def test_exact_step_on_a_table_wider_than_the_rows(per_thread_groups, monkeypatch):
    """The flat graph's table is as wide as the longest context: columns past a row's pages point to the null block."""
    priors = [30, 61, 100]
    case = _case(priors, 1)
    wide = torch.zeros(len(priors), 64, dtype=torch.int32)
    wide[:, : case[2].shape[1]] = case[2]
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    old = _run_flat(case)
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "1")
    new = _run_flat(case, wide_table=wide)
    for rank in range(W):
        torch.testing.assert_close(new[rank][0].float(), old[rank][0].float(), atol=3e-2, rtol=3e-2)


def test_the_step_refuses_exact_without_flat(per_thread_groups, monkeypatch):
    """EXACT=1 with FLAT=0 must stop the step, not run the old path silently."""
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "1")
    with pytest.raises(ValueError, match="needs VLLM_NEURON_ERGO_DECODE_FLAT=1"):
        _run_flat(_case([30, 61], 1))


def test_a_layer_the_kernel_does_not_fit_keeps_the_library_call(per_thread_groups, monkeypatch):
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "1")
    monkeypatch.setattr(DE, "eligible", lambda *a, **k: False)
    results = _run_flat(_case([30, 61], 1))
    assert len(results[0][1]) == 1  # the library kernel ran


def test_eligible_limits():
    assert DE.eligible(32, 128, 8, 64, False, 1000)
    assert DE.eligible(32, 128, 8, 64, True, 1000)
    assert not DE.eligible(8, 128, 8, 64, False, 1000)  # a page that does not tile a sub-tile of 128 rows
    assert not DE.eligible(48, 128, 8, 64, False, 1000)
    assert not DE.eligible(32, 64, 8, 64, False, 1000)  # head dimension
    assert not DE.eligible(32, 128, 200, 64, False, 1000)  # more than 128 gathered heads
    assert not DE.eligible(32, 128, 8, 64, False, 1 << 20)  # pool row numbers beyond float32's exact integers


# -- the switch --------------------------------------------------------------------------------------


@pytest.mark.parametrize("value,on", [(None, False), ("", False), ("0", False), ("1", True), (" TRUE ", True)])
def test_switch_values(monkeypatch, value, on):
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    if value is not None:
        monkeypatch.setenv(C.DECODE_EXACT_ENV, value)
    assert C.decode_exact() is on


def test_switch_needs_decode_flat(monkeypatch):
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "1")
    with pytest.raises(ValueError, match="needs VLLM_NEURON_ERGO_DECODE_FLAT=1"):
        C.decode_exact()
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "maybe")
    with pytest.raises(ValueError, match="must be 1 or 0"):
        C.decode_exact()


def test_switch_is_in_the_compile_cache_key(monkeypatch):
    import vllm_neuron.vllm.inductor_cache as IC

    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    assert IC._model_graph_switches() == {C.DECODE_FLAT_ENV: "1"}
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "0")
    assert IC._model_graph_switches() == {C.DECODE_FLAT_ENV: "1"}
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "1")
    assert IC._model_graph_switches() == {C.DECODE_FLAT_ENV: "1", C.DECODE_EXACT_ENV: "1"}


# -- a speculative verify block through the exact kernel (DSpark) ----------------------------------------------------


@pytest.mark.parametrize("priors", [[30, 61, 100], [0, 5], [64, 63]])
def test_verify_rows_through_the_exact_kernel_equal_token_by_token_decode(per_thread_groups, monkeypatch, priors):
    """A DSpark verify block (K + 1 = 8 tokens per request) runs as one-token rows, each with its own position and
    its request's block table. With the switch on every row goes through our kernel (none through the library kernel),
    reading its request's pages up to its own fill; the output equals token-by-token decode with the switch on, and the
    block writes the same slots with the same values."""
    from test_dspark_verify_rows import _run_ranks

    S = 8
    case = _case(priors, S, 9)
    seen = []
    real_partial = DE.partial_attention

    def spy(qs, k_cache, v_cache, table, filled, *args, **kwargs):
        seen.append((qs.shape[0], table.shape[0], [int(x) for x in filled.reshape(-1)]))
        return real_partial(qs, k_cache, v_cache, table, filled, *args, **kwargs)

    def no_library(*args, **kwargs):
        raise AssertionError("the library attention kernel ran: the verify rows did not take the exact kernel")

    monkeypatch.setattr(DE, "partial_attention", spy)
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "1")
    monkeypatch.setattr(ergo_model.NF, "attention_decode", no_library)
    results = _run_ranks(case)
    assert seen, "the exact kernel never ran"
    rows = len(priors) * S
    assert any(n == rows for n, _, _ in seen), f"no call carried the {rows} verify rows: {[s[:2] for s in seen]}"
    for ref_out, rows_out, ref, blk in results:
        assert torch.isfinite(rows_out.float()).all()
        torch.testing.assert_close(rows_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        # the block's K is projected by the plain torch write, the reference's by the exact path: equal up to rounding
        torch.testing.assert_close(blk.k_cache[1:].float(), ref.k_cache[1:].float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(blk.v_cache[1:].float(), ref.v_cache[1:].float(), atol=2e-2, rtol=2e-2)
        written = (blk.k_cache[1:] != 0).any(-1) != (ref.k_cache[1:] != 0).any(-1)
        assert not written.any(), "the block wrote other slots than token-by-token decode"
    # each verify row's fill is its own: the rows of one request see one more token each (on the ranks that own it)
    fills = [f for n, _, f in seen if n == rows][0]
    for b in range(len(priors)):
        per_row = fills[b * S : (b + 1) * S]
        assert per_row == sorted(per_row), f"request {b}: fills {per_row} do not grow with the row"


def test_the_verify_rows_table_is_built_once_per_step_with_exact_only(monkeypatch):
    """With the exact kernel on, the global layers of one verify step share one rows table object (so one work list,
    see ``_decode_exact_out``); without it every call builds its own, as before. A new step's table is a new table."""
    attn = types.SimpleNamespace(dcp_size=2, sliding_window=None)
    build = ergo_model.ErgoAttention._verify_rows_table
    table = torch.arange(6, dtype=torch.int32).view(2, 3)
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    monkeypatch.setenv(C.DECODE_EXACT_ENV, "1")
    md = {}
    first = build(attn, md, table, 4)
    assert first.shape == (8, 3) and torch.equal(first[:4], table[0].expand(4, 3)) and torch.equal(first[4:], table[1].expand(4, 3))
    assert build(attn, md, table, 4) is first, "a second layer of the step must reuse the table"
    other = table.clone()
    assert build(attn, md, other, 4) is not first, "another table object is another step"
    # VLLM_NEURON_DSPARK_ROWS: each row names its request; the global layers share that table as well
    req = torch.tensor([0, 1, 1, 1, 0], dtype=torch.int64)
    md = {}
    by_row = build(attn, md, table, 1, req)
    assert torch.equal(by_row, table[req])
    assert build(attn, md, table, 1, req) is by_row, "a second layer of the step must reuse the table"
    moved = torch.tensor([1, 1, 0, 0, 0], dtype=torch.int64)
    assert torch.equal(build(attn, md, table, 1, moved), table[moved]), "another row layout is another table"
    sliding = types.SimpleNamespace(dcp_size=2, sliding_window=768)
    md = {}
    assert torch.equal(build(sliding, md, table, 1, req), table[req]) and md == {}, "a sliding layer keeps its own table"
    monkeypatch.delenv(C.DECODE_EXACT_ENV)
    md = {}
    assert build(attn, md, table, 4) is not build(attn, md, table, 4)
    assert md == {}, "without the switch nothing is kept"


def test_block_verify_with_flat_decode_is_logged_and_rows_is_not(monkeypatch, caplog):
    """The block form of a verify step keeps the full-width mask, so the flat and exact gains are not there: say so."""
    import logging

    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block")
    with caplog.at_level(logging.WARNING, logger=ergo_model.logger.name):
        assert ergo_model.warn_block_verify_with_flat() is True
    assert "whole table width" in caplog.text
    caplog.clear()
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "rows")
    with caplog.at_level(logging.WARNING, logger=ergo_model.logger.name):
        assert ergo_model.warn_block_verify_with_flat() is False
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", "block")
    monkeypatch.delenv(C.DECODE_FLAT_ENV)
    assert ergo_model.warn_block_verify_with_flat() is False
    assert caplog.text == ""

# SPDX-License-Identifier: Apache-2.0
"""Flat-buffer prefill attention of the global layers (``VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT``).

CPU, torch. A group of W ranks runs as W threads with real collectives (all-gather, reduce-scatter); each rank holds
its own interleaved cache shard (block ``vb`` of a request on rank ``vb % W``), with finite poison in every slot that
holds no key of the request (the null block, unused blocks, the tail of a partly filled block, other requests'
blocks), so a read of a key outside a row's range changes the output.

Checked here:
 - ``flat_global_prefill`` equals a dense float32 attention over each request's own keys, for BF16 and FP8 caches,
   an empty prior, a prior that ends inside a block, a prior of whole virtual blocks, ranks that hold no key of a
   row, several requests in one chunk, and padding rows;
 - no row sees another request's keys: changing every K and V of one request leaves the rows of the others
   bit-identical, and the same test fails when the lower bound of the ranges is planted to 0;
 - ``ErgoAttention.forward_prefill`` with the switch on gives the old segmented path's output (its torch fallback) for
   a BF16 and an FP8 cache, with and without a prior, and with the switch off still calls the segmented kernel;
 - the switch is off by default, bad values are refused, and it enters the compile-cache fingerprint while on;
 - the function traces as one graph.
The library kernel itself is checked in ``test_prefill_flat_sim.py`` (CPU simulator) and, opt-in, BIRSim.
"""

import os
import threading
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn as nn

import ergo_neuron.config as C
import ergo_neuron.model as M
import ergo_neuron.prefill_flat as PF
import vllm_neuron.functional as NF
from ergo_neuron.model import ErgoAttention

FP8 = torch.float8_e4m3fn
I, D = 16, 128
SCALING = D**-0.5
ATOL = RTOL = 3e-2


# -- a world of W ranks as threads ---------------------------------------------------------------


class _Comm:
    def __init__(self, world):
        self.world, self.barrier, self.buf = world, threading.Barrier(world), [None] * world

    def exchange(self, rank, x):
        self.buf[rank] = x
        self.barrier.wait()
        parts = list(self.buf)
        self.barrier.wait()
        return parts


class _Group:
    def __init__(self, comm, rank):
        self.comm, self.rank, self.ranks = comm, rank, list(range(comm.world))
        self.rank_in_group_tensor = torch.tensor([rank], dtype=torch.int32)

    def all_gather(self, x, dim=0):
        return torch.cat(self.comm.exchange(self.rank, x.clone()), dim=dim)

    def reduce_scatter(self, x, dim=0):
        parts = self.comm.exchange(self.rank, x.clone())
        total = parts[0].clone()
        for p in parts[1:]:
            total = total + p
        return total.chunk(self.comm.world, dim=dim)[self.rank].contiguous()


def run_world(world, fn):
    comm, out, err = _Comm(world), [None] * world, []

    def go(rank):
        try:
            out[rank] = fn(rank, _Group(comm, rank))
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            comm.barrier.abort()

    threads = [threading.Thread(target=go, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if err:
        raise err[0]
    return out


# -- a sharded cache of several requests -----------------------------------------------------------


class Scene:
    """Requests ``[(prior, q_len)]`` over a group of ``world`` ranks, block size ``I``, one KV head.

    ``k[j]`` / ``v[j]`` [total_j, D] are the true (BF16-representable) keys of request j. ``cache(rank)`` returns
    that rank's pool as (k_cache, v_cache) in standard layout, or in the packed-FP8 layout when ``fp8``.
    """

    def __init__(self, world, reqs, heads_local=2, pad_rows=0, fp8=False, scale=1.0, seed=0, extra_blocks=2):
        g = torch.Generator().manual_seed(seed)
        self.world, self.reqs, self.fp8, self.scale, self.hl = world, reqs, fp8, scale, heads_local
        self.prior = torch.tensor([p for p, _ in reqs], dtype=torch.int64)
        self.q_lens = torch.tensor([n for _, n in reqs], dtype=torch.int64)
        self.rows = int(self.q_lens.sum()) + pad_rows
        totals = [p + n for p, n in reqs]
        nvb = [-(-t // I) for t in totals]
        self.nb = max(-(-n // world) for n in nvb) + extra_blocks  # table width
        pool = sum(-(-n // world) for n in nvb) + 3
        self.pool = pool
        self.true_k, self.true_v, self.stored_k, self.stored_v = [], [], [], []
        for t in totals:
            if fp8:
                sk = (torch.randn(t, D, generator=g) * 2).clamp(-200, 200).to(FP8)
                sv = (torch.randn(t, D, generator=g) * 2).clamp(-200, 200).to(FP8)
                self.true_k.append((sk.float() / scale).to(torch.bfloat16))
                self.true_v.append((sv.float() / scale).to(torch.bfloat16))
                self.stored_k.append(sk)
                self.stored_v.append(sv)
            else:
                k = torch.randn(t, D, generator=g).to(torch.bfloat16)
                v = torch.randn(t, D, generator=g).to(torch.bfloat16)
                self.true_k.append(k), self.true_v.append(v), self.stored_k.append(k), self.stored_v.append(v)
        dt = FP8 if fp8 else torch.bfloat16
        self.kc = [(torch.randn(pool, 1, I, D, generator=g) * 3).to(dt) for _ in range(world)]  # finite poison
        self.vc = [(torch.randn(pool, 1, I, D, generator=g) * 3).to(dt) for _ in range(world)]
        self.live = [set() for _ in range(world)]  # (physical block, offset) of every written key
        self.tables = [torch.full((len(reqs), self.nb), -1, dtype=torch.int32) for _ in range(world)]
        free = [list(torch.randperm(pool - 1, generator=g).add(1).tolist()) for _ in range(world)]
        for j, (t, n) in enumerate(zip(totals, nvb)):
            for vb in range(n):
                r, loc = vb % world, vb // world
                phys = free[r].pop()
                self.tables[r][j, loc] = phys
                lo, hi = vb * I, min((vb + 1) * I, t)
                self.live[r].update((phys, o) for o in range(hi - lo))
                self.kc[r][phys, 0, : hi - lo] = self.stored_k[j][lo:hi]
                self.vc[r][phys, 0, : hi - lo] = self.stored_v[j][lo:hi]
        for r in range(world):  # padding entries of the tables: block 0 for half of them (null block), -1 for the rest
            self.tables[r][:, -1] = 0
        self.q = [(torch.randn(heads_local, self.rows, D, generator=g)).to(torch.bfloat16) for _ in range(world)]

    def cache(self, rank):
        k, v = self.kc[rank], self.vc[rank]
        if self.fp8:  # packed K: positions 2j, 2j + 1 are lanes 0, 1 of slot j
            k = k.view(self.pool, 1, I // 2, 2, D).transpose(3, 4).contiguous()
        return k, v

    def dense(self):
        """[W * heads_local, rows, D] float32: every row over its own request's keys <= its position."""
        hg = self.world * self.hl
        q = torch.cat(self.q, dim=0).float() * SCALING
        out = torch.zeros(hg, self.rows, D)
        row = 0
        for j, (p, n) in enumerate(self.reqs):
            k, v = self.true_k[j].float(), self.true_v[j].float()
            for i in range(n):
                pos = p + i
                s = q[:, row + i] @ k[: pos + 1].T
                out[:, row + i] = torch.softmax(s, dim=-1) @ v[: pos + 1]
            row += n
        return out


def attn_for_dequant(scale):
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.dtype = torch.bfloat16
    a.k_scale_float = a.v_scale_float = scale
    return a


def run_flat(scene, tables=None, q_lens=None, prior=None):
    to_bf16 = attn_for_dequant(scene.scale)._prefill_bf16_cache if scene.fp8 else None

    def fn(rank, group):
        k, v = scene.cache(rank)
        return PF.flat_global_prefill(
            scene.q[rank], k, v, (tables or scene.tables)[rank], scene.prior if prior is None else prior,
            scene.q_lens if q_lens is None else q_lens, I, group.rank_in_group_tensor.reshape(1, 1), scene.world, group,
            SCALING, to_bf16=to_bf16, tp_out=False,
        )

    return torch.cat(run_world(scene.world, fn), dim=0)  # [W * heads_local, rows, D]


def live_rows(scene):
    return slice(0, int(scene.q_lens.sum()))


CASES = {
    "empty_prior": [(0, 40)],
    "prior_whole_virtual_blocks": [(64, 48)],  # W = 2 or 4: 64 = whole virtual-block rows of W * I = 32 / 64
    "prior_ends_inside_block": [(37, 45)],
    "short_first_chunk_ranks_without_keys": [(0, 5)],
    "three_requests": [(0, 40), (100, 30), (37, 20)],
    "request_in_a_later_chunk_and_new_one": [(150, 20), (0, 17)],
}


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("fp8,scale", [(False, 1.0), (True, 1.0), (True, 2.0)])
@pytest.mark.parametrize("case", sorted(CASES))
def test_matches_dense_reference(world, fp8, scale, case):
    scene = Scene(world, CASES[case], pad_rows=3, fp8=fp8, scale=scale, seed=len(case))
    out = run_flat(scene)
    ref = scene.dense()
    rows = live_rows(scene)
    err = (out[:, rows].float() - ref[:, rows]).abs().max()
    assert torch.allclose(out[:, rows].float(), ref[:, rows], atol=ATOL, rtol=RTOL), err
    assert torch.equal(out[:, rows.stop :], torch.zeros_like(out[:, rows.stop :])), "padding rows output 0"
    assert ref[:, rows].abs().max() > 0.1  # the check is not on zeros


def _rows_of(scene, j):
    start = int(scene.q_lens[:j].sum())
    return slice(start, start + int(scene.q_lens[j]))


@pytest.mark.parametrize("plant", [False, True])
def test_no_row_sees_another_requests_keys(plant, monkeypatch):
    """Rewrite every K and V of request 1: request 0 and 2 must not move (bit for bit). With the lower bound of
    the ranges planted to 0 (a row sees every request before it) the same check fails."""
    reqs = [(40, 30), (90, 25), (0, 20)]
    base = Scene(2, reqs, pad_rows=2, seed=5)
    other = Scene(2, reqs, pad_rows=2, seed=5)
    g = torch.Generator().manual_seed(99)
    for r in range(2):  # blocks of request 1 get other keys: its table entries
        for loc in range(base.nb):
            phys = int(other.tables[r][1, loc])
            if phys > 0:
                other.kc[r][phys] = (torch.randn(1, I, D, generator=g) * 4).to(torch.bfloat16)
                other.vc[r][phys] = (torch.randn(1, I, D, generator=g) * 4).to(torch.bfloat16)
    if plant:
        real = PF.row_ranges

        def broken(*a, **kw):
            lo, hi, pos = real(*a, **kw)
            return torch.zeros_like(lo), hi, pos  # range [0, offset + visible): earlier requests leak in

        monkeypatch.setattr(PF, "row_ranges", broken)
    a, b = run_flat(base), run_flat(other)
    same_0 = torch.equal(a[:, _rows_of(base, 0)], b[:, _rows_of(base, 0)])
    same_2 = torch.equal(a[:, _rows_of(base, 2)], b[:, _rows_of(base, 2)])
    assert not torch.equal(a[:, _rows_of(base, 1)], b[:, _rows_of(base, 1)]), "the rewrite reached request 1"
    if plant:
        assert not (same_0 and same_2), "the planted leak went unnoticed"
    else:
        assert same_0 and same_2


def test_poison_in_unowned_slots_does_not_reach_the_output():
    """Every slot that holds no key of the request (null block, unused blocks, tails of partly filled blocks) is
    made 40 times larger: nothing may read it."""
    scene = Scene(4, [(0, 21), (20, 30)], seed=11)
    ref = run_flat(scene)
    for r in range(4):
        keep = torch.zeros(scene.pool, I, dtype=torch.bool)
        for blk, off in scene.live[r]:
            keep[blk, off] = True
        factor = torch.where(keep, 1.0, 40.0).view(scene.pool, 1, I, 1)
        scene.kc[r] = (scene.kc[r].float() * factor).to(torch.bfloat16)
        scene.vc[r] = (scene.vc[r].float() * factor).to(torch.bfloat16)
    assert torch.equal(run_flat(scene), ref)


def test_visible_keys_counts_the_local_prefix():
    """Brute force: the keys of rank r at or before global position p."""
    for world in (1, 2, 4, 8):
        for p in range(0, 5 * world * I):
            for r in range(world):
                want = sum(1 for g in range(p + 1) if (g // I) % world == r)
                got = PF.visible_keys(torch.tensor([p]), torch.tensor(r), world, I)
                assert int(got) == want, (world, p, r)


def test_row_ranges_split_requests_and_pad():
    lo, hi, pos = PF.row_ranges(torch.tensor([3, 2]), torch.tensor([0, 20]), 7, 100, torch.tensor(0), 1, I)
    assert lo.tolist() == [0, 0, 0, 100, 100, 100, 100]  # padding rows ride on the last request, empty range
    assert hi.tolist() == [1, 2, 3, 121, 122, 100, 100]
    assert pos[:5].tolist() == [0, 1, 2, 20, 21]


# -- forward_prefill: the flat path against the segmented path ------------------------------------------

BS, NBP, H = 32, 12, 1
HID = 256


def _attn(world, group, fp8, scale=1.0):
    from test_fp8_prefill_bf16 import _global_attn

    a = _global_attn()
    a.dcp_size, a.dcp_group = world, group
    if fp8:
        a.set_kv_cache_scales(scale, scale, "cpu")
    else:
        a._kv_view = None
        a.fp8_packed = False
        a.k_cache = torch.zeros(NBP, H, BS, D, dtype=torch.bfloat16)
        a.v_cache = torch.zeros(NBP, H, BS, D, dtype=torch.bfloat16)
    return a


def _chunk_md(rank, world, prior, rows, width=6):
    pos = prior + torch.arange(rows)
    vb = pos // BS
    phys = 1 + vb // world  # rank r's local block j is physical block 1 + j
    slots = torch.where(vb % world == rank, phys * BS + pos % BS, torch.zeros_like(pos))
    n_local = -(-(prior + rows) // BS // world) + 1
    table = torch.zeros(1, width, dtype=torch.int32)
    table[0, : min(n_local, width)] = torch.arange(1, 1 + min(n_local, width), dtype=torch.int32)
    return {"slot_mapping": slots, "block_size": BS, "kv_segment_size": 2048, "block_table_tensor": table,
            "cached_seq_len": torch.full((1, 1), prior, dtype=torch.long)}


def _two_chunks(world, fp8, flat, monkeypatch, priors, rows=64):
    if flat:
        monkeypatch.setenv(C.PREFILL_GLOBAL_FLAT_ENV, "1")
    else:
        monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    g = torch.Generator().manual_seed(3)
    hs = [torch.randn(rows, HID, generator=g).bfloat16() for _ in priors]
    cos, sin = torch.ones(rows, D, dtype=torch.bfloat16), torch.zeros(rows, D, dtype=torch.bfloat16)

    def fn(rank, group):
        a = _attn(world, group, fp8, scale=2.0)
        outs = []
        for h, prior in zip(hs, priors):
            md = _chunk_md(rank, world, prior, rows)
            outs.append(a.forward_prefill(h, (cos, sin), {a.layer_name: md}))
        return outs

    return run_world(world, fn)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("world", [2, 4])
def test_forward_prefill_flat_matches_segmented_path(world, fp8, monkeypatch):
    rows = 32 * world
    priors = [0, rows, 2 * rows]
    old = _two_chunks(world, fp8, False, monkeypatch, priors, rows)
    new = _two_chunks(world, fp8, True, monkeypatch, priors, rows)
    for rank in range(world):
        for i, (o, n) in enumerate(zip(old[rank], new[rank])):
            err = (o.float() - n.float()).abs().max()
            assert torch.allclose(o.float(), n.float(), atol=ATOL, rtol=RTOL), (rank, i, err)
            assert o.abs().max() > 0.05


def test_switch_off_still_calls_the_segmented_kernel_and_on_does_not(monkeypatch):
    calls = []

    def fake(**kw):
        calls.append(1)
        return torch.zeros(kw["q"].shape[0], D, kw["q"].shape[1], dtype=torch.bfloat16)

    monkeypatch.setattr(NF, "segmented_attention_cp", fake)
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    one = types.SimpleNamespace(rank_in_group_tensor=torch.zeros(1, dtype=torch.int32),
                                all_gather=lambda x, dim=0: x, reduce_scatter=lambda x, dim=0: x)
    a = _attn(1, one, False)
    a.dcp_size = 2  # the DCP branch; identity collectives
    rows = 64
    cos, sin = torch.ones(rows, D, dtype=torch.bfloat16), torch.zeros(rows, D, dtype=torch.bfloat16)
    a.forward_prefill(torch.randn(rows, HID).bfloat16(), (cos, sin), {a.layer_name: _chunk_md(0, 1, 0, rows)})
    assert len(calls) == 1
    _two_chunks(2, False, True, monkeypatch, [0], 64)  # switch on, real two-rank group
    assert len(calls) == 1, "the flat path must not call the segmented kernel"


def test_more_than_one_kv_head_per_core_keeps_the_segmented_path():
    one = types.SimpleNamespace(rank_in_group_tensor=torch.zeros(1, dtype=torch.int32))
    a = _attn(1, one, False)
    md = _chunk_md(0, 1, 0, 64)
    assert a._flat_prefill_fits(md, 64)
    a.num_kv_heads_per_rank = 2
    assert not a._flat_prefill_fits(md, 64)


# -- the switch --------------------------------------------------------------------------------------


@pytest.mark.parametrize("value, on", [(None, False), ("", False), ("0", False), ("1", True), (" TRUE ", True)])
def test_switch_values(monkeypatch, value, on):
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(C.PREFILL_GLOBAL_FLAT_ENV, value)
    assert C.prefill_global_flat() is on


def test_bad_value_is_refused(monkeypatch):
    monkeypatch.setenv(C.PREFILL_GLOBAL_FLAT_ENV, "maybe")
    with pytest.raises(ValueError, match="must be 1 or 0"):
        C.prefill_global_flat()


def test_compile_cache_key_follows_the_switch():
    from test_prefill_path import _fingerprint

    mp = pytest.MonkeyPatch()
    try:
        mp.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
        base_inputs, base = _fingerprint(mp)
        assert "model_switches" not in base_inputs
        assert _fingerprint(mp, **{C.PREFILL_GLOBAL_FLAT_ENV: "0"})[1] == base
        on_inputs, on = _fingerprint(mp, **{C.PREFILL_GLOBAL_FLAT_ENV: "1"})
        assert on_inputs["model_switches"] == {C.PREFILL_GLOBAL_FLAT_ENV: "1"}
        assert on != base
    finally:
        mp.undo()


def test_flat_prefill_traces_as_one_graph():
    scene = Scene(1, [(0, 20), (33, 30)], pad_rows=4, seed=2)
    k, v = scene.cache(0)
    ident = types.SimpleNamespace(rank_in_group_tensor=torch.zeros(1, dtype=torch.int32))

    def fn(q, table, prior, lens):
        return PF.flat_global_prefill(q, k, v, table, prior, lens, I, ident.rank_in_group_tensor, 1, ident, SCALING, tp_out=False)

    args = (scene.q[0], scene.tables[0], scene.prior, scene.q_lens)
    eager = fn(*args)
    torch._dynamo.reset()
    traced = torch.compile(fn, fullgraph=True, backend="aot_eager")(*args)
    assert torch.allclose(eager.float(), traced.float(), atol=1e-2)

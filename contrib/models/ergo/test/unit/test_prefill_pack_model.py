# SPDX-License-Identifier: Apache-2.0
"""Several requests in one prefill chunk (``VLLM_NEURON_PREFILL_PACK``), model side.

CPU, torch. A small stack of one sliding-window layer and one global layer (real ``ErgoAttention.forward_prefill``;
the global layer runs over a DCP group of W ranks as W threads with real collectives) takes a chunk that holds the
rows of several requests, with priors of different lengths, and gives the logits of each request's last row.

Checked here:
 - the logits and the KV cache after a packed chunk equal those of the same requests sent one at a time (empty prior,
   priors that end inside a block, a prior longer than the window, a request of one row, a padded request slot);
 - no leak between requests: the same comparison fails when the lower bound of the global ranges, or of the window
   ranges, is planted to 0 (a row then sees the keys of the requests before it);
 - nothing outside a row's own window is read: the keys of the other requests' blocks and the evicted blocks are
   poisoned and the output does not move;
 - ``flat_window_prefill`` equals a dense windowed attention;
 - a packed chunk without the flat path of the global layers is refused, the model refuses the switch without the
   flat path, and the switch enters the compile-cache key while it is on.
"""

import os
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn as nn

import ergo_neuron.config as C
import ergo_neuron.prefill_flat as PF
from test_prefill_flat import D, HID, _attn, run_world

GBS = 32  # block size of the global layer (a global virtual block spans GBS * W tokens)
SBS = 16  # block size of the sliding layer
WINDOW = 32
SLOTS = 3  # request slots of a packed chunk
ROWS = 128
PRIOR_ROWS = 192
V = 64
ATOL = RTOL = 3e-2

CASES = {
    "empty_prior_and_prior": [(0, 40), (64, 50)],
    "three_requests_priors_inside_blocks_longer_than_window": [(37, 20), (0, 17), (150, 30)],
    "one_row_request": [(70, 1), (0, 33)],
}


def _embeddings(reqs, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(p + n, HID, generator=g).bfloat16() for p, n in reqs]


class Geometry:
    """Where each request's blocks sit in the global pool of a rank and in the sliding pool."""

    def __init__(self, reqs, world):
        most = max(p + n for p, n in reqs)
        self.world = world
        self.nloc = -(-most // (GBS * world)) + 1  # local blocks of a request on a rank
        self.gwidth = self.nloc + 1
        self.gpool = 1 + len(reqs) * self.nloc + 1
        self.gbase = [1 + j * self.nloc for j in range(len(reqs))]
        self.ns = -(-most // SBS) + 1
        self.swidth = self.ns + 1
        self.spool = 1 + len(reqs) * self.ns + 1
        self.sbase = [1 + j * self.ns for j in range(len(reqs))]

    def gslot(self, j, pos, rank):
        vb = pos // GBS
        if vb % self.world != rank:
            return 0
        return (self.gbase[j] + vb // self.world) * GBS + pos % GBS

    def sslot(self, j, pos):
        return (self.sbase[j] + pos // SBS) * SBS + pos % SBS

    def stable(self, nreq, slots):
        t = torch.zeros(slots, self.swidth, dtype=torch.int32)
        for j in range(nreq):
            t[j, : self.ns] = torch.arange(self.sbase[j], self.sbase[j] + self.ns, dtype=torch.int32)
        return t


def _modules(rank, group, geo, seed=3):
    g = torch.Generator().manual_seed(seed)
    gl = _attn(geo.world, group, False)
    gl.layer_name = "layers.5.self_attn"
    gl.k_cache = (torch.randn(geo.gpool, 1, GBS, D, generator=g) * 3).bfloat16()  # finite poison everywhere
    gl.v_cache = (torch.randn(geo.gpool, 1, GBS, D, generator=g) * 3).bfloat16()
    sl = _attn(1, None, False)
    sl.layer_name = "layers.0.self_attn"
    sl.sliding_window, sl.dcp_size, sl.dcp_group = WINDOW, 1, None
    sl.qkv_proj_weight = nn.Parameter((torch.randn(HID, 3 * D, generator=g) / 16).bfloat16())
    sl.k_cache = (torch.randn(geo.spool, 1, SBS, D, generator=g) * 3).bfloat16()
    sl.v_cache = (torch.randn(geo.spool, 1, SBS, D, generator=g) * 3).bfloat16()
    return sl, gl


def _chunk(rank, geo, pieces, rows, slots):
    """Metadata of both layers for ``pieces`` = [(request, start position, rows)], padded to ``rows`` rows."""
    n = sum(m for _, _, m in pieces)
    gslots, sslots = torch.zeros(rows, dtype=torch.int64), torch.zeros(rows, dtype=torch.int64)
    i = 0
    for j, start, m in pieces:
        for pos in range(start, start + m):
            gslots[i], sslots[i] = geo.gslot(j, pos, rank), geo.sslot(j, pos)
            i += 1
    assert i == n <= rows
    lens = torch.zeros(slots, dtype=torch.int64)
    prior = torch.zeros(slots, dtype=torch.int64)
    for k, (j, start, m) in enumerate(pieces):
        lens[k], prior[k] = m, start
    common = {"kv_segment_size": 2048, "prefill_query_lens": lens, "prefill_prior_tokens": prior,
              "cached_seq_len": torch.full((1, 1), int(prior.max()), dtype=torch.long)}
    # slot k of the tables holds the request of piece k
    gtable = torch.zeros(slots, geo.gwidth, dtype=torch.int32)
    stable = torch.zeros(slots, geo.swidth, dtype=torch.int32)
    full_s = geo.stable(len(geo.sbase), len(geo.sbase))
    for k, (j, start, m) in enumerate(pieces):
        gtable[k, : geo.nloc] = torch.arange(geo.gbase[j], geo.gbase[j] + geo.nloc, dtype=torch.int32)
        stable[k] = full_s[j]
        stable[k, : max(0, start - (WINDOW - 1)) // SBS] = 0
    g_md = dict(common, block_size=GBS, slot_mapping=gslots, block_table_tensor=gtable)
    s_md = dict(common, block_size=SBS, slot_mapping=sslots, block_table_tensor=stable)
    return g_md, s_md, n


def _rms(x):
    x = x.float()
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).bfloat16()


def _run_chunk(sl, gl, emb, pieces, rows, slots, geo, rank, head):
    g_md, s_md, n = _chunk(rank, geo, pieces, rows, slots)
    h = torch.zeros(rows, HID, dtype=torch.bfloat16)
    i = 0
    for j, start, m in pieces:
        h[i : i + m] = emb[j][start : start + m]
        i += m
    cos, sin = torch.ones(rows, D, dtype=torch.bfloat16), torch.zeros(rows, D, dtype=torch.bfloat16)
    for layer, md in ((sl, s_md), (gl, g_md)):
        out = layer.forward_prefill(_rms(h), (cos, sin), {layer.layer_name: md})
        h = (h.float() + out.float()).bfloat16()
    ends = torch.cumsum(torch.tensor([m for _, _, m in pieces]), 0) - 1
    return (h[ends].float() @ head.float()), h[:n]


def _scenario(world, reqs, arm):
    """Run the requests' priors alone, then the last piece of each request packed ('packed') or one by one ('alone')."""
    geo = Geometry(reqs, world)
    emb = _embeddings(reqs)
    head = (torch.randn(HID, V, generator=torch.Generator().manual_seed(9)) / 16).bfloat16()

    def fn(rank, group):
        sl, gl = _modules(rank, group, geo)
        for j, (p, _) in enumerate(reqs):
            if p:
                _run_chunk(sl, gl, emb, [(j, 0, p)], PRIOR_ROWS, SLOTS, geo, rank, head)
        pieces = [(j, p, n) for j, (p, n) in enumerate(reqs)]
        if arm == "packed":
            logits, hidden = _run_chunk(sl, gl, emb, pieces, ROWS, SLOTS, geo, rank, head)
        else:
            outs = [_run_chunk(sl, gl, emb, [pc], ROWS // 2, SLOTS, geo, rank, head) for pc in pieces]
            logits = torch.cat([o[0] for o in outs], 0)
            hidden = torch.cat([o[1] for o in outs], 0)
        return logits, hidden, [t.clone() for t in (sl.k_cache, sl.v_cache, gl.k_cache, gl.v_cache)]

    return run_world(world, fn), geo


def _same(world, reqs):
    packed, geo = _scenario(world, reqs, "packed")
    alone, _ = _scenario(world, reqs, "alone")
    ok = True
    for rank in range(world):
        (lp, hp, cp), (la, ha, ca) = packed[rank], alone[rank]
        ok &= bool(torch.allclose(lp, la, atol=ATOL, rtol=RTOL))
        ok &= bool(torch.allclose(hp.float(), ha.float(), atol=ATOL, rtol=RTOL))
        for a, b in zip(cp, ca):  # block 0 is the null block: padding rows write there
            ok &= bool(torch.allclose(a[1:].float(), b[1:].float(), atol=ATOL, rtol=RTOL))
    assert packed[0][0].abs().max() > 0.1, "the comparison is on zeros"
    return ok


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("case", sorted(CASES))
def test_packed_equals_alone(world, case, monkeypatch):
    monkeypatch.setenv(C.PREFILL_GLOBAL_FLAT_ENV, "1")
    assert _same(world, CASES[case])


def test_planted_leak_in_the_global_ranges_is_caught(monkeypatch):
    """The lower bound of every row's key range planted to 0: rows of later requests see earlier requests' keys."""
    monkeypatch.setenv(C.PREFILL_GLOBAL_FLAT_ENV, "1")
    real = PF.row_ranges

    def broken(*a, **kw):
        lo, hi, pos = real(*a, **kw)
        return torch.zeros_like(lo), hi, pos

    monkeypatch.setattr(PF, "row_ranges", broken)
    assert not _same(2, CASES["three_requests_priors_inside_blocks_longer_than_window"])


def test_planted_leak_in_the_window_ranges_is_caught(monkeypatch):
    monkeypatch.setenv(C.PREFILL_GLOBAL_FLAT_ENV, "1")
    real = PF.window_ranges

    def broken(*a, **kw):
        lo, hi, first = real(*a, **kw)
        return torch.zeros_like(lo), hi, first

    monkeypatch.setattr(PF, "window_ranges", broken)
    assert not _same(2, CASES["three_requests_priors_inside_blocks_longer_than_window"])


# -- the window attention against a dense reference ---------------------------------------------------------


def _dense_window(q, ks, vs, reqs, scale):
    """q [Nh, rows, D]; per request true K, V [total, D]: every row over its last WINDOW keys."""
    out = torch.zeros_like(q, dtype=torch.float32)
    row = 0
    for (p, n), k, v in zip(reqs, ks, vs):
        for i in range(n):
            pos = p + i
            lo = max(0, pos - WINDOW + 1)
            s = (q[:, row + i].float() * scale) @ k[lo : pos + 1].float().T
            out[:, row + i] = torch.softmax(s, -1) @ v[lo : pos + 1].float()
        row += n
    return out


@pytest.mark.parametrize("reqs", [[(0, 20)], [(37, 20), (0, 17), (150, 30)], [(15, 40), (200, 9)]])
def test_window_attention_equals_dense(reqs):
    g = torch.Generator().manual_seed(4)
    geo = Geometry(reqs, 2)
    pool = torch.randn(geo.spool, 1, SBS, D, generator=g).bfloat16() * 3
    kc, vc = pool.clone(), pool.clone().flip(0)
    ks, vs = [], []
    table = torch.zeros(len(reqs) + 1, geo.swidth, dtype=torch.int32)  # one empty request slot
    for j, (p, n) in enumerate(reqs):
        k = torch.randn(p + n, D, generator=g).bfloat16()
        v = torch.randn(p + n, D, generator=g).bfloat16()
        ks.append(k), vs.append(v)
        for pos in range(p + n):
            b, o = geo.sbase[j] + pos // SBS, pos % SBS
            kc[b, 0, o], vc[b, 0, o] = k[pos], v[pos]
        table[j, : geo.ns] = torch.arange(geo.sbase[j], geo.sbase[j] + geo.ns, dtype=torch.int32)
        table[j, : max(0, p - (WINDOW - 1)) // SBS] = 0
    rows = sum(n for _, n in reqs) + 5
    q = torch.randn(2, rows, D, generator=g).bfloat16()
    lens = torch.tensor([n for _, n in reqs] + [0])
    prior = torch.tensor([p for p, _ in reqs] + [0])
    out = PF.flat_window_prefill(q, kc, vc, table, prior, lens, SBS, WINDOW, D**-0.5, tp_out=False)
    live = sum(n for _, n in reqs)
    ref = _dense_window(q, ks, vs, reqs, D**-0.5)
    assert torch.allclose(out[:, :live].float(), ref[:, :live], atol=ATOL, rtol=RTOL)
    assert torch.equal(out[:, live:], torch.zeros_like(out[:, live:])), "padding rows output 0"
    assert ref[:, :live].abs().max() > 0.1
    # keys outside every row's window are never read: scale them all up
    seen = torch.zeros(geo.spool, SBS, dtype=torch.bool)
    for j, (p, n) in enumerate(reqs):
        for pos in range(max(0, p - (WINDOW - 1)), p + n):
            seen[geo.sbase[j] + pos // SBS, pos % SBS] = True
    factor = torch.where(seen, 1.0, 40.0).view(geo.spool, 1, SBS, 1)
    out2 = PF.flat_window_prefill(
        q, (kc.float() * factor).bfloat16(), (vc.float() * factor).bfloat16(), table, prior, lens, SBS, WINDOW,
        D**-0.5, tp_out=False,
    )
    assert torch.equal(out2, out)


def test_window_blocks_hold_every_row_of_the_chunk():
    for rows in (1, 16, 17, 128, 2048):
        for prior in (0, 1, 15, 16, 17, 31, 32, 33, 500, 513):
            n = PF.window_blocks(rows, SBS, WINDOW, 10**6)
            first = max(0, prior - (WINDOW - 1)) // SBS
            last = (prior + rows - 1) // SBS
            assert last - first + 1 <= n, (rows, prior)


# -- refusals and the compile-cache key ---------------------------------------------------------------------


def test_packed_chunk_without_the_flat_path_is_refused(monkeypatch):
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    geo = Geometry([(0, 40)], 2)
    emb = _embeddings([(0, 40)])
    head = torch.zeros(HID, V).bfloat16()

    def fn(rank, group):
        sl, gl = _modules(rank, group, geo)
        return _run_chunk(sl, gl, emb, [(0, 0, 40)], ROWS, SLOTS, geo, rank, head)

    with pytest.raises(RuntimeError, match="flat prefill path"):
        run_world(2, fn)


def test_packed_window_layer_needs_one_kv_head_per_core(monkeypatch):
    monkeypatch.setenv(C.PREFILL_GLOBAL_FLAT_ENV, "1")
    geo = Geometry([(0, 40)], 2)
    emb = _embeddings([(0, 40)])
    head = torch.zeros(HID, V).bfloat16()

    def fn(rank, group):
        sl, gl = _modules(rank, group, geo)
        sl.num_kv_heads_per_rank = 2
        return _run_chunk(sl, gl, emb, [(0, 0, 40)], ROWS, SLOTS, geo, rank, head)

    with pytest.raises(RuntimeError, match="one KV head per core"):
        run_world(2, fn)


def test_model_refuses_the_switch_without_the_flat_path(monkeypatch):
    from ergo_neuron.model import ErgoForCausalLM

    monkeypatch.setenv("VLLM_NEURON_PREFILL_PACK", "2")
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    with pytest.raises(ValueError, match="PREFILL_GLOBAL_FLAT"):
        ErgoForCausalLM(types.SimpleNamespace(layer_types=["x"], num_hidden_layers=1))


def test_compile_cache_key_follows_the_switch(monkeypatch):
    from test_prefill_path import _fingerprint

    mp = pytest.MonkeyPatch()
    try:
        mp.delenv("VLLM_NEURON_PREFILL_PACK", raising=False)
        base_inputs, base = _fingerprint(mp)
        assert "model_switches" not in base_inputs
        for off in ("", "0", "1"):
            mp.setenv("VLLM_NEURON_PREFILL_PACK", off)
            assert _fingerprint(mp)[1] == base
        mp.setenv("VLLM_NEURON_PREFILL_PACK", "2")
        two_inputs, two = _fingerprint(mp)
        assert two_inputs["model_switches"] == {"VLLM_NEURON_PREFILL_PACK": "2"}
        mp.setenv("VLLM_NEURON_PREFILL_PACK", "4")
        assert len({base, two, _fingerprint(mp)[1]}) == 3
    finally:
        mp.undo()


def test_flat_buffer_limits_match_the_kernel_file():
    from vllm_neuron.utils import prefill_pack as P

    from ergo_neuron.kernels.prefill_flat import KEY_TILE, MAX_KEYS

    assert (P.FLAT_MAX_KEYS, P.FLAT_KEY_TILE) == (MAX_KEYS, KEY_TILE)

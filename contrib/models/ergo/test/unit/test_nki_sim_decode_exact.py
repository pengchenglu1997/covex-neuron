# SPDX-License-Identifier: Apache-2.0
"""NKI CPU simulator, target trn2 (LNC 2): our decode attention kernel (``kernels/decode_exact.py``).

The kernel loops over a work list that is exact to 512 slots per row and returns each rank's partial ``(o, m, l)``.
Here it runs in ``nki.simulate`` and is compared with

* a dense float64 numpy attention over the row's own keys (the page layout and the work list are rebuilt from the
  definition by hand), for BF16, FP8 and packed-FP8 pools;
* the torch version of the same contract (``partial_torch``);
* the whole decode path of several ranks (this file's multi-rank test): QKV, the kernel on every rank's shard of the KV
  of each request, the new token, the merge over the group, the output projection, against the numpy reference of
  ``test_nki_sim_decode_flat.py`` and against the library kernel's flat call on the same inputs.

Cases: lengths below, at and above a block (32), a sub-tile (128), an item (512) and a table edge; rows of very
different lengths in one call; an empty prior; a padded row (null table, nothing filled); batches of 1 to 32 rows.
The slots a row does not have (past its fill, pages past its table prefix, the null page) hold large finite values, so a
read that is not masked moves the result. The last tests plant the faults the loop could have (an item dropped, a mask
one slot late) and show the checks reject them.

What this shows: layout, index, mask and merge errors in the real kernel code. It does not show device compilation
(``test_nki_birsim_decode_exact.py``), device numerics, the DMA cost of the gathers or time.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

import ergo_neuron.decode_exact as DE  # noqa: E402
from ergo_neuron.kernels.decode_exact import decode_exact_kernel  # noqa: E402

BF16 = ml_dtypes.bfloat16
F8 = ml_dtypes.float8_e4m3  # the cache type of the kernels
D, H = 128, 8
BLOCK = 32
TABLE = 128  # pages per row: 4,096 local slots = 8 items of 512
POISON = 40.0
ATOL_O = 0.03  # on the normalised output (values of order 1); BF16 probabilities
ATOL_M = 2e-3


class Case:
    """One rank's pools and rows. ``lens`` are the filled local slots of each row; a length of -1 is a padded row."""

    def __init__(self, lens, kv="bf16", block=BLOCK, seed=0):
        self.lens, self.kv, self.block = [max(n, 0) for n in lens], kv, block
        self.padded = [n < 0 for n in lens]
        b = len(lens)
        rng = np.random.default_rng(seed + 7 * b + sum(self.lens))
        dt = BF16 if kv == "bf16" else F8
        nb = 1 + b * TABLE
        # every slot starts as poison, then the filled ones get the row's keys and values
        k = (rng.standard_normal((nb, block, D)) * POISON).astype(np.float32)
        v = (rng.standard_normal((nb, block, D)) * POISON).astype(np.float32)
        self.table = (1 + np.arange(b * TABLE).reshape(b, TABLE)).astype(np.int32)
        self.keys, self.vals = [], []
        for i, n in enumerate(self.lens):
            kr = (rng.standard_normal((n, D)) * 0.8).astype(np.float32)
            vr = rng.standard_normal((n, D)).astype(np.float32)
            cast = BF16 if kv == "bf16" else F8
            kr = kr.astype(cast).astype(np.float32)  # the cache holds the rounded values
            vr = vr.astype(cast).astype(np.float32)
            self.keys.append(kr)
            self.vals.append(vr)
            slots = np.arange(n)
            page, off = self.table[i, slots // block], slots % block
            k[page, off], v[page, off] = kr, vr
            if self.padded[i]:
                self.table[i] = 0  # the null page everywhere
        self.kp = k.astype(dt) if kv == "bf16" else np.clip(k, -200, 200).astype(dt)
        self.vp = v.astype(dt) if kv == "bf16" else np.clip(v, -200, 200).astype(dt)
        self.q = (rng.standard_normal((b, H, D)) * 0.3).astype(BF16)
        self.packed = kv == "fp8_packed"
        self.k_in = (
            self.kp.reshape(nb, block // 2, 2, D).transpose(0, 1, 3, 2).copy() if self.packed else self.kp
        )  # lane l of pair j is token 2 j + l

    def work(self, n_prg=2):
        return DE.work_list(torch.from_numpy(self.table), torch.tensor(self.lens), self.block, self.packed, n_prg)

    def simulate(self, n_prg=2, kidx=None, trips=None, as_bytes=False):
        """as_bytes: the pools go in as uint8, the dtype an FP8 cache is bound with in the graph."""
        k0, t0 = self.work(n_prg)
        kidx = k0 if kidx is None else kidx
        trips = t0 if trips is None else trips
        b = len(self.lens)
        lens = np.broadcast_to(np.array(self.lens, np.float32)[None], (H, b)).copy()
        k_in, vp = (self.k_in.view(np.uint8), self.vp.view(np.uint8)) if as_bytes else (self.k_in, self.vp)
        out = nki.simulate(decode_exact_kernel)(
            qT=np.ascontiguousarray(self.q.transpose(0, 2, 1)), K=k_in, V=vp, kidx=kidx.numpy(), lens=lens,
            trips=trips.numpy(), packed=self.packed,
        )
        return torch.from_numpy(np.asarray(out, np.float32).copy())  # [n_prg, B, H, D + 2]

    def dense(self, i):
        """Float64 attention of row ``i`` over its own keys -> (normalised o [H, D], m [H], l [H] against m)."""
        q = self.q[i].astype(np.float64)
        n = self.lens[i]
        if n == 0:
            return np.zeros((H, D)), np.full(H, DE.M_INIT), np.zeros(H)
        s = q @ self.keys[i].astype(np.float64).T
        m = np.maximum(s.max(-1), DE.M_INIT)
        p = np.exp(s - m[:, None])
        return (p @ self.vals[i].astype(np.float64)) / p.sum(-1, keepdims=True), m, p.sum(-1)


def check(case, out, atol=ATOL_O):
    """Merge the two programs' partials and compare every row with the dense attention. Returns the largest error."""
    o, m, l = DE.merge_programs(out)
    worst = 0.0
    for i in range(len(case.lens)):
        ro, rm, rl = case.dense(i)
        assert torch.isfinite(o[i]).all() and torch.isfinite(l[i]).all(), i
        np.testing.assert_allclose(m[i].numpy(), rm, atol=ATOL_M, err_msg=f"m of row {i}")
        np.testing.assert_allclose(l[i].numpy(), rl, rtol=2e-2, atol=1e-6, err_msg=f"l of row {i}")
        if case.lens[i]:
            got = (o[i] / l[i].unsqueeze(-1)).numpy()
            err = float(np.abs(got - ro).max())
            worst = max(worst, err)
            assert err < atol, (i, case.lens[i], err)
        else:
            assert (o[i] == 0).all() and (l[i] == 0).all() and (m[i] == DE.M_INIT).all(), i
    return worst


# lengths below, at and above a block (32), a sub-tile (128), an item (512) and the table (4,096)
EDGES = [0, 1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096]


@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_packed"])
def test_every_edge_in_one_batch(kv):
    case = Case(EDGES + [-1], kv)  # 22 lengths and a padded row
    check(case, case.simulate())


@pytest.mark.parametrize("lens", [[3, 4000, 70, 2500], [5000 - 904, 1, 2049, 0], [512] * 3, [1]])
def test_rows_of_very_different_lengths(lens):
    case = Case(lens)
    check(case, case.simulate())


@pytest.mark.parametrize("b", [1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32])
def test_batch_sizes_1_to_32(b):
    rng = np.random.default_rng(b)
    lens = [int(x) for x in rng.integers(0, 4097, b)]
    lens[0] = EDGES[b % len(EDGES)]
    case = Case(lens, seed=b)
    check(case, case.simulate())


@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_packed"])
def test_empty_prior_and_padded_rows(kv):
    case = Case([0, -1, 0, 300, -1], kv)
    out = case.simulate()
    check(case, out)
    o, m, l = DE.merge_programs(out)
    assert (l[[0, 1, 2, 4]] == 0).all() and (o[[0, 1, 2, 4]] == 0).all()


@pytest.mark.parametrize("block", [16, 64])
def test_other_page_sizes(block):
    case = Case([5, 130, 700, 1500], block=block)
    check(case, case.simulate())


@pytest.mark.parametrize("kv", ["fp8", "fp8_packed"])
def test_pools_bound_as_uint8_give_the_same_result(kv):
    """The kernel takes an FP8 cache as the bytes the graph input holds (uint8) and views them as FP8 after the load: the
    graph then has no FP8 view of the pool, which the device compiler would copy. The bytes are the same, so the result is
    bit for bit the one with FP8 pools."""
    case = Case([0, 1, 33, 520, 1100, 4096, -1], kv, seed=5)
    want = case.simulate()
    got = case.simulate(as_bytes=True)
    assert torch.equal(got, want)
    check(case, got)


def test_work_list_for_one_program():
    """One program takes every item of a row (the list a launch on one core would use)."""
    case = Case([100, 900, 0])
    k0, t0 = case.work(1)
    assert k0.shape[0] == 1 and t0[0].tolist() == [1, 2, 0]


def test_matches_the_torch_contract():
    case = Case([0, 1, 33, 520, 1100, 4096], seed=3)
    out = case.simulate()
    o, m, l = DE.merge_programs(out)
    ro, rm, rl = DE.partial_torch(
        torch.from_numpy(case.q.astype(np.float32)).to(torch.bfloat16),
        torch.from_numpy(case.k_in.astype(np.float32)).to(torch.bfloat16),
        torch.from_numpy(case.vp.astype(np.float32)).to(torch.bfloat16),
        torch.from_numpy(case.table), torch.tensor(case.lens), BLOCK, False,
    )
    torch.testing.assert_close(m, rm, atol=ATOL_M, rtol=0)
    torch.testing.assert_close(l, rl, atol=1e-6, rtol=2e-2)
    torch.testing.assert_close(o / l.clamp(min=1e-30).unsqueeze(-1), ro / rl.clamp(min=1e-30).unsqueeze(-1), atol=ATOL_O, rtol=0)


def test_reads_only_the_pages_the_rows_fill():
    """Every page past the last item a row runs holds NaN: a kernel that gathered one item too many would give NaN
    (the mask adds -1e30 to a NaN score, which stays NaN), so the result must equal the one without the NaN."""
    lens = [100, 600, 1300]
    a = Case(lens, seed=11)
    out_a = a.simulate()
    b = Case(lens, seed=11)
    for i, n in enumerate(lens):
        first_dead = -(-n // 512) * 512 // BLOCK  # first page of the first item the row does not run
        for page in b.table[i, first_dead:]:
            b.kp[page], b.vp[page] = BF16(np.nan), BF16(np.nan)
    out_b = b.simulate()
    assert torch.isfinite(out_b).all()
    torch.testing.assert_close(out_a, out_b)


# -- the planted faults ---------------------------------------------------------------------------


def test_a_dropped_item_is_rejected():
    case = Case([100, 2600, 1100])
    k0, t0 = case.work()
    bad = t0.clone()
    bad[:, 1] = bad[:, 1] - 1  # the long row loses a round on each core
    with pytest.raises(AssertionError):
        check(case, case.simulate(trips=bad))
    check(case, case.simulate())  # the same case with the right list passes


def test_a_mask_one_slot_late_is_rejected():
    """A row whose fill is one slot short of what the kernel is told: the kernel then reads one slot of poison."""
    case = Case([100, 513, 1000])
    out = case.simulate()
    check(case, out)
    lied = Case([100, 513, 1000])
    lied.lens = [100, 514, 1000]  # the kernel gets 514 for the middle row, whose slot 513 holds poison
    with pytest.raises(AssertionError):
        check(case, lied.simulate())


# -- the whole decode path of several ranks ----------------------------------------------------------


def _pipeline_outputs(case_flat, world):
    """Our path on the inputs of ``test_nki_sim_decode_flat._Case``: [W, B, H] like its ``reference()``."""
    import test_nki_sim_decode_flat as F

    b = len(case_flat.priors)
    state = F._local_state(case_flat.priors)
    x = case_flat.x[:, 0].astype(np.float32)
    k_new = x @ case_flat.wk.astype(np.float32)
    v_new = x @ case_flat.wv.astype(np.float32)
    parts = []
    for r in range(world):
        lf, owner = state[r]
        qs = np.stack([(x @ case_flat.wq[q].astype(np.float32)) * F.D**-0.5 for q in range(world)], 1)  # [B, world, D]
        kv = case_flat.kc[r], case_flat.vc[r]
        packed = case_flat.kv == "fp8_packed"
        n_prg = 2
        kidx, trips = DE.work_list(torch.from_numpy(case_flat.table), torch.from_numpy(lf.reshape(-1)), F.BLOCK, packed, n_prg)
        lens = np.broadcast_to(lf.reshape(1, b), (world, b)).copy()
        out = nki.simulate(decode_exact_kernel)(
            qT=np.ascontiguousarray(qs.astype(BF16).transpose(0, 2, 1)), K=kv[0], V=kv[1], kidx=kidx.numpy(), lens=lens,
            trips=trips.numpy(), packed=packed,
        )
        o, m, l = DE.merge_programs(torch.from_numpy(np.asarray(out, np.float32).copy()))
        score = torch.einsum("bhd,bd->bh", torch.from_numpy(qs.astype(BF16).astype(np.float32)), torch.from_numpy(k_new))
        parts.append(DE.add_new_token(o, m, l, score, torch.from_numpy(v_new), torch.from_numpy(owner.reshape(-1))))
    top = torch.stack([p[1] for p in parts]).amax(0)
    denom = sum(torch.exp(p[1] - top) * p[2] for p in parts)
    merged = sum(torch.exp(p[1] - top).unsqueeze(-1) * p[0] for p in parts) / denom.unsqueeze(-1)  # [B, world, D]
    return np.stack([merged[:, r].numpy() @ case_flat.wo[r].astype(np.float32) for r in range(world)])


@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_packed"])
@pytest.mark.parametrize(
    "priors,padded",
    [([5, 100, 2000], False), ([0, 7], False), ([4000, 600, 0], True)],
    ids=["short", "prior0", "padded"],
)
def test_four_ranks_equal_the_reference(priors, padded, kv):
    import test_nki_sim_decode_flat as F

    case = F._Case(priors, padded_last=padded, kv=kv)
    got = _pipeline_outputs(case, F.W)
    real = [i for i in range(len(priors)) if not (padded and i == len(priors) - 1)]
    np.testing.assert_allclose(got[:, real], case.reference()[:, real], atol=F.ATOL)


@pytest.mark.parametrize("kv", ["bf16", "fp8_packed"])
def test_four_ranks_equal_the_library_flat_call(kv):
    import test_nki_sim_decode_flat as F

    case = F._Case([5, 100, 2000], kv=kv)
    ours = _pipeline_outputs(case, F.W)
    lib = case.run("flat", bound=F._bound(case.priors))
    np.testing.assert_allclose(ours, lib, atol=F.ATOL)


# -- the device wrapper (chunks of rows, the two cores' partials) ---------------------------------------


def _np(t):
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(BF16)
    if t.dtype in (torch.float8_e4m3fn,):
        return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
    return t.contiguous().numpy()


class SimNki:
    """Stands in for ``wrap_nki(kernel)[grid]``: runs the kernel in ``nki.simulate`` on numpy copies."""

    def __init__(self, kernel, calls):
        self.kernel, self.calls = kernel, calls

    def __getitem__(self, grid):
        return self

    def __call__(self, **kw):
        self.calls.append(kw["qT"].shape[0])
        out = nki.simulate(self.kernel)(**{k: (_np(v) if torch.is_tensor(v) else v) for k, v in kw.items()})
        return torch.from_numpy(np.asarray(out, np.float32).copy())


@pytest.mark.parametrize("kv", ["bf16", "fp8_packed"])
def test_wrapper_runs_rows_in_chunks_and_matches_torch(monkeypatch, kv):
    import libtorch_neuronx_lite.nki.nki_hop as hop

    calls = []
    monkeypatch.setattr(hop, "wrap_nki", lambda kernel: SimNki(kernel, calls))
    monkeypatch.setattr(DE, "MAX_ROWS", 3)
    case = Case([0, 70, 600, 1200, 33, 2100, 5, 513], kv=kv, seed=5)
    packed = case.packed
    kp = torch.from_numpy(case.k_in.astype(np.float32)).to(torch.float8_e4m3fn if kv != "bf16" else torch.bfloat16)
    vp = torch.from_numpy(case.vp.astype(np.float32)).to(torch.float8_e4m3fn if kv != "bf16" else torch.bfloat16)
    qs = torch.from_numpy(case.q.astype(np.float32)).to(torch.bfloat16)
    table, filled = torch.from_numpy(case.table), torch.tensor(case.lens)
    o, m, l = DE.partial_kernel(qs, kp, vp, table, filled, BLOCK, packed)
    assert calls == [3, 3, 2]
    ro, rm, rl = DE.partial_torch(qs, kp, vp, table, filled, BLOCK, packed)
    torch.testing.assert_close(m, rm, atol=ATOL_M, rtol=0)
    torch.testing.assert_close(l, rl, atol=1e-6, rtol=2e-2)
    torch.testing.assert_close(o / l.clamp(min=1e-30).unsqueeze(-1), ro / rl.clamp(min=1e-30).unsqueeze(-1), atol=ATOL_O, rtol=0)

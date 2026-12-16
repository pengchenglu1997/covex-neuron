"""NKI simulator check of the K write kernel (kernels/kv_write.py) against the torch write it replaces.

The reference is ``_write_packed_k_bytes_one_pass`` (the one-pass write of a decode step) on the same bytes: every byte of
every page above the null page must be the same afterwards. Padding rows and rows of a DCP rank that does not own the token
(slot -1) are skipped by the kernel; the torch write points them at the null page and puts its stored bytes back, so the
null page is the same too.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

import ergo_neuron.model as M  # noqa: E402
from ergo_neuron.kernels.kv_write import kv_write_packed_k_kernel  # noqa: E402

D, BLOCK, PAGES = 128, 32, 40


def _torch_write(pool, rows, slots):
    """The torch one-pass write of rows to ``slots`` (page * BLOCK + position, -1 = not written) on a copy of ``pool``."""
    out = pool.clone()
    slots = torch.as_tensor(slots, dtype=torch.long)
    blocks = torch.where(slots >= 0, slots // BLOCK, torch.zeros_like(slots))
    pos = torch.where(slots >= 0, slots % BLOCK, torch.zeros_like(slots))
    heads = torch.zeros_like(blocks)
    M._write_packed_k_bytes_one_pass(out.view(PAGES, 1, BLOCK // 2, D, 2), rows, blocks, heads, pos)
    return out


def _case(slots, seed=0):
    rng = np.random.default_rng(seed)
    pool = torch.from_numpy(rng.integers(0, 256, (PAGES, BLOCK // 2, D, 2), dtype=np.uint8))
    rows = torch.from_numpy(rng.integers(0, 256, (len(slots), D), dtype=np.uint8))
    return pool, rows


def _run(pool, rows, slots, n_prg=2):
    k = pool.numpy().copy()
    nki.simulate(kv_write_packed_k_kernel)(
        K=k, k_new=rows.numpy(), slot=np.array(slots, dtype=np.int32).reshape(-1, 1)
    )
    return torch.from_numpy(k)


def _distinct_slots(n, seed):
    """n slots of n different pages (one row per request), a random position in each page."""
    rng = np.random.default_rng(seed)
    pages = rng.choice(np.arange(1, PAGES), n, replace=False)
    return [int(p) * BLOCK + int(rng.integers(0, BLOCK)) for p in pages]


@pytest.mark.parametrize("n", [1, 2, 3, 8, 17])
def test_rows_land_in_their_lane_and_keep_the_other(n):
    slots = _distinct_slots(n, n)
    pool, rows = _case(slots, n)
    got = _run(pool, rows, slots)
    assert torch.equal(got, _torch_write(pool, rows, slots))


def test_the_pool_with_its_head_dimension_as_bound():
    """The model passes the pool as bound, [pages, 1, block / 2, D, 2]: the same bytes change."""
    slots = _distinct_slots(5, 11)
    pool, rows = _case(slots, 11)
    k = pool.numpy().copy().reshape(PAGES, 1, BLOCK // 2, D, 2)
    nki.simulate(kv_write_packed_k_kernel)(K=k, k_new=rows.numpy(), slot=np.array(slots, dtype=np.int32).reshape(-1, 1))
    assert torch.equal(torch.from_numpy(k).reshape(pool.shape), _torch_write(pool, rows, slots))


def test_both_parities_in_one_call():
    slots = [1 * BLOCK + 4, 2 * BLOCK + 5, 3 * BLOCK + 30, 4 * BLOCK + 31]  # even, odd, even, odd
    pool, rows = _case(slots, 7)
    got = _run(pool, rows, slots)
    assert torch.equal(got, _torch_write(pool, rows, slots))
    # one byte lane of the four slots changed, nothing else
    assert int((got != pool).sum()) <= 4 * D


def test_dead_rows_change_nothing():
    slots = [-1, 3 * BLOCK + 9, -1, -1, 5 * BLOCK + 2]
    pool, rows = _case(slots, 3)
    got = _run(pool, rows, slots)
    assert torch.equal(got[1:], _torch_write(pool, rows, slots)[1:])  # above the null page: as the torch write
    assert torch.equal(got[0], pool[0])  # the null page is left alone
    want = pool.clone()
    for i, s in enumerate(slots):
        if s >= 0:
            want[s // BLOCK, (s % BLOCK) // 2, :, s % 2] = rows[i]
    assert torch.equal(got, want)


def test_an_all_dead_call_is_a_no_op():
    slots = [-1, -1, -1]
    pool, rows = _case(slots, 4)
    assert torch.equal(_run(pool, rows, slots), pool)


def test_more_rows_than_a_tile():
    n = 130
    slots = [int(p) * BLOCK + (7 * int(p)) % BLOCK for p in range(1, PAGES)] * 4
    slots = slots[:n]
    # a slot may appear once: give the extra rows their own page by spreading over positions of distinct pages
    slots = [(1 + i % (PAGES - 1)) * BLOCK + (i // (PAGES - 1)) * 2 + (i % 2) for i in range(n)]
    pool, rows = _case(slots, 5)
    want = pool.clone()
    for i, s in enumerate(slots):
        want[s // BLOCK, (s % BLOCK) // 2, :, s % 2] = rows[i]
    assert torch.equal(_run(pool, rows, slots), want)


def test_the_two_bytes_of_a_slot_from_two_calls():
    """A later step writes the other lane of the slot: both bytes stay."""
    pool, rows = _case([2 * BLOCK + 6], 8)
    first = _run(pool, rows, [2 * BLOCK + 6])
    second = _run(first, rows[:1] + 1, [2 * BLOCK + 7])
    assert torch.equal(second[2, 3, :, 0], rows[0])
    assert torch.equal(second[2, 3, :, 1], rows[0] + 1)


def test_edge_slots_in_a_pool_bound_as_fp8():
    """The model binds the pool as FP8, 5-D: the first and the last page, the first and last slot of a page, both lanes."""
    import ml_dtypes

    slots = [1 * BLOCK + 0, (PAGES - 1) * BLOCK + BLOCK - 1, 7 * BLOCK + BLOCK - 2, 9 * BLOCK + 1, (PAGES - 2) * BLOCK + 0]
    pool, rows = _case(slots, 21)
    k = pool.numpy().copy().reshape(PAGES, 1, BLOCK // 2, D, 2).view(ml_dtypes.float8_e4m3fn)
    nki.simulate(kv_write_packed_k_kernel)(K=k, k_new=rows.numpy(), slot=np.array(slots, dtype=np.int32).reshape(-1, 1))
    got = torch.from_numpy(k.view(np.uint8).reshape(pool.shape))
    assert torch.equal(got, _torch_write(pool, rows, slots))
    assert torch.equal(got[0], pool[0])


_LAUNCHES = []


def _simulated_wrap_nki(kernel):
    """Stands for ``wrap_nki``: ``wrap(kernel)[lnc](**tensors)`` runs the kernel in the simulator on the bytes of the
    tensors, in place."""
    import ml_dtypes

    class _Launch:
        def __getitem__(self, lnc):
            def run(**tensors):
                _LAUNCHES.append(kernel)
                args = {}
                for name, t in tensors.items():
                    fp8 = t.dtype == torch.float8_e4m3fn
                    arr = t.view(torch.uint8).numpy() if fp8 else t.numpy()
                    args[name] = arr.view(ml_dtypes.float8_e4m3fn) if fp8 else arr
                nki.simulate(kernel)(**args)

            return run

    return _Launch()


def _model_write(use_kernel, monkeypatch, slot_mapping, seed):
    """``ErgoAttention._write_kv`` of a decode step on a plain FP8 packed pool, through the kernel or the torch write."""
    import libtorch_neuronx_lite.nki.nki_hop as hop
    import vllm_neuron.utils.neuron_utils as NU

    monkeypatch.setattr(NU, "can_run_kernel", lambda *a, **kw: use_kernel)
    monkeypatch.setattr(hop, "wrap_nki", _simulated_wrap_nki)
    pool, _ = _case([0], seed)
    k = pool.view(torch.float8_e4m3fn).reshape(PAGES, 1, BLOCK // 2, D, 2).clone()
    v = torch.zeros(PAGES, 1, BLOCK, D, dtype=torch.float8_e4m3fn)
    a = M.ErgoAttention.__new__(M.ErgoAttention)
    torch.nn.Module.__init__(a)
    a._kv_view, a.k_cache, a.v_cache, a.fp8_packed = None, k, v, True
    a.num_kv_heads_per_rank, a.head_dim, a.sliding_window = 1, D, None
    a.k_scale = a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(seed)
    rows = (torch.randn(len(slot_mapping), 1, D, generator=g) * 3).bfloat16()
    a._write_kv(rows, rows, torch.tensor(slot_mapping), BLOCK, prescaled=True, one_row_per_slot=True)
    return a.k_cache.view(torch.uint8).clone(), a.v_cache.view(torch.uint8).clone()


def test_the_model_write_through_the_kernel_leaves_the_same_cache_as_the_torch_write(monkeypatch):
    """Every byte of K and V after ``_write_kv``: first and last page, both lanes, several rows, padding rows (-1 and the
    null page) in between. The kernel path is the simulator on the pool as bound (FP8, 5-D)."""
    slot_mapping = [BLOCK + 0, -1, (PAGES - 1) * BLOCK + BLOCK - 1, 5 * BLOCK + 6, 0, 12 * BLOCK + 7, (PAGES - 2) * BLOCK + 2]
    _LAUNCHES.clear()
    want_k, want_v = _model_write(False, monkeypatch, slot_mapping, 5)
    assert _LAUNCHES == []  # the reference is the torch write
    got_k, got_v = _model_write(True, monkeypatch, slot_mapping, 5)
    assert len(_LAUNCHES) == 1  # one launch of the kernel for the step
    assert torch.equal(got_k, want_k)
    assert torch.equal(got_v, want_v)
    start_k, _ = _model_write(True, monkeypatch, [-1, -1], 5)  # all rows dead: the pool as it was
    assert not torch.equal(got_k, start_k)


def test_a_pool_past_the_slot_limit_keeps_the_torch_write(monkeypatch):
    import types

    import vllm_neuron.utils.neuron_utils as NU

    monkeypatch.setattr(NU, "can_run_kernel", lambda *a, **kw: True)

    def layer(pages):
        pool = torch.empty(pages, 1, BLOCK // 2, 128, 2, dtype=torch.float8_e4m3fn, device="meta")
        return types.SimpleNamespace(k_cache=pool, sliding_window=None)

    limit = (1 << 24) // BLOCK
    assert M.ErgoAttention._k_write_by_kernel(layer(limit - 1), None, 1)
    assert not M.ErgoAttention._k_write_by_kernel(layer(limit), None, 1)


def test_the_switch_is_in_the_compile_cache_key_only_while_off(monkeypatch):
    from vllm_neuron.vllm import inductor_cache as IC

    name = "VLLM_NEURON_ERGO_KV_WRITE_KERNEL"
    monkeypatch.delenv(name, raising=False)
    assert name not in IC._model_graph_switches()
    monkeypatch.setenv(name, "1")
    assert name not in IC._model_graph_switches()
    monkeypatch.setenv(name, "0")
    assert IC._model_graph_switches()[name] == "0"


@pytest.mark.parametrize("n", [2, 3, 4, 17, 128, 130])
def test_two_cores_write_what_one_core_writes(monkeypatch, n):
    """The two cores of a pair run the kernel on the same pool, each its half of the rows (all rows on core 0 when the count
    is odd). Run the program once per core on one pool: every row lands once, whichever core goes first."""
    import ergo_neuron.kernels.kv_write as KW

    slots = [(1 + i % (PAGES - 1)) * BLOCK + (i // (PAGES - 1)) * 2 + (i % 2) for i in range(n)]
    pool, rows = _case(slots, n)
    want = _run(pool, rows, slots)
    assert not torch.equal(want, pool)
    monkeypatch.setattr(KW.nl, "num_programs", lambda axes=0: 2)
    for order in ((0, 1), (1, 0)):
        k = pool
        for core in order:
            monkeypatch.setattr(KW.nl, "program_id", lambda axis=0, core=core: core)
            k = _run(k, rows, slots)
        assert torch.equal(k, want)

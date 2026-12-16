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

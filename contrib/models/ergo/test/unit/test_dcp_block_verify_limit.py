# SPDX-License-Identifier: Apache-2.0
"""Before start-up: no DCP decode kernel call of a block verify step (K01) outgrows one batch tile.

test_dcp_kernel_row_limit.py holds the same rule for one-token rows. With ``VLLM_NEURON_ERGO_VERIFY_ATTN=block`` a call
takes requests of S = K + 1 query tokens, so the kernel's per-request cost (8 bytes x q_head x s_active x tile) and its
batch-sharding test (bs x q_head x s_active >= 128) both scale with S. ``dcp_row_chunks(..., s_active=S)`` must agree
with nkilib's own is_batch_sharded / uses_batch_tiling for every request count, so the CP softmax-stats export never
sees a batch-tiled call (the 2026-12-12 trace failure).
"""

import pytest
from ergo_neuron.model import (
    _kernel_call_fits_one_tile,
    dcp_row_chunks,
    dcp_rows_per_kernel_call,
)
from test_dcp_kernel_row_limit import (  # the kernel's rule: nkilib where installed, else a copy of nkilib 2.34
    LOCAL_SLOTS,
    NUM_SEQS,
    PMAX,
    Q_HEADS,
    SOURCE,
    _fa_tile,
    is_batch_sharded,
    uses_batch_tiling,
)

S_VALUES = [2, 4, 8]  # K = 1, 3, 7


def _tiled(requests, s_prior, s_active, qk_swapped):
    sharded = is_batch_sharded(requests, Q_HEADS, s_active, s_prior, PMAX)
    per_core = requests // 2 if sharded else requests
    s_local = s_prior if sharded else s_prior // 2
    tiled, tile = uses_batch_tiling(
        per_core, Q_HEADS, s_active, _fa_tile(s_local), True, 2, qk_swapped=qk_swapped
    )
    tile = min(tile, per_core)
    bqs = per_core * Q_HEADS * s_active
    dst = (min(bqs, PMAX), -(-bqs // PMAX))  # attention_block_tkg's CP stats buffer: the whole per-core batch
    src_n = tile * Q_HEADS * s_active
    src = (min(src_n, PMAX), -(-src_n // PMAX))  # one batch tile's running stats
    return tiled, src, dst


@pytest.mark.parametrize("qk_swapped", [False, True])
@pytest.mark.parametrize("s_prior", LOCAL_SLOTS)
@pytest.mark.parametrize("s_active", S_VALUES)
@pytest.mark.parametrize("num_seqs", NUM_SEQS)
def test_every_block_verify_call_fits_one_batch_tile(num_seqs, s_active, s_prior, qk_swapped):
    chunks = dcp_row_chunks(num_seqs, Q_HEADS, s_prior, s_active=s_active)
    assert sum(chunks) == num_seqs
    assert max(chunks) <= dcp_rows_per_kernel_call(Q_HEADS, s_prior, s_active=s_active)
    for n in chunks:
        tiled, src, dst = _tiled(n, s_prior, s_active, qk_swapped)
        assert not tiled and src == dst, f"{SOURCE}: a call of {n} requests x {s_active} tokens is batch-tiled ({src} vs {dst})"


@pytest.mark.parametrize("s_active", S_VALUES)
@pytest.mark.parametrize("requests", range(1, 65))
def test_the_model_rule_matches_the_kernel_rule(requests, s_active):
    for s_prior in LOCAL_SLOTS:
        tiled = any(_tiled(requests, s_prior, s_active, swap)[0] for swap in (False, True))
        assert _kernel_call_fits_one_tile(requests, Q_HEADS, s_prior, s_active) == (not tiled), (
            SOURCE, requests, s_active, s_prior,
        )


def test_the_checker_can_fail():
    """Self-check: 32 requests x 8 tokens in one call is batch-tiled at 65,536 slots, so a planner that returned one
    call would be rejected by the rule above."""
    tiled, src, dst = _tiled(32, 65536, 8, qk_swapped=False)
    assert tiled and src != dst, (SOURCE, src, dst)


def test_collective_calls_per_layer_rows_and_block():
    """Kernel calls (each runs 3 CP collectives: Q gather, softmax stats, output) per global layer of a verify step.

    Printed with -s; asserted: block never needs more calls than rows, and never fewer than one."""
    table = []
    for s_prior in LOCAL_SLOTS:
        for num_seqs in NUM_SEQS:
            for s in (4, 8):
                rows = len(dcp_row_chunks(num_seqs * s, Q_HEADS, s_prior))
                block = len(dcp_row_chunks(num_seqs, Q_HEADS, s_prior, s_active=s))
                table.append((s_prior, num_seqs, s, rows, block))
                assert 1 <= block <= rows, (s_prior, num_seqs, s, rows, block)
    print("local_slots num_seqs S calls_rows calls_block")
    for row in table:
        print(*row)

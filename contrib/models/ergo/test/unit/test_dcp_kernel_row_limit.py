# SPDX-License-Identifier: Apache-2.0
"""Before start-up: no DCP decode kernel call of a speculative verify step outgrows one batch tile.

On trn2 (2026-12-12, DSpark K = 7, max-num-seqs 32) the trace failed in nkilib's attention_block_tkg with
"tensor_copy src and dst must have the same number of elements per partition: src has 2 (shape (128, 2)), dst has 8
(shape (128, 8))": 256 verify rows in one call, 128 per core, batch-tiled in tiles of 32, while the DCP softmax-stats
export holds the whole per-core batch. Here the kernel's own rule decides: nkilib's is_batch_sharded and
uses_batch_tiling where nkilib is installed (the device venv, so G0 runs this on the box), otherwise a copy of them
from nkilib 2.34 (src/nkilib_src/nkilib/core/attention/attention_tkg_utils.py).
"""

import pytest
from ergo_neuron.model import (
    _kernel_call_fits_one_tile,
    dcp_row_chunks,
    dcp_rows_per_kernel_call,
)

PMAX = 128
Q_HEADS = (
    8  # Ergo at TP 64, DCP 8: one query head per rank, eight after the DCP all-to-all
)
LOCAL_SLOTS = [
    65536,
    262144,
]  # local KV slots of the decode ctx buckets (block table columns x 32)
NUM_SEQS = [1, 2, 4, 8, 16, 32]

try:  # the device venv
    from nkilib.core.attention.attention_tkg_utils import (
        is_batch_sharded,
        uses_batch_tiling,
    )

    SOURCE = "nkilib"
except ImportError:  # copied from nkilib 2.34
    SOURCE = "copy of nkilib 2.34"
    _BATCH_TILE_SBUF_BUDGET = 16 * 1024 * 1024

    def is_batch_sharded(bs, q_head, s_active, curr_sprior, p_max, fuse_rope=False):
        if fuse_rope:
            return False
        return (bs % 2 == 0) and (
            bs * q_head * s_active >= p_max or curr_sprior <= 2 * p_max
        )

    def uses_batch_tiling(
        bs_per_nc,
        q_head,
        s_active,
        fa_tile_s_prior,
        is_auto_alloc,
        dtype_size,
        qk_swapped=False,
    ):
        bytes_per_element = 10 if dtype_size == 4 else 8
        per_batch_cost = bytes_per_element * q_head * s_active * fa_tile_s_prior
        if per_batch_cost == 0:
            return (False, bs_per_nc)
        max_tile_bs = _BATCH_TILE_SBUF_BUDGET // per_batch_cost
        if is_auto_alloc:
            max_tile_bs = max(max_tile_bs, 1)
        assert max_tile_bs >= 1
        max_tile_bs = min(bs_per_nc, max_tile_bs)
        if qk_swapped:
            col = max(1, PMAX // (q_head * s_active))
            max_tile_bs = max((max_tile_bs // col) * col, col)
        return (max_tile_bs < bs_per_nc, max_tile_bs)


def _fa_tile(s_prior):
    return min(s_prior, 8192)  # uses_flash_attention: the FA tile is 8K above 8K prior slots


def _tiled(rows, s_prior, qk_swapped):
    """Whether the kernel batch-tiles one call of `rows` one-token rows (LNC 2), and the stats shapes involved."""
    sharded = is_batch_sharded(rows, Q_HEADS, 1, s_prior, PMAX)
    per_core = rows // 2 if sharded else rows
    s_local = s_prior if sharded else s_prior // 2
    tiled, tile = uses_batch_tiling(
        per_core, Q_HEADS, 1, _fa_tile(s_local), True, 2, qk_swapped=qk_swapped
    )
    tile = min(
        tile, per_core
    )  # the QK-swap rounding can name a tile above a small batch; the loop runs it whole
    bqs = per_core * Q_HEADS
    dst = (
        min(bqs, PMAX),
        -(-bqs // PMAX),
    )  # attention_block_tkg's CP stats buffer: the whole per-core batch
    src = (
        min(tile * Q_HEADS, PMAX),
        -(-(tile * Q_HEADS) // PMAX),
    )  # one batch tile's running stats
    return tiled, src, dst


def test_the_device_failure_is_one_call_of_256_rows():
    tiled, src, dst = _tiled(256, 65536, qk_swapped=False)
    assert tiled and src == (128, 2) and dst == (128, 8), (SOURCE, src, dst)


@pytest.mark.parametrize("qk_swapped", [False, True])
@pytest.mark.parametrize("s_prior", LOCAL_SLOTS)
@pytest.mark.parametrize("k", [1, 3, 7, 8])
@pytest.mark.parametrize("num_seqs", NUM_SEQS)
def test_every_verify_call_fits_one_batch_tile(num_seqs, k, s_prior, qk_swapped):
    rows = num_seqs * (k + 1)
    chunks = dcp_row_chunks(rows, Q_HEADS, s_prior)
    assert sum(chunks) == rows and max(chunks) <= dcp_rows_per_kernel_call(
        Q_HEADS, s_prior
    )
    for n in chunks:
        tiled, src, dst = _tiled(n, s_prior, qk_swapped)
        assert not tiled and src == dst, (
            f"{SOURCE}: a call of {n} rows is batch-tiled (stats {src} vs {dst})"
        )


@pytest.mark.parametrize("rows", range(1, 257))
def test_the_model_rule_matches_the_kernel_rule(rows):
    """dcp_row_chunks decides with a copy of the kernel's rule; it must agree with nkilib for every row count."""
    for s_prior in LOCAL_SLOTS:
        tiled = any(_tiled(rows, s_prior, swap)[0] for swap in (False, True))
        assert _kernel_call_fits_one_tile(rows, Q_HEADS, s_prior) == (not tiled), (
            SOURCE,
            rows,
            s_prior,
        )


def test_plain_decode_stays_one_call():
    """Without speculation a step has at most max-num-seqs (32) rows: one call, as before."""
    assert all(
        dcp_row_chunks(n, Q_HEADS, s) == [n] for n in NUM_SEQS for s in LOCAL_SLOTS
    )

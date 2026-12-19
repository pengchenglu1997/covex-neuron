# SPDX-License-Identifier: Apache-2.0
"""Bit-exact parity tests for power-of-2 bitwise index math and decode bucket 12 support."""

from types import SimpleNamespace

import pytest
import torch

from contrib.models.ergo.src.dcp_rows import _dcp_row_state, _kernel_call_fits_one_tile, dcp_row_chunks
from contrib.models.ergo.src.fp8_kv_write import (
    _decode_write_index,
    _write_packed_k_bytes,
    _write_packed_k_bytes_lane_scatter,
    _write_packed_k_bytes_one_pass,
    _write_packed_k_words,
)
from vllm_neuron.functional.attention.attention_decode import packed_fp8_viable_for_bucket
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.bucket_utils import validate_num_seqs_buckets


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("block_size", [1, 2, 16, 32, 64, 128, 24])
def test_paged_slot_indices_bit_exact(dtype, block_size):
    num_blocks = 128
    max_slot = num_blocks * block_size
    slots = torch.tensor(
        [-5, -1, 0, 1, block_size - 1, block_size, block_size + 1, max_slot - 1, max_slot, max_slot + 99],
        dtype=dtype,
    )
    blocks, pos = paged_slot_indices(slots, block_size, num_blocks)
    safe = torch.where((slots < 0) | (slots >= max_slot), torch.zeros_like(slots), slots)
    assert blocks.dtype == dtype and pos.dtype == dtype
    assert torch.equal(blocks, safe // block_size)
    assert torch.equal(pos, safe % block_size)


@pytest.mark.parametrize("block_size,W", [(32, 8), (16, 4), (32, 1), (24, 6)])
def test_dcp_row_state_bit_exact(block_size, W):
    positions = torch.tensor(
        [0, 1, 31, 32, 33, 95, 96, 100, 255, 256, 257, 4095, 65536, 524287],
        dtype=torch.int64,
    )
    B, S = positions.shape[0], 1
    vblock = block_size * W
    for rank in range(W):
        grp = SimpleNamespace(rank_in_group_tensor=torch.tensor(rank, dtype=torch.int32))
        lf, own = _dcp_row_state(positions, B, S, block_size, W, grp)
        # Reference float32 division + remainder formula
        n = positions.view(B, S)[:, 0:1].to(torch.float32)
        R = float(rank)
        full = torch.div(n, vblock, rounding_mode="trunc")
        rem = n - full * vblock
        lf_ref = full * block_size + torch.clamp(rem - R * block_size, min=0, max=block_size)
        own_ref = (torch.div(rem, block_size, rounding_mode="trunc") % W == R).float()
        assert torch.equal(lf, lf_ref)
        assert torch.equal(own, own_ref)


def test_fp8_kv_write_bitwise_parity():
    num_blocks, nkh, block_size, D = 8, 1, 32, 16
    slots = torch.tensor([32, 33, 64, 65, 97, -1, 128, 159], dtype=torch.int64)
    blocks, pos = paged_slot_indices(slots, block_size, num_blocks)
    heads = torch.zeros_like(blocks)
    rows_u8 = torch.randint(1, 200, (slots.shape[0], D), dtype=torch.uint8)

    # Two-pass bytes vs words
    k_bytes = torch.zeros((num_blocks, nkh, block_size // 2, D, 2), dtype=torch.uint8)
    _write_packed_k_bytes(k_bytes, rows_u8, blocks, heads, pos)
    k_words = torch.zeros((num_blocks, nkh, block_size // 2, D), dtype=torch.bfloat16)
    _write_packed_k_words(k_words, rows_u8.view(torch.float8_e4m3fn), blocks, heads, pos)
    assert torch.equal(k_bytes, k_words.unsqueeze(-1).view(torch.uint8))

    # Distinct-slot decode rows: two-pass == one-pass == lane-scatter on blocks > 0
    dec_slots = torch.tensor([32, 65, 96, 129, -1, 191], dtype=torch.int64)
    db, dp = paged_slot_indices(dec_slots, block_size, num_blocks)
    dh = torch.zeros_like(db)
    drows = torch.randint(1, 200, (dec_slots.shape[0], D), dtype=torch.uint8)
    k1 = torch.zeros((num_blocks, nkh, block_size // 2, D, 2), dtype=torch.uint8)
    k2 = torch.zeros_like(k1)
    k3 = torch.zeros_like(k1)
    _write_packed_k_bytes(k1, drows, db, dh, dp)
    _write_packed_k_bytes_one_pass(k2, drows, db, dh, dp)
    pre = _decode_write_index(dec_slots, block_size, num_blocks, nkh, dec_slots.device)
    _write_packed_k_bytes_lane_scatter(k3, drows, db, dh, dp, pre=pre)
    assert torch.equal(k1[1:], k2[1:])
    assert torch.equal(k1[1:], k3[1:])


def test_decode_bucket_12_supported_across_ergo_paths():
    for buckets in ([1, 4, 8, 12, 16, 32], [1, 2, 4, 8, 12, 16, 32], [8, 12, 16, 24]):
        assert validate_num_seqs_buckets(buckets, max_num_seqs=max(buckets)) == buckets

    for q_heads, s_prior in ((1, 4096), (8, 65536), (8, 262144), (8, 524288)):
        assert _kernel_call_fits_one_tile(12, q_heads, s_prior, 1) is True
        assert dcp_row_chunks(12, q_heads, s_prior, 1) == [12]

    for nb in (2048, 8192, 16384):
        assert packed_fp8_viable_for_bucket(12, 32, nb, 8, 1) is True
        assert packed_fp8_viable_for_bucket(14, 32, nb, 8, 1) is True
    # Both bucket 12 (96 < 128) and bucket 14 (112 < 128) stay strictly below _BOUND_Q_ROWS_LIMIT=128
    # and run in ONE single fused attention_block_tkg call (unlike bucket 16 which splits into [8, 8]).
    from contrib.models.ergo.src.attention import _BOUND_Q_ROWS_LIMIT
    for b in (12, 14):
        assert b % 2 == 0
        assert b * 8 < _BOUND_Q_ROWS_LIMIT
        for s_prior in (1024, 16384, 32768, 65536):
            assert _kernel_call_fits_one_tile(b, 8, s_prior, 1) is True
            assert dcp_row_chunks(b, 8, s_prior, 1) == [b]


@pytest.mark.parametrize("T", [1, 12, 16, 32, 256])
def test_local_dense_routing_bit_exact_with_scatter_and_slice(T):
    from contrib.models.ergo.src.moe import dense_routing, local_dense_routing

    E, world, k = 256, 64, 8
    El = E // world
    g = torch.Generator().manual_seed(T * 13)
    logits = torch.randn((T, E), generator=g)
    vals, ids = torch.topk(logits, k, dim=-1)
    weights = torch.softmax(vals, dim=-1)
    full = dense_routing(weights, ids, E)
    for r in (0, 1, 7, 31, 63):
        grp = SimpleNamespace(
            world_size=world,
            rank_in_group=r,
            rank_in_group_tensor=torch.tensor([r], dtype=torch.int32),
        )
        got = local_dense_routing(weights, ids, El, grp)
        want = full[:, r * El : (r + 1) * El]
        assert got.dtype == want.dtype == torch.float32
        assert torch.equal(got, want)


def test_hoisted_slot_index_called_once_per_group_on_bf16_and_prefill(monkeypatch):
    import torch.nn as nn
    import contrib.models.ergo.src.attention as A

    nb, h, bs, d = 16, 1, 32, 128

    def _bf16_layer():
        a = A.ErgoAttention.__new__(A.ErgoAttention)
        nn.Module.__init__(a)
        a.num_kv_heads_per_rank, a.head_dim = h, d
        a.sliding_window = 1024
        a._kv_view = None
        a.fp8_packed = False
        a.k_cache = torch.zeros(nb, h, bs, d, dtype=torch.bfloat16)
        a.v_cache = torch.zeros(nb, h, bs, d, dtype=torch.bfloat16)
        return a

    calls = []
    orig = A.paged_slot_indices
    monkeypatch.setattr(A, "paged_slot_indices", lambda *args: calls.append(args) or orig(*args))

    layers = [_bf16_layer() for _ in range(8)]
    slots = torch.tensor([1 * bs + 3, 2 * bs + 7, -1, 5 * bs + 31], dtype=torch.int64)
    md = {"slot_mapping": slots, "block_size": bs}
    k = torch.randn(1, 4, d, dtype=torch.bfloat16)
    v = torch.randn(1, 4, d, dtype=torch.bfloat16)

    for layer in layers:
        layer._decode_write(k, v, md, slots, bs, 1, fp8_kv=False)
    assert len(calls) == 1, f"expected 1 paged_slot_indices call across 8 sliding layers, got {len(calls)}"

    ref = _bf16_layer()
    ref._write_kv(k, v, slots, bs, prescaled=False, one_row_per_slot=True)
    for layer in layers:
        assert torch.equal(layer.k_cache, ref.k_cache)
        assert torch.equal(layer.v_cache, ref.v_cache)


# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Ergo's packed FP8 KV cache: the K write and both prefill read paths.

The torch fallbacks run here (no Neuron device). They read the packed cache the
way the kernels do, so a wrong layout or a wrong scale shows up as a mismatch.
"""

import math
import types

import pytest
import torch

import vllm_neuron.functional as NF
from ergo_neuron.model import ErgoAttention
from vllm_neuron.functional.attention.attention_decode import _unswizzle_packed_k
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

FP8 = torch.float8_e4m3fn
BLOCK = 32
D = 128
NUM_BLOCKS = 12


def _attn(packed: bool, fp8: bool, scale: float = 1.0, block=BLOCK, num_blocks=NUM_BLOCKS):
    """The parts of ErgoAttention that _write_kv reads, with empty caches."""
    dtype = FP8 if fp8 else torch.bfloat16
    k_shape = (num_blocks, 1, block // 2, D, 2) if packed else (num_blocks, 1, block, D)
    return types.SimpleNamespace(
        num_kv_heads_per_rank=1,
        head_dim=D,
        k_cache=torch.zeros(k_shape, dtype=dtype),
        v_cache=torch.zeros(num_blocks, 1, block, D, dtype=dtype),
        k_scale=torch.full((1, 1), scale, dtype=torch.bfloat16),
        v_scale=torch.full((1, 1), scale, dtype=torch.bfloat16),
        fp8_packed=packed,
    )


def _write(attn, k, v, slots, prescaled=False, block=BLOCK):
    ErgoAttention._write_kv(attn, k.unsqueeze(0), v.unsqueeze(0), slots, block, prescaled)


def _slots(block, start, n, block_size=BLOCK):
    return torch.arange(start, start + n) + block * block_size


def _bytes(t):
    return t.contiguous().view(torch.uint8)


def test_packed_write_matches_plain_layout():
    """Prefill chunks with odd starts, a block change, padding and single decode tokens."""
    torch.manual_seed(0)
    plain, packed = _attn(packed=False, fp8=True), _attn(packed=True, fp8=True)
    pad = torch.tensor([-1, -1])
    steps = [
        torch.cat([_slots(3, 0, 21), pad]),                 # chunk ends at an odd position
        torch.cat([_slots(3, 21, 11), _slots(5, 0, 9)]),    # starts odd, crosses into block 5
        _slots(5, 9, 1),                                    # decode token, odd position
        _slots(5, 10, 1),                                   # decode token, even position
        torch.cat([pad[:1], _slots(7, 30, 2), pad[:1]]),    # last pair of a block
    ]
    for slots in steps:
        k = torch.randn(slots.shape[0], D, dtype=torch.bfloat16) * 3
        v = torch.randn(slots.shape[0], D, dtype=torch.bfloat16) * 3
        for attn in (plain, packed):
            _write(attn, k, v, slots)
    # Block 0 is the null block (padding and the scratch slot); compare the rest.
    got = _unswizzle_packed_k(packed.k_cache)[1:]
    assert torch.equal(_bytes(got), _bytes(plain.k_cache[1:]))
    assert torch.equal(_bytes(packed.v_cache[1:]), _bytes(plain.v_cache[1:]))
    assert _bytes(got[[3 - 1, 5 - 1, 7 - 1]]).any()  # the written blocks are not all zero


def _fill(attn, k, v, block_ids, block=BLOCK):
    """Write len(k) tokens into consecutive slots of the given blocks, in two chunks."""
    slots = torch.cat([_slots(b, 0, block, block) for b in block_ids])[: k.shape[0]]
    cut = 37  # odd, so the second chunk starts in the middle of a slot pair
    _write(attn, k[:cut], v[:cut], slots[:cut], block=block)
    _write(attn, k[cut:], v[cut:], slots[cut:], block=block)


def _rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_sliding_prefill_reads_packed_cache(scale):
    """segmented_attention (sliding-window layers): packed FP8 against BF16 and FP8-rounded BF16."""
    torch.manual_seed(1)
    prior, s_q, n_heads = 64, 64, 2
    tokens = prior + s_q
    block_ids = [2, 4, 6, 9]
    k = torch.randn(tokens, D, dtype=torch.bfloat16)
    v = torch.randn(tokens, D, dtype=torch.bfloat16)
    q = torch.randn(n_heads, s_q, D, dtype=torch.bfloat16)

    bf16 = _attn(packed=False, fp8=False)
    rounded = _attn(packed=False, fp8=False)  # BF16 cache holding the FP8-rounded values
    fp8 = _attn(packed=True, fp8=True, scale=scale)
    _fill(bf16, k, v, block_ids)
    k_r = (k.float() * scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(FP8).float() / scale
    v_r = (v.float() * scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(FP8).float() / scale
    _fill(rounded, k_r.to(torch.bfloat16), v_r.to(torch.bfloat16), block_ids)
    _fill(fp8, k, v, block_ids)

    table = torch.tensor([block_ids], dtype=torch.int32)
    prior_t = torch.full((n_heads, 1), prior, dtype=torch.int32)
    scaling = 1.0 / math.sqrt(D)

    def run(attn, packed, k_scale_float):
        out = NF.segmented_attention(
            q, k_cache=attn.k_cache, v_cache=attn.v_cache, block_tables=table,
            prior_tokens=prior_t, block_size=BLOCK, kv_segment_size=2048,
            scale=scaling / k_scale_float, sliding_window=512, tp_q=True, tp_out=True,
            fp8_packed=packed,
        )
        # Ergo divides by v_scale_float; here the K and V scales are equal, so k_scale_float is the same value.
        return out / k_scale_float if k_scale_float != 1.0 else out

    ref = run(bf16, False, 1.0)
    want = run(rounded, False, 1.0)
    got = run(fp8, True, scale)
    assert _rel_err(got, want) < 2e-2, "packed read differs from the same FP8 values in BF16"
    assert _rel_err(got, ref) < 8e-2, "FP8 KV error against BF16 is larger than expected"


class _OneRankGroup:
    """A DCP group of one rank: the collectives are identities."""

    ranks = (0,)

    def all_gather(self, x, dim=0):
        return x

    def reduce_scatter(self, x, dim=0):
        return x


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_global_prefill_reads_packed_cache_with_dequant_scales(scale):
    """segmented_attention_cp (global layers): packed FP8 with k/v dequant = 1 / write scale."""
    torch.manual_seed(2)
    prior, s_q, n_heads = 64, 64, 2
    tokens = prior + s_q
    block_ids = [1, 3, 8, 10]
    k = torch.randn(tokens, D, dtype=torch.bfloat16)
    v = torch.randn(tokens, D, dtype=torch.bfloat16)
    q = torch.randn(n_heads, s_q, D, dtype=torch.bfloat16)

    bf16 = _attn(packed=False, fp8=False)
    fp8 = _attn(packed=True, fp8=True, scale=scale)
    _fill(bf16, k, v, block_ids)
    _fill(fp8, k, v, block_ids)
    table = torch.tensor([block_ids], dtype=torch.int32)
    dequant = torch.full((128, 1), 1.0 / scale, dtype=torch.float32)

    def run(attn, packed):
        return NF.segmented_attention_cp(
            q=q, k_cache=attn.k_cache, v_cache=attn.v_cache, block_tables=table,
            prior_tokens=torch.tensor(prior), block_size=BLOCK,
            cp_rank=torch.zeros(1, 1, dtype=torch.int32), cp_world_size=1,
            cp_kv_cache_interleave_size=BLOCK, cp_group=_OneRankGroup(),
            scale=1.0 / math.sqrt(D), tp_q=True, tp_out=True,
            fp8_packed=packed,
            k_scale=dequant if packed else None,
            v_scale=dequant if packed else None,
        )

    ref, got = run(bf16, False), run(fp8, True)
    assert torch.isfinite(got.float()).all()
    assert _rel_err(got, ref) < 8e-2, "packed FP8 DCP prefill differs from BF16 beyond FP8 error"


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_decode_reads_packed_cache_and_writes_new_token(scale):
    """attention_decode as Ergo calls it (no DCP): packed FP8 cache against BF16, then the new K/V write."""
    torch.manual_seed(3)
    H, B = 256, 2
    priors = [45, 70]  # odd and even, so the new tokens land in lanes 1 and 0
    tables = [[2, 4, 6, 8], [3, 5, 7, 9]]  # 4 x 32 = 128 slots: s_prior must be a multiple of 128
    scaling = 1.0 / math.sqrt(D)

    bf16, rounded = _attn(packed=False, fp8=False), _attn(packed=False, fp8=False)
    fp8, fp8_plain = _attn(packed=True, fp8=True, scale=scale), _attn(packed=False, fp8=True, scale=scale)
    for n, blocks in zip(priors, tables):
        k = torch.randn(n, D, dtype=torch.bfloat16)
        v = torch.randn(n, D, dtype=torch.bfloat16)
        k_r = (k.float() * scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(FP8).float() / scale
        v_r = (v.float() * scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(FP8).float() / scale
        _fill(bf16, k, v, blocks)
        _fill(rounded, k_r.to(torch.bfloat16), v_r.to(torch.bfloat16), blocks)
        _fill(fp8, k, v, blocks)
        _fill(fp8_plain, k, v, blocks)

    X = torch.randn(B, 1, H, dtype=torch.bfloat16)
    W_qkv = (torch.randn(H, 3 * D) / math.sqrt(H)).to(torch.bfloat16)  # 1 Q head, 1 KV head
    W_o = (torch.randn(D, H) / math.sqrt(D)).to(torch.bfloat16)
    table = torch.tensor(tables, dtype=torch.int32)
    pos = torch.tensor(priors, dtype=torch.float32).view(B, 1)
    ones = torch.ones(1, D, dtype=torch.bfloat16)

    def run(attn, k_scale_float):
        packed = attn.fp8_packed
        fp8_kv = attn.k_cache.dtype == FP8
        # Same head-dim handling as ErgoAttention.forward_decode.
        k_cache = attn.k_cache.squeeze(1) if attn.k_cache.dim() == (5 if packed else 4) else attn.k_cache
        v_cache = attn.v_cache.squeeze(1)
        return NF.attention_decode(
            X=X, X_hidden_dim_actual=H, rmsnorm_X_enabled=False, W_qkv=W_qkv, bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=1e-6,
            rmsnorm_QK_pre_rope_W_Q=ones, rmsnorm_QK_pre_rope_W_K=ones,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None, sin=None, rope_contiguous_layout=True, K_cache_transposed=False,
            active_blocks_table=table, K_cache=k_cache, V_cache=v_cache, pos_ids=pos,
            softmax_scale=scaling / k_scale_float, update_cache=False,
            W_out=W_o / k_scale_float, bias_out=None, transposed_out=False, out_in_sb=False,
            k_scale=attn.k_scale if fp8_kv else None, v_scale=attn.v_scale if fp8_kv else None,
            fp8_packed=packed,
        )

    ref, _, _ = run(bf16, 1.0)
    want, _, _ = run(rounded, 1.0)
    got, k_new, v_new = run(fp8, scale)
    assert torch.isfinite(got.float()).all()
    assert _rel_err(got, want) < 2e-2, "packed decode read differs from the same FP8 values in BF16"
    assert _rel_err(got, ref) < 8e-2, "FP8 KV decode error against BF16 is larger than expected"

    # Write the new tokens the way forward_decode does (rows in (b, s) order, already scaled).
    _, k_new_plain, v_new_plain = run(fp8_plain, scale)
    slots = torch.tensor([blocks[p // BLOCK] * BLOCK + p % BLOCK for p, blocks in zip(priors, tables)])
    for attn, kn, vn in ((fp8, k_new, v_new), (fp8_plain, k_new_plain, v_new_plain)):
        k_rows = kn.permute(1, 2, 0).reshape(B, D)
        v_rows = vn.reshape(B, D)
        ErgoAttention._write_kv(attn, k_rows, v_rows, slots, BLOCK, prescaled=True)
    assert torch.equal(_bytes(_unswizzle_packed_k(fp8.k_cache)[1:]), _bytes(fp8_plain.k_cache[1:]))
    assert torch.equal(_bytes(fp8.v_cache[1:]), _bytes(fp8_plain.v_cache[1:]))


from ergo_neuron.model import _widen_block_table_for_packed_fp8  # noqa: E402
from vllm_neuron.functional.attention.attention_decode import packed_fp8_viable_for_bucket  # noqa: E402


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32])
def test_sliding_decode_table_is_widened_to_a_packed_viable_width(batch):
    """The runner's sliding-window table (24 x 32 = 768) fails the packed kernel's check (NCC_INKI016)."""
    assert not packed_fp8_viable_for_bucket(BLOCK, batch, 1, 1, 24 * BLOCK)
    table = torch.arange(batch * 24, dtype=torch.int32).view(batch, 24) + 1
    wide = _widen_block_table_for_packed_fp8(table, BLOCK, 1, 1)
    assert wide.shape == (batch, 32) and wide.dtype == torch.int32
    assert torch.equal(wide[:, :24], table) and not wide[:, 24:].any()  # extra entries: null block
    assert packed_fp8_viable_for_bucket(BLOCK, batch, 1, 1, wide.shape[1] * BLOCK)
    assert _widen_block_table_for_packed_fp8(wide, BLOCK, 1, 1) is wide  # already viable: unchanged


def test_widened_table_does_not_change_the_decode_output():
    """The extra null-block entries sit past every position, so the mask hides them."""
    torch.manual_seed(4)
    H, B = 256, 2
    priors = [45, 200]
    blocks = [[2, 4], [3, 5, 6, 7, 8, 9, 10]]
    fp8 = _attn(packed=True, fp8=True)
    for n, ids in zip(priors, blocks):
        _fill(fp8, torch.randn(n, D, dtype=torch.bfloat16), torch.randn(n, D, dtype=torch.bfloat16), ids)
    # Garbage in the null block: if the mask let the padding through, the output would move.
    fp8.k_cache[0] = (torch.randn(fp8.k_cache[0].shape) * 50).clamp(-200, 200).to(FP8)
    fp8.v_cache[0] = torch.full(fp8.v_cache[0].shape, 200.0).to(FP8)
    table = torch.zeros(B, 24, dtype=torch.int32)  # the runner's sliding-window width
    for r, ids in enumerate(blocks):
        table[r, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    X = torch.randn(B, 1, H, dtype=torch.bfloat16)
    W_qkv = (torch.randn(H, 3 * D) / math.sqrt(H)).to(torch.bfloat16)
    W_o = (torch.randn(D, H) / math.sqrt(D)).to(torch.bfloat16)
    ones = torch.ones(1, D, dtype=torch.bfloat16)
    pos = torch.tensor(priors, dtype=torch.float32).view(B, 1)

    def run(t):
        out, _, _ = NF.attention_decode(
            X=X, X_hidden_dim_actual=H, rmsnorm_X_enabled=False, W_qkv=W_qkv, bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=1e-6,
            rmsnorm_QK_pre_rope_W_Q=ones, rmsnorm_QK_pre_rope_W_K=ones,
            rmsnorm_QK_post_rope_enabled=False, cos=None, sin=None, rope_contiguous_layout=True,
            K_cache_transposed=False, active_blocks_table=t, K_cache=fp8.k_cache.squeeze(1),
            V_cache=fp8.v_cache.squeeze(1), pos_ids=pos, swa_start_pos_ids=torch.zeros(B, 1),
            softmax_scale=1.0 / math.sqrt(D), update_cache=False, W_out=W_o, bias_out=None,
            transposed_out=False, out_in_sb=False, k_scale=fp8.k_scale, v_scale=fp8.v_scale,
            fp8_packed=True,
        )
        return out

    narrow = run(table)
    wide = run(_widen_block_table_for_packed_fp8(table, BLOCK, 1, 1))
    assert torch.isfinite(wide.float()).all()
    assert torch.allclose(wide.float(), narrow.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("k_scale,v_scale", [(1.0, 1.0), (2.0, 0.5)])
def test_set_kv_cache_scales_keeps_every_form_consistent(k_scale, v_scale):
    """Write multipliers, folded floats and the CP dequant tensors come from one call."""
    attn = types.SimpleNamespace()
    ErgoAttention.set_kv_cache_scales(attn, k_scale, v_scale, "cpu")
    assert attn.k_scale.shape == (1, 1) and attn.k_scale.dtype == torch.bfloat16
    assert attn.k_scale.item() == k_scale and attn.v_scale.item() == v_scale
    assert (attn.k_scale_float, attn.v_scale_float) == (k_scale, v_scale)
    assert attn.k_dequant.shape == (128, 1) and attn.k_dequant.dtype == torch.float32
    assert torch.all(attn.k_dequant == 1.0 / k_scale) and torch.all(attn.v_dequant == 1.0 / v_scale)


@pytest.mark.parametrize("scale", [0.7, 1.3, 5.3, 0.1])
def test_scale_not_representable_in_bf16_write_and_read_agree(scale):
    """A scale BF16 cannot hold (0.7) must give one value in every form.

    Before: k_scale was the BF16 tensor (0.69921875) while k_scale_float and k_dequant used the
    exact 0.7, so write * read = 0.7 / 0.69921875 = 1.0011 (up to 2^-9) instead of 1.
    """
    attn = types.SimpleNamespace()
    ErgoAttention.set_kv_cache_scales(attn, scale, scale, "cpu")
    eff = attn.k_scale.item()
    assert eff != scale  # BF16 rounded it: the case under test
    for write, folded, dequant in (
        (attn.k_scale, attn.k_scale_float, attn.k_dequant),
        (attn.v_scale, attn.v_scale_float, attn.v_dequant),
    ):
        assert write.item() == folded
        assert abs(dequant[0, 0].item() * write.item() - 1.0) < 2e-7  # FP32 reciprocal
    x = torch.randn(64, 128, dtype=torch.float32)
    wrote = x * attn.k_scale.float()
    read = wrote / attn.k_scale_float
    assert torch.allclose(read, x, rtol=1e-6, atol=0)


# -- --kv-cache-dtype-skip-layers sliding_window: BF16 sliding layers at block 16 ------------------


def _window_reference(q, k, v, prior, scaling, window):
    """softmax(q k^T) v for query i at position prior + i over keys in (pos - window, pos].

    q [Nh, S_q, D], k/v [prior + S_q, D]; returns [Nh, D, S_q] like tp_out=True.
    """
    s_q = q.shape[1]
    scores = torch.einsum("hqd,kd->hqk", q.float(), k.float()) * scaling
    q_pos = prior + torch.arange(s_q).view(s_q, 1)
    k_pos = torch.arange(k.shape[0]).view(1, -1)
    scores = scores.masked_fill((k_pos > q_pos) | (k_pos <= q_pos - window), float("-inf"))
    out = torch.einsum("hqk,kd->hqd", scores.softmax(-1), v.float())
    return out.transpose(1, 2)


@pytest.mark.parametrize("block", [16, 32])
def test_sliding_bf16_prefill_at_block_16_and_32(block):
    """segmented_attention on a BF16 cache (a sliding layer under the skip flag) vs a windowed reference.

    640 prior tokens and 64 new ones against window 512, so the window binds for every query,
    over 3 KV segments of 256 tokens.
    """
    torch.manual_seed(5)
    prior, s_q, n_heads, window = 640, 64, 2, 512
    tokens = prior + s_q
    k = torch.randn(tokens, D, dtype=torch.bfloat16)
    v = torch.randn(tokens, D, dtype=torch.bfloat16)
    q = torch.randn(n_heads, s_q, D, dtype=torch.bfloat16)
    n_blocks = tokens // block
    block_ids = [1 + 2 * j for j in range(n_blocks)]  # not contiguous
    attn = _attn(packed=False, fp8=False, block=block, num_blocks=2 * n_blocks + 2)
    _fill(attn, k, v, block_ids, block=block)
    scaling = 1.0 / math.sqrt(D)
    got = NF.segmented_attention(
        q, k_cache=attn.k_cache, v_cache=attn.v_cache,
        block_tables=torch.tensor([block_ids], dtype=torch.int32),
        prior_tokens=torch.full((n_heads, 1), prior, dtype=torch.int32), block_size=block,
        kv_segment_size=256, scale=scaling, sliding_window=window, tp_q=True, tp_out=True,
        fp8_packed=False,
    )
    want = _window_reference(q, k, v, prior, scaling, window)
    assert _rel_err(got, want) < 2e-2
    # The window binds: full causal attention is far from the windowed result.
    full = _window_reference(q, k, v, prior, scaling, tokens + 1)
    assert _rel_err(full, want) > 0.1


def _rms(x, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


@pytest.mark.parametrize("block", [16, 32])
def test_sliding_bf16_decode_on_the_trimmed_table(block):
    """attention_decode on a BF16 sliding cache, the way forward_decode calls it, vs a torch reference.

    The table is trimmed to the runner's sliding width (_compute_swa_num_blocks: 48 blocks at 16,
    24 at 32, both 768 tokens); positions are shifted by swa_kv_pos_offset like forward_decode.
    One sequence is shorter than the window, one is past it (1000 prior tokens).
    """
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    torch.manual_seed(6)
    H, window = 256, 512
    priors = [45, 1000]
    B = len(priors)
    data = [
        (torch.randn(n, D, dtype=torch.bfloat16), torch.randn(n, D, dtype=torch.bfloat16))
        for n in priors
    ]
    X = torch.randn(B, 1, H, dtype=torch.bfloat16)
    W_qkv = (torch.randn(H, 3 * D) / math.sqrt(H)).to(torch.bfloat16)
    W_o = (torch.randn(D, H) / math.sqrt(D)).to(torch.bfloat16)
    ones = torch.ones(1, D, dtype=torch.bfloat16)
    scaling = 1.0 / math.sqrt(D)

    runner = types.SimpleNamespace(max_model_len=4096)
    width = NeuronModelRunner._compute_swa_num_blocks(runner, window, block, B)
    assert width * block == 768

    # Full per-sequence tables, then the runner's trim (_compute_swa_decode_tensors):
    # start block and position offset.
    tables, next_id = [], 1
    for n in priors:
        n_blocks = n // block + width
        tables.append(list(range(next_id, next_id + n_blocks)))
        next_id += n_blocks
    starts = [max(n // block - width + 1, 0) for n in priors]
    trimmed = [t[s : s + width] for t, s in zip(tables, starts)]
    offsets = torch.tensor([s * block for s in starts], dtype=torch.float32).view(B, 1)
    assert starts[0] == 0 and starts[1] > 0  # the long sequence is trimmed

    def run(zero_cache=False):
        attn = _attn(packed=False, fp8=False, block=block, num_blocks=next_id)
        if not zero_cache:
            for (k, v), ids in zip(data, tables):
                _fill(attn, k, v, ids, block=block)
        pos = torch.tensor(priors, dtype=torch.float32).view(B, 1) - offsets
        out, _, _ = NF.attention_decode(
            X=X, X_hidden_dim_actual=H, rmsnorm_X_enabled=False, W_qkv=W_qkv, bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=1e-6,
            rmsnorm_QK_pre_rope_W_Q=ones, rmsnorm_QK_pre_rope_W_K=ones,
            rmsnorm_QK_post_rope_enabled=False, cos=None, sin=None, rope_contiguous_layout=True,
            K_cache_transposed=False, active_blocks_table=torch.tensor(trimmed, dtype=torch.int32),
            K_cache=attn.k_cache.squeeze(1), V_cache=attn.v_cache.squeeze(1), pos_ids=pos,
            swa_start_pos_ids=torch.clamp(pos - window + 1, min=0),
            softmax_scale=scaling, update_cache=False, W_out=W_o, bias_out=None,
            transposed_out=False, out_in_sb=False, k_scale=None, v_scale=None, fp8_packed=False,
        )
        return out.reshape(B, H)

    # Reference: Q, K, V of the new token from W_qkv ([Q | K | V] columns), RMSNorm on Q and K,
    # softmax over the window (the last window - 1 cached tokens plus the new token), then W_out.
    qkv = X.view(B, H).float() @ W_qkv.float()
    q_new, k_new, v_new = _rms(qkv[:, :D]), _rms(qkv[:, D : 2 * D]), qkv[:, 2 * D :]
    want = []
    for b, (k, v) in enumerate(data):
        n = priors[b]
        lo = max(n - window + 1, 0)
        keys = torch.cat([k[lo:n].float(), k_new[b : b + 1]])
        vals = torch.cat([v[lo:n].float(), v_new[b : b + 1]])
        p = ((keys @ q_new[b]) * scaling).softmax(-1)
        want.append((p @ vals) @ W_o.float())
    want = torch.stack(want)

    got = run()
    assert torch.isfinite(got.float()).all()
    assert _rel_err(got, want) < 2e-2
    # Negative control: the output depends on the cached tokens.
    assert _rel_err(run(zero_cache=True), want) > 0.1


def _scale_model(n_layers=8, every=4):
    """Layers as _load_kv_cache_scales sees them; set_kv_cache_scales injects non-1 scales (2, 0.5)."""
    layers = []
    for i in range(n_layers):
        attn = types.SimpleNamespace(
            layer_idx=i,
            sliding_window=None if (i + 1) % every == 0 else 512,
            k_scale=None, v_scale=None, k_scale_float=1.0, v_scale_float=1.0,
            k_dequant=None, v_dequant=None,
        )
        attn.set_kv_cache_scales = (
            lambda k, v, device, a=attn: ErgoAttention.set_kv_cache_scales(a, 2.0, 0.5, device)
        )
        layers.append(types.SimpleNamespace(self_attn=attn))
    return types.SimpleNamespace(model=types.SimpleNamespace(layers=layers))


@pytest.mark.parametrize(
    "cache_dtype, skip, scaled",
    [
        ("fp8_e4m3", ["sliding_window"], "global"),
        ("fp8_e4m3", [], "all"),
        ("auto", ["sliding_window"], "none"),
        ("auto", [], "none"),
    ],
)
def test_kv_scales_only_on_fp8_layers(monkeypatch, cache_dtype, skip, scaled):
    import vllm.config

    from ergo_neuron.model import ErgoForCausalLM

    config = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype=cache_dtype, kv_cache_dtype_skip_layers=skip)
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: config)
    model = _scale_model()
    ErgoForCausalLM._load_kv_cache_scales(model, "cpu")
    for layer in model.model.layers:
        attn = layer.self_attn
        is_global = attn.sliding_window is None
        want = scaled == "all" or (scaled == "global" and is_global)
        if want:
            assert (attn.k_scale_float, attn.v_scale_float) == (2.0, 0.5)
            assert attn.k_scale is not None and attn.k_dequant is not None
        else:
            # A BF16 layer keeps scale 1.0 and no write multipliers or dequant tensors.
            assert (attn.k_scale_float, attn.v_scale_float) == (1.0, 1.0)
            assert attn.k_scale is None and attn.k_dequant is None


@pytest.mark.parametrize("rank", [0, 1])
def test_dcp_decode_ownership_with_interleave_32(monkeypatch, rank):
    """Characterization of the existing _dcp_decode_mask at block 32 = DCP interleave 32.

    This diff does not change the mask. That the global layers keep block 32 (= --block-size, the
    interleave) under the skip flag is asserted by the runner tests in
    test/unit/vllm/test_kv_cache_dtype_skip_layers.py.
    """
    W, block = 2, BLOCK
    priors = [0, 31, 32, 63, 64, 100, 200]
    captured = {}

    def fake_mask(**kwargs):
        captured.update(kwargs)
        return torch.zeros(1)

    monkeypatch.setattr(NF, "gen_attention_decode_mask", fake_mask)
    attn = types.SimpleNamespace(
        dcp_size=W,
        dcp_group=types.SimpleNamespace(rank_in_group_tensor=torch.tensor(rank)),
        num_heads_per_rank=1,
    )
    B = len(priors)
    positions = torch.tensor(priors, dtype=torch.int32)
    ErgoAttention._dcp_decode_mask(attn, positions, {}, B, 1, block, 4 * block)
    # Token t lives on rank (t // block) % W; the new token at position n goes to the owner of n.
    want_local = [sum(1 for t in range(n) if (t // block) % W == rank) for n in priors]
    want_owner = [float((n // block) % W == rank) for n in priors]
    assert captured["local_filled_slots"].view(-1).tolist() == want_local
    assert captured["dcp_active_mask"].view(-1).tolist() == want_owner
    assert captured["block_len"] == block

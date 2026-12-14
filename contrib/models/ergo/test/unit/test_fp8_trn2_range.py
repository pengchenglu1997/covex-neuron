# SPDX-License-Identifier: Apache-2.0
"""FP8 KV value range on trn2 (legacy e4m3, max finite 240), checked on CPU.

The KV cache dtype is ``torch.float8_e4m3fn`` (max 448). On trn2 the hardware type is legacy e4m3
(IEEE-like: exponent 15 is inf/NaN, max finite 240), and the stack maps the one to the other
(``UNSAFE_FP8FNCAST``, compiler flag). The two types share every byte with |value| <= 240; a larger
float cast to e4m3fn gives a byte (0x78 and up) that the legacy type reads as inf or NaN, and that byte
then stays in the cache. So every cache write must clamp to ``FP8_CLAMP_MAX`` = 240 on trn2.

CPU runs resolve ``FP8_CLAMP_MAX`` to 448 (no platform target), so the tiny end-to-end test never
exercises the 240 clamp. These tests decode the written bytes with the legacy rule.
"""

import math
import os
import subprocess
import sys
import types

import pytest
import torch

import ergo_neuron.model as ergo_model
from ergo_neuron.model import ErgoAttention

FP8 = torch.float8_e4m3fn
BLOCK, D, NUM_BLOCKS = 32, 128, 8


def legacy_e4m3(byte: int) -> float:
    """Value of one byte under the trn2 legacy e4m3 type (bias 7, exponent 15 = inf or NaN)."""
    sign = -1.0 if byte & 0x80 else 1.0
    exp, man = (byte >> 3) & 0xF, byte & 7
    if exp == 15:
        return sign * math.inf if man == 0 else math.nan
    if exp == 0:
        return sign * (man / 8) * 2.0**-6
    return sign * (1 + man / 8) * 2.0 ** (exp - 7)


_LEGACY = torch.tensor([legacy_e4m3(b) for b in range(256)], dtype=torch.float32)


def _attn(packed: bool):
    k_shape = (NUM_BLOCKS, 1, BLOCK // 2, D, 2) if packed else (NUM_BLOCKS, 1, BLOCK, D)
    return types.SimpleNamespace(
        num_kv_heads_per_rank=1,
        head_dim=D,
        k_cache=torch.zeros(k_shape, dtype=FP8),
        v_cache=torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=FP8),
        k_scale=torch.full((1, 1), 1.0, dtype=torch.bfloat16),
        v_scale=torch.full((1, 1), 1.0, dtype=torch.bfloat16),
        fp8_packed=packed,
    )


def _legacy_values(cache: torch.Tensor) -> torch.Tensor:
    return _LEGACY[cache.contiguous().view(torch.uint8).long()]


def _rows(n: int, amp: float) -> torch.Tensor:
    """Rows whose magnitudes run past 240 up to ``amp`` (both signs), the case an unscaled cache can hit."""
    g = torch.Generator().manual_seed(0)
    mag = torch.rand(n, D, generator=g) * amp
    sign = torch.where(torch.rand(n, D, generator=g) < 0.5, -1.0, 1.0)
    return (mag * sign).to(torch.bfloat16)


def _write(attn, k, v, prescaled: bool, one_row_per_slot: bool):
    n = k.shape[0]
    slots = torch.arange(n) + 2 * BLOCK  # block 2, positions 0..n-1
    ErgoAttention._write_kv(attn, k.unsqueeze(0), v.unsqueeze(0), slots, BLOCK, prescaled, one_row_per_slot)


def _run(clamp_max: float, packed: bool, prescaled: bool, monkeypatch):
    monkeypatch.setattr(ergo_model, "FP8_CLAMP_MAX", clamp_max)
    monkeypatch.setattr(ergo_model, "_FP8_DECODE_CLAMP", True)
    attn = _attn(packed)
    k, v = _rows(30, 1000.0), _rows(30, 1000.0)
    _write(attn, k, v, prescaled, one_row_per_slot=prescaled)
    return _legacy_values(attn.k_cache[2]), _legacy_values(attn.v_cache[2])


@pytest.mark.parametrize("prescaled", [False, True], ids=["prefill_write", "decode_write"])
@pytest.mark.parametrize("packed", [False, True], ids=["plain_k", "packed_k"])
def test_trn2_clamp_keeps_every_written_byte_finite(prescaled, packed, monkeypatch):
    k, v = _run(240.0, packed, prescaled, monkeypatch)
    for name, x in (("K", k), ("V", v)):
        assert torch.isfinite(x).all(), f"{name}: a written byte is inf/NaN under legacy e4m3"
        assert x.abs().max() <= 240.0
    assert k.abs().max() > 200 and v.abs().max() > 200  # the rows did reach the range edge


@pytest.mark.parametrize("prescaled", [False, True], ids=["prefill_write", "decode_write"])
def test_clamp_448_would_poison_the_cache_on_trn2(prescaled, monkeypatch):
    """Negative control: the CPU default clamp (448) writes bytes that legacy e4m3 reads as inf/NaN."""
    k, v = _run(448.0, True, prescaled, monkeypatch)
    assert not (torch.isfinite(k).all() and torch.isfinite(v).all())


def test_fp8_clamp_max_is_240_on_trn2_and_448_on_trn3():
    """FP8_CLAMP_MAX is resolved once at import, so the target is set in a fresh process."""
    code = "from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX as m; print(m)"
    for target, want in (("trn2", "240.0"), ("trn3", "448.0")):
        env = dict(os.environ, NEURON_PLATFORM_TARGET_OVERRIDE=target, VLLM_NEURON_CPU_MODE="1")
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert out.stdout.strip().splitlines()[-1] == want, (target, out.stdout[-300:], out.stderr[-300:])


def _slots_at(positions):
    return torch.tensor(positions) + 2 * BLOCK  # block 2


def test_rejected_verify_rows_leave_committed_fp8_bytes_unchanged():
    """Speculative verify writes several rows per request; rejected ones are rewritten by the next step.

    Committed positions must hold the same FP8 bytes as plain one-token decode, in the packed K layout
    where two positions share one slot (the writes keep the stored lane of the other position).
    """
    g = torch.Generator().manual_seed(1)
    true_k, true_v = (torch.randn(11, D, generator=g).to(torch.bfloat16) * 4 for _ in range(2))
    junk_k, junk_v = (torch.randn(11, D, generator=g).to(torch.bfloat16) * 4 for _ in range(2))

    ref = _attn(packed=True)
    for p in range(11):  # plain decode, one token per step
        ErgoAttention._write_kv(ref, true_k[p : p + 1].unsqueeze(0), true_v[p : p + 1].unsqueeze(0),
                                _slots_at([p]), BLOCK, False, True)

    got = _attn(packed=True)
    for p in range(6):  # committed prefix
        ErgoAttention._write_kv(got, true_k[p : p + 1].unsqueeze(0), true_v[p : p + 1].unsqueeze(0),
                                _slots_at([p]), BLOCK, False, True)
    rows = [6, 7, 8, 9]  # verify step: position 6 is accepted, 7..9 are rejected drafts (junk values)
    k = torch.cat([true_k[6:7], junk_k[7:10]])
    v = torch.cat([true_v[6:7], junk_v[7:10]])
    ErgoAttention._write_kv(got, k.unsqueeze(0), v.unsqueeze(0), _slots_at(rows), BLOCK, False, False)
    assert not torch.equal(got.k_cache.view(torch.uint8), ref.k_cache.view(torch.uint8))  # junk is really in the cache
    rows = [7, 8, 9, 10]  # next step re-writes the rejected positions with the real values
    ErgoAttention._write_kv(got, true_k[7:11].unsqueeze(0), true_v[7:11].unsqueeze(0), _slots_at(rows), BLOCK, False, False)

    assert torch.equal(got.k_cache[1:].contiguous().view(torch.uint8), ref.k_cache[1:].contiguous().view(torch.uint8))
    assert torch.equal(got.v_cache[1:].contiguous().view(torch.uint8), ref.v_cache[1:].contiguous().view(torch.uint8))


def test_one_pass_write_is_not_safe_for_verify_rows():
    """Negative control: the decode one-pass K write assumes one row per slot; with two positions of one
    slot in the same call it loses a lane, so verify steps (S > 1) must keep the two-pass write."""
    g = torch.Generator().manual_seed(2)
    k = torch.randn(2, D, generator=g).to(torch.bfloat16) * 4
    v = torch.randn(2, D, generator=g).to(torch.bfloat16) * 4
    a, b = _attn(packed=True), _attn(packed=True)
    ErgoAttention._write_kv(a, k.unsqueeze(0), v.unsqueeze(0), _slots_at([6, 7]), BLOCK, False, False)
    ErgoAttention._write_kv(b, k.unsqueeze(0), v.unsqueeze(0), _slots_at([6, 7]), BLOCK, False, True)
    assert not torch.equal(a.k_cache.contiguous().view(torch.uint8), b.k_cache.contiguous().view(torch.uint8))


def test_kv_scale_loader_logs_clamp_once_and_skips_bf16_layers(monkeypatch, caplog):
    """The server log names the clamp the writes use (device check: 240 on trn2), once, FP8 layers only."""
    import vllm.config as vllm_config

    cache = types.SimpleNamespace(cache_dtype="fp8_e4m3", kv_cache_dtype_skip_layers=["sliding_window"])
    monkeypatch.setattr(vllm_config, "get_current_vllm_config", lambda: types.SimpleNamespace(cache_config=cache))

    def layer(idx, window):
        a = ErgoAttention.__new__(ErgoAttention)
        a.layer_idx, a.sliding_window = idx, window
        a.k_scale = a.v_scale = a.k_dequant = a.v_dequant = None
        a.k_scale_float = a.v_scale_float = 1.0
        return types.SimpleNamespace(self_attn=a)

    layers = [layer(0, 512), layer(1, None), layer(2, 512), layer(3, None)]
    model = types.SimpleNamespace(model=types.SimpleNamespace(layers=layers))
    with caplog.at_level("INFO", logger=ergo_model.logger.name):
        ergo_model.ErgoForCausalLM._load_kv_cache_scales(model, torch.device("cpu"))
    lines = [r.getMessage() for r in caplog.records if "FP8 KV cache: write clamp max" in r.getMessage()]
    assert len(lines) == 1 and "clamp max" in lines[0]
    assert layers[0].self_attn.k_scale is None and layers[2].self_attn.k_scale is None  # sliding stays BF16
    assert layers[1].self_attn.k_scale is not None and layers[3].self_attn.k_scale is not None

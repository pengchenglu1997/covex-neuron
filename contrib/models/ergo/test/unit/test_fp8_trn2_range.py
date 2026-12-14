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

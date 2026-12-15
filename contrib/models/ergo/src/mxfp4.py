# SPDX-License-Identifier: Apache-2.0
"""MXFP4 -> FP8 with one power-of-two scale per output row.

An MXFP4 weight is ``code * 2**s``: ``code`` is FP4 e2m1
(0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6) and ``s`` is one UE8M0 exponent per 32
inputs. Trn2 has no FP4 matmul, but its TensorEngine multiplies an FP8 operand
by a bf16 one directly. So each row is rebased to one exponent ``S``:

    w = code * 2**(s - S) * 2**S,     S = max_b(s) - max_shift

and ``code * 2**(s - S)`` is stored as FP8. Two stored formats:

* ``e5m2`` (default). ``max_shift = 13`` puts the row's largest block at
  6 * 2**13 = 49152 <= 57344 (the e5m2 maximum). The smallest e5m2 subnormal is
  2**-16, so a block whose scale is up to 28 binades below the row's largest
  (``s - S >= -15``, code 0.5) is still exact. Every row of every layer of the
  released Ergo checkpoint has a spread of at most 18, so the conversion is
  value-exact for all 33.8 billion blocks. A block further below the window is
  refused (``ValueError``): the conversion never zeroes a weight.
* ``e4m3`` (legacy, ``VLLM_NEURON_ERGO_EXPERT_FP8=e4m3``). Trn2's e4m3 (max 240,
  subnormals down to 2**-9) holds ``code * 2**(s - S)`` exactly only while
  ``s - S`` lies in [-8, 5], 14 binades. Blocks below that are counted and set
  to zero: 13,571 blocks of the released checkpoint (the ``down_proj`` rows of
  layer 5 expert 206, layer 61 expert 174 and layer 62 expert 74). The result
  is not the MXFP4 value, so it is kept only to compare against.

Layout (as released): ``blocks`` uint8 ``[..., out, in // 2]`` with the even
input in the low nibble, ``scales`` uint8 ``[..., out, in // 32]``, bias 127.
"""

import os

import torch

FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
              -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
MX_BLOCK = 32

EXPERT_FP8_ENV = "VLLM_NEURON_ERGO_EXPERT_FP8"
DEFAULT_FORMAT = "e5m2"

# Per format: (torch dtype, max_shift, min_shift), the window of s - S (S = row max exponent - max_shift).
#   e5m2: 6 * 2**13 = 49152 <= 57344; 0.5 * 2**-15 = 2**-16, the smallest e5m2 subnormal.
#   e4m3: 6 * 2**5 = 192 <= 240 (Trn2 e4m3 max finite); 0.5 * 2**-8 = 2**-9, the smallest subnormal.
_FORMATS = {
    "e5m2": (torch.float8_e5m2, 13, -15),
    "e4m3": (torch.float8_e4m3fn, 5, -8),
}


def expert_fp8_format() -> str:
    """The stored expert FP8 format: ``VLLM_NEURON_ERGO_EXPERT_FP8`` = ``e5m2`` (default) or ``e4m3``."""
    fmt = os.environ.get(EXPERT_FP8_ENV, DEFAULT_FORMAT).strip().lower() or DEFAULT_FORMAT
    if fmt not in _FORMATS:
        raise ValueError(f"{EXPERT_FP8_ENV}={fmt!r}: expected one of {sorted(_FORMATS)}")
    return fmt


def fp8_dtype(fmt: str) -> torch.dtype:
    """torch dtype the expert weights are stored in for ``fmt``."""
    return _FORMATS[fmt][0]


def max_shift(fmt: str) -> int:
    """Row exponent offset: ``S = max(s) - max_shift(fmt)``."""
    return _FORMATS[fmt][1]


def min_shift(fmt: str) -> int:
    """Lowest exact ``s - S`` for ``fmt``; blocks below it cannot be stored."""
    return _FORMATS[fmt][2]


def _fp8_lut(fmt: str, device=None) -> torch.Tensor:
    """FP8 bit patterns of ``code * 2**shift`` for shift in [min_shift, max_shift].

    Returns uint8 ``[n_shift, 16]``; index with ``[shift - min_shift, code]``.
    """
    dtype, hi, lo = _FORMATS[fmt]
    codes = torch.tensor(FP4_VALUES, dtype=torch.float32, device="cpu")
    shifts = torch.arange(lo, hi + 1, dtype=torch.float32, device="cpu")
    vals = codes[None, :] * torch.exp2(shifts)[:, None]
    f8 = vals.to(dtype)
    assert torch.equal(f8.to(torch.float32), vals), "LUT is not exact"
    return f8.view(torch.uint8).to(device)


def mxfp4_to_fp8_rows(
    blocks: torch.Tensor, scales: torch.Tensor, fmt: str | None = None
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Convert MXFP4 to FP8 + per-row scale.

    Args:
        blocks: uint8 ``[..., R, K // 2]``.
        scales: uint8 ``[..., R, K // 32]``.
        fmt: ``"e5m2"`` or ``"e4m3"``; default from ``VLLM_NEURON_ERGO_EXPERT_FP8``.

    Returns:
        ``(w_fp8 [..., R, K], row_scale [..., R] float32, n_clamped)`` with
        ``w = w_fp8.float() * row_scale[..., None]`` equal to the MXFP4 value.
        ``w_fp8`` is float8_e5m2 or float8_e4m3fn. A 32-block whose scale lies
        below the format's window cannot be stored: for ``e5m2`` that raises
        ``ValueError`` (nothing is zeroed); for ``e4m3`` the block is set to
        zero and counted in ``n_clamped`` (always 0 for ``e5m2``).
    """
    assert blocks.dtype == torch.uint8 and scales.dtype == torch.uint8
    fmt = fmt or expert_fp8_format()
    dtype, hi, lo = _FORMATS[fmt]
    *lead, R, Kh = blocks.shape
    K = Kh * 2
    assert scales.shape[-1] * MX_BLOCK == K, (blocks.shape, scales.shape)

    s = scales.to(torch.int16)
    S = s.amax(dim=-1, keepdim=True) - hi                  # [..., R, 1]
    shift = s - S                                          # [..., R, K/32] <= hi
    under = shift < lo                                     # below the window
    n_under = int(under.sum())
    if n_under and fmt == "e5m2":
        spread = int((s.amax(dim=-1, keepdim=True) - s).max())
        raise ValueError(
            f"{n_under} MXFP4 blocks have a scale more than {hi - lo} binades below their row's "
            f"largest (spread up to {spread}); e5m2 cannot hold them exactly. "
            f"Set {EXPERT_FP8_ENV}=e4m3 to zero them instead."
        )
    n_clamped = n_under
    shift = shift.clamp(min=lo)

    lut = _fp8_lut(fmt, blocks.device)                     # [hi - lo + 1, 16]
    lo_n = (blocks & 0x0F).to(torch.int64)
    hi_n = (blocks >> 4).to(torch.int64)
    codes = torch.stack((lo_n, hi_n), dim=-1).reshape(*lead, R, K)  # even input = low nibble
    # one shift per 32 inputs
    sh = (shift - lo).to(torch.int64).repeat_interleave(MX_BLOCK, dim=-1)
    w = lut[sh, codes]                                     # uint8 [..., R, K]
    if n_clamped:
        w = w.masked_fill(under.repeat_interleave(MX_BLOCK, dim=-1), 0)  # 0x00 = +0.0
    row_scale = torch.exp2((S.squeeze(-1) - 127).to(torch.float32))
    return w.view(dtype), row_scale, n_clamped


def mxfp4_dequant_reference(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Plain float32 MXFP4 dequant (for tests)."""
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32, device=blocks.device)
    lo = lut[(blocks & 0x0F).long()]
    hi = lut[(blocks >> 4).long()]
    *lead, R, Kh = blocks.shape
    vals = torch.stack((lo, hi), dim=-1).reshape(*lead, R, Kh * 2)
    exp = (scales.to(torch.int32) - 127).repeat_interleave(MX_BLOCK, dim=-1)
    return torch.ldexp(vals, exp.to(torch.float32))

# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the MXFP4 -> FP8 conversion (e5m2 default, legacy e4m3), and routing ignores padding rows."""

import pytest
import torch

from ergo_neuron.moe import dense_routing, route
from ergo_neuron.mxfp4 import (
    EXPERT_FP8_ENV,
    expert_fp8_format,
    max_shift,
    min_shift,
    mxfp4_dequant_reference,
    mxfp4_to_fp8_rows,
)


def random_mxfp4(rows, cols, exp_lo, exp_hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    scales = torch.randint(exp_lo, exp_hi + 1, (rows, cols // 32), dtype=torch.uint8, generator=g)
    return blocks, scales


def test_default_format_is_e5m2(monkeypatch):
    monkeypatch.delenv(EXPERT_FP8_ENV, raising=False)
    assert expert_fp8_format() == "e5m2"
    blocks, scales = random_mxfp4(4, 64, 120, 127)
    w8, _, _ = mxfp4_to_fp8_rows(blocks, scales)
    assert w8.dtype == torch.float8_e5m2


def test_env_selects_the_legacy_e4m3_format(monkeypatch):
    monkeypatch.setenv(EXPERT_FP8_ENV, "e4m3")
    assert expert_fp8_format() == "e4m3"
    blocks, scales = random_mxfp4(4, 64, 120, 127)
    w8, _, _ = mxfp4_to_fp8_rows(blocks, scales)
    assert w8.dtype == torch.float8_e4m3fn


def test_env_rejects_an_unknown_format(monkeypatch):
    monkeypatch.setenv(EXPERT_FP8_ENV, "e3m4")
    with pytest.raises(ValueError, match=EXPERT_FP8_ENV):
        expert_fp8_format()


@pytest.mark.parametrize("spread", [1, 6, 14])
def test_e4m3_conversion_is_exact_within_its_window(spread):
    # Scales within 14 binades of the row maximum fit e4m3 exactly.
    blocks, scales = random_mxfp4(64, 256, 127 - spread + 1, 127)
    w8, row_scale, clamped = mxfp4_to_fp8_rows(blocks, scales, "e4m3")
    assert clamped == 0
    assert w8.dtype == torch.float8_e4m3fn and w8.shape == (64, 256)
    assert torch.equal(w8.float() * row_scale[:, None], mxfp4_dequant_reference(blocks, scales))


def test_e4m3_blocks_outside_the_window_are_flushed_to_zero():
    blocks, scales = random_mxfp4(4, 64, 127, 127)
    scales[:, 0] = 100  # 27 binades below the row maximum
    w8, row_scale, clamped = mxfp4_to_fp8_rows(blocks, scales, "e4m3")
    assert clamped == 4
    w = w8.float() * row_scale[:, None]
    assert (w[:, :32] == 0).all()  # the out-of-window block
    assert torch.equal(w[:, 32:], mxfp4_dequant_reference(blocks, scales)[:, 32:])  # the rest stays exact


def _spread_case(spread, rows=32, cols=256, seed=0):
    """Rows whose scales run from 127 down to 127 - spread: block 0 holds the row maximum, block 1 the
    minimum, and the minimum block carries all 16 FP4 codes (twice) so every code meets the lowest shift."""
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    scales = torch.randint(127 - spread, 128, (rows, cols // 32), dtype=torch.uint8, generator=g)
    scales[:, 0] = 127
    scales[:, 1] = 127 - spread
    all_codes = torch.arange(16, dtype=torch.uint8)
    blocks[:, 16:32] = (all_codes[0::2] | (all_codes[1::2] << 4)).repeat(2)[:16]  # block 1 (inputs 32..63)
    return blocks, scales


@pytest.mark.parametrize("spread", range(0, 29))
def test_e5m2_conversion_is_value_exact_for_spreads_0_to_28(spread):
    blocks, scales = _spread_case(spread, seed=spread)
    w8, row_scale, clamped = mxfp4_to_fp8_rows(blocks, scales, "e5m2")
    assert clamped == 0
    assert w8.dtype == torch.float8_e5m2 and w8.shape == (32, 256)
    expect = mxfp4_dequant_reference(blocks, scales)
    got = w8.float() * row_scale[:, None]
    assert torch.equal(got, expect)
    # bit-exact too, not only equal as floats: -0.0 stays -0.0
    assert torch.equal(torch.signbit(got), torch.signbit(expect))
    # the row maximum block sits at 6 * 2**13 at most, below the e5m2 maximum 57344
    assert w8.float().abs().max() <= 6 * 2.0 ** max_shift("e5m2") <= 57344


def test_e5m2_window_is_28_binades():
    assert max_shift("e5m2") - min_shift("e5m2") == 28


@pytest.mark.parametrize("spread", [29, 30, 60])
def test_e5m2_refuses_a_spread_beyond_28(spread):
    blocks, scales = _spread_case(28, seed=1)
    scales[3, 1] = 127 - spread  # one block of one row falls out of the window
    with pytest.raises(ValueError, match="e5m2 cannot hold them exactly"):
        mxfp4_to_fp8_rows(blocks, scales, "e5m2")


def test_e5m2_never_zeroes_a_weight():
    # every code of every scale in a wide, legal range comes back unchanged, and none is zero unless its code is
    blocks, scales = random_mxfp4(256, 1024, 100, 128, seed=7)
    w8, row_scale, clamped = mxfp4_to_fp8_rows(blocks, scales, "e5m2")
    expect = mxfp4_dequant_reference(blocks, scales)
    assert clamped == 0
    assert torch.equal(w8.float() * row_scale[:, None], expect)
    assert torch.equal(w8.float() == 0, expect == 0)


def test_e5m2_row_scale_is_a_power_of_two_from_the_row_maximum():
    blocks, scales = _spread_case(10, seed=3)
    scales[5, 4] = 130  # raises that row's maximum
    _, row_scale, _ = mxfp4_to_fp8_rows(blocks, scales, "e5m2")
    assert row_scale[0] == 2.0 ** (127 - 13 - 127)
    assert row_scale[5] == 2.0 ** (130 - 13 - 127)


def test_router_picks_top_k_and_renormalizes():
    torch.manual_seed(0)
    x = torch.randn(5, 16, dtype=torch.bfloat16)
    w = torch.randn(16, 32, dtype=torch.bfloat16)
    bias = torch.zeros(32)
    weights, ids = route(x, w, bias, top_k=4, scale=2.0)
    assert ids.shape == (5, 4) and weights.shape == (5, 4)
    torch.testing.assert_close(weights.sum(-1), torch.full((5,), 2.0), atol=2e-2, rtol=0)
    expected = torch.topk(torch.sigmoid(x.float() @ w.float()), 4, dim=-1).indices
    assert torch.equal(ids.sort(-1).values, expected.sort(-1).values)


def test_padding_rows_route_to_no_expert():
    torch.manual_seed(0)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    weights, ids = route(x, torch.randn(16, 32, dtype=torch.bfloat16), torch.zeros(32), 4, 1.0)
    mask = torch.tensor([True, True, False, False])  # two padding rows, as in a decode bucket
    comb = dense_routing(weights * mask.unsqueeze(1).float(), ids, 32)
    assert comb.shape == (4, 32)
    assert (comb[2:] == 0).all()
    assert ((comb[:2] != 0).sum(-1) == 4).all()

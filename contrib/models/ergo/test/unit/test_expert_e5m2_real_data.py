# SPDX-License-Identifier: Apache-2.0
"""The e5m2 expert conversion on real MXFP4 blocks and scales of the released checkpoint.

Needs a local sample of the checkpoint; skipped when ``ERGO_MXFP4_SAMPLE_DIR`` is unset or missing. The directory
holds ``blocks/L{layer}_{up|down}_e{expert}.u8`` (one expert's uint8 ``blocks``: up ``[I, H // 2]``, down
``[H, I // 2]``, row-major) and ``scales/layer{layer}_{up|down}.u8`` (all 256 experts' uint8 ``scales``:
up ``[256, I, H // 32]``, down ``[256, H, I // 32]``). Sampled: layers 5, 61 and 62, five experts each,
including the three experts whose ``down_proj`` the e4m3 converter flushed to zero (layer 5 expert 206,
layer 61 expert 174, layer 62 expert 74).

For every sampled tensor the e5m2 rows, decoded back to float and multiplied by the row scale, must equal the
MXFP4 dequantisation (code x 2**exp) exactly, with no block set to zero. The flagged tensors must also show
that the legacy e4m3 converter does zero blocks (so the test sees the difference it is there to remove).
"""

import glob
import os
import re

import numpy as np
import pytest
import torch

from ergo_neuron.mxfp4 import mxfp4_dequant_reference, mxfp4_to_fp8_rows

H, I, N_EXPERTS = 8192, 4096, 256
SAMPLE_DIR = os.environ.get("ERGO_MXFP4_SAMPLE_DIR", "")
# (layer, expert) -> blocks of its down_proj that the e4m3 converter zeroes; the three sum to 13,571
FLAGGED_ZEROED = {(5, 206): 19, (61, 174): 6726, (62, 74): 6826}
FLAGGED = set(FLAGGED_ZEROED)

pytestmark = pytest.mark.skipif(
    not (SAMPLE_DIR and os.path.isdir(os.path.join(SAMPLE_DIR, "blocks"))),
    reason="set ERGO_MXFP4_SAMPLE_DIR to a directory with blocks/ and scales/ of the released checkpoint",
)


def _cases():
    out = []
    for path in sorted(glob.glob(os.path.join(SAMPLE_DIR, "blocks", "L*_e*.u8"))):
        m = re.match(r"L(\d+)_(up|down)_e(\d+)\.u8", os.path.basename(path))
        out.append((int(m.group(1)), m.group(2), int(m.group(3))))
    return out


def _load(layer, kind, expert):
    rows, cols = (I, H) if kind == "up" else (H, I)
    blocks = np.fromfile(os.path.join(SAMPLE_DIR, "blocks", f"L{layer}_{kind}_e{expert}.u8"), dtype=np.uint8)
    blocks = torch.from_numpy(blocks).view(rows, cols // 2)
    scales = np.memmap(os.path.join(SAMPLE_DIR, "scales", f"layer{layer}_{kind}.u8"), dtype=np.uint8, mode="r")
    scales = scales.reshape(N_EXPERTS, rows, cols // 32)[expert]
    return blocks, torch.from_numpy(np.array(scales))


def test_the_sample_covers_the_flagged_experts():
    have = {(layer, expert) for layer, kind, expert in _cases() if kind == "down"}
    assert FLAGGED <= have
    assert {layer for layer, _, _ in _cases()} == {5, 61, 62}
    assert len(_cases()) == 30


@pytest.mark.parametrize("layer,kind,expert", _cases() if SAMPLE_DIR else [])
def test_e5m2_rows_equal_the_mxfp4_values(layer, kind, expert):
    blocks, scales = _load(layer, kind, expert)
    rows_per_chunk = 1024
    flagged = kind == "down" and (layer, expert) in FLAGGED
    zeroed_e4m3 = 0
    max_spread = 0
    for r in range(0, blocks.shape[0], rows_per_chunk):
        b, s = blocks[r : r + rows_per_chunk], scales[r : r + rows_per_chunk]
        w8, row_scale, n = mxfp4_to_fp8_rows(b, s, "e5m2")
        assert n == 0 and w8.dtype == torch.float8_e5m2
        got = w8.float() * row_scale[:, None]
        expect = mxfp4_dequant_reference(b, s)
        assert torch.equal(got, expect), f"L{layer} {kind} e{expert} rows {r}..: e5m2 differs from MXFP4"
        assert torch.equal(torch.signbit(got), torch.signbit(expect))
        si = s.to(torch.int16)
        max_spread = max(max_spread, int((si.amax(-1, keepdim=True) - si).max()))
        if flagged:
            zeroed_e4m3 += mxfp4_to_fp8_rows(b, s, "e4m3")[2]
    assert max_spread <= 28
    if flagged:
        assert zeroed_e4m3 == FLAGGED_ZEROED[(layer, expert)]

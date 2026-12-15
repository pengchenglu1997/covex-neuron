# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end test of the split KV pool (VLLM_NEURON_KV_SPLIT_POOL=1) through the real vLLM engine.

The split changes where KV blocks live (a block pool and buffers of their own for the FP8 global layers
and for the BF16 sliding layers), not what attention computes. This test runs the tiny random-weight Ergo
(``ergo_tiny_ckpt``) with the served FP8 configuration twice, with the flag off (the stock shared pool,
FP8 layers on their own ``separate_fp8`` buffers) and on, on the same prompts as ``test_tiny_e2e_fp8``
(shorter than the window, several prefill chunks, prefix-cache hits, concurrent requests, a short prompt
again after the long ones), and compares tokens and logits token by token.

It needs ``ergo_tiny_ckpt.py`` and ``test_tiny_e2e_fp8.py`` (the end-to-end helper) next to it and is
skipped without them.

    VLLM_NEURON_CPU_MODE=1 ERGO_E2E_OUT=/some/dir pytest contrib/models/ergo/test/unit/test_tiny_e2e_split_pool.py -s
"""

import json
import os

import pytest
import torch

e2e = pytest.importorskip("test_tiny_e2e_fp8", reason="needs the tiny end-to-end helper")

# Two engine starts, minutes on CPU: opt in, so a unit-test run (the device script's T0 included) skips it.
pytestmark = pytest.mark.skipif(
    os.environ.get("ERGO_E2E_SPLIT") != "1", reason="Set ERGO_E2E_SPLIT=1 to run the two-engine comparison."
)

ARM = "fp8_sep8_p1"  # FP8 global KV, BF16 prefill copy, own FP8 buffers: the served configuration
CHUNK = "chunk128"
# The tiny engine has 256 block ids (num_gpu_blocks_override). The sliding pool gets 64 of them.
SLIDING_BLOCKS = "64"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from vllm_neuron.vllm.patches import split_kv_pool_patch as sp

    ckpt = e2e.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ergo_split")))
    names = ("VLLM_NEURON_KV_SPLIT_POOL", "VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS")
    old = {k: os.environ.get(k) for k in names}
    calls = []
    real_split = sp.split_kv_cache_configs

    def counted(vllm_config, configs, **kwargs):
        out = real_split(vllm_config, configs, **kwargs)
        calls.append([(c.num_blocks, c.sliding_num_blocks) for c in out])
        return out

    try:
        os.environ.pop("VLLM_NEURON_KV_SPLIT_POOL", None)
        stock = e2e._run_arm(ckpt, ARM, CHUNK)
        stock_calls = list(calls)
        os.environ["VLLM_NEURON_KV_SPLIT_POOL"] = "1"
        os.environ["VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS"] = SLIDING_BLOCKS
        sp.split_kv_cache_configs = counted
        # The plugin hook ran at import, before the flag was set: install it now.
        assert sp.apply_split_kv_pool_patch()
        split = e2e._run_arm(ckpt, ARM, CHUNK)
    finally:
        sp.split_kv_cache_configs = real_split
        sp.remove_split_kv_pool_patch()
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return stock, split, stock_calls, calls


def test_split_pool_matches_the_stock_pool_token_by_token(runs):
    stock, split, _, _ = runs
    names = list(stock["_lens"])
    assert names == list(split["_lens"])
    rows = {}
    for name in names:
        s, p = stock[name], split[name]
        rows[name] = {
            "len": stock["_lens"][name],
            "same_tokens": s["tokens"] == p["tokens"],
            "logits_bitwise_equal": bool(torch.equal(s["logits"], p["logits"])),
            "max_abs_logit_diff": float((s["logits"] - p["logits"]).abs().max()),
            "tokens": p["tokens"],
        }
    print("\nsplit pool vs stock pool, FP8 global KV, chunk 128")
    for name, r in rows.items():
        print(
            f"  {name:20s} len={r['len']:5d} same_tokens={r['same_tokens']!s:5} "
            f"bitwise={r['logits_bitwise_equal']!s:5} max|dlogit|={r['max_abs_logit_diff']:.3g} {r['tokens']}"
        )
    out = os.environ.get("ERGO_E2E_OUT", "/tmp/ergo_e2e_out")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "split_vs_stock.json"), "w") as f:
        json.dump(rows, f, indent=1)
    assert all(r["same_tokens"] for r in rows.values()), rows
    # Output-neutral: same attention math on the same values. Only the block ids differ.
    assert all(r["max_abs_logit_diff"] <= 1e-3 for r in rows.values()), rows


def test_split_run_used_the_split_pool(runs):
    """The second run really ran with two pools (G + S = the 256 ids of the tiny engine)."""
    stock, split, stock_calls, calls = runs
    assert stock_calls == []
    # one config per TP worker
    assert calls == [[(256 - int(SLIDING_BLOCKS), int(SLIDING_BLOCKS))] * 2]
    assert stock["_paths"].keys() == split["_paths"].keys()

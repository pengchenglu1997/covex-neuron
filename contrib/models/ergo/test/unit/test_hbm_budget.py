# SPDX-License-Identifier: Apache-2.0
"""tools/hbm_budget.py: the per-core HBM budget reproduces what past device starts logged.

The expected numbers below are copied from server logs of real starts (weights, "KV cache size" tokens, the
runtime's memory tables), not computed from the tool.
"""

import copy
import importlib.util
import json
import os
import sys

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses looks its module up here
    spec.loader.exec_module(mod)
    return mod


hb = _load("hbm_budget")
CALIB = hb.load_json(hb.DEFAULT_CALIBRATION)
CFG = hb.ergo_config(None)
GIB = hb.GIB


def _run(label):
    return next(r for r in CALIB["runs"] if r["label"] == label)


def _budget(label, **over):
    s = hb.settings_for_run(_run(label), CFG, hb.DSPARK_DRAFTER)
    for k, v in over.items():
        setattr(s, k, v)
    return hb.compute_budget(s, CALIB)


# ------------------------------------------------------------------ weights, ring (logged byte counts)


def test_target_weights_are_the_logged_16_98_gib():
    w = sum(hb.target_weight_bytes(CFG, 64).values())
    assert w == 18_234_506_240 + 1_048_576  # parameters + the rope tables
    assert round(w / GIB, 2) == 16.98


def test_dspark_ring_and_fused_weight_match_the_server_log():
    # "DSpark: ring 347247648 bytes per core ... fused context K/V weight 20971520 bytes"
    ring, fused, ring_len = hb.dspark_ring_bytes(hb.DSPARK_DRAFTER, 64, 32, 4096)
    assert (ring, fused, ring_len) == (347_247_648, 20_971_520, 4104)


def test_drafter_weights_plus_target_are_the_logged_17_56_gib():
    d = hb.drafter_weight_bytes(hb.DSPARK_DRAFTER, 64, 262144, 8192)
    assert sum(d.values()) == 253_954_560
    res = _budget("dspark-0.78-b32")
    assert round(res["weights_accounted"] / GIB, 2) == 17.56


# ------------------------------------------------------------------ KV pool (logged "KV cache size")


@pytest.mark.parametrize(
    "label,tokens,blocks_per_request",
    [
        ("bf16-0.86", 3_162_620, 2483),
        ("bf16-0.82", 2_332_374, 2483),
        ("dspark-0.80-6b", 1_534_646, 2291),
        ("dspark-0.78-6b", 1_084_733, 2291),
        ("fp8-0.76-6b", 1_851_644, 2915),
    ],
)
def test_kv_tokens_match_the_server_log_exactly(label, tokens, blocks_per_request):
    res = _budget(label)
    assert res["kv"]["tokens"] == tokens
    assert res["kv"]["blocks_per_request"] == blocks_per_request


def test_in_flight_reservation_matters():
    """Counting one in-flight batch instead of two for the plain server changes the logged token count."""
    wrong = _budget("bf16-0.86", max_concurrent_batches=1)
    assert wrong["kv"]["tokens"] != 3_162_620


def test_vllm_page_and_sliding_block_rules_agree():
    pytest.importorskip("vllm")
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    full = FullAttentionSpec(block_size=32, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    fp8 = FullAttentionSpec(block_size=32, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn)
    sw = SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16,
                           sliding_window=512)
    plan = hb.plan_kv(CFG, 64, 8, 32, "bf16", 524288, 4096)
    assert plan.page_bytes["global"] == full.page_size_bytes
    plan8 = hb.plan_kv(CFG, 64, 8, 32, "fp8-global", 524288, 4096)
    assert plan8.page_bytes == {"global": fp8.page_size_bytes, "sliding": sw.page_size_bytes}
    assert sw.max_admission_blocks_per_request(max_in_flight_tokens=4096, max_model_len=524288) == hb.cdiv(
        511 + 4096, 16) + 1


# ------------------------------------------------------------------ calibration and verdicts


def test_calibration_reproduces_every_logged_run():
    rows, ok = hb.calibrate(CALIB, CFG, hb.DSPARK_DRAFTER)
    bad = [(r["run"], c["name"]) for r in rows for c in r["checks"] if not c["ok"]]
    assert ok and not bad, bad
    assert len(rows) >= 6


def test_calibration_fails_when_the_drafter_ring_is_forgotten(monkeypatch):
    """The check is sensitive: a budget that leaves the DSpark ring out no longer matches the logs."""
    monkeypatch.setattr(hb, "dspark_ring_bytes", lambda *a, **k: (0, 0, 4104))
    rows, ok = hb.calibrate(CALIB, CFG, hb.DSPARK_DRAFTER)
    assert not ok
    assert any(not c["ok"] and c["name"] == "KV tokens" for r in rows for c in r["checks"])


def test_calibration_fails_when_graphs_are_free():
    calib = copy.deepcopy(CALIB)
    calib["profiles"]["dspark"]["graph_mib"] = 0.0
    _, ok = hb.calibrate(calib, CFG, hb.DSPARK_DRAFTER)
    assert not ok


def test_dspark_with_six_buckets_does_not_fit_at_0_80_and_0_82():
    # 2026-12-12: 56 graphs per core, the start failed at graph 28 while loading model code.
    for mem in (0.80, 0.82):
        res = _budget("dspark-0.80-6b", mem=mem)
        assert res["graphs"]["total"] == 56
        assert res["verdict"] == "does-not-fit" and res["margin"] < -3 * GIB


def test_dspark_single_bucket_fits_at_0_78():
    # 2026-12-13: num_seqs_buckets [32], 11 graphs per core, every graph loaded.
    res = _budget("dspark-0.78-b32")
    assert res["graphs"]["total"] == 11
    assert res["verdict"] == "fits" and res["margin"] > 2 * GIB


def test_more_buckets_or_more_memory_never_help():
    base = _budget("dspark-0.78-b32")
    more = _budget("dspark-0.78-b32", num_seqs_buckets=[8, 16, 32])
    assert more["margin"] < base["margin"]
    greedy = _budget("dspark-0.78-b32", mem=0.84)
    assert greedy["margin"] < base["margin"]


def test_fp8_separate_carrier_costs_a_second_pool():
    alias = _budget("fp8-0.76-6b", fp8_carrier="alias")
    sep = _budget("fp8-0.76-6b", fp8_carrier="separate")
    assert sep["categories"]["FP8 separate carriers"] == alias["kv"]["num_blocks"] * 16 * 8192
    assert sep["margin"] < alias["margin"]


def test_headroom_variable_sets_the_pool():
    # KV = HBM - weights - headroom (the budget ignores the memory fraction and the cap).
    res = _budget("bf16-0.86", reserved_headroom_gib=4.0)
    expect = int(24 * GIB) - res["weights_accounted"] - 4 * GIB
    assert abs(res["kv"]["budget"] - expect) < res["kv"]["bytes_per_block"] + 1


# ------------------------------------------------------------------ inputs and command line


def test_index_check_flags_a_mismatch():
    keys = {f"layers.{i}.feed_forward.gate_kernel": "a.safetensors" for i in range(1, 64)}
    keys.update({f"layers.{i}.attention.q": "a.safetensors" for i in range(64)})
    assert hb.check_index({"weight_map": keys}, CFG) == []
    short = {k: v for k, v in keys.items() if not k.startswith("layers.63.")}
    assert any("63 layers" in w for w in hb.check_index({"weight_map": short}, CFG))


def test_config_json_overrides_defaults_and_bad_shapes_are_refused():
    cfg = hb.ergo_config({"num_hidden_layers": 8, "global_attention_every_n_layers": 4})
    assert cfg["layer_types"].count("full_attention") == 2
    with pytest.raises(ValueError, match="split over TP"):
        hb.target_weight_bytes(CFG, 48)


def test_cli_exit_code_follows_the_verdict(tmp_path, capsys):
    fits = ["--mem", "0.78", "--spec", "dspark", "--additional-config",
            json.dumps({"neuron_config": {"num_seqs_buckets": [32]}})]
    assert hb.main(fits) == 0
    assert "VERDICT: fits" in capsys.readouterr().out
    assert hb.main(["--mem", "0.80", "--spec", "dspark"]) == 1
    assert "VERDICT: does-not-fit" in capsys.readouterr().out
    assert hb.main(fits + ["--json", "--min-margin-gib", "100"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["verdict"] == "fits" and doc["graphs"]["total"] == 11


def test_cli_reads_a_config_file(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"model_type": "ergo", "num_hidden_layers": 64}))
    assert hb.main(["--config", str(p), "--mem", "0.82"]) == 0
    assert hb.main(["--calibrate"]) == 0

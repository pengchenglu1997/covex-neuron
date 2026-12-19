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


def test_group_ring_counts_the_shared_slots_and_the_wider_weights():
    """The figures of the model itself (test_dspark_drafter.py, test_group_ring_memory_at_the_shipped_sizes)."""
    off = hb.dspark_ring_bytes(hb.DSPARK_DRAFTER, 64, 32, 32768)
    on = hb.dspark_ring_bytes(hb.DSPARK_DRAFTER, 64, 32, 32768, group_ring=True)
    assert off[0] == 2_773_242_912 and on[0] == off[0] * 5 // 33 and on[1:] == off[1:]
    layers = [hb.drafter_weight_bytes(hb.DSPARK_DRAFTER, 64, 262144, 8192, g)["drafter layers"] for g in (False, True)]
    assert layers[1] - layers[0] == 5 * 2 * 8192 * 7 * 128 * 2
    assert hb.dspark_ring_bytes(hb.DSPARK_DRAFTER, 8, 32, 32768, True) == hb.dspark_ring_bytes(hb.DSPARK_DRAFTER, 8, 32, 32768)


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


# ------------------------------------------------------------------ the profile of the build at ec27f42
#
# Device figures copied from the records of the two starts (neuron-monitor report at ready, fullest logical core,
# bytes per category) and from the driver's counters after the largest shapes; not computed from the tool.

MONITOR_12_12 = dict(constants=224809852, model_code=2373992960, model_shared_scratchpad=603979776,
                     runtime_memory=17093376, tensors=21175566812)  # build e561879, MEM 0.82
MONITOR_EC27F42 = dict(constants=224826708, model_code=1655243648, model_shared_scratchpad=603979776,
                       runtime_memory=17093376, tensors=21177664012)  # build ec27f42, MEM 0.82
PEAK_EC27F42_GIB = 22.370  # driver peak counter, fullest core, after one 524K prompt, 32 at once, 31 decodes + 1 long
NEW = "bf16-ec27f42"


def _new(mem, **over):
    s = hb.Settings(cfg=CFG, mem=mem, profile=NEW)
    for k, v in over.items():
        setattr(s, k, v)
    return hb.compute_budget(s, CALIB)


def test_only_model_code_differs_between_the_two_builds():
    same = [k for k in MONITOR_12_12 if k != "model_code"]
    for k in same:  # within 20 KiB (constants) and 2.1 MB (tensors)
        assert abs(MONITOR_12_12[k] - MONITOR_EC27F42[k]) < 2.2e6, k
    assert (MONITOR_12_12["model_code"] - MONITOR_EC27F42["model_code"]) / hb.MIB == pytest.approx(685.4, abs=0.1)


def test_default_profile_is_still_the_12_12_build():
    s = hb.Settings(cfg=CFG, mem=0.82)
    assert hb.compute_budget(s, CALIB)["profile"] == "bf16"
    assert hb.compute_budget(s, CALIB)["margin"] / GIB == pytest.approx(0.686, abs=0.001)
    s.mem = 0.84
    assert hb.compute_budget(s, CALIB)["margin"] / GIB == pytest.approx(0.206, abs=0.001)
    assert hb.main(["--mem", "0.84", "--min-margin-gib", "0.5"]) == 1  # the refusal that started the refit


def test_old_profile_matches_the_12_12_monitor_within_one_percent_of_the_non_tensor_part():
    mon = sum(v for k, v in MONITOR_12_12.items() if k != "tensors") / hb.MIB
    pred, _ = hb.nontensor_mib(CALIB["profiles"]["bf16"], 19)
    assert abs(pred - mon) < 0.01 * mon  # 3079.2 (failure table) against 3070.7 (monitor at ready)


def test_new_profile_reproduces_the_monitor_and_the_peak_of_its_start():
    res = _new(0.82)
    mon = sum(MONITOR_EC27F42.values()) / GIB
    assert (res["tensors"] + res["nontensor"]) / GIB == pytest.approx(mon, abs=0.002)  # 22.053 at ready
    assert res["total"] / GIB == pytest.approx(PEAK_EC27F42_GIB, abs=0.002)
    assert res["kv"]["tokens"] == 2332374
    # the 12-12 profile misses this build by 0.44 GiB at the peak: the reason for the refit
    old = hb.compute_budget(hb.Settings(cfg=CFG, mem=0.82), CALIB)
    assert (old["total"] / GIB - PEAK_EC27F42_GIB) > 0.4


@pytest.mark.parametrize("mem, blocks, margin, passes", [
    (0.82, 11046, 1.130, True),
    (0.83, 12029, 0.890, True),
    (0.84, 13012, 0.650, True),
    (0.85, 13995, 0.410, False),  # under the unchanged 0.5 GiB gate
])
def test_new_profile_predictions_and_the_unchanged_gate(mem, blocks, margin, passes, capsys):
    res = _new(mem)
    assert res["kv"]["num_blocks"] == blocks
    assert res["margin"] / GIB == pytest.approx(margin, abs=0.002)
    rc = hb.main(["--mem", str(mem), "--profile", NEW, "--min-margin-gib", "0.5"])
    assert (rc == 0) == passes
    assert f"profile: {NEW}" in capsys.readouterr().out


def test_each_step_of_mem_costs_exactly_the_kv_pool_step():
    # The model puts everything but the KV pool at its measured size; a step of MEM moves the pool only.
    m = [_new(x)["margin"] for x in (0.82, 0.83, 0.84, 0.85)]
    steps = [(a - b) / GIB for a, b in zip(m, m[1:])]
    assert all(0.235 < s < 0.245 for s in steps), steps


def test_the_peak_growth_term_is_what_keeps_the_prediction_honest():
    calib = copy.deepcopy(CALIB)
    calib["profiles"][NEW]["serving_growth_mib"] = 0.0  # a model that stops at 'ready'
    _, ok = hb.calibrate(calib, CFG, hb.DSPARK_DRAFTER)
    assert not ok
    s = hb.Settings(cfg=CFG, mem=0.85, profile=NEW)
    assert hb.compute_budget(s, calib)["margin"] / GIB > 0.5  # would have passed 0.85 against a measured peak
    assert hb.compute_budget(s, CALIB)["margin"] / GIB < 0.5


def test_calibration_fails_when_the_new_profile_is_the_old_one():
    calib = copy.deepcopy(CALIB)
    calib["profiles"][NEW] = copy.deepcopy(CALIB["profiles"]["bf16"])
    rows, ok = hb.calibrate(calib, CFG, hb.DSPARK_DRAFTER)
    assert not ok
    bad = {c["name"] for r in rows if r["run"] == "bf16-ec27f42-0.82" for c in r["checks"] if not c["ok"]}
    assert {"used at ready", "used at the peak"} <= bad


def test_profile_fitted_on_one_start_is_exact_at_its_graph_count_only():
    prof = CALIB["profiles"][NEW]
    at19, notes = hb.nontensor_mib(prof, 19)
    assert notes == [] and at19 == pytest.approx(2385.3, abs=0.05)
    more, notes_more = hb.nontensor_mib(prof, 22)
    assert more == pytest.approx(at19 + 3 * prof["graph_mib"]) and "upper bound" in notes_more[0]
    fewer, notes_fewer = hb.nontensor_mib(prof, 4)
    assert fewer == at19 and "no credit" in notes_fewer[0]
    # a profile without fitted_graphs keeps the linear rule of the older profiles
    lin, _ = hb.nontensor_mib(CALIB["profiles"]["bf16"], 4)
    assert lin < hb.nontensor_mib(CALIB["profiles"]["bf16"], 19)[0]


def test_new_profile_with_more_buckets_costs_more_and_says_so(capsys):
    base = _new(0.82)
    wide = _new(0.82, num_seqs_buckets=[1, 2, 4, 8, 16, 32, 64])
    assert wide["graphs"]["total"] == 22 and wide["notes"]
    assert (base["margin"] - wide["margin"]) / GIB == pytest.approx(3 * 93.0 / 1024, abs=0.002)
    narrow = _new(0.82, num_seqs_buckets=[32])
    assert narrow["margin"] == base["margin"] and narrow["notes"]


def test_unknown_profile_names_the_known_ones():
    with pytest.raises(ValueError, match="bf16-ec27f42"):
        hb.compute_budget(hb.Settings(cfg=CFG, profile="nope"), CALIB)


def test_new_profile_refuses_a_drafter_and_flags_fp8_kv():
    with pytest.raises(ValueError, match="without a drafter"):
        hb.compute_budget(hb.Settings(cfg=CFG, mem=0.8, profile=NEW, drafter_cfg=hb.DSPARK_DRAFTER), CALIB)
    res = _new(0.84, kv_dtype="fp8-global")
    assert any("fitted with bf16 KV" in n for n in res["notes"])
    assert not any("fitted with" in n for n in _new(0.84)["notes"])


# ---- FP32 audit and the draft placeholder tables -------------------------------------------------------------

MIB = hb.MIB


def test_fp32_audit_agrees_with_the_weight_table_it_sits_beside():
    """Two separate sums over the same modules: the audit's FP32 rows must equal the matching rows of the budget."""
    rows = {r["name"]: r for r in hb.fp32_resident_bytes(CFG, 64)}
    w = hb.target_weight_bytes(CFG, 64)
    assert rows["embedding table"]["bytes"] == w["embedding (fp32, vocab-sharded)"] == 128 * MIB
    assert rows["norm weights and residual gates"]["bytes"] == w["norms and residual gates (fp32)"]
    assert rows["rotary tables"]["bytes"] == w["rope tables (fp32 buffers)"]
    # The expert group of the budget holds FP8 weights plus these three FP32 groups.
    n_moe, El, H, I = 63, 4, CFG["hidden_size"], CFG["moe_intermediate_size"]
    fp8 = n_moe * 2 * El * H * I
    fp32 = sum(rows[n]["bytes"] for n in ("expert scales", "expert output norms"))
    assert fp8 + fp32 == w["routed experts (fp8 + scales + norm)"]


def test_only_the_embedding_has_a_smaller_form_and_the_switch_halves_it():
    rows = hb.fp32_resident_bytes(CFG, 64)
    smaller = [r for r in rows if r["bf16_bytes"] is not None]
    assert [r["name"] for r in smaller] == ["embedding table"]
    assert smaller[0]["bf16_bytes"] * 2 == smaller[0]["bytes"] == 128 * MIB


def test_draft_placeholder_tables_are_two_vocabulary_tables_in_bf16():
    got = hb.draft_placeholder_bytes(hb.DSPARK_DRAFTER, 64, CFG["vocab_size"], CFG["hidden_size"])
    assert got == 128 * MIB
    # The budget counts the same two tables in the drafter's weights.
    d = hb.drafter_weight_bytes(hb.DSPARK_DRAFTER, 64, CFG["vocab_size"], CFG["hidden_size"])
    assert d["drafter embedding (bf16 placeholder)"] + d["drafter lm_head (bf16 placeholder)"] == got


def test_fp32_audit_cli_prints_the_list(capsys):
    assert hb.main(["--fp32-audit"]) == 0
    out = capsys.readouterr().out
    assert "embedding table" in out and "128.00 MiB" in out and "draft placeholder tables" in out

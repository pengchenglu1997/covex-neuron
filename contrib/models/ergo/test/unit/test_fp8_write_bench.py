# SPDX-License-Identifier: Apache-2.0
"""The decode-write microbench (tools/fp8_write_bench.py) runs on CPU as a dry run."""

import importlib.util
import json
import os
import sys

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import torch

import ergo_neuron.attention as M

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "fp8_write_bench.py")


def _load():
    spec = importlib.util.spec_from_file_location("fp8_write_bench", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fp8_write_bench"] = mod  # the spawned --cores workers pickle their entry point by module name
    spec.loader.exec_module(mod)
    return mod


def test_cpu_dry_run_times_every_variant_and_checks_bytes(tmp_path, capsys):
    bench = _load()
    saved = {n: getattr(M, n) for n in bench.FP8_FLAG_NAMES.values()}
    out = tmp_path / "bench.json"
    results = bench.main(
        ["--cpu", "--blocks", "64", "--batch", "1", "4", "--layers", "3", "--iters", "5", "--warmup", "1",
         "--json", str(out)]
    )
    # the module switches are restored
    assert {n: getattr(M, n) for n in bench.FP8_FLAG_NAMES.values()} == saved
    assert len(results) == 2 * len(bench.VARIANTS)
    assert {r["variant"] for r in results} == set(bench.VARIANTS)
    for r in results:
        assert r["iters"] == 5 and r["median_ms"] >= 0
        if r["variant"].startswith("fp8"):
            assert r["bytes_equal_to_fp8_current"] is True
    data = json.loads(out.read_text())
    assert data["meta"]["device_numbers"] is False and data["meta"]["device_numbers_status"] == "to be measured"
    assert len(data["results"]) == len(results)
    table = capsys.readouterr().out
    assert "DRY RUN" in table and "fp8_lane_scatter" in table and "bf16" in table


def test_cpu_dry_run_compiled_under_dynamo_fullgraph_with_the_u8_carrier():
    bench = _load()
    results = bench.main(
        ["--cpu", "--cpu-compile", "--cache", "u8", "--blocks", "64", "--batch", "4", "--layers", "2",
         "--iters", "3", "--warmup", "1", "--variants", "noop", "fp8_current", "fp8_all_three"]
    )
    assert [r["variant"] for r in results] == ["noop", "fp8_current", "fp8_all_three"]
    assert all(r["bytes_equal_to_fp8_current"] for r in results if r["variant"].startswith("fp8"))


SMALL = ["--cpu", "--blocks", "64", "--batch", "4", "--layers", "2", "--iters", "4", "--warmup", "1"]


def test_cpu_concurrent_run_with_two_cores_aggregates_and_writes_json(tmp_path, capsys):
    bench = _load()
    out = tmp_path / "conc.json"
    results = bench.main(SMALL + ["--cores", "2", "--variants", "noop", "bf16", "fp8_current", "fp8_lane_scatter",
                                  "--json", str(out)])
    assert [r["variant"] for r in results] == ["noop", "bf16", "fp8_current", "fp8_lane_scatter"]
    for r in results:
        c = r["concurrent"]
        assert c["cores"] == 2 and len(c["per_core_median_ms"]) == 2 and len(c["per_core_p90_ms"]) == 2
        assert c["max_median_ms"] == max(c["per_core_median_ms"]) and c["min_median_ms"] == min(c["per_core_median_ms"])
        assert c["max_p90_ms"] == max(c["per_core_p90_ms"])
        assert c["bytes_equal_all"] is (True if r["variant"].startswith("fp8") else None)
    data = json.loads(out.read_text())
    conc = data["meta"]["concurrent"]
    assert conc["cores"] == 2
    # each worker was pinned to its own core, at LNC 2, in its own process
    assert [w["visible_cores"] for w in conc["workers"]] == ["0", "1"]
    assert {w["logical_nc_config"] for w in conc["workers"]} == {"2"}
    assert len({w["pid"] for w in conc["workers"]}) == 2 and os.getpid() not in {w["pid"] for w in conc["workers"]}
    assert data["meta"]["args"]["cores"] == 2
    assert data["results"][2]["concurrent"]["per_core_median_ms"] == results[2]["concurrent"]["per_core_median_ms"]
    text = capsys.readouterr().out
    assert "all 2 cores at once" in text and "per-core medians" in text and "single core" in text
    assert "NEURON_RT_VISIBLE_CORES=0..1" in text


def test_workers_wait_on_the_start_barrier_after_warmup_before_timing():
    bench = _load()
    events = []

    class Barrier:
        def wait(self, timeout=None):
            events.append("barrier")

    args = bench.argparse.Namespace(cache="plain_fp8", layers=2, pool=2, iters=3, warmup=2, preset="default",
                                    barrier_timeout=5)
    import torch

    r = bench.run_variant(M, "bf16", bench.VARIANTS["bf16"], 16, 2, args, torch.device("cpu"), None, None, Barrier())
    assert events == ["barrier"] and r["iters"] == 3


def test_a_failing_worker_aborts_the_run_instead_of_hanging(tmp_path):
    bench = _load()
    import pytest

    ns = bench.argparse.Namespace(cpu=True, cpu_compile=False, preset="default", blocks=[1], batch=[4], layers=2,
                                  iters=2, warmup=1, pool=2, cache="plain_fp8", variants=["noop", "bf16"],
                                  barrier_timeout=30)
    # a shape the bench cannot build (one block leaves none above 0 to write into): every worker fails
    with pytest.raises(RuntimeError, match="worker run on 2 core.s. failed"):
        bench.run_phase(ns, 2)
    with pytest.raises(RuntimeError, match="worker run on 1 core.s. failed"):  # main: the single-core pass fails first
        bench.main(["--cpu", "--blocks", "1", "--batch", "4", "--layers", "2", "--iters", "2", "--warmup", "1",
                    "--cores", "2", "--variants", "noop", "bf16"])


def test_aggregate_takes_every_cores_median_and_the_max():
    bench = _load()
    row = lambda m, p, ok=None: {"variant": "fp8_current", "blocks": 8, "batch": 1, "median_ms": m, "p90_ms": p,
                                 **({"bytes_equal_to_fp8_current": ok} if ok is not None else {})}
    agg = bench.aggregate([[row(1.0, 1.5, True)], [row(3.0, 3.5, True)], [row(2.0, 2.5, False)]])
    assert agg == [{"cores": 3, "per_core_median_ms": [1.0, 3.0, 2.0], "max_median_ms": 3.0, "min_median_ms": 1.0,
                    "per_core_p90_ms": [1.5, 3.5, 2.5], "max_p90_ms": 3.5, "bytes_equal_all": False}]


def test_served_preset_uses_block_16_for_bf16_and_32_for_fp8_and_prints_it(tmp_path, capsys):
    bench = _load()
    out = tmp_path / "served.json"
    results = bench.main(SMALL + ["--preset", "served", "--variants", "noop", "bf16", "fp8_current", "fp8_all_three",
                                  "--json", str(out)])
    sizes = {r["variant"]: r["block_size"] for r in results}
    assert sizes == {"noop": 32, "bf16": 16, "fp8_current": 32, "fp8_all_three": 32}
    assert all(r["bytes_equal_to_fp8_current"] for r in results if r["variant"].startswith("fp8"))
    text = capsys.readouterr().out
    assert "preset: served" in text and "block size FP8 32, BF16 16" in text
    meta = json.loads(out.read_text())["meta"]
    assert meta["preset"] == "served" and meta["args"]["preset"] == "served"
    assert bench.PRESETS["served"]["blocks"] == [10295, 17492] and bench.PRESETS["served"]["batch"] == [1, 8, 32]


def test_default_preset_is_unchanged_and_explicit_shapes_override_the_preset(capsys):
    bench = _load()
    results = bench.main(SMALL + ["--variants", "bf16"])
    assert results[0]["block_size"] == 32 and results[0]["blocks"] == 64
    assert "preset: default" in capsys.readouterr().out
    assert bench.PRESETS["default"]["blocks"] == [1024, 7200] and bench.PRESETS["default"]["batch"] == [1, 8, 32]


def _doc(rows, preset="default", **extra):
    meta = {"measured_on": "x", "device_numbers": True, "args": {"preset": preset, "layers": 16, "cache": "plain_fp8"}}
    return {"meta": meta, "results": rows, **extra}


def _row(variant, median, blocks=8, batch=1, conc=None):
    r = {"variant": variant, "blocks": blocks, "batch": batch, "median_ms": median}
    if conc is not None:
        r["concurrent"] = {"max_median_ms": conc}
    return r


def test_compare_runs_gives_the_difference_per_variant_and_net_of_noop():
    bench = _load()
    old = _doc([_row("noop", 1.0), _row("fp8_current", 3.0, conc=4.0), _row("bf16", 2.0)])
    new = [_row("noop", 1.5), _row("fp8_current", 2.5, conc=3.0), _row("fp8_lane_scatter", 2.0)]
    cmp = bench.compare_runs(old, new, _doc(new)["meta"], "old.json")
    by = {r["variant"]: r for r in cmp["rows"]}
    assert by["noop"]["delta_ms"] == 0.5 and by["noop"]["delta_pct"] == 50.0
    assert by["fp8_current"]["delta_ms"] == -0.5 and by["fp8_current"]["delta_pct"] == -16.67
    assert by["fp8_current"]["delta_minus_noop_ms"] == -1.0  # (2.5 - 1.5) - (3.0 - 1.0)
    assert by["fp8_current"]["delta_concurrent_max_ms"] == -1.0  # both runs have the concurrent max (4.0, 3.0)
    assert cmp["only_in_earlier"] == [("bf16", 8, 1)] and cmp["only_in_this_run"] == [("fp8_lane_scatter", 8, 1)]
    assert cmp["warnings"] == []
    # a different preset is flagged
    cmp2 = bench.compare_runs(old, new, _doc(new, preset="served")["meta"], "old.json")
    assert any("preset differs" in w for w in cmp2["warnings"])


def test_compare_runs_concurrent_difference_when_both_runs_have_it():
    bench = _load()
    old = _doc([_row("fp8_current", 3.0, conc=4.0)])
    new = [_row("fp8_current", 2.5, conc=3.5)]
    row = bench.compare_runs(old, new, _doc(new)["meta"], "o.json")["rows"][0]
    assert row["delta_concurrent_max_ms"] == -0.5 and row["delta_minus_noop_ms"] is None


def test_compare_to_option_prints_the_difference_and_stores_it_in_the_json(tmp_path, capsys):
    bench = _load()
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    args = SMALL + ["--variants", "noop", "fp8_current", "bf16"]
    bench.main(args + ["--json", str(first)])
    capsys.readouterr()
    bench.main(args + ["--compare-to", str(first), "--json", str(second)])
    text = capsys.readouterr().out
    assert f"Change since {first}" in text and "diff minus noop" in text
    cmp = json.loads(second.read_text())["compare_to"]
    assert cmp["file"] == str(first) and len(cmp["rows"]) == 3 and cmp["warnings"] == []
    old = json.loads(first.read_text())["results"]
    for row in cmp["rows"]:
        before = next(r for r in old if r["variant"] == row["variant"])
        assert row["old_median_ms"] == before["median_ms"]
        assert abs(row["delta_ms"] - (row["new_median_ms"] - before["median_ms"])) < 1e-3


def test_g2_ratio_within_30_percent_has_no_warning_and_beyond_it_a_note():
    bench = _load()
    res = [_row("bf16", 2.0), _row("fp8_current", 3.0)]  # bench difference +1.0 ms
    ok = bench.g2_check(res, 1.2)["per_shape"][0]  # ratio 0.83
    assert ok["bench_delta_ms"] == 1.0 and ok["ratio"] == 0.833 and ok["off"] is False and "within 30%" in ok["note"]
    off = bench.g2_check(res, 0.5)["per_shape"][0]  # ratio 2.0
    assert off["ratio"] == 2.0 and off["off"] is True
    assert "off by 100%" in off["note"] and "more than 30%" in off["note"]
    low = bench.g2_check(res, 2.0)["per_shape"][0]  # ratio 0.5
    assert low["off"] is True and "off by 50%" in low["note"]
    edge = bench.g2_check(res, 1 / 0.75)["per_shape"][0]  # ratio 0.75, 25% off
    assert edge["off"] is False
    zero = bench.g2_check(res, 0.0)["per_shape"][0]
    assert zero["ratio"] is None and zero["off"] is True and "undefined" in zero["note"]
    missing = bench.g2_check([_row("bf16", 2.0)], 1.0)["per_shape"][0]
    assert missing["bench_delta_ms"] is None and "was not run" in missing["note"]


def test_g2_uses_the_max_over_cores_when_the_run_was_concurrent():
    bench = _load()
    res = [_row("bf16", 2.0, conc=2.5), _row("fp8_current", 3.0, conc=4.5)]
    row = bench.g2_check(res, 2.0)["per_shape"][0]
    assert row["bench_delta_ms"] == 2.0 and row["ratio"] == 1.0 and "all cores" in row["basis"]


def test_g2_option_prints_ratio_and_note_and_stores_it_in_the_json(tmp_path, capsys):
    bench = _load()
    out = tmp_path / "g2.json"
    bench.main(SMALL + ["--variants", "bf16", "fp8_current", "--g2-delta-ms", "1000", "--json", str(out)])
    text = capsys.readouterr().out
    g2 = json.loads(out.read_text())["g2"]
    assert g2["g2_delta_ms"] == 1000.0 and g2["variant"] == "fp8_current" and g2["baseline"] == "bf16"
    row = g2["per_shape"][0]
    assert row["off"] is True  # a CPU eager difference is nowhere near 1000 ms
    assert "Bench vs full-model G2" in text and "NOTE:" in text and "ratio bench/G2" in text


def test_every_writing_variant_matches_the_cpu_reference_and_leaves_block_0_alone(capsys):
    bench = _load()
    results = bench.main(SMALL + ["--batch", "1", "4"])
    for r in results:
        if r["variant"] == "noop":
            assert "cpu_reference" not in r
            continue
        assert r["cpu_reference"] == {"ok": True, "k_mismatch_bytes": 0, "v_mismatch_bytes": 0}, r["variant"]
        b0 = r["block0"]
        assert b0["k"] in ("unchanged", "slot0_only") and b0["v"] in ("unchanged", "slot0_only"), r
        assert b0["null_slot_finite"] is True
    table = capsys.readouterr().out
    assert "cpu ref" in table and "block 0" in table and "MISMATCH" not in table and "VIOLATION" not in table


def test_k_and_v_writes_are_timed_apart_and_each_part_leaves_the_other_cache_alone(capsys):
    bench = _load()
    saved = {n: getattr(M, n) for n in bench._K_WRITERS if hasattr(M, n)}
    results = bench.main(SMALL + ["--variants", "noop", "bf16", "fp8_current", "fp8_all_three", "--parts", "both", "k", "v"])
    assert {r["variant"] for r in results} == {
        "noop", "bf16", "bf16@k", "bf16@v", "fp8_current", "fp8_current@k", "fp8_current@v",
        "fp8_all_three", "fp8_all_three@k", "fp8_all_three@v",
    }
    assert {n: getattr(M, n) for n in saved} == saved  # the K writers are restored after a V-only run
    for r in results:
        if r["variant"] != "noop":
            assert r["cpu_reference"]["ok"] is True, r["variant"]  # the untouched cache equals the untouched reference
            assert r["part"] == bench.split_variant(r["variant"])[1]
    assert "fp8_current@k" in capsys.readouterr().out


def test_the_reference_check_catches_a_wrong_write(monkeypatch):
    bench = _load()
    real = M.ErgoAttention._decode_write

    def broken(self, k_rows, v_rows, md, slot_mapping, block_size, S, fp8_kv):
        real(self, k_rows * 0, v_rows, md, slot_mapping, block_size, S, fp8_kv)  # K rows lost

    monkeypatch.setattr(M.ErgoAttention, "_decode_write", broken)
    r = bench.main(SMALL + ["--variants", "fp8_current"])[0]
    assert r["cpu_reference"]["ok"] is False and r["cpu_reference"]["k_mismatch_bytes"] > 0


def test_the_poison_check_flags_a_write_that_moves_block_0(monkeypatch):
    bench = _load()
    real = M.ErgoAttention._decode_write

    def scribbling(self, k_rows, v_rows, md, slot_mapping, block_size, S, fp8_kv):
        real(self, k_rows, v_rows, md, slot_mapping, block_size, S, fp8_kv)
        self.v_cache.view(torch.uint8)[0, 0, 5] = 0  # a stray write into block 0, slot 5
    monkeypatch.setattr(M.ErgoAttention, "_decode_write", scribbling)
    r = bench.main(SMALL + ["--variants", "fp8_current"])[0]
    assert r["block0"]["v"] == "VIOLATION"


def test_no_check_skips_the_reference_and_u8_refuses_parts(capsys):
    bench = _load()
    r = bench.main(SMALL + ["--variants", "fp8_current", "--no-check"])[0]
    assert "cpu_reference" not in r and "block0" not in r
    import pytest

    with pytest.raises(NotImplementedError):
        bench.main(SMALL + ["--variants", "fp8_current", "--cache", "u8", "--parts", "k"])

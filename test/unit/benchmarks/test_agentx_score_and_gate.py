# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AgentX phase-split scoring, SVG chart rendering, and PR promotion gate."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "agentx"))

import render_ergo_readme_charts as charts_mod  # noqa: E402
import score as score_mod  # noqa: E402
import validate_pr_gate as gate_mod  # noqa: E402
from prices import DEFAULT_PRICES  # noqa: E402


def _make_valid_export_lines(
    concurrency: int = 1,
    n_prof: int = 40,
    n_warm_ok: int = 2,
    n_warm_err: int = 3,
    n_prof_err: int = 0,
    duration_s: float = 3605.0,
    itl_ms: float = 50.0,
    ttft_ms: float = 2000.0,
    e2e_ms: float = 40000.0,
    isl: int = 120000,
    osl: int = 600,
) -> str:
    """Create a realistic finalized profile_export.jsonl with `concurrency` overlapping lanes."""
    n_prof = max(n_prof, concurrency + 4)
    rows: list[dict] = []
    for _ in range(n_warm_ok):
        rows.append(
            {
                "metadata": {"benchmark_phase": "warmup", "concurrency": concurrency},
                "metrics": {
                    "input_sequence_length": isl,
                    "output_sequence_length": osl,
                },
            }
        )
    for _ in range(n_warm_err):
        rows.append(
            {
                "metadata": {"benchmark_phase": "warmup", "concurrency": concurrency},
                "error": {"type": "CancelledError"},
            }
        )
    base_ns = 1_000_000_000
    total_ns = int(duration_s * 1e9)
    # First `concurrency` requests overlap simultaneously across an active burst
    # window (`peak_concurrent_requests == concurrency`), and remaining requests
    # span cleanly to `base_ns + total_ns`.
    burst_end_ns = base_ns + min(int(e2e_ms * 1e6), total_ns // 2)
    for idx in range(n_prof):
        if idx < concurrency:
            start_ns = base_ns + idx * 1_000_000
            end_ns = burst_end_ns
        elif idx == n_prof - 1:
            end_ns = base_ns + total_ns
            start_ns = end_ns - int(e2e_ms * 1e6)
        else:
            frac = (idx - concurrency + 1) / max(2, (n_prof - concurrency))
            start_ns = burst_end_ns + int(frac * (total_ns - (burst_end_ns - base_ns) - int(e2e_ms * 1e6)))
            end_ns = start_ns + int(e2e_ms * 1e6)
        rows.append(
            {
                "metadata": {
                    "benchmark_phase": "profiling",
                    "concurrency": concurrency,
                    "session_num": idx % concurrency,
                    "request_start_ns": start_ns,
                    "request_end_ns": end_ns,
                },
                "metrics": {
                    "input_sequence_length": isl,
                    "output_sequence_length": osl,
                    "time_to_first_token": ttft_ms,
                    "request_latency": e2e_ms,
                    "inter_token_latency": itl_ms,
                },
            }
        )
    for _ in range(n_prof_err):
        rows.append(
            {
                "metadata": {"benchmark_phase": "profiling", "concurrency": concurrency},
                "error": {"type": "InvalidInferenceResultError"},
            }
        )
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def _build_checked_promotion_body(
    template: str,
    scored_points: dict[str, dict],
    base_points: dict[str, dict] | None = None,
    base_sha: str = "d218c77",
    cand_sha: str = "e853218",
) -> str:
    """Populate all 6 C1-C32 rows from scored baseline & candidate and all 6 named attestations."""
    body = template.replace(
        "- Baseline SHA -> This PR SHA (same instance, same settings):",
        f"- Baseline SHA -> This PR SHA (same instance, same settings): {base_sha} -> {cand_sha}",
    )
    for c_low in gate_mod.REQUIRED_CONCS:
        c_up = c_low.upper()
        sc = scored_points[c_low]
        bc = base_points[c_low] if base_points else None
        dec_v = sc["p90_interactivity_tok_s_per_user"]
        tot_v = sc["total_tok_s_per_chip"]
        out_v = sc["output_tok_s_per_chip"]
        ttft_v = sc["ttft_p90_s"]
        e2e_v = sc["e2e_p90_s"]
        b_dec = bc["p90_interactivity_tok_s_per_user"] if bc else round(dec_v * 0.9, 3)
        b_tot = bc["total_tok_s_per_chip"] if bc else round(tot_v * 0.9, 1)
        b_out = bc["output_tok_s_per_chip"] if bc else round(out_v * 0.9, 3)
        b_ttft = bc["ttft_p90_s"] if bc else round(ttft_v * 1.1, 2)
        b_e2e = bc["e2e_p90_s"] if bc else round(e2e_v * 1.1, 2)
        row = (
            f"| {c_up} "
            f"| {b_dec} -> {dec_v} "
            f"| {b_tot} -> {tot_v} "
            f"| {b_out} -> {out_v} "
            f"| {b_ttft} -> {ttft_v} "
            f"| {b_e2e} -> {e2e_v} "
            f"| {sc['duration_s']}s / {sc['profiling_requests_ok']} "
            f"| {sc['profiling_requests_error']} / {sc['warmup_requests_error']} |"
        )
        body = body.replace(f"| {c_up} | | | | | | | |", row)

    evidences = [
        "benchmarks/results/2026-12-20-ergo-full.json",
        "contrib/models/ergo/README.md#dspark",
        "contrib/models/ergo/src/mxfp4.py",
        "contrib/models/ergo/src/kernels/moe_cte.py",
        "contrib/models/ergo/src/factory.py",
        "9f7042e49254e1891c7e5f0db9837eb804eca091",
    ]
    idx = 0

    def _fill_box(match: re.Match[str]) -> str:
        nonlocal idx
        line = match.group(0).replace("- [ ]", "- [x]", 1)
        ev = evidences[idx % len(evidences)]
        idx += 1
        return f"{line} {ev}"

    promo_pat = re.compile(
        r"(### Ergo Headline / SemiAnalysis Promotion Gate.*?)(?=\n## Accuracy)",
        re.S,
    )
    body = promo_pat.sub(
        lambda m: re.sub(r"^\s*-\s*\[\s\]\s+.+$", _fill_box, m.group(1), flags=re.M),
        body,
    )
    body = body.replace(
        "Results file & sanitized exports: benchmarks/results/",
        "Results file & sanitized exports: benchmarks/results/2026-12-20-ergo-full.json",
    )
    return body


def _stage_valid_six_point_workspace(
    root: Path,
    base_readme: str,
    template: str,
    *,
    c32_itl_ms: float = 90.0,
    c1_base_isl_mult: float = 1.0,
    c1_cand_ttft_ms: float | None = None,
    c1_base_ttft_ms: float | None = None,
    instance_id: str = "i-0ergo1213trn2box01",
    cand_sha: str = "e8532180123456789abcdef0123456789abcdef0",
    base_sha: str = "d218c77f5f2aa8fd710e4abf3a5ef2ceda39b215",
) -> tuple[dict[str, dict], Path, str, str]:
    """Build a complete, genuinely passing 6-point promotion workspace with same-instance baseline."""
    res_dir = root / "benchmarks/results/2026-12-20-ergo-full"
    san_recs: dict[str, str] = {}
    base_san_recs: dict[str, str] = {}
    pts: dict[str, dict] = {}
    base_pts: dict[str, dict] = {}
    for idx, c in enumerate(gate_mod.REQUIRED_CONCS):
        c_num = int(c.lstrip("c"))
        cdir = res_dir / "cand" / c
        bdir = res_dir / "base" / c
        cdir.mkdir(parents=True, exist_ok=True)
        bdir.mkdir(parents=True, exist_ok=True)
        itl_val = c32_itl_ms if c == "c32" else (40.0 + idx * 10.0)
        cand_isl = 120000 + idx * 5000
        cand_osl = 600 + idx * 20
        cand_ttft = (
            c1_cand_ttft_ms
            if (c == "c1" and c1_cand_ttft_ms is not None)
            else (1500.0 + idx * 500.0)
        )
        (cdir / "profile_export.jsonl").write_text(
            _make_valid_export_lines(
                concurrency=c_num,
                n_prof=max(40, c_num + 12),
                itl_ms=itl_val,
                ttft_ms=cand_ttft,
                e2e_ms=30000.0 + idx * 5000.0,
                isl=cand_isl,
                osl=cand_osl,
            )
        )
        (cdir / "run_config.json").write_text(
            json.dumps(
                {
                    "concurrency": c_num,
                    "commit_sha": cand_sha,
                    "instance_id": instance_id,
                }
            )
        )
        sc = score_mod.score(cdir, 16, dict(DEFAULT_PRICES), c, strict_finalized=True)
        sc["concurrency"] = c_num
        san_recs[c] = f"2026-12-20-ergo-full/cand/{c}/profile_export.jsonl"
        pts[c] = sc

        # Same-instance main baseline (~10% slower across metrics unless overridden for regression tests)
        b_isl = int(round(cand_isl * 0.90 * (c1_base_isl_mult if c == "c1" else 1.0)))
        b_osl = int(round(cand_osl * 0.90))
        base_ttft = (
            c1_base_ttft_ms
            if (c == "c1" and c1_base_ttft_ms is not None)
            else round((1500.0 + idx * 500.0) * 1.12, 2)
        )
        (bdir / "profile_export.jsonl").write_text(
            _make_valid_export_lines(
                concurrency=c_num,
                n_prof=max(40, c_num + 12),
                itl_ms=round(itl_val * 1.12, 3),
                ttft_ms=base_ttft,
                e2e_ms=round((30000.0 + idx * 5000.0) * 1.12, 2),
                isl=b_isl,
                osl=b_osl,
            )
        )
        (bdir / "run_config.json").write_text(
            json.dumps(
                {
                    "concurrency": c_num,
                    "commit_sha": base_sha,
                    "instance_id": instance_id,
                }
            )
        )
        bsc = score_mod.score(bdir, 16, dict(DEFAULT_PRICES), c, strict_finalized=True)
        bsc["concurrency"] = c_num
        base_san_recs[c] = f"2026-12-20-ergo-full/base/{c}/profile_export.jsonl"
        base_pts[c] = bsc

    jf = root / "benchmarks/results/2026-12-20-ergo-full.json"
    summary_payload = {
        "model": "Amazon-FMR/Ergo",
        "checkpoint_revision": "746d7568105afa62f08e88f7632cef007897e1be",
        "commit_sha": cand_sha,
        "engine": f"Covex-Code/covex-neuron@{cand_sha[:7]}",
        "instance_id": instance_id,
        "chips_used": 16,
        "series_label": "Covex Trn2 (unofficial, C1–C32)",
        "baseline": {
            "commit_sha": base_sha,
            "instance_id": instance_id,
            "same_instance": True,
            "series_label": f"main @ {base_sha[:7]} baseline",
            "points": base_pts,
            "sanitized_records": base_san_recs,
        },
        "points": pts,
        "sanitized_records": san_recs,
    }
    jf.write_text(json.dumps(summary_payload))

    charts_mod.main([str(jf), "--repo-root", str(root), "--write"])

    def _fmt_readme_cell(val: float) -> str:
        if val < 1.0:
            return f"{val:.2f}"
        if val < 10.0:
            return f"{val:.2f}"
        return f"{val:.1f}"

    new_readme_row = (
        "| [Dec 20 DSpark](benchmarks/results/2026-12-20-ergo-full.md) *(unofficial)* | "
        + " | ".join(
            _fmt_readme_cell(float(pts[c]["p90_interactivity_tok_s_per_user"]))
            for c in gate_mod.REQUIRED_CONCS
        )
        + " |"
    )
    target_line = "| [Decode buckets 2, 4](benchmarks/results/2026-12-10-ergo-decode-buckets.md) *(preliminary)* | **19.9** (+42%) | **12.8** (+11%) | — | — | — | — |"
    head_readme = base_readme.replace(target_line, target_line + "\n" + new_readme_row)
    (root / "README.md").write_text(head_readme)
    body = _build_checked_promotion_body(template, pts, base_points=base_pts)
    return pts, jf, head_readme, body


class TestAgentXScorerAndPRGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.template = (REPO_ROOT / ".github" / "pull_request_template.md").read_text()
        cls.base_readme = (REPO_ROOT / "README.md").read_text()

    def test_01_score_reproduces_all_four_committed_ergo_exports(self) -> None:
        expected = {
            "2026-12-10-ergo-decode-buckets/c1": (160, 1, 0, 11),
            "2026-12-10-ergo-decode-buckets/c4": (195, 1, 18, 26),
            "2026-12-06-ergo-agentx-c24-c32/c24": (136, 0, 19, 32),
            "2026-12-06-ergo-agentx-c24-c32/c32": (100, 0, 20, 47),
        }
        for rel, (p_ok, p_err, w_ok, w_err) in expected.items():
            res = score_mod.score(
                REPO_ROOT / "benchmarks" / "results" / rel,
                16,
                dict(DEFAULT_PRICES),
                strict_finalized=True,
            )
            self.assertEqual(res["profiling_requests_ok"], p_ok, rel)
            self.assertEqual(res["profiling_requests_error"], p_err, rel)
            self.assertEqual(res["warmup_requests_ok"], w_ok, rel)
            self.assertEqual(res["warmup_requests_error"], w_err, rel)
            self.assertEqual(res["unknown_phases"], {}, rel)

    def test_02_score_exposes_unknown_and_missing_phases_while_preserving_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            rows = [
                {
                    "metadata": {
                        "request_start_ns": 1_000_000_000,
                        "request_end_ns": 11_000_000_000,
                    },
                    "metrics": {
                        "input_sequence_length": 1000,
                        "output_sequence_length": 50,
                        "time_to_first_token": 500,
                        "request_latency": 2000,
                        "inter_token_latency": 40,
                    },
                },
                {
                    "metadata": {"benchmark_phase": "cooldown"},
                    "error": {"type": "CooldownAbort"},
                },
            ]
            (p / "profile_export.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n"
            )
            res = score_mod.score(p, 16, dict(DEFAULT_PRICES))
            self.assertEqual(res["profiled"], 1)
            self.assertEqual(res["warmup_dropped"], 1)
            self.assertEqual(res["unknown_phase_requests_ok"], 1)
            self.assertEqual(res["unknown_phase_requests_error"], 1)
            self.assertEqual(res["unknown_phases"], {"<missing>": 1, "cooldown": 1})

    def test_03_score_strict_finalized_rejects_truncated_last_line(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            content = _make_valid_export_lines(concurrency=1, n_prof=6) + '{"half_written": '
            (p / "profile_export.jsonl").write_text(content)
            res = score_mod.score(p, 16, dict(DEFAULT_PRICES), strict_finalized=False)
            self.assertEqual(res["profiling_requests_ok"], 6)
            with self.assertRaises(SystemExit):
                score_mod.score(p, 16, dict(DEFAULT_PRICES), strict_finalized=True)

    def test_04_empty_template_fails(self) -> None:
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["benchmarks/results/2026-12-13-ergo-test.md"],
            self.template,
        )
        self.assertFalse(ok)
        self.assertTrue(any("at least one measured row" in e for e in errs), errs)

    def test_05_internal_c24_only_experiment_passes_with_tradeoff_warning(self) -> None:
        body = self.template.replace(
            "| C1 | | | | | | | |",
            "| C1 | not run (C24 queue experiment) | | | | | | |",
        ).replace(
            "| C24 | | | | | | | |",
            "| C24 | 0.567 -> 5.049 | 244.7 -> 368.4 | 0.880 -> 1.920 | 318.3 -> 1037.1 | 1267 -> 1300 | 3600s / 212 | 0 / 34 |",
        )
        ok, errs, warns = gate_mod.validate_gate(
            REPO_ROOT,
            ["vllm_neuron/vllm/core/scheduler.py", "benchmarks/results/2026-12-13-ergo-c24.md"],
            body,
        )
        self.assertTrue(ok, errs)
        self.assertTrue(any("P90 TTFT s" in w for w in warns), warns)

    def test_06_internal_pr_fails_when_2pct_no_regression_falsely_checked(self) -> None:
        body = self.template.replace(
            "| C8 | | | | | | | |",
            "| C8 | 4.336 -> 5.422 | 716.6 -> 202.6 | 3.349 -> 0.786 | 5.49 -> 280.81 | 213.5 -> 379.6 | 3600s / 40 | 0 / 10 |",
        ).replace(
            "- [ ] At least +3% tok/s or −5% TTFT/ITL, with no reported metric at any tested concurrency worse by more than 2%",
            "- [x] At least +3% tok/s or −5% TTFT/ITL, with no reported metric at any tested concurrency worse by more than 2%",
        )
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["contrib/models/ergo/src/model.py", "benchmarks/results/2026-12-13-ergo.md"],
            body,
        )
        self.assertFalse(ok)
        self.assertTrue(any("<= 2% no-regression" in e for e in errs), errs)

    def test_07_incomplete_5_to_7_cell_ergo_row_rejected_not_generic(self) -> None:
        body = self.template.replace(
            "| C24 | | | | | | | |",
            "| C24 | 5.05 | 368.4 | 1.92 | 285.0 |",
        )
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["contrib/models/ergo/src/model.py", "benchmarks/results/2026-12-13-ergo.md"],
            body,
        )
        self.assertFalse(ok)
        self.assertTrue(any("has only 5 column(s)" in e for e in errs), errs)

    def test_08_non_ergo_pr_updating_unrelated_readme_subsection_passes(self) -> None:
        body = self.template.replace(
            "| | | | | |",
            "| P90 tok/s/user | C8 | 41.2 | 48.9 | +18.7% |",
            1,
        )
        head_readme = self.base_readme.replace(
            "## Architecture",
            "### Qwen3-32B\n\n| Model | C8 |\n|---|---|\n| Qwen3-32B | 48.9 |\n\n## Architecture",
        )
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["vllm_neuron/model/qwen3/model.py", "benchmarks/results/2026-12-18-qwen3.md", "README.md"],
            body,
            base_readme_text=self.base_readme,
            head_readme_text=head_readme,
        )
        self.assertTrue(ok, errs)

    def test_09_unrelated_readme_logo_edit_with_no_perf_change_passes(self) -> None:
        head_readme = self.base_readme.replace('height="58"', 'height="60"')
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["README.md", "docs/assets/covex-logo-light.svg"],
            "## Summary\nLogo tweak.",
            labels={"no-perf-change"},
            base_readme_text=self.base_readme,
            head_readme_text=head_readme,
        )
        self.assertTrue(ok, errs)

    def test_10_chart_only_split_pr_blocked_even_with_no_perf_change(self) -> None:
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["docs/assets/ergo-agentx-frontier-light.svg"],
            self.template,
            labels={"no-perf-change"},
        )
        self.assertFalse(ok)

    def test_11_readme_ergo_row_only_split_pr_blocked_even_with_no_perf_change(self) -> None:
        head_readme = self.base_readme.replace("**19.9** (+42%)", "**24.7** (+77%)")
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["README.md"],
            self.template,
            labels={"no-perf-change"},
            base_readme_text=self.base_readme,
            head_readme_text=head_readme,
        )
        self.assertFalse(ok)

    def test_12_empty_json_object_exports_with_inflated_summary_fail_rescoring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res_dir = root / "benchmarks/results/2026-12-20-ergo-full"
            fake_sc = {
                "concurrency": 1,
                "duration_s": 3605.0,
                "profiling_requests_ok": 150,
                "profiling_requests_error": 0,
                "warmup_requests_ok": 10,
                "warmup_requests_error": 12,
                "p90_interactivity_tok_s_per_user": 20.0,
                "total_tok_s_per_chip": 1255.0,
                "output_tok_s_per_chip": 6.25,
                "ttft_p90_s": 2.0,
                "e2e_p90_s": 40.0,
            }
            san_recs = {}
            pts = {}
            for idx, c in enumerate(gate_mod.REQUIRED_CONCS):
                c_num = int(c.lstrip("c"))
                cdir = res_dir / c
                cdir.mkdir(parents=True)
                (cdir / "profile_export.jsonl").write_text(f'{{"idx": {idx}}}\n')
                (cdir / "run_config.json").write_text(json.dumps({"concurrency": c_num}))
                san_recs[c] = f"2026-12-20-ergo-full/{c}/profile_export.jsonl"
                pt_copy = dict(fake_sc)
                pt_copy["concurrency"] = c_num
                pts[c] = pt_copy
            (root / "benchmarks/results/2026-12-20-ergo-full.json").write_text(
                json.dumps(
                    {
                        "model": "Amazon-FMR/Ergo",
                        "checkpoint_revision": "746d7568105afa62f08e88f7632cef007897e1be",
                        "engine": "Covex-Code/covex-neuron@e853218",
                        "chips_used": 16,
                        "baseline": {
                            "commit_sha": "d218c77",
                            "same_instance": True,
                            "sanitized_records": san_recs,
                        },
                        "points": pts,
                        "sanitized_records": san_recs,
                    }
                )
            )
            body = _build_checked_promotion_body(self.template, pts)
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["docs/assets/ergo-agentx-frontier-light.svg", "benchmarks/results/2026-12-20-ergo-full.json"],
                body,
            )
            self.assertFalse(ok)
            self.assertTrue(
                any("score.py rejected" in e or "unknown/missing benchmark_phase" in e for e in errs),
                errs,
            )

    def test_13_valid_six_point_curve_passes_and_checklist_mutations_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pts, jf, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template
            )
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                labels={"no-perf-change"},
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertTrue(ok, errs)

            # Duplicating one attestation while dropping native MXFP4 -> FAIL
            dup_body = re.sub(
                r"^\s*-\s*\[x\].*Native per-32-block.*$",
                "- [x] Allowed KV cache dtypes (`BF16` sliding-window layers) — Evidence: contrib/models/ergo/src/factory.py",
                body,
                flags=re.M,
            )
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["docs/assets/ergo-agentx-frontier-light.svg"],
                dup_body,
            )
            self.assertFalse(ok)
            self.assertTrue(any("native per-32-block MXFP4" in e for e in errs), errs)

            # Missing supporting evidence link after `Evidence:` -> FAIL
            no_ev_body = body.replace("Evidence: contrib/models/ergo/src/mxfp4.py", "Evidence:   ")
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["docs/assets/ergo-agentx-frontier-light.svg"],
                no_ev_body,
            )
            self.assertFalse(ok)
            self.assertTrue(any("supporting evidence" in e for e in errs), errs)

    def test_14_public_promotion_enforces_2pct_no_regression_rule(self) -> None:
        # Case 1: Genuine re-scored C1 total throughput regression (> 2%) MUST fail public promotion
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Baseline C1 has 2.5x more input tokens than candidate -> candidate total_tok_s_per_chip regresses > 2%
            _, _, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template, c1_base_isl_mult=2.5
            )
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("<= 2% no-regression rule on unrounded" in e for e in errs), errs)

    def test_15_public_promotion_rejects_chips_used_8_divisor(self) -> None:
        # Case 2: Scoring a full-instance curve with chips_used=8 MUST fail public promotion
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, jf, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template
            )
            payload = json.loads(jf.read_text())
            payload["chips_used"] = 8
            jf.write_text(json.dumps(payload))
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("chips_used == 16" in e for e in errs), errs)

    def test_16_public_promotion_rejects_copied_exports_and_concurrency_mismatch(self) -> None:
        # Case 3: Six copies of one export (even in separate folders) or wrong run_config concurrency MUST fail
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, jf, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template
            )
            # 16a. Copy C1 export content into C4's folder (even stamping concurrency=4 in metadata)
            c1_lines = (root / "benchmarks/results/2026-12-20-ergo-full/cand/c1/profile_export.jsonl").read_text().splitlines()
            retagged = []
            for ln in c1_lines:
                obj = json.loads(ln)
                obj["metadata"]["concurrency"] = 4
                retagged.append(json.dumps(obj))
            c4_exp = root / "benchmarks/results/2026-12-20-ergo-full/cand/c4/profile_export.jsonl"
            orig_c4_text = c4_exp.read_text()
            c4_exp.write_text("\n".join(retagged) + "\n")
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("export content duplicates 'c1'" in e for e in errs), errs)

            # 16b. Restore C4 export, mismatch C32's run_config.json concurrency to 16 -> FAIL
            c4_exp.write_text(orig_c4_text)
            c32_cfg = root / "benchmarks/results/2026-12-20-ergo-full/cand/c32/run_config.json"
            c32_cfg.write_text(json.dumps({"concurrency": 16}))
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("run configuration concurrency" in e for e in errs), errs)

    def test_17_public_promotion_rejects_readme_060_for_measured_046_at_c32(self) -> None:
        # Case 4: Measured 0.461 at C32 passes when README displays 0.46, and FAILS when README displays 0.60
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # itl_ms = 2169.2 -> 1000 / 2169.2 = 0.461 tok/s/user
            pts, _, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template, c32_itl_ms=2169.2
            )
            self.assertEqual(pts["c32"]["p90_interactivity_tok_s_per_user"], 0.461)
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertTrue(ok, errs)

            # Inflate README C32 cell from 0.46 to 0.60 (which was within 0.15 absolute tolerance before) -> FAIL
            inflated_readme = re.sub(r"\|\s*0\.46\s*\|$", "| 0.60 |", head_readme, flags=re.M)
            self.assertNotEqual(inflated_readme, head_readme)
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=inflated_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("README.md new Ergo table row [C32]" in e for e in errs), errs)

    def test_18_public_promotion_rejects_svg_disagreeing_with_validated_export(self) -> None:
        # Case 5: Editing C32's value in a committed SVG away from the generated chart MUST fail
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pts, _, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template, c32_itl_ms=2169.2
            )
            svg_p = root / "docs/assets/ergo-agentx-curve-light.svg"
            orig_svg = svg_p.read_text()
            self.assertIn('data-conc="C32" data-metric="p90_decode">0.46</text>', orig_svg)
            tampered_svg = orig_svg.replace(
                'data-conc="C32" data-metric="p90_decode">0.46</text>',
                'data-conc="C32" data-metric="p90_decode">0.60</text>',
            )
            svg_p.write_text(tampered_svg)
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["docs/assets/ergo-agentx-curve-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(
                any("ergo-agentx-curve-light.svg: committed SVG does not match" in e for e in errs),
                errs,
            )

    def test_19_public_promotion_requires_named_same_instance_baseline_sha_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, jf, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template
            )
            # 19a. Blank Baseline SHA -> This PR SHA line in PR body MUST fail
            blank_sha_body = body.replace("d218c77 -> e853218", "")
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                blank_sha_body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("non-blank git commit SHAs" in e for e in errs), errs)

            # 19b. Missing baseline object or same_instance=False in summary JSON MUST fail
            payload = json.loads(jf.read_text())
            payload["baseline"]["same_instance"] = False
            jf.write_text(json.dumps(payload))
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("same_instance" in e for e in errs), errs)

    def test_20_public_promotion_rejects_explicit_valid_submission_false(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, jf, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template
            )
            payload = json.loads(jf.read_text())
            payload["points"]["c32"]["valid_submission"] = False
            jf.write_text(json.dumps(payload))
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("valid_submission=False" in e for e in errs), errs)

    def test_21_documented_chart_cli_matches_ci_with_allowed_summary_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, jf, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template
            )
            # Introduce an allowed +0.1 tok/s/chip rounding difference in summary.json
            payload = json.loads(jf.read_text())
            payload["points"]["c8"]["total_tok_s_per_chip"] = round(
                payload["points"]["c8"]["total_tok_s_per_chip"] + 0.1, 1
            )
            jf.write_text(json.dumps(payload))
            # Run the exact documented chart CLI command and verify CI accepts its output
            rc = charts_mod.main([str(jf), "--repo-root", str(root), "--write"])
            self.assertEqual(rc, 0)
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertTrue(ok, errs)

    def test_22_public_promotion_enforces_candidate_sha_and_same_instance_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, _, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template
            )
            # 22a. PR body declares candidate be40199 while measured summary/run_config say e853218 -> FAIL
            mismatched_cand_body = body.replace("d218c77 -> e853218", "d218c77 -> be40199")
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                mismatched_cand_body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(
                any("does not match PR body candidate SHA (be40199)" in e for e in errs),
                errs,
            )

            # 22b. Baseline run_config records a different instance_id alongside same_instance=true -> FAIL
            b_c1_cfg = root / "benchmarks/results/2026-12-20-ergo-full/base/c1/run_config.json"
            b_c1_cfg.write_text(
                json.dumps(
                    {
                        "concurrency": 1,
                        "commit_sha": "d218c77f5f2aa8fd710e4abf3a5ef2ceda39b215",
                        "instance_id": "i-0differentbox999",
                    }
                )
            )
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("conflicting instance_id" in e for e in errs), errs)

    def test_23_public_promotion_rejects_missing_latency_samples_naming_point_and_metric(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, jf, head_readme, body = _stage_valid_six_point_workspace(
                root, self.base_readme, self.template
            )
            # Strip every C1 candidate TTFT measurement so score.py returns ttft_p90_s = 0.0
            c1_exp = root / "benchmarks/results/2026-12-20-ergo-full/cand/c1/profile_export.jsonl"
            stripped_rows = []
            for ln in c1_exp.read_text().splitlines():
                obj = json.loads(ln)
                if "metrics" in obj:
                    obj["metrics"].pop("time_to_first_token", None)
                stripped_rows.append(json.dumps(obj))
            c1_exp.write_text("\n".join(stripped_rows) + "\n")

            payload = json.loads(jf.read_text())
            payload["points"]["c1"]["ttft_p90_s"] = 0.0
            jf.write_text(json.dumps(payload))
            charts_mod.main([str(jf), "--repo-root", str(root), "--write"])
            zero_ttft_body = body.replace("| 1.68 -> 1.5 ", "| 1.68 -> 0.00 ")

            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                zero_ttft_body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(
                any(
                    "[c1]" in e and "P90 TTFT s (time_to_first_token)" in e
                    for e in errs
                ),
                errs,
            )

    def test_24_public_promotion_uses_unrounded_scores_when_2pct_checklist_checked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # C1 TTFT changes from 10.49s -> 10.65s (+1.53% <= 2%), displayed as integer 10 -> 11
            _, _, head_readme, body = _stage_valid_six_point_workspace(
                root,
                self.base_readme,
                self.template,
                c1_base_ttft_ms=10490.0,
                c1_cand_ttft_ms=10650.0,
            )
            rounded_display_body = body.replace("| 10.49 -> 10.65 ", "| 10 -> 11 ").replace(
                "- [ ] At least +3% tok/s or −5% TTFT/ITL, with no reported metric at any tested concurrency worse by more than 2%",
                "- [x] At least +3% tok/s or −5% TTFT/ITL, with no reported metric at any tested concurrency worse by more than 2%",
            )
            self.assertIn("| 10 -> 11 ", rounded_display_body)
            ok, errs, warns = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                rounded_display_body,
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertTrue(ok, errs)
            self.assertEqual(warns, [])


if __name__ == "__main__":
    unittest.main()

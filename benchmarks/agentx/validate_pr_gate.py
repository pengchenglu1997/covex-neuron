"""Validate PR benchmark tables and Ergo AgentX headline curve promotions.

Invoked by `.github/workflows/covex-benchmark-gate.yml` and tested directly by
`test/unit/benchmarks/test_agentx_score_and_gate.py`.

Key rules enforced:
1. Any edit to `docs/assets/ergo-*` or to the Ergo section inside `README.md`'s
   `## Benchmarks` block is treated as an Ergo headline curve promotion on its
   own (closing the two-PR split loophole, even when labeled `no-perf-change`),
   while unrelated `README.md` edits (logos, Get Started, other models) remain
   unaffected.
2. Internal feature PRs that do not touch the public Ergo headline curve may
   report partial concurrencies (e.g. a `C24`-only experiment with other rows
   marked `not run (reason)`), provided every measured Ergo row populates all
   8 columns. Paired `base -> PR` regressions > 2% emit reviewer warnings and
   fail CI if the author simultaneously checks the `<= 2% no-regression` box.
3. Promoting an Ergo headline curve requires:
   - All 6 `C1, C4, C8, C16, C24, C32` rows populated in `### Ergo AgentX (C1–C32)`.
   - All 6 named requirements in `### Ergo Headline / SemiAnalysis Promotion Gate`
     checked with non-empty supporting evidence references (URL, repo path, or
     commit SHA).
   - A `benchmarks/results/*ergo*.json` summary (changed in the PR or explicitly
     referenced in `## Benchmark`) linking 6 distinct, finalized
     `profile_export.jsonl` files with explicit `"profiling"` / `"warmup"`
     phases (no truncated lines or unknown phases), each re-scoring via
     `benchmarks/agentx/score.py` to `duration_s >= 3500`,
     `profiling_requests_error == 0`, matching the summary JSON and PR table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_ergo_readme_charts as charts_mod  # noqa: E402
import score as score_mod  # noqa: E402
from prices import DEFAULT_PRICES  # noqa: E402

REQUIRED_CONCS = ("c1", "c4", "c8", "c16", "c24", "c32")
HEADER_FIRST_CELLS = {"metric", "c", "concurrency", "sessions", "point"}
UNMEASURED_PREFIXES = ("not run", "n/a", "na", "-", "—", "–")

NAMED_PROMOTION_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "6-point 1h zero-error sweep & profile_export.jsonl",
        re.compile(
            r"all\s+6\s+points.*3500s?.*0.*profiling\s+errors.*profile_export\.jsonl",
            re.I,
        ),
    ),
    (
        "native BF16 Ergo-dspark at 32,768 window & acceptance",
        re.compile(r"native\s+bf16.*ergo-dspark.*32,?768.*acceptance", re.I),
    ),
    (
        "native per-32-block MXFP4 with 0 flushed/zeroed blocks",
        re.compile(r"native\s+per-32-block.*mxfp4.*0.*(?:flushed|zeroed)", re.I),
    ),
    (
        "FP32 prefill local sums & cross-chip TP/EP reductions",
        re.compile(r"fp32.*prefill.*(?:tp/ep|cross-chip|reductions|collectives)", re.I),
    ),
    (
        "allowed KV cache dtypes (BF16 sliding-window)",
        re.compile(r"kv\s+cache\s+dtypes.*bf16.*sliding-window", re.I),
    ),
    (
        "public commit SHA, commands, accuracy & unofficial label",
        re.compile(r"public\s+commit.*accuracy.*unofficial", re.I),
    ),
)

EVIDENCE_TOKEN_RE = re.compile(
    r"(https?://\S+|"
    r"(?:benchmarks|contrib|vllm_neuron|docs|test|examples)/\S+|"
    r"\b[0-9a-f]{7,40}\b|"
    r"#\d+)",
    re.I,
)


def extract_ergo_readme_benchmark_lines(readme_text: str) -> list[str]:
    """Extract normalized Ergo-specific lines inside README.md's `## Benchmarks` block.

    Isolates the Ergo headline benchmark block so edits to logos, Architecture,
    Get Started, Documentation, or non-Ergo `### <Other Model>` subsections under
    `## Benchmarks` do not trigger the Ergo headline promotion gate.
    """
    m = re.search(r"^## Benchmarks\s*$(.*?)(?=^## |\Z)", readme_text, re.S | re.M)
    if not m:
        return []
    block = m.group(1)
    # Keep content inside `## Benchmarks` that precedes any non-Ergo `###` subsection
    # or lies within an `### ...Ergo...` subsection.
    kept_lines: list[str] = []
    in_ergo_sub = True
    for raw in block.splitlines():
        sub_m = re.match(r"^###\s+(.+)$", raw.strip())
        if sub_m:
            in_ergo_sub = "ergo" in sub_m.group(1).lower()
        if in_ergo_sub:
            s = raw.strip()
            if s:
                kept_lines.append(s)
    return kept_lines


def readme_ergo_benchmarks_changed(
    repo_root: Path,
    base_sha: str | None = None,
    base_readme_text: str | None = None,
    head_readme_text: str | None = None,
) -> bool:
    """Return True if README.md's Ergo `## Benchmarks` content changed vs base."""
    if head_readme_text is None:
        readme_path = repo_root / "README.md"
        head_readme_text = readme_path.read_text() if readme_path.exists() else ""
    if base_readme_text is None:
        if not base_sha:
            return True
        p = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{base_sha}:README.md"],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            return True
        base_readme_text = p.stdout
    return extract_ergo_readme_benchmark_lines(
        base_readme_text
    ) != extract_ergo_readme_benchmark_lines(head_readme_text)


def is_unmeasured(val: str) -> bool:
    v = val.strip().lower()
    return not v or any(
        v == p or v.startswith(p + " ") or v.startswith(p + "(")
        for p in UNMEASURED_PREFIXES
    )


def _is_num(x: object) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float))


def _is_int(x: object) -> bool:
    return not isinstance(x, bool) and isinstance(x, int)


_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_PLACEHOLDER_INSTANCE_IDS = {
    "",
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "tbd",
    "todo",
    "localhost",
}


def _sha_matches(sha_a: str, sha_b: str) -> bool:
    a, b = sha_a.strip().lower(), sha_b.strip().lower()
    return bool(
        _HEX_SHA_RE.fullmatch(a)
        and _HEX_SHA_RE.fullmatch(b)
        and (a.startswith(b) or b.startswith(a))
    )


def _clean_instance_id(val: object) -> tuple[str | None, str | None]:
    if val is None:
        return None, None
    if not isinstance(val, str):
        return None, f"invalid non-string instance identifier {val!r}"
    s = val.strip()
    if s.lower() in _PLACEHOLDER_INSTANCE_IDS or len(s) < 4:
        return None, f"invalid placeholder instance identifier {val!r}"
    return s, None


def _parse_pair_or_single(cell: str) -> tuple[float | None, float | None]:
    """Parse `base -> cand` (or `base → cand` or single `cand`) floats from a table cell."""
    cleaned = re.sub(r"\([^)]*\)", " ", cell)
    cleaned = cleaned.replace(",", "")
    arrow_parts = re.split(r"->|→", cleaned)
    nums_per_part = [
        [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", part)]
        for part in arrow_parts
    ]
    if len(nums_per_part) >= 2 and nums_per_part[0] and nums_per_part[1]:
        return nums_per_part[0][0], nums_per_part[1][0]
    if len(nums_per_part) == 1 and nums_per_part[0]:
        return None, nums_per_part[0][0]
    return None, None


def _extract_side_token(cell: str, side: int) -> str | None:
    """Extract displayed numeric literal from `side=0` (base) or `side=-1` (cand)."""
    cleaned = re.sub(r"\([^)]*\)", " ", cell).replace("*", "").replace(",", "")
    parts = re.split(r"->|→", cleaned)
    if side == 0 and len(parts) < 2:
        return None
    target = parts[0] if side == 0 else parts[-1]
    m = re.search(r"[-+]?\d+(?:\.\d+)?", target)
    return m.group(0) if m else None


def _matches_displayed_precision(cell: str, actual_val: float, *, side: int = -1) -> tuple[bool, str]:
    """Compare displayed base (`side=0`) or cand (`side=-1`) value with `actual_val` at displayed precision."""
    tok = _extract_side_token(cell, side)
    if tok is None:
        return False, "no numeric value found"
    decimals = len(tok.split(".", 1)[1]) if "." in tok else 0
    abs_actual = abs(actual_val)
    if abs_actual < 1.0 and decimals < 2:
        return False, f"displayed {tok!r} needs >= 2 decimals for values < 1.0 (measured {actual_val})"
    if 1.0 <= abs_actual < 10.0 and decimals < 1:
        return False, f"displayed {tok!r} needs >= 1 decimal for values < 10.0 (measured {actual_val})"
    try:
        disp_dec = Decimal(tok)
        act_dec = Decimal(str(actual_val))
    except InvalidOperation:
        return False, f"invalid decimal {tok!r}"
    quant = Decimal(10) ** (-decimals)
    r_even = act_dec.quantize(quant, rounding=ROUND_HALF_EVEN)
    r_up = act_dec.quantize(quant, rounding=ROUND_HALF_UP)
    if disp_dec != r_even and disp_dec != r_up:
        return (
            False,
            f"displayed {tok!r} != measured {actual_val} rounded to {decimals} decimal(s) ({r_even})",
        )
    return True, ""


def _inspect_export_identity_and_run_config(
    export_path: Path,
) -> tuple[str, str, list[int], list[str], list[str], list[str]]:
    """Return `(raw_sha256, canonical_sha256, run_concs, run_shas, run_instance_ids, config_errors)`."""
    raw_bytes = export_path.read_bytes()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()

    canon_hasher = hashlib.sha256()
    record_concs: set[int] = set()
    found_shas: list[str] = []
    found_iids: list[str] = []
    cfg_errs: list[str] = []

    for ln in raw_bytes.decode("utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except ValueError:
            # Let score_mod(strict_finalized=True) report the exact line error
            continue
        if isinstance(obj, dict):
            md = dict(obj.get("metadata") or {})
            if "concurrency" in md:
                mc = md.pop("concurrency")
                if _is_int(mc) and mc > 0:
                    record_concs.add(int(mc))
                else:
                    cfg_errs.append(f"invalid metadata.concurrency={mc!r} in {export_path.name}")
            if "commit_sha" in md:
                m_sha = md.pop("commit_sha")
                if m_sha is not None:
                    found_shas.append(str(m_sha).strip().lower())
            if "instance_id" in md:
                m_iid = md.pop("instance_id")
                iid, ierr = _clean_instance_id(m_iid)
                if ierr:
                    cfg_errs.append(f"{export_path.name} metadata.instance_id: {ierr}")
                elif iid:
                    found_iids.append(iid)
            norm_obj = dict(obj)
            if md:
                norm_obj["metadata"] = md
            else:
                norm_obj.pop("metadata", None)
            canon_hasher.update(json.dumps(norm_obj, sort_keys=True).encode("utf-8") + b"\n")

    found_concs: list[int] = sorted(record_concs)
    for cfg_name in ("run_config.json", "profile_export_aiperf.json"):
        cfg_p = export_path.parent / cfg_name
        if cfg_p.exists():
            try:
                cfg_obj = json.loads(cfg_p.read_text())
            except ValueError as exc:
                cfg_errs.append(f"{cfg_p.name}: invalid JSON ({exc})")
                continue
            if "valid_submission" in cfg_obj and cfg_obj["valid_submission"] is not None:
                if cfg_obj["valid_submission"] is not True:
                    cfg_errs.append(
                        f"{cfg_p.name}: valid_submission={cfg_obj['valid_submission']!r} (must be true)"
                    )
            for cand_c in (
                cfg_obj.get("concurrency"),
                (cfg_obj.get("input_config") or {}).get("concurrency"),
                (cfg_obj.get("load_config") or {}).get("concurrency"),
            ):
                if cand_c is not None:
                    if _is_int(cand_c) and cand_c > 0:
                        found_concs.append(int(cand_c))
                    else:
                        cfg_errs.append(f"{cfg_p.name}: invalid concurrency={cand_c!r}")
            for sha_key in ("commit_sha", "git_sha", "build_sha"):
                if cfg_obj.get(sha_key) is not None:
                    found_shas.append(str(cfg_obj[sha_key]).strip().lower())
            for iid_key in ("instance_id", "box_id", "host_id"):
                if iid_key in cfg_obj and cfg_obj[iid_key] is not None:
                    iid, ierr = _clean_instance_id(cfg_obj[iid_key])
                    if ierr:
                        cfg_errs.append(f"{cfg_p.name} {iid_key}: {ierr}")
                    elif iid:
                        found_iids.append(iid)
    return (
        raw_sha,
        canon_hasher.hexdigest(),
        found_concs,
        sorted(set(found_shas)),
        sorted(set(found_iids)),
        cfg_errs,
    )


def validate_gate(
    repo_root: Path,
    changed_files: list[str],
    body: str,
    labels: set[str] | None = None,
    head_ref: str = "",
    base_sha: str | None = None,
    base_readme_text: str | None = None,
    head_readme_text: str | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Run benchmark-gate checks. Returns `(ok, errors, warnings)`."""
    labels = labels or set()
    errors: list[str] = []
    warnings: list[str] = []

    if head_ref == "upstream-main":
        return True, [], []

    touches_results = any(f.startswith("benchmarks/results/") for f in changed_files)
    touches_ergo_assets = any(f.startswith("docs/assets/ergo-") for f in changed_files)
    touches_readme_ergo = (
        "README.md" in changed_files
        and readme_ergo_benchmarks_changed(
            repo_root,
            base_sha=base_sha,
            base_readme_text=base_readme_text,
            head_readme_text=head_readme_text,
        )
    )
    promotes_ergo_headline = touches_ergo_assets or touches_readme_ergo

    if "no-perf-change" in labels and not promotes_ergo_headline:
        return True, [], []

    if not touches_results and not promotes_ergo_headline:
        return (
            False,
            [
                "Add the raw before/after results under benchmarks/results/ "
                "(see benchmarks/README.md)."
            ],
            [],
        )

    m = re.search(r"^## Benchmark\s*$(.*?)(?=^## |\Z)", body, re.S | re.M)
    if not m:
        return (
            False,
            [
                "The PR description is missing the '## Benchmark' section "
                "from the template."
            ],
            [],
        )

    bench_section = m.group(1)

    # Split `### Ergo AgentX...` subsection from the generic benchmark area so
    # incomplete 5-to-7-cell Ergo rows cannot fall through into `generic_rows`.
    ergo_sub_m = re.search(
        r"^### Ergo AgentX[^\n]*$(.*?)(?=^### |^## |\Z)",
        bench_section,
        re.S | re.M,
    )
    ergo_sub_text = ergo_sub_m.group(1) if ergo_sub_m else ""
    generic_area_text = (
        bench_section[: ergo_sub_m.start()] + bench_section[ergo_sub_m.end() :]
        if ergo_sub_m
        else bench_section
    )

    generic_rows: list[list[str]] = []
    ergo_measured_rows: dict[str, list[str]] = {}

    def _parse_ergo_row(cells: list[str]) -> None:
        c0_low = cells[0].lower()
        if not re.fullmatch(r"c?(1|4|8|16|24|32)", c0_low):
            errors.append(
                f"Unexpected concurrency label '{cells[0]}' in Ergo AgentX table "
                "(expected C1, C4, C8, C16, C24, or C32)."
            )
            return
        conc_key = "c" + c0_low.lstrip("c")
        if len(cells) >= 2 and all(is_unmeasured(x) for x in cells[1:]):
            return
        if len(cells) < 8:
            errors.append(
                f"Ergo AgentX row '{cells[0]}' has only {len(cells)} column(s); "
                "all 8 columns are required for measured Ergo rows."
            )
            return
        missing_cols = [
            idx + 1 for idx, col_val in enumerate(cells[:8]) if is_unmeasured(col_val)
        ]
        if missing_cols:
            errors.append(
                f"Ergo AgentX row '{cells[0]}' is missing required column(s) "
                f"{missing_cols} (must report P90 decode tok/s/user, total tok/s/chip, "
                "output tok/s/chip, P90 TTFT, P90 E2E, window/profiled count, and "
                "profiling/warmup errors on the same row)."
            )
            return
        ergo_measured_rows[conc_key] = cells[:8]

    for line in ergo_sub_text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 2 or set("".join(cells)) <= set("-: "):
            continue
        if cells[0].lower() in HEADER_FIRST_CELLS:
            continue
        _parse_ergo_row(cells)

    in_ergo_shaped_table = False
    for line in generic_area_text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            in_ergo_shaped_table = False
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 2 or set("".join(cells)) <= set("-: "):
            continue
        c0_low = cells[0].lower()
        if c0_low in HEADER_FIRST_CELLS:
            in_ergo_shaped_table = c0_low in {"c", "concurrency", "sessions", "point"}
            continue
        if in_ergo_shaped_table or re.fullmatch(r"c(1|4|8|16|24|32)", c0_low):
            _parse_ergo_row(cells)
        elif len(cells) >= 5 and all(cells[:4]) and not is_unmeasured(cells[3]):
            generic_rows.append(cells)

    if errors:
        return False, errors, warnings

    if len(generic_rows) + len(ergo_measured_rows) == 0:
        return (
            False,
            [
                "Fill in at least one measured row in the '## Benchmark' table "
                "(headers and 'not run' rows do not count)."
            ],
            warnings,
        )

    # Compute paired base -> PR regressions (> 2%) and improvements (+3% / -5%)
    regressions_over_2pct: list[str] = []
    has_qualifying_gain = False
    metric_specs = (
        (1, "P90 decode tok/s/user", "higher"),
        (2, "Total tok/s/chip", "higher"),
        (3, "Output tok/s/chip", "higher"),
        (4, "P90 TTFT s", "lower"),
        (5, "P90 E2E s", "lower"),
    )
    for conc_key, row_cells in sorted(ergo_measured_rows.items()):
        for col_idx, col_name, direction in metric_specs:
            base_v, cand_v = _parse_pair_or_single(row_cells[col_idx])
            if base_v is None or cand_v is None or base_v <= 0:
                continue
            pct = (cand_v - base_v) / base_v
            if direction == "higher":
                if pct >= 0.03:
                    has_qualifying_gain = True
                if pct < -0.02:
                    regressions_over_2pct.append(
                        f"{conc_key.upper()} {col_name}: {base_v} -> {cand_v} ({pct * 100:.1f}%)"
                    )
            else:
                if pct <= -0.05:
                    has_qualifying_gain = True
                if pct > 0.02:
                    regressions_over_2pct.append(
                        f"{conc_key.upper()} {col_name}: {base_v} -> {cand_v} (+{pct * 100:.1f}%)"
                    )

    if not promotes_ergo_headline:
        for reg in regressions_over_2pct:
            warnings.append(f"Paired Ergo metric regression > 2%: {reg}")
        claims_no_2pct_regression = bool(
            re.search(
                r"^\s*-\s*\[[xX]\]\s+At least \+3% tok/s.*worse by more than 2%",
                body,
                re.M | re.I,
            )
        )
        if claims_no_2pct_regression and regressions_over_2pct:
            errors.append(
                "Checklist ticks '<= 2% no-regression', but paired Ergo table values show "
                f"> 2% regression ({'; '.join(regressions_over_2pct)}). Untick that checkbox "
                "and explain the tradeoff for reviewer sign-off, or resolve the regression."
            )
            return False, errors, warnings
        return True, [], warnings

    # --- Full Ergo Headline / SemiAnalysis Promotion Gate ---
    sha_m = re.search(
        r"Baseline SHA\s*->\s*This PR SHA[^\n]*:\s*`?([0-9a-f]{7,40})`?\s*(?:->|→)\s*`?([0-9a-f]{7,40})`?",
        bench_section,
        re.I,
    )
    if not sha_m:
        errors.append(
            "Public Ergo curve promotion requires non-blank git commit SHAs on "
            "'- Baseline SHA -> This PR SHA (same instance, same settings): <base_sha> -> <pr_sha>'."
        )
        return False, errors, warnings
    declared_base_sha, declared_cand_sha = sha_m.group(1).lower(), sha_m.group(2).lower()
    if declared_base_sha.startswith(declared_cand_sha) or declared_cand_sha.startswith(declared_base_sha):
        errors.append(
            f"Declared Baseline SHA ({declared_base_sha}) and PR SHA ({declared_cand_sha}) must be distinct."
        )
        return False, errors, warnings

    missing_table = [c.upper() for c in REQUIRED_CONCS if c not in ergo_measured_rows]
    if missing_table:
        errors.append(
            "Promoting an Ergo curve to README.md or docs/assets/ergo-* requires all "
            f"6 C1-C32 rows filled in '### Ergo AgentX (C1–C32)'; missing: "
            f"{', '.join(missing_table)}."
        )
        return False, errors, warnings

    # Require paired base -> PR values in all 5 performance columns (unrounded 2% check runs after re-scoring)
    missing_pairs: list[str] = []
    for c_key in REQUIRED_CONCS:
        r_cells = ergo_measured_rows[c_key]
        for col_idx, col_name, _ in metric_specs:
            b_v, c_v = _parse_pair_or_single(r_cells[col_idx])
            if b_v is None or c_v is None or b_v <= 0:
                missing_pairs.append(f"{c_key.upper()} {col_name}")
    if missing_pairs:
        errors.append(
            "Public Ergo curve promotion requires paired 'base -> PR' comparisons across all "
            f"C1-C32 performance columns; missing base -> PR pair in: {', '.join(missing_pairs[:6])}."
        )
        return False, errors, warnings

    promo_m = re.search(
        r"^### Ergo Headline / SemiAnalysis Promotion Gate\s*$(.*?)(?=^### |^## |\Z)",
        bench_section,
        re.S | re.M,
    )
    if not promo_m:
        errors.append(
            "Promoting an Ergo curve to README.md or docs/assets/ergo-* requires the "
            "'### Ergo Headline / SemiAnalysis Promotion Gate' checklist in the PR body."
        )
        return False, errors, warnings

    promo_block = promo_m.group(1)
    checked_lines = re.findall(r"^\s*-\s*\[[xX]\]\s+(.+)$", promo_block, re.M)
    unchecked_lines = re.findall(r"^\s*-\s*\[\s\]\s+(.+)$", promo_block, re.M)
    if unchecked_lines:
        errors.append(
            f"{len(unchecked_lines)} item(s) in '### Ergo Headline / SemiAnalysis "
            "Promotion Gate' are still unchecked."
        )
    if len(checked_lines) != len(NAMED_PROMOTION_CHECKS):
        errors.append(
            f"Expected {len(NAMED_PROMOTION_CHECKS)} checked items in '### Ergo Headline / "
            f"SemiAnalysis Promotion Gate', found {len(checked_lines)}."
        )

    for label_name, pat in NAMED_PROMOTION_CHECKS:
        matches = [ln for ln in checked_lines if pat.search(ln)]
        if not matches:
            errors.append(
                "Missing checked promotion requirement in '### Ergo Headline / "
                f"SemiAnalysis Promotion Gate': {label_name}."
            )
            continue
        if len(matches) > 1:
            errors.append(
                f"Duplicate checked promotion requirement for '{label_name}' "
                "(each of the 6 named requirements must appear once)."
            )
            continue
        matched_line = matches[0]
        # Strip the template text before `Evidence:` if present so only supplied evidence matches
        if "Evidence:" not in matched_line:
            errors.append(
                f"Promotion requirement '{label_name}' must include 'Evidence: <link/path/SHA>'."
            )
            continue
        ev_part = matched_line.split("Evidence:", 1)[1].strip()
        ev_part = re.sub(r"<!--.*?-->", "", ev_part).strip()
        if not ev_part or not EVIDENCE_TOKEN_RE.search(ev_part):
            errors.append(
                f"Promotion requirement '{label_name}' must include a supporting "
                "evidence link, repo file path, or commit SHA after 'Evidence:'."
            )

    if errors:
        return False, errors, warnings

    # Locate candidate Ergo summary JSON(s): changed in PR diff OR cited in `## Benchmark`
    candidate_jsons: list[Path] = []
    seen_json_paths: set[Path] = set()
    for f in changed_files:
        if f.startswith("benchmarks/results/") and f.endswith(".json") and "ergo" in f.lower():
            p = (repo_root / f).resolve()
            if p.exists() and p not in seen_json_paths:
                candidate_jsons.append(p)
                seen_json_paths.add(p)
    for cited in re.findall(r"benchmarks/results/[A-Za-z0-9_./-]*ergo[A-Za-z0-9_./-]*\.json", bench_section, re.I):
        p = (repo_root / cited).resolve()
        if p.exists() and p not in seen_json_paths:
            candidate_jsons.append(p)
            seen_json_paths.add(p)

    if not candidate_jsons:
        errors.append(
            "Promoting an Ergo headline curve requires a benchmarks/results/*ergo*.json "
            "summary file (either modified in the PR or linked in '## Benchmark')."
        )
        return False, errors, warnings

    qualifying_json: Path | None = None
    last_json_errors: list[str] = []

    for jf in candidate_jsons:
        j_errs: list[str] = []
        try:
            data = json.loads(jf.read_text())
        except ValueError as exc:
            last_json_errors.append(f"{jf}: invalid JSON ({exc})")
            continue

        for prov_field in ("model", "checkpoint_revision"):
            if not str(data.get(prov_field) or "").strip():
                j_errs.append(f"{jf.name}: missing required provenance field '{prov_field}'")

        cand_top_shas: list[tuple[str, str]] = []
        if data.get("commit_sha") is not None:
            cand_top_shas.append(("commit_sha", str(data["commit_sha"]).strip().lower()))
        if isinstance(data.get("candidate"), dict) and data["candidate"].get("commit_sha") is not None:
            cand_top_shas.append(
                ("candidate.commit_sha", str(data["candidate"]["commit_sha"]).strip().lower())
            )
        eng_str = str(data.get("engine") or "").strip()
        eng_m = re.search(r"@([0-9a-f]{7,40})\b", eng_str, re.I)
        if eng_m:
            cand_top_shas.append(("engine", eng_m.group(1).lower()))
        elif _HEX_SHA_RE.fullmatch(eng_str.lower()):
            cand_top_shas.append(("engine", eng_str.lower()))

        if not cand_top_shas:
            j_errs.append(
                f"{jf.name}: missing measured candidate build SHA "
                "('commit_sha', 'candidate.commit_sha', or 'engine@<sha>')"
            )
        for sha_src, c_sha in cand_top_shas:
            if not _sha_matches(c_sha, declared_cand_sha):
                j_errs.append(
                    f"{jf.name}: {sha_src}={c_sha!r} does not match PR body candidate SHA ({declared_cand_sha})"
                )

        if "valid_submission" in data and data["valid_submission"] is not None:
            if data["valid_submission"] is not True:
                j_errs.append(f"{jf.name}: top-level valid_submission={data['valid_submission']!r} (must be true)")

        chips = data.get("chips_used")
        if not _is_int(chips) or chips != 16:
            j_errs.append(
                f"{jf.name}: chips_used={chips!r} (full-instance trn2.48xlarge Ergo curve requires chips_used == 16)"
            )
            last_json_errors.extend(j_errs)
            continue

        base_info = data.get("baseline")
        if not isinstance(base_info, dict):
            j_errs.append(
                f"{jf.name}: missing 'baseline' object binding a named same-instance main run "
                "(requires commit_sha, same_instance=true, and sanitized_records)"
            )
            last_json_errors.extend(j_errs)
            continue
        json_base_sha = str(base_info.get("commit_sha") or "").strip().lower()
        if not _sha_matches(json_base_sha, declared_base_sha):
            j_errs.append(
                f"{jf.name}: baseline.commit_sha={base_info.get('commit_sha')!r} does not match "
                f"PR body Baseline SHA ({declared_base_sha})"
            )
        if base_info.get("same_instance") is not True:
            j_errs.append(
                f"{jf.name}: baseline.same_instance={base_info.get('same_instance')!r} (must be true)"
            )
        if "valid_submission" in base_info and base_info["valid_submission"] is not None:
            if base_info["valid_submission"] is not True:
                j_errs.append(f"{jf.name}: baseline.valid_submission={base_info['valid_submission']!r} (must be true)")

        cand_iids: set[str] = set()
        base_iids: set[str] = set()
        for src_obj, target_set, label_prefix in (
            (data, cand_iids, "top-level"),
            (data.get("candidate") if isinstance(data.get("candidate"), dict) else {}, cand_iids, "candidate"),
            (base_info, base_iids, "baseline"),
        ):
            for iid_key in ("instance_id", "box_id", "host_id"):
                if iid_key in src_obj and src_obj[iid_key] is not None:
                    iid, ierr = _clean_instance_id(src_obj[iid_key])
                    if ierr:
                        j_errs.append(f"{jf.name} {label_prefix}.{iid_key}: {ierr}")
                    elif iid:
                        target_set.add(iid)

        resolved_exports: set[Path] = set()
        seen_raw_shas: dict[str, str] = {}
        seen_canon_shas: dict[str, str] = {}

        def _rescore_arm(
            arm_tag: str,
            raw_records_map: dict,
            raw_points_map: dict | None,
            expected_arm_sha: str,
            arm_iids: set[str],
        ) -> dict[str, dict]:
            arm_rescored: dict[str, dict] = {}
            rec_map = {str(k).lower(): v for k, v in (raw_records_map or {}).items()}
            pt_map = (
                {str(k).lower(): v for k, v in raw_points_map.items()}
                if isinstance(raw_points_map, dict)
                else None
            )
            for c in REQUIRED_CONCS:
                expected_c = int(c.lstrip("c"))
                tag_c = f"{arm_tag}.{c}" if arm_tag != "candidate" else c
                pt = pt_map.get(c) if pt_map is not None else None
                if pt_map is not None:
                    if pt is None:
                        j_errs.append(f"{jf.name}: missing point '{tag_c}'")
                        continue
                    if "valid_submission" in pt and pt["valid_submission"] is not None:
                        if pt["valid_submission"] is not True:
                            j_errs.append(
                                f"{jf.name} [{tag_c}]: valid_submission={pt['valid_submission']!r} "
                                "(explicit false/invalid submission cannot be promoted)"
                            )
                    pt_conc = pt.get("concurrency")
                    if not _is_int(pt_conc) or pt_conc != expected_c:
                        j_errs.append(
                            f"{jf.name} [{tag_c}]: point concurrency={pt_conc!r} (must equal {expected_c})"
                        )
                    if pt.get("commit_sha") is not None:
                        if not _sha_matches(str(pt["commit_sha"]), expected_arm_sha):
                            j_errs.append(
                                f"{jf.name} [{tag_c}]: point commit_sha={pt['commit_sha']!r} "
                                f"does not match declared {arm_tag} SHA ({expected_arm_sha})"
                            )
                    for iid_key in ("instance_id", "box_id", "host_id"):
                        if iid_key in pt and pt[iid_key] is not None:
                            iid, ierr = _clean_instance_id(pt[iid_key])
                            if ierr:
                                j_errs.append(f"{jf.name} [{tag_c}] {iid_key}: {ierr}")
                            elif iid:
                                arm_iids.add(iid)
                rec_rel = rec_map.get(c)
                if not rec_rel:
                    j_errs.append(f"{jf.name} [{tag_c}]: missing sanitized_records['{c}'] path")
                    continue
                cand_paths = [repo_root / rec_rel, repo_root / "benchmarks/results" / rec_rel, jf.parent / rec_rel]
                export_path = next((cp.resolve() for cp in cand_paths if cp.exists()), None)
                if export_path is None:
                    j_errs.append(f"{jf.name} [{tag_c}]: sanitized export not found at {rec_rel}")
                    continue
                if export_path.name != "profile_export.jsonl":
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: export must be named 'profile_export.jsonl' (got {export_path.name})"
                    )
                    continue
                if export_path in resolved_exports:
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: duplicate profile_export.jsonl path shared with another point"
                    )
                    continue
                resolved_exports.add(export_path)

                raw_sha, canon_sha, run_concs, run_shas, run_iids, cfg_errs = (
                    _inspect_export_identity_and_run_config(export_path)
                )
                if cfg_errs:
                    j_errs.extend(f"{jf.name} [{tag_c}]: {ce}" for ce in cfg_errs)
                    continue
                if raw_sha in seen_raw_shas or canon_sha in seen_canon_shas:
                    prev_c = seen_raw_shas.get(raw_sha) or seen_canon_shas.get(canon_sha)
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: export content duplicates '{prev_c}' "
                        "(each baseline and candidate point must come from its own distinct AgentX run)"
                    )
                    continue
                seen_raw_shas[raw_sha] = tag_c
                seen_canon_shas[canon_sha] = tag_c

                for r_sha in run_shas:
                    if not _sha_matches(r_sha, expected_arm_sha):
                        j_errs.append(
                            f"{jf.name} [{tag_c}]: run_config/export commit_sha={r_sha!r} "
                            f"does not match declared {arm_tag} SHA ({expected_arm_sha})"
                        )
                arm_iids.update(run_iids)

                if not run_concs:
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: missing run configuration concurrency (record "
                        "concurrency in sibling run_config.json or record metadata.concurrency)"
                    )
                    continue
                if set(run_concs) != {expected_c}:
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: run configuration concurrency {sorted(set(run_concs))} "
                        f"does not match point {expected_c}"
                    )
                    continue

                try:
                    actual = score_mod.score(
                        export_path.parent,
                        16,
                        dict(DEFAULT_PRICES),
                        c,
                        strict_finalized=True,
                        include_unrounded=True,
                    )
                except (SystemExit, ValueError, ZeroDivisionError, KeyError, TypeError) as exc:
                    j_errs.append(f"{jf.name} [{tag_c}]: score.py rejected {export_path}: {exc}")
                    continue

                if actual["unknown_phases"]:
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: export contains unknown/missing benchmark_phase records "
                        f"{actual['unknown_phases']} (all records must be 'profiling' or 'warmup')"
                    )
                    continue

                peak_req = actual.get("peak_concurrent_requests", 0)
                max_plausible_peak = max(8, expected_c * 4)
                if peak_req < expected_c or peak_req > max_plausible_peak:
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: export peak_concurrent_requests={peak_req} is inconsistent "
                        f"with concurrency {expected_c} (expected [{expected_c}, {max_plausible_peak}])"
                    )
                    continue

                if actual["duration_s"] < 3500.0:
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: re-scored duration_s={actual['duration_s']} (< 3500s 1h requirement)"
                    )
                if actual["profiling_requests_error"] != 0:
                    j_errs.append(
                        f"{jf.name} [{tag_c}]: re-scored profiling_requests_error="
                        f"{actual['profiling_requests_error']} (must be 0)"
                    )
                if actual["profiling_requests_ok"] <= 0:
                    j_errs.append(f"{jf.name} [{tag_c}]: re-scored profiling_requests_ok <= 0")

                lsc = actual.get("latency_sample_counts") or {}
                unr = actual.get("_unrounded") or {}
                prof_ok = actual["profiling_requests_ok"]
                for raw_k, unr_k, metric_label, req_n in (
                    ("time_to_first_token", "ttft_p90_s", "P90 TTFT s (time_to_first_token)", prof_ok),
                    ("request_latency", "e2e_p90_s", "P90 E2E s (request_latency)", prof_ok),
                    (
                        "inter_token_latency",
                        "p90_interactivity_tok_s_per_user",
                        "P90 decode tok/s/user (inter_token_latency)",
                        int(lsc.get("multi_token_requests", 0)),
                    ),
                ):
                    got_n = int(lsc.get(raw_k, 0))
                    if req_n <= 0 or got_n < req_n or float(unr.get(unr_k, 0.0)) <= 0.0:
                        j_errs.append(
                            f"{jf.name} [{tag_c}]: missing or invalid samples for mandatory latency metric "
                            f"{metric_label} ({got_n}/{req_n} valid samples, P90={unr.get(unr_k, 0.0)})"
                        )

                if pt is not None:
                    for exact_key in (
                        "profiling_requests_ok",
                        "profiling_requests_error",
                        "warmup_requests_ok",
                        "warmup_requests_error",
                    ):
                        s_val = pt.get(exact_key)
                        if not _is_int(s_val) or s_val != actual[exact_key]:
                            j_errs.append(
                                f"{jf.name} [{tag_c}]: summary {exact_key}={s_val!r} does not match "
                                f"re-scored export ({actual[exact_key]})"
                            )
                    for m_key, tol in (
                        ("duration_s", 0.5),
                        ("p90_interactivity_tok_s_per_user", 0.02),
                        ("total_tok_s_per_chip", 0.5),
                        ("output_tok_s_per_chip", 0.02),
                        ("ttft_p90_s", 0.1),
                        ("e2e_p90_s", 0.1),
                    ):
                        s_val = pt.get(m_key)
                        a_val = actual[m_key]
                        if not _is_num(s_val) or abs(float(s_val) - float(a_val)) > tol:
                            j_errs.append(
                                f"{jf.name} [{tag_c}]: summary {m_key}={s_val!r} does not match "
                                f"re-scored export ({a_val})"
                            )
                arm_rescored[c] = actual
            return arm_rescored

        rescored_by_conc = _rescore_arm(
            "candidate",
            data.get("sanitized_records") or {},
            data.get("points") or {},
            declared_cand_sha,
            cand_iids,
        )
        rescored_base_by_conc = _rescore_arm(
            "baseline",
            base_info.get("sanitized_records") or {},
            base_info.get("points") if isinstance(base_info.get("points"), dict) else None,
            declared_base_sha,
            base_iids,
        )

        if not cand_iids or not base_iids:
            j_errs.append(
                f"{jf.name}: missing stable instance_id across baseline and candidate runs "
                "(record instance_id in summary/baseline and run_config.json)"
            )
        elif len(cand_iids | base_iids) > 1:
            j_errs.append(
                f"{jf.name}: conflicting instance_id across baseline ({sorted(base_iids)}) "
                f"and candidate ({sorted(cand_iids)}) runs despite same_instance=true"
            )

        # Verify PR table base -> PR values against re-scored baseline & candidate, and compute unrounded 2% rule
        table_checks = (
            (1, "p90_interactivity_tok_s_per_user", "P90 decode tok/s/user", "higher"),
            (2, "total_tok_s_per_chip", "Total tok/s/chip", "higher"),
            (3, "output_tok_s_per_chip", "Output tok/s/chip", "higher"),
            (4, "ttft_p90_s", "P90 TTFT s", "lower"),
            (5, "e2e_p90_s", "P90 E2E s", "lower"),
        )
        if len(rescored_by_conc) == 6 and len(rescored_base_by_conc) == 6:
            unrounded_regs: list[str] = []
            unrounded_gain = False
            for c in REQUIRED_CONCS:
                actual = rescored_by_conc[c]
                base_actual = rescored_base_by_conc[c]
                row_cells = ergo_measured_rows[c]
                for col_idx, m_key, col_label, direction in table_checks:
                    ok_b, reason_b = _matches_displayed_precision(
                        row_cells[col_idx], float(base_actual[m_key]), side=0
                    )
                    if not ok_b:
                        j_errs.append(
                            f"PR table [{c.upper()}] baseline {col_label} ({row_cells[col_idx]!r}) "
                            f"does not match re-scored baseline export: {reason_b}"
                        )
                    ok_c, reason_c = _matches_displayed_precision(
                        row_cells[col_idx], float(actual[m_key]), side=-1
                    )
                    if not ok_c:
                        j_errs.append(
                            f"PR table [{c.upper()}] candidate {col_label} ({row_cells[col_idx]!r}) "
                            f"does not match re-scored candidate export: {reason_c}"
                        )
                    raw_b = base_actual["_unrounded"][m_key]
                    raw_c = actual["_unrounded"][m_key]
                    if raw_b <= 0 or raw_c <= 0:
                        continue
                    pct = (raw_c - raw_b) / raw_b
                    if direction == "higher":
                        if pct >= 0.03:
                            unrounded_gain = True
                        if pct < -0.02:
                            unrounded_regs.append(
                                f"{c.upper()} {col_label}: {raw_b:.4f} -> {raw_c:.4f} ({pct * 100:.2f}%)"
                            )
                    else:
                        if pct <= -0.05:
                            unrounded_gain = True
                        if pct > 0.02:
                            unrounded_regs.append(
                                f"{c.upper()} {col_label}: {raw_b:.4f} -> {raw_c:.4f} (+{pct * 100:.2f}%)"
                            )

                win_ok_nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", row_cells[6].replace(",", ""))]
                if (
                    len(win_ok_nums) < 2
                    or abs(win_ok_nums[0] - float(actual["duration_s"])) > 2.0
                    or int(round(win_ok_nums[1])) != actual["profiling_requests_ok"]
                ):
                    j_errs.append(
                        f"PR table [{c.upper()}] Window s / Profiled OK ({row_cells[6]!r}) "
                        f"does not match re-scored export ({actual['duration_s']}s / "
                        f"{actual['profiling_requests_ok']})"
                    )
                err_nums = [int(x) for x in re.findall(r"\d+", row_cells[7])]
                if (
                    len(err_nums) < 2
                    or err_nums[0] != actual["profiling_requests_error"]
                    or err_nums[1] != actual["warmup_requests_error"]
                ):
                    j_errs.append(
                        f"PR table [{c.upper()}] Profiling / Warmup Err ({row_cells[7]!r}) "
                        f"does not match re-scored export ({actual['profiling_requests_error']} / "
                        f"{actual['warmup_requests_error']})"
                    )

            if unrounded_regs:
                j_errs.append(
                    "Public Ergo curve promotion enforces the <= 2% no-regression rule on unrounded "
                    f"re-scored baseline vs candidate ({'; '.join(unrounded_regs)})"
                )
            if not unrounded_gain:
                j_errs.append(
                    "Public Ergo curve promotion requires at least +3% throughput/decode speed or "
                    "-5% TTFT/E2E improvement on unrounded re-scored baseline vs candidate"
                )

        # If README.md's Ergo table added/edited a C1-C32 row, compare rounded to displayed precision
        if touches_readme_ergo and len(rescored_by_conc) == 6:
            curr_readme = (
                head_readme_text
                if head_readme_text is not None
                else ((repo_root / "README.md").read_text() if (repo_root / "README.md").exists() else "")
            )
            prev_readme = base_readme_text
            if prev_readme is None and base_sha:
                p = subprocess.run(
                    ["git", "-C", str(repo_root), "show", f"{base_sha}:README.md"],
                    capture_output=True,
                    text=True,
                )
                prev_readme = p.stdout if p.returncode == 0 else ""
            prev_lines = set(extract_ergo_readme_benchmark_lines(prev_readme or ""))
            added_table_rows = [
                ln
                for ln in extract_ergo_readme_benchmark_lines(curr_readme)
                if ln.startswith("|")
                and ln not in prev_lines
                and not set(ln.replace("|", "")) <= set("-: ")
                and not ln.strip().strip("|").split("|")[0].strip().lower().startswith("release")
            ]
            for r_ln in added_table_rows:
                r_cells = [c.strip() for c in r_ln.strip().strip("|").split("|")]
                if len(r_cells) >= 7:
                    for idx_c, c_key in enumerate(REQUIRED_CONCS, start=1):
                        exp_v = float(rescored_by_conc[c_key]["p90_interactivity_tok_s_per_user"])
                        ok_prec, reason = _matches_displayed_precision(r_cells[idx_c], exp_v)
                        if not ok_prec:
                            j_errs.append(
                                f"README.md new Ergo table row [{c_key.upper()}] ({r_cells[idx_c]!r}) "
                                f"does not match re-scored export: {reason}"
                            )

        # Verify committed / changed Ergo SVGs match deterministic output generated from validated scores
        if len(rescored_by_conc) == 6 and len(rescored_base_by_conc) == 6:
            series_label = str(data.get("series_label") or "Covex Trn2 (unofficial, C1–C32)")
            base_label = str(
                base_info.get("series_label") or f"main @ {json_base_sha[:7]} baseline"
            )
            expected_svgs = charts_mod.render_all_ergo_readme_svgs(
                rescored_by_conc,
                rescored_base_by_conc,
                series_label=series_label,
                base_label=base_label,
            )
            changed_ergo_assets = [f for f in changed_files if f.startswith("docs/assets/ergo-")]
            for asset_rel in changed_ergo_assets:
                if asset_rel not in expected_svgs:
                    j_errs.append(
                        f"Unsupported Ergo chart asset '{asset_rel}'; generate the 4 standard "
                        "SVGs via benchmarks/agentx/render_ergo_readme_charts.py."
                    )
            svgs_to_verify = set(changed_ergo_assets) & set(expected_svgs.keys())
            for std_rel in expected_svgs:
                if (repo_root / std_rel).exists():
                    svgs_to_verify.add(std_rel)
            for svg_rel in sorted(svgs_to_verify):
                svg_p = repo_root / svg_rel
                if not svg_p.exists():
                    j_errs.append(f"{svg_rel}: changed SVG file does not exist on disk")
                    continue
                if svg_p.read_text().strip() != expected_svgs[svg_rel].strip():
                    j_errs.append(
                        f"{svg_rel}: committed SVG does not match chart generated from "
                        f"validated exports (run: python3 -I benchmarks/agentx/render_ergo_readme_charts.py "
                        f"benchmarks/results/{jf.name} --repo-root . --write)"
                    )

        if not j_errs:
            qualifying_json = jf
            break
        last_json_errors.extend(j_errs)

    if qualifying_json is None:
        errors.extend(last_json_errors)
        return False, errors, warnings

    return True, [], warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate PR benchmark evidence and Ergo headline gate.")
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--changed-files", type=Path, required=True)
    ap.add_argument("--body-file", type=Path, required=True)
    ap.add_argument("--labels", default=os.environ.get("LABELS", ""))
    ap.add_argument("--head-ref", default=os.environ.get("HEAD_REF", ""))
    ap.add_argument("--base-sha", default=os.environ.get("BASE_SHA", ""))
    args = ap.parse_args(argv)

    changed = [
        ln.strip()
        for ln in args.changed_files.read_text().splitlines()
        if ln.strip()
    ]
    body = args.body_file.read_text()
    label_set = {x.strip() for x in args.labels.split(",") if x.strip()}

    ok, errors, warnings = validate_gate(
        repo_root=args.repo_root.resolve(),
        changed_files=changed,
        body=body,
        labels=label_set,
        head_ref=args.head_ref,
        base_sha=args.base_sha or None,
    )
    for w in warnings:
        print(f"::warning::{w}")
    if not ok:
        for e in errors:
            print(f"::error::{e}")
        return 1
    print("Benchmark gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
"""Deterministically render the README Ergo AgentX SVGs from validated scores.

    python3 -I benchmarks/agentx/render_ergo_readme_charts.py SUMMARY_JSON [--repo-root .] [--write]

Generates:
  - `docs/assets/ergo-agentx-curve-light.svg`
  - `docs/assets/ergo-agentx-curve-dark.svg`
  - `docs/assets/ergo-agentx-frontier-light.svg`
  - `docs/assets/ergo-agentx-frontier-dark.svg`

`validate_pr_gate.py` calls `render_all_ergo_readme_svgs` directly on the
re-scored `profile_export.jsonl` metrics and checks any committed
`docs/assets/ergo-*` SVG against that deterministic output so a chart can never
display a value that disagrees with the validated exports.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path

CONCS: tuple[tuple[str, int], ...] = (
    ("c1", 1),
    ("c4", 4),
    ("c8", 8),
    ("c16", 16),
    ("c24", 24),
    ("c32", 32),
)

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#FAFBFD",
        "border": "#E3E8EE",
        "grid": "#E8EEF4",
        "axis": "#CBD5E1",
        "fg_strong": "#0A2540",
        "fg_mid": "#525F7F",
        "fg_muted": "#697386",
        "active": "#4F46E5",
        "delta": "#4338CA",
        "base_line": "#94A3B8",
        "base_dot": "#64748B",
        "faint_line": "#CBD5E1",
        "conn": "#C7D2FE",
    },
    "dark": {
        "bg": "#11161F",
        "border": "#28303D",
        "grid": "#1E2633",
        "axis": "#334155",
        "fg_strong": "#F0F6FC",
        "fg_mid": "#94A3B8",
        "fg_muted": "#7D8590",
        "active": "#818CF8",
        "delta": "#A5B4FC",
        "base_line": "#64748B",
        "base_dot": "#94A3B8",
        "faint_line": "#475569",
        "conn": "#3730A3",
    },
}

CB_USD_PER_CHIP_HR = 2.235


def fmt_decode(v: float) -> str:
    if v >= 10.0:
        return f"{v:.1f}"
    return f"{v:.2f}"


def fmt_ttft(v: float) -> str:
    if v >= 10.0:
        return f"{round(v):.0f}s"
    return f"{v:.1f}s"


def _nice_ceiling(max_v: float, step: float) -> float:
    return max(step, math.ceil(max_v / step) * step)


def render_curve_svg(
    cand_points: dict[str, dict],
    theme_name: str,
    base_points: dict[str, dict[str, float]],
    series_label: str = "Covex Trn2 (unofficial, C1–C32)",
    base_label: str = "main baseline",
) -> str:
    t = THEMES[theme_name]
    base = base_points
    max_y_raw = max(
        max(float(cand_points[c]["p90_interactivity_tok_s_per_user"]) for c, _ in CONCS),
        max(float(base[c]["p90_interactivity_tok_s_per_user"]) for c, _ in CONCS),
    )
    y_step = 5.0 if max_y_raw <= 30.0 else (10.0 if max_y_raw <= 80.0 else 25.0)
    y_max = _nice_ceiling(max_y_raw * 1.05, y_step)

    x_left, x_right = 114.0, 934.0
    y_top, y_bot = 94.0, 304.0

    def x_pos(c_num: int) -> float:
        return round(x_left + (c_num - 1) / 31.0 * (x_right - x_left), 2)

    def y_pos(val: float) -> float:
        return round(y_bot - (val / y_max) * (y_bot - y_top), 2)

    grid_lines: list[str] = []
    n_ticks = int(round(y_max / y_step))
    for i in range(1, n_ticks + 1):
        tv = i * y_step
        yy = y_pos(tv)
        grid_lines.append(
            f'  <line x1="84" y1="{yy}" x2="960" y2="{yy}" stroke="{t["grid"]}" stroke-width="1"/>\n'
            f'  <text x="72" y="{round(yy + 4.5, 2)}" class="f tick-y">{int(tv)}</text>'
        )
    grid_lines.append('  <text x="72" y="308.5" class="f tick-y">0</text>')

    x_ticks: list[str] = []
    for c_key, c_num in CONCS:
        xx = x_pos(c_num)
        u_lbl = "1 user" if c_num == 1 else f"{c_num} users"
        x_ticks.append(
            f'  <line x1="{xx}" y1="304" x2="{xx}" y2="310" stroke="{t["axis"]}" stroke-width="1.25"/>\n'
            f'  <text x="{xx}" y="328" class="f tick-x">{c_key.upper()}</text>\n'
            f'  <text x="{xx}" y="344" class="f tick-sub">{u_lbl}</text>'
        )

    base_coords = [(x_pos(cn), y_pos(float(base[ck]["p90_interactivity_tok_s_per_user"])), ck) for ck, cn in CONCS]
    cand_coords = [(x_pos(cn), y_pos(float(cand_points[ck]["p90_interactivity_tok_s_per_user"])), ck) for ck, cn in CONCS]

    base_poly = " ".join(f"{x},{y}" for x, y, _ in base_coords)
    cand_poly = " ".join(f"{x},{y}" for x, y, _ in cand_coords)

    base_elems = [
        f'  <polyline points="{base_poly}" fill="none" stroke="{t["base_line"]}" stroke-width="1.85" stroke-dasharray="5 4" stroke-linejoin="round"/>'
    ]
    for x, y, ck in base_coords:
        bv = float(base[ck]["p90_interactivity_tok_s_per_user"])
        base_elems.append(
            f'  <circle cx="{x}" cy="{y}" r="3.8" fill="{t["bg"]}" stroke="{t["base_dot"]}" stroke-width="1.75"/>\n'
            f'  <text x="{x}" y="{round(y + 18.0, 2)}" text-anchor="middle" class="f val-base">{fmt_decode(bv)}</text>'
        )

    cand_elems = [
        f'  <polyline points="{cand_poly}" fill="none" stroke="{t["active"]}" stroke-width="2.85" stroke-linecap="round" stroke-linejoin="round"/>'
    ]
    for x, y, ck in cand_coords:
        cv = float(cand_points[ck]["p90_interactivity_tok_s_per_user"])
        cand_elems.append(
            f'  <circle cx="{x}" cy="{y}" r="4.6" fill="{t["active"]}" stroke="{t["bg"]}" stroke-width="1.8"/>\n'
            f'  <text x="{x}" y="{round(y - 12.0, 2)}" text-anchor="middle" class="f val-active" data-conc="{ck.upper()}" data-metric="p90_decode">{fmt_decode(cv)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="372" viewBox="0 0 1000 372" role="img" aria-label="Amazon Ergo AgentX P90 tokens per second per user from C1 to C32">
  <title>Amazon Ergo on Trainium2 — AgentX P90 (tok/s/user)</title>
  <style>
    .f {{ font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Helvetica, Arial, sans-serif; font-variant-numeric: tabular-nums; }}
    .leg-active {{ font-size: 13px; font-weight: 600; fill: {t["fg_strong"]}; }}
    .leg-base {{ font-size: 13px; font-weight: 500; fill: {t["fg_mid"]}; }}
    .meta {{ font-size: 12.5px; font-weight: 500; fill: {t["fg_muted"]}; text-anchor: end; }}
    .axis-y {{ font-size: 12.5px; font-weight: 600; fill: {t["fg_mid"]}; text-anchor: middle; }}
    .tick-y {{ font-size: 12.5px; font-weight: 500; fill: {t["fg_mid"]}; text-anchor: end; }}
    .tick-x {{ font-size: 13px; font-weight: 600; fill: {t["fg_strong"]}; text-anchor: middle; }}
    .tick-sub {{ font-size: 11.5px; font-weight: 400; fill: {t["fg_muted"]}; text-anchor: middle; }}
    .val-active {{ font-size: 13px; font-weight: 700; fill: {t["fg_strong"]}; paint-order: stroke; stroke: {t["bg"]}; stroke-width: 4.5px; stroke-linejoin: round; }}
    .val-delta {{ font-size: 12px; font-weight: 600; fill: {t["delta"]}; }}
    .val-base {{ font-size: 12.5px; font-weight: 500; fill: {t["fg_mid"]}; paint-order: stroke; stroke: {t["bg"]}; stroke-width: 4px; stroke-linejoin: round; }}
  </style>

  <rect x="0.5" y="0.5" width="999" height="371" rx="10" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>

  <line x1="36" y1="34" x2="60" y2="34" stroke="{t["active"]}" stroke-width="2.75"/>
  <circle cx="48" cy="34" r="4.2" fill="{t["active"]}" stroke="{t["bg"]}" stroke-width="1.5"/>
  <text x="70" y="38.5" class="f leg-active">{html.escape(series_label)}</text>

  <line x1="386" y1="34" x2="410" y2="34" stroke="{t["base_line"]}" stroke-width="1.8" stroke-dasharray="5 3.5"/>
  <circle cx="398" cy="34" r="3.6" fill="{t["bg"]}" stroke="{t["base_dot"]}" stroke-width="1.6"/>
  <text x="420" y="38.5" class="f leg-base">{html.escape(base_label)}</text>

  <text x="960" y="38.5" class="f meta">P90 tok/s/user · higher is better</text>

{chr(10).join(grid_lines)}

  <text x="26" y="192" transform="rotate(-90 26 192)" class="f axis-y">P90 tok/s/user</text>

  <line x1="84" y1="304" x2="960" y2="304" stroke="{t["axis"]}" stroke-width="1.25"/>
{chr(10).join(x_ticks)}

{chr(10).join(base_elems)}

{chr(10).join(cand_elems)}
</svg>
"""


def render_frontier_svg(
    cand_points: dict[str, dict],
    theme_name: str,
    base_points: dict[str, dict[str, float]],
    series_label: str = "Covex Trn2 (unofficial, C1–C32)",
    base_label: str = "main baseline (C1–C32)",
) -> str:
    t = THEMES[theme_name]
    base = base_points

    max_tput = max(
        max(float(cand_points[c]["total_tok_s_per_chip"]) for c, _ in CONCS),
        max(float(base[c]["total_tok_s_per_chip"]) for c, _ in CONCS),
    )
    max_dec = max(
        max(float(cand_points[c]["p90_interactivity_tok_s_per_user"]) for c, _ in CONCS),
        max(float(base[c]["p90_interactivity_tok_s_per_user"]) for c, _ in CONCS),
    )
    tput_step = 200.0 if max_tput <= 1200.0 else 500.0
    tput_max = _nice_ceiling(max_tput * 1.1, tput_step)
    dec_step = 5.0 if max_dec <= 30.0 else 10.0
    dec_max = _nice_ceiling(max_dec * 1.05, dec_step)

    lx0, lx1, ly_top, ly_bot = 64.0, 414.0, 98.0, 314.0

    def lx(dec_v: float) -> float:
        return round(lx0 + (dec_v / dec_max) * (lx1 - lx0), 2)

    def ly(tp_v: float) -> float:
        return round(ly_bot - (tp_v / tput_max) * (ly_bot - ly_top), 2)

    left_grid: list[str] = [
        '  <text x="56.0" y="318.0" class="f tick-l">0</text>\n'
        '  <text x="422.0" y="318.0" class="f tick-r">0</text>'
    ]
    for i in range(1, int(round(tput_max / tput_step)) + 1):
        tv = i * tput_step
        yy = ly(tv)
        m_tok_usd = tv * 3600.0 / CB_USD_PER_CHIP_HR / 1e6
        left_grid.append(
            f'  <line x1="{lx0}" y1="{yy}" x2="{lx1}" y2="{yy}" stroke="{t["grid"]}" stroke-width="1"/>\n'
            f'  <text x="56.0" y="{round(yy + 4.0, 2)}" class="f tick-l">{int(tv)}</text>\n'
            f'  <text x="422.0" y="{round(yy + 4.0, 2)}" class="f tick-r">{m_tok_usd:.2f}M</text>'
        )

    for i in range(0, int(round(dec_max / dec_step)) + 1):
        dv = i * dec_step
        xx = lx(dv)
        if i > 0:
            left_grid.append(
                f'  <line x1="{xx}" y1="{ly_top}" x2="{xx}" y2="{ly_bot}" stroke="{t["grid"]}" stroke-width="1"/>'
            )
        left_grid.append(
            f'  <line x1="{xx}" y1="{ly_bot}" x2="{xx}" y2="319.0" stroke="{t["axis"]}" stroke-width="1.25"/>\n'
            f'  <text x="{xx}" y="334.0" class="f tick-x">{int(dv)}</text>'
        )

    base_l_pts = [
        (lx(float(base[ck]["p90_interactivity_tok_s_per_user"])), ly(float(base[ck]["total_tok_s_per_chip"])), ck)
        for ck, _ in CONCS
    ]
    cand_l_pts = [
        (lx(float(cand_points[ck]["p90_interactivity_tok_s_per_user"])), ly(float(cand_points[ck]["total_tok_s_per_chip"])), ck)
        for ck, _ in CONCS
    ]
    base_l_poly = " ".join(f"{x},{y}" for x, y, _ in base_l_pts)
    cand_l_poly = " ".join(f"{x},{y}" for x, y, _ in cand_l_pts)

    left_series = [
        f'  <polyline points="{base_l_poly}" fill="none" stroke="{t["base_line"]}" stroke-width="1.6" stroke-dasharray="4 3.5" stroke-linejoin="round"/>',
        f'  <polyline points="{cand_l_poly}" fill="none" stroke="{t["active"]}" stroke-width="2.75" stroke-linecap="round" stroke-linejoin="round"/>',
    ]
    for x, y, ck in base_l_pts:
        left_series.append(
            f'  <circle cx="{x}" cy="{y}" r="3.4" fill="{t["bg"]}" stroke="{t["base_dot"]}" stroke-width="1.6"/>'
        )
    for x, y, ck in cand_l_pts:
        tp_v = float(cand_points[ck]["total_tok_s_per_chip"])
        dec_v = float(cand_points[ck]["p90_interactivity_tok_s_per_user"])
        left_series.append(
            f'  <circle cx="{x}" cy="{y}" r="4.3" fill="{t["active"]}" stroke="{t["bg"]}" stroke-width="1.75"/>\n'
            f'  <text x="{x}" y="{round(y - 9.0, 2)}" text-anchor="middle" class="f val-active" data-conc="{ck.upper()}" data-metric="frontier">{ck.upper()} · {round(tp_v):.0f} ({fmt_decode(dec_v)})</text>'
        )

    # Right panel: log10 P90 TTFT (1s .. 1000s+)
    rx0, rx1, ry_top, ry_bot = 600.0, 946.0, 98.0, 314.0
    max_ttft = max(
        max(float(cand_points[c]["ttft_p90_s"]) for c, _ in CONCS),
        max(float(base[c]["ttft_p90_s"]) for c, _ in CONCS),
        1000.0,
    )
    log_max = max(3.0, math.ceil(math.log10(max_ttft)))

    def rx(c_num: int) -> float:
        return round(rx0 + (c_num - 1) / 31.0 * (rx1 - rx0), 2)

    def ry(ttft_s: float) -> float:
        lv = max(0.0, math.log10(max(1.0, ttft_s)))
        return round(ry_bot - (lv / log_max) * (ry_bot - ry_top), 2)

    right_grid = ['  <text x="574.0" y="318.0" class="f tick-l">1s</text>']
    for exp_i in range(1, int(log_max) + 1):
        tv = 10 ** exp_i
        yy = ry(float(tv))
        lbl = f"{tv:,}s"
        right_grid.append(
            f'  <line x1="582.0" y1="{yy}" x2="964.0" y2="{yy}" stroke="{t["grid"]}" stroke-width="1"/>\n'
            f'  <text x="574.0" y="{round(yy + 4.0, 2)}" class="f tick-l">{lbl}</text>'
        )
    for ck, cn in CONCS:
        xx = rx(cn)
        right_grid.append(
            f'  <line x1="{xx}" y1="{ry_bot}" x2="{xx}" y2="319.0" stroke="{t["axis"]}" stroke-width="1.25"/>\n'
            f'  <text x="{xx}" y="334.0" class="f tick-x">{ck.upper()}</text>'
        )

    base_r_pts = [(rx(cn), ry(float(base[ck]["ttft_p90_s"])), ck) for ck, cn in CONCS]
    cand_r_pts = [(rx(cn), ry(float(cand_points[ck]["ttft_p90_s"])), ck) for ck, cn in CONCS]
    base_r_poly = " ".join(f"{x},{y}" for x, y, _ in base_r_pts)
    cand_r_poly = " ".join(f"{x},{y}" for x, y, _ in cand_r_pts)

    right_series = [
        f'  <polyline points="{base_r_poly}" fill="none" stroke="{t["base_line"]}" stroke-width="1.85" stroke-dasharray="5 4" stroke-linejoin="round"/>',
        f'  <polyline points="{cand_r_poly}" fill="none" stroke="{t["active"]}" stroke-width="2.85" stroke-linecap="round" stroke-linejoin="round"/>',
    ]
    for x, y, _ in base_r_pts:
        right_series.append(
            f'  <circle cx="{x}" cy="{y}" r="3.6" fill="{t["bg"]}" stroke="{t["base_dot"]}" stroke-width="1.6"/>'
        )
    for x, y, ck in cand_r_pts:
        tv = float(cand_points[ck]["ttft_p90_s"])
        right_series.append(
            f'  <circle cx="{x}" cy="{y}" r="4.4" fill="{t["active"]}" stroke="{t["bg"]}" stroke-width="1.75"/>\n'
            f'  <text x="{x}" y="{round(y - 10.0, 2)}" text-anchor="middle" class="f val-active" data-conc="{ck.upper()}" data-metric="ttft_p90">{fmt_ttft(tv)}</text>'
        )

    peak_ck = max((ck for ck, _ in CONCS), key=lambda k: float(cand_points[k]["total_tok_s_per_chip"]))
    peak_tot = round(float(cand_points[peak_ck]["total_tok_s_per_chip"]))
    peak_out = float(cand_points[peak_ck]["output_tok_s_per_chip"])

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="418" viewBox="0 0 1000 418" role="img" aria-label="Amazon Ergo AgentX throughput frontier, tokens per rental dollar, and P90 time to first token across C1 to C32">
  <title>Amazon Ergo on Trainium2 — AgentX Throughput Frontier, Rental Economics &amp; P90 TTFT</title>
  <style>
    .f {{ font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Helvetica, Arial, sans-serif; font-variant-numeric: tabular-nums; }}
    .leg-active {{ font-size: 13px; font-weight: 600; fill: {t["fg_strong"]}; }}
    .leg-base {{ font-size: 13px; font-weight: 500; fill: {t["fg_mid"]}; }}
    .p-title {{ font-size: 13.5px; font-weight: 700; fill: {t["fg_strong"]}; }}
    .p-meta {{ font-size: 11.5px; font-weight: 500; fill: {t["fg_muted"]}; text-anchor: end; }}
    .axis-lbl {{ font-size: 12px; font-weight: 600; fill: {t["fg_mid"]}; text-anchor: middle; }}
    .tick-l {{ font-size: 11.5px; font-weight: 500; fill: {t["fg_mid"]}; text-anchor: end; }}
    .tick-r {{ font-size: 11.5px; font-weight: 500; fill: {t["fg_mid"]}; text-anchor: start; }}
    .tick-x {{ font-size: 12px; font-weight: 600; fill: {t["fg_strong"]}; text-anchor: middle; }}
    .val-active {{ font-size: 11.5px; font-weight: 700; fill: {t["fg_strong"]}; paint-order: stroke; stroke: {t["bg"]}; stroke-width: 4px; stroke-linejoin: round; }}
    .val-base {{ font-size: 11.5px; font-weight: 500; fill: {t["fg_mid"]}; paint-order: stroke; stroke: {t["bg"]}; stroke-width: 3.8px; stroke-linejoin: round; }}
    .foot {{ font-size: 11px; font-weight: 400; fill: {t["fg_muted"]}; }}
  </style>

  <rect x="0.5" y="0.5" width="999" height="417" rx="10" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>

  <line x1="36" y1="30" x2="60" y2="30" stroke="{t["active"]}" stroke-width="2.75"/>
  <circle cx="48" cy="30" r="4.2" fill="{t["active"]}" stroke="{t["bg"]}" stroke-width="1.5"/>
  <text x="70" y="34.5" class="f leg-active">{html.escape(series_label)}</text>

  <line x1="386" y1="30" x2="410" y2="30" stroke="{t["base_line"]}" stroke-width="1.8" stroke-dasharray="5 3.5"/>
  <circle cx="398" cy="30" r="3.6" fill="{t["bg"]}" stroke="{t["base_dot"]}" stroke-width="1.6"/>
  <text x="420" y="34.5" class="f leg-base">{html.escape(base_label)}</text>

  <text x="964" y="34.5" class="f p-meta">1× trn2.48xlarge (16 chips) · 1h per point</text>
  <line x1="28" y1="50" x2="972" y2="50" stroke="{t["grid"]}" stroke-width="1"/>

  <text x="36" y="74" class="f p-title">AgentX: Throughput &amp; Tokens/$ vs. Interactivity</text>
  <text x="480" y="74" class="f p-meta">up &amp; right is better</text>
{chr(10).join(left_grid)}
  <line x1="64.0" y1="314.0" x2="414.0" y2="314.0" stroke="{t["axis"]}" stroke-width="1.25"/>
  <line x1="64.0" y1="98.0" x2="64.0" y2="314.0" stroke="{t["axis"]}" stroke-width="1"/>
  <line x1="414.0" y1="98.0" x2="414.0" y2="314.0" stroke="{t["axis"]}" stroke-width="1"/>
  <text x="20" y="206" transform="rotate(-90 20 206)" class="f axis-lbl">Total tok/s/chip</text>
  <text x="476" y="206" transform="rotate(90 476 206)" class="f axis-lbl">Tokens per rental $ (M tok/$)</text>
  <text x="239.0" y="358" class="f axis-lbl">P90 decode speed — 1 / P90 ITL (tok/s/user)</text>
{chr(10).join(left_series)}

  <line x1="500" y1="62" x2="500" y2="366" stroke="{t["grid"]}" stroke-width="1"/>

  <text x="520" y="74" class="f p-title">First-Token Wait Across Concurrency</text>
  <text x="964" y="74" class="f p-meta">P90 TTFT (s, log) · lower is better</text>
{chr(10).join(right_grid)}
  <line x1="582.0" y1="314.0" x2="964.0" y2="314.0" stroke="{t["axis"]}" stroke-width="1.25"/>
  <text x="522" y="206" transform="rotate(-90 522 206)" class="f axis-lbl">P90 TTFT (seconds)</text>
  <text x="773.0" y="358" class="f axis-lbl">Concurrent users (C1–C32)</text>
{chr(10).join(right_series)}

  <line x1="28" y1="378" x2="972" y2="378" stroke="{t["grid"]}" stroke-width="1"/>
  <text x="36" y="399" class="f foot">Total tokens = cached + uncached input + output ({peak_ck.upper()} peak: {peak_tot} total tok/s/chip, {peak_out:.2f} generated output tok/s/chip) · Rental $: AWS EC2 Capacity Block $35.76/hr ($2.235/chip-hr, us-east-2)</text>
</svg>
"""


def render_all_ergo_readme_svgs(
    cand_points: dict[str, dict],
    base_points: dict[str, dict[str, float]],
    series_label: str = "Covex Trn2 (unofficial, C1–C32)",
    base_label: str = "main baseline",
) -> dict[str, str]:
    """Return a map of repo-relative SVG asset path -> deterministic SVG text."""
    frontier_base_label = (
        f"{base_label} (C1–C32)" if "(C1–C32)" not in base_label else base_label
    )
    return {
        "docs/assets/ergo-agentx-curve-light.svg": render_curve_svg(
            cand_points, "light", base_points, series_label=series_label, base_label=base_label
        ),
        "docs/assets/ergo-agentx-curve-dark.svg": render_curve_svg(
            cand_points, "dark", base_points, series_label=series_label, base_label=base_label
        ),
        "docs/assets/ergo-agentx-frontier-light.svg": render_frontier_svg(
            cand_points, "light", base_points, series_label=series_label, base_label=frontier_base_label
        ),
        "docs/assets/ergo-agentx-frontier-dark.svg": render_frontier_svg(
            cand_points, "dark", base_points, series_label=series_label, base_label=frontier_base_label
        ),
    }


def _resolve_export_dir(repo_root: Path, summary_json: Path, rec_rel: str) -> Path:
    for cand in (
        repo_root / rec_rel,
        repo_root / "benchmarks/results" / rec_rel,
        summary_json.parent / rec_rel,
    ):
        if cand.exists():
            return cand.resolve().parent if cand.is_file() else cand.resolve()
    raise SystemExit(f"Export path not found for {rec_rel!r} under {repo_root}")


def rescore_summary_for_charts(
    summary_json: Path,
    repo_root: Path,
) -> tuple[dict[str, dict], dict[str, dict], str, str]:
    """Re-score candidate and baseline exports from `summary_json` identically to CI."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import score as score_mod  # noqa: E402
    from prices import DEFAULT_PRICES  # noqa: E402

    data = json.loads(summary_json.read_text())
    chips = int(data.get("chips_used") or 16)
    records = {str(k).lower(): v for k, v in (data.get("sanitized_records") or {}).items()}
    cand_pts: dict[str, dict] = {}
    for ck, _ in CONCS:
        if ck not in records:
            raise SystemExit(f"{summary_json}: missing sanitized_records['{ck}']")
        edir = _resolve_export_dir(repo_root, summary_json, records[ck])
        cand_pts[ck] = score_mod.score(edir, chips, dict(DEFAULT_PRICES), ck, strict_finalized=True)

    base_info = data.get("baseline") if isinstance(data.get("baseline"), dict) else None
    if not base_info or not isinstance(base_info.get("sanitized_records"), dict):
        raise SystemExit(f"{summary_json}: missing baseline.sanitized_records for same-instance comparison")
    b_recs = {str(k).lower(): v for k, v in base_info["sanitized_records"].items()}
    base_pts: dict[str, dict] = {}
    for ck, _ in CONCS:
        if ck not in b_recs:
            raise SystemExit(f"{summary_json}: missing baseline.sanitized_records['{ck}']")
        bdir = _resolve_export_dir(repo_root, summary_json, b_recs[ck])
        base_pts[ck] = score_mod.score(bdir, chips, dict(DEFAULT_PRICES), ck, strict_finalized=True)
    b_sha = str(base_info.get("commit_sha") or "").strip()
    base_label = str(base_info.get("series_label") or (f"main @ {b_sha[:7]} baseline" if b_sha else "main baseline"))

    series_label = str(data.get("series_label") or "Covex Trn2 (unofficial, C1–C32)")
    return cand_pts, base_pts, series_label, base_label


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render Ergo README SVGs from re-scored exports.")
    ap.add_argument("summary_json", type=Path)
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--series-label", default=None)
    ap.add_argument("--write", action="store_true", help="write the 4 SVG files under docs/assets/")
    args = ap.parse_args(argv)

    repo_root = args.repo_root.resolve()
    summary_p = args.summary_json if args.summary_json.is_absolute() else (repo_root / args.summary_json)
    if not summary_p.exists():
        summary_p = args.summary_json.resolve()
    cand_pts, base_pts, series_label, base_label = rescore_summary_for_charts(summary_p, repo_root)
    if args.series_label:
        series_label = args.series_label
    svgs = render_all_ergo_readme_svgs(
        cand_pts, base_pts, series_label=series_label, base_label=base_label
    )
    if args.write:
        for rel, content in svgs.items():
            out_p = repo_root / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(content)
            print(f"Wrote {out_p}")
    else:
        print(json.dumps({k: len(v) for k, v in svgs.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

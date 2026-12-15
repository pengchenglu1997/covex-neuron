"""Summarise a step trace (VLLM_NEURON_STEP_TRACE) by step kind.

    python3 -I benchmarks/agentx/step_trace_report.py TRACE.jsonl [--skip-first N] [--json] [--include-idle-gaps]

For each kind (decode, prefill, mixed) and for all steps, prints the step count and the p50 / p90 of
gap_ms (host time between two steps), sched_ms (time inside schedule()), order_waiting_ms (the
waiting-order step inside schedule()), run_ms (schedule end to output back) and update_ms. The record
fields are defined in vllm_neuron/vllm/core/step_trace.py.

gap_ms of a step whose previous step left the engine with no request (prev_empty true) is the time the
engine waited for new work (closed-loop pauses), not host overhead. Those gaps are left out of the gap_ms
statistics by default and counted in "gap_idle_excluded"; --include-idle-gaps keeps them. Their other
fields are always kept. Only the engine-core process is traced, not the workers (see step_trace.py).

Percentiles interpolate linearly between closest ranks (numpy's default), as score.py does. A null
value (gap_ms of the first step) is left out of that field. gap_ms can be negative with async
scheduling (the next schedule() began before the last output was processed); the report then adds the
share of steps with gap_ms <= 0, because a p50 of a mix of overlapped and idle steps hides that.
"""

from __future__ import annotations

import argparse
import json
import sys

FIELDS = ("gap_ms", "sched_ms", "order_waiting_ms", "run_ms", "update_ms")


def percentile(data: list[float], p: float) -> float:
    ordered = sorted(data)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * p / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def load(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # A run killed mid-write leaves a torn last line; anything else is worth a note.
                print(f"skipped line {number}: not json", file=sys.stderr)
    return records


def gap_values(rows: list[dict], include_idle: bool) -> list[float]:
    return [
        r["gap_ms"]
        for r in rows
        if r.get("gap_ms") is not None and (include_idle or not r.get("prev_empty"))
    ]


def summarise(records: list[dict], include_idle_gaps: bool = False) -> dict:
    groups: dict[str, list[dict]] = {"all": records}
    for rec in records:
        groups.setdefault(rec.get("kind", "unknown"), []).append(rec)
    out: dict[str, dict] = {}
    for kind, rows in groups.items():
        entry: dict = {"steps": len(rows)}
        for field in FIELDS:
            if field == "gap_ms":
                values = gap_values(rows, include_idle_gaps)
            else:
                values = [r[field] for r in rows if r.get(field) is not None]
            if values:
                entry[field] = {
                    "n": len(values),
                    "p50": percentile(values, 50),
                    "p90": percentile(values, 90),
                }
        entry["gap_idle_excluded"] = (
            0
            if include_idle_gaps
            else sum(1 for r in rows if r.get("gap_ms") is not None and r.get("prev_empty"))
        )
        gaps = gap_values(rows, include_idle_gaps)
        if gaps:
            entry["gap_le_zero_share"] = sum(1 for g in gaps if g <= 0) / len(gaps)
        out[kind] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("trace")
    parser.add_argument("--skip-first", type=int, default=0, help="drop the first N steps (warmup)")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    parser.add_argument(
        "--include-idle-gaps",
        action="store_true",
        help="keep gap_ms of steps that began after the engine had no request (prev_empty)",
    )
    args = parser.parse_args()
    records = load(args.trace)[args.skip_first :]
    if not records:
        sys.exit("no records")
    summary = summarise(records, args.include_idle_gaps)
    if args.json:
        print(json.dumps(summary, indent=2))
        return
    header = f"{'kind':8} {'steps':>7}  " + "  ".join(f"{f[:-3] + ' p50/p90':>22}" for f in FIELDS)
    print(header)
    for kind in ("all", "decode", "prefill", "mixed", "unknown"):
        entry = summary.get(kind)
        if entry is None:
            continue
        cells = []
        for field in FIELDS:
            stat = entry.get(field)
            cells.append(f"{stat['p50']:>9.3f} / {stat['p90']:<9.3f}" if stat else f"{'-':>22}")
        print(f"{kind:8} {entry['steps']:>7}  " + "  ".join(cells))
        if "gap_le_zero_share" in entry:
            print(f"{'':8} {'':>7}  gap_ms <= 0 in {entry['gap_le_zero_share']:.1%} of steps (overlapped)")
        if entry.get("gap_idle_excluded"):
            print(f"{'':8} {'':>7}  {entry['gap_idle_excluded']} gap_ms left out: engine had no request (prev_empty)")


if __name__ == "__main__":
    main()

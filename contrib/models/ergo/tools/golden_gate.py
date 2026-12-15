#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Accuracy gate: replay golden records (golden_record.py) against a candidate server.

Candidate = a server with FP8 KV, speculative decoding, a scheduler change, ... Golden = the same prompts recorded on
the reference (BF16, official configuration).

Teacher-forced check. For each record the candidate is sent prompt + golden continuation and asked for prompt_logprobs
(vLLM completions extra parameter). The entry at every golden position gives the candidate's top-1 token there, with
the golden prefix as context, so one wrong token cannot hide the ones after it. A position is a flip when the candidate's
top-1 differs from the golden token (an exact tie is not a flip). Positions are tiered by the GOLDEN margin
(top1 - top2 logprob):
  tier A  margin >= --tier-a-margin   must have zero flips (--tier-a-budget)
  tier B  margin >= --tier-b-margin   flips within a budget (--tier-b-max-rate and/or --tier-b-max-flips)
  tier C  below that (near-ties)      reported only
Prompts longer than --stepwise-above tokens are not sent with prompt_logprobs (it computes a vocabulary-wide logprob
row for every prompt token). Instead --stepwise-positions positions are checked one by one: prompt + golden[:j] with
max_tokens=1, which reuses the prefix cache.

Free-running check. The candidate decodes greedily from the prompt alone; the first position that differs from the
golden output is reported with its golden margin and tier. A first divergence in tier A fails.

Errors are not passes: an unreachable server, an HTTP error, a malformed or short response, a record without a margin,
or a run with fewer than --min-tier-a-positions tier-A positions (a gate that checks nothing) ends as status "error".

Exit code: 0 pass, 1 fail (flips over budget), 2 error. --report-only reports flips but never exits 1 (used to
calibrate: run it twice against the BF16 server and read calibration.max_flip_margin of each report).

Calibrating the noise floor (by design, see README): record golden on BF16 run 1. Gate a second BF16 run of the same
configuration against it with --report-only, and a BF16 run at another batch size (--concurrency 4, or the server at
another max_num_seqs). Whatever a correct BF16 engine flips is the noise floor. Set --tier-a-margin above the largest
flipped margin seen there (--suggest-from REPORT [REPORT ...] prints a value with 25% headroom), and set the tier-B
budget from the highest tier-B flip rate seen.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden_common import (FORMAT_VERSION, GoldenError, http_json, is_number, now_utc, parse_kv,  # noqa: E402
                           parse_token_key, read_jsonl, sampled_top_logprobs, single_choice)

TIERS = ("A", "B", "C")


def tier_of(margin, tier_a, tier_b):
    return "A" if margin >= tier_a else "B" if margin >= tier_b else "C"


def load_golden(path):
    rows = read_jsonl(path)
    if not rows or rows[0].get("type") != "meta":
        raise GoldenError(f"{path}: first line is not a meta line")
    meta, recs = rows[0], [r for r in rows[1:] if r.get("type") == "record"]
    if meta.get("format") != FORMAT_VERSION:
        raise GoldenError(f"{path}: format {meta.get('format')!r}, expected {FORMAT_VERSION}")
    if not recs:
        raise GoldenError(f"{path}: no records")
    for r in recs:
        n = len(r.get("output_ids") or [])
        if n == 0 or len(r.get("margins") or []) != n or not r.get("prompt_ids"):
            raise GoldenError(f"{path}: record {r.get('id')!r} has no prompt, no output or no margin per position")
        if not all(is_number(m) for m in r["margins"]):
            raise GoldenError(f"{path}: record {r.get('id')!r} has a non-numeric margin")
    return meta, recs


def _entry_pairs(entry, what):
    """One prompt_logprobs entry {token_id: {logprob, rank, decoded_token}} -> [(token_id, logprob)]."""
    if not isinstance(entry, dict) or not entry:
        raise GoldenError(f"{what}: missing prompt_logprobs entry")
    pairs = []
    for k, v in entry.items():
        lp = v.get("logprob") if isinstance(v, dict) else None
        if not is_number(lp):
            raise GoldenError(f"{what}: entry without a numeric logprob")
        pairs.append((parse_token_key(k), float(lp)))
    return pairs


def judge(pairs, golden_tok):
    """(flip, candidate_top1, golden_logprob_in_candidate). An exact tie with the golden token is not a flip."""
    d = dict(pairs)
    best = max(lp for _, lp in pairs)
    top1 = min(t for t, lp in pairs if lp == best)
    if golden_tok in d and d[golden_tok] == best:
        top1 = golden_tok
    return top1 != golden_tok, top1, d.get(golden_tok)


class Gate:
    def __init__(self, url, model, topk, timeout):
        self.url, self.model, self.topk, self.timeout = url, model, topk, timeout

    def complete(self, body, what):
        return http_json(self.url, "/v1/completions",
                         {"model": self.model, "temperature": 0, "return_token_ids": True,
                          "skip_special_tokens": False, **body}, self.timeout)

    def teacher_forced(self, rec):
        """Per golden position: (position, flip, candidate_top1, golden_logprob_in_candidate)."""
        P, out = rec["prompt_ids"], rec["output_ids"]
        what = rec["id"]
        resp = self.complete({"prompt": P + out, "max_tokens": 1, "prompt_logprobs": self.topk}, what)
        ch = single_choice(resp, what)
        pl, echoed = ch.get("prompt_logprobs"), ch.get("prompt_token_ids")
        if not isinstance(pl, list) or len(pl) != len(P) + len(out):
            raise GoldenError(f"{what}: prompt_logprobs has {len(pl) if isinstance(pl, list) else None} entries, "
                              f"expected {len(P) + len(out)}")
        if echoed != P + out:
            raise GoldenError(f"{what}: server echoed different prompt token ids than were sent")
        res = []
        for j, tok in enumerate(out):
            flip, top1, glp = judge(_entry_pairs(pl[len(P) + j], f"{what} position {j}"), tok)
            res.append((j, flip, top1, glp))
        return res

    def stepwise(self, rec, positions):
        P, out = rec["prompt_ids"], rec["output_ids"]
        res = []
        for j in positions:
            what = f"{rec['id']} position {j}"
            resp = self.complete({"prompt": P + out[:j], "max_tokens": 1, "logprobs": self.topk,
                                  "return_tokens_as_token_ids": True}, what)
            ids, tops = sampled_top_logprobs(single_choice(resp, what), 1, what)
            flip, top1, glp = judge(tops[0], out[j])
            res.append((j, flip, top1, glp))
        return res

    def free_run(self, rec):
        out = rec["output_ids"]
        resp = self.complete({"prompt": rec["prompt_ids"], "max_tokens": len(out)}, rec["id"])
        ch = single_choice(resp, rec["id"])
        ids = ch.get("token_ids")
        if not isinstance(ids, list) or not ids:
            raise GoldenError(f"{rec['id']}: free-running response has no token_ids")
        if len(ids) < len(out) and ch.get("finish_reason") != "stop":
            raise GoldenError(f"{rec['id']}: free-running response has {len(ids)} of {len(out)} tokens "
                              f"and finish_reason {ch.get('finish_reason')!r}: short response")
        n = min(len(ids), len(out))
        for j in range(n):
            if ids[j] != out[j]:
                return j
        if len(ids) < len(out):
            return len(ids)  # the candidate stopped where the golden went on
        return None


def spread(n, k):
    if k >= n:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]


def check_record(gate, rec, a):
    row = {"id": rec["id"], "kind": rec.get("kind"), "prompt_tokens": len(rec["prompt_ids"]),
           "golden_tokens": len(rec["output_ids"]), "flips": [], "checked": 0, "free_run": None, "error": None}
    try:
        long_prompt = a.stepwise_above and len(rec["prompt_ids"]) > a.stepwise_above
        if long_prompt:
            res = gate.stepwise(rec, spread(len(rec["output_ids"]), a.stepwise_positions))
            row["method"] = "stepwise"
        else:
            res = gate.teacher_forced(rec)
            row["method"] = "prompt_logprobs"
        row["checked"] = len(res)
        row["positions"] = [r[0] for r in res]
        deltas = []
        for j, flip, top1, glp in res:
            m = rec["margins"][j]
            if glp is not None:
                deltas.append(abs(glp - rec["top"][j][0][1]) if rec.get("top") else 0.0)
            if flip:
                row["flips"].append({"pos": j, "margin": m, "tier": tier_of(m, a.tier_a_margin, a.tier_b_margin),
                                     "golden": rec["output_ids"][j], "candidate": top1})
        row["tier_positions"] = {t: 0 for t in TIERS}
        for j, *_ in res:
            row["tier_positions"][tier_of(rec["margins"][j], a.tier_a_margin, a.tier_b_margin)] += 1
        row["max_abs_dlogp"] = max(deltas) if deltas else None
        row["mean_abs_dlogp"] = sum(deltas) / len(deltas) if deltas else None
        if not a.no_free_run and not (a.free_run_max_prompt and len(rec["prompt_ids"]) > a.free_run_max_prompt):
            d = gate.free_run(rec)
            if d is None:
                row["free_run"] = {"first_divergence": None}
            else:
                m = rec["margins"][d]
                row["free_run"] = {"first_divergence": d, "margin": m,
                                   "tier": tier_of(m, a.tier_a_margin, a.tier_b_margin)}
    except GoldenError as e:
        row["error"] = str(e)
    return row


def summarize(rows, a):
    tiers = {t: {"positions": 0, "flips": 0, "max_flip_margin": None} for t in TIERS}
    errors, fr = [], {"checked": 0, "diverged": 0, "tier_a_divergences": 0, "tier_counts": {t: 0 for t in TIERS}}
    for r in rows:
        if r["error"]:
            errors.append(f"{r['id']}: {r['error']}")
            continue
        for t in TIERS:
            tiers[t]["positions"] += r["tier_positions"][t]
        for f in r["flips"]:
            t = tiers[f["tier"]]
            t["flips"] += 1
            t["max_flip_margin"] = f["margin"] if t["max_flip_margin"] is None else max(t["max_flip_margin"], f["margin"])
        if r["free_run"] is not None:
            fr["checked"] += 1
            if r["free_run"]["first_divergence"] is not None:
                fr["diverged"] += 1
                fr["tier_counts"][r["free_run"]["tier"]] += 1
    fr["tier_a_divergences"] = fr["tier_counts"]["A"]
    for t in TIERS:
        tiers[t]["flip_rate"] = tiers[t]["flips"] / tiers[t]["positions"] if tiers[t]["positions"] else None
    flip_margins = [t["max_flip_margin"] for t in tiers.values() if t["max_flip_margin"] is not None]
    max_flip = max(flip_margins) if flip_margins else None
    reasons = []
    if tiers["A"]["positions"] < a.min_tier_a_positions:
        errors.append(f"only {tiers['A']['positions']} tier-A positions were checked (need {a.min_tier_a_positions}): "
                      "the gate would check nothing")
    if tiers["A"]["flips"] > a.tier_a_budget:
        reasons.append(f"tier A: {tiers['A']['flips']} flips, budget {a.tier_a_budget}")
    b = tiers["B"]
    if a.tier_b_max_flips is not None and b["flips"] > a.tier_b_max_flips:
        reasons.append(f"tier B: {b['flips']} flips, budget {a.tier_b_max_flips}")
    if b["flip_rate"] is not None and b["flip_rate"] > a.tier_b_max_rate:
        reasons.append(f"tier B: flip rate {b['flip_rate']:.4f}, budget {a.tier_b_max_rate}")
    if fr["tier_a_divergences"] > 0:
        reasons.append(f"free-running: {fr['tier_a_divergences']} first divergence(s) at tier-A margin")
    status = "error" if errors else ("fail" if reasons and not a.report_only else "pass")
    return {"status": status, "reasons": reasons, "errors": errors, "tiers": tiers, "free_run": fr,
            "calibration": {"max_flip_margin": max_flip, "suggested_tier_a_margin": suggest_tier_a(max_flip)},
            "records_checked": sum(1 for r in rows if not r["error"]), "records_total": len(rows)}


def suggest_tier_a(max_flip_margin, headroom=1.25, step=0.05):
    """Smallest multiple of `step` at or above max_flip_margin * headroom; None when nothing flipped."""
    if max_flip_margin is None:
        return None
    return round(math.ceil(max_flip_margin * headroom / step - 1e-9) * step, 4)


def suggest_from(paths):
    vals = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            v = json.load(f)["summary"]["calibration"]["max_flip_margin"]
        if v is not None:
            vals.append(v)
    mx = max(vals) if vals else None
    print(json.dumps({"max_flip_margin_over_reports": mx, "suggested_tier_a_margin": suggest_tier_a(mx)}))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--golden", help="golden JSONL from golden_record.py")
    ap.add_argument("--url", default=os.environ.get("GOLDEN_URL", "http://localhost:8000"))
    ap.add_argument("--model", default="ergo")
    ap.add_argument("--out", help="write the full report (JSON) here")
    ap.add_argument("--label", default="", help="name of the candidate configuration, stored in the report")
    ap.add_argument("--meta", action="append", help="key=value describing the candidate (repeatable)")
    ap.add_argument("--topk", type=int, default=5, help="prompt_logprobs / logprobs per position")
    ap.add_argument("--tier-a-margin", type=float, default=1.5)
    ap.add_argument("--tier-b-margin", type=float, default=0.5)
    ap.add_argument("--tier-a-budget", type=int, default=0, help="allowed tier-A flips")
    ap.add_argument("--tier-b-max-rate", type=float, default=0.02, help="allowed tier-B flips / tier-B positions")
    ap.add_argument("--tier-b-max-flips", type=int, default=None, help="allowed tier-B flips, absolute")
    ap.add_argument("--min-tier-a-positions", type=int, default=1)
    ap.add_argument("--stepwise-above", type=int, default=32768,
                    help="prompts longer than this are checked position by position (0 = never)")
    ap.add_argument("--stepwise-positions", type=int, default=8)
    ap.add_argument("--no-free-run", action="store_true")
    ap.add_argument("--free-run-max-prompt", type=int, default=0, help="skip free-running above this many prompt tokens")
    ap.add_argument("--concurrency", type=int, default=1, help="records in flight (1 keeps golden order for prefix reuse)")
    ap.add_argument("--only", help="comma list of record ids")
    ap.add_argument("--report-only", action="store_true", help="flips never fail the run (noise-floor calibration)")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--suggest-from", nargs="+", metavar="REPORT",
                    help="print a tier-A margin suggested by earlier BF16-vs-BF16 reports and exit")
    return ap


def run(a):
    meta, recs = load_golden(a.golden)
    if a.only:
        keep = set(a.only.split(","))
        recs = [r for r in recs if r["id"] in keep]
        if not recs:
            raise GoldenError("--only matched no record")
    gate = Gate(a.url, a.model, a.topk, a.timeout)
    if a.concurrency > 1:
        with ThreadPoolExecutor(a.concurrency) as ex:
            rows = list(ex.map(lambda r: check_record(gate, r, a), recs))
    else:
        rows = []
        for r in recs:
            rows.append(check_record(gate, r, a))
            x = rows[-1]
            print(f"{x['id']}: " + (f"ERROR {x['error']}" if x["error"] else
                  f"{x['checked']} positions, {len(x['flips'])} flips, free-run divergence "
                  f"{x['free_run']['first_divergence'] if x['free_run'] else 'skipped'}"), flush=True)
    summary = summarize(rows, a)
    report = {"type": "report", "format": FORMAT_VERSION, "date": now_utc(), "label": a.label,
              "candidate": parse_kv(a.meta), "golden": {k: meta.get(k) for k in
                                                        ("model", "server_config", "commit", "date")},
              "settings": {k: getattr(a, k) for k in ("topk", "tier_a_margin", "tier_b_margin", "tier_a_budget",
                                                       "tier_b_max_rate", "tier_b_max_flips", "stepwise_above",
                                                       "stepwise_positions", "concurrency", "report_only")},
              "summary": summary, "records": rows}
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=1)
    return report


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.suggest_from:
        return suggest_from(a.suggest_from)
    if not a.golden:
        ap.error("--golden is required")
    if a.tier_a_margin < a.tier_b_margin:
        ap.error("--tier-a-margin must be at least --tier-b-margin")
    report = run(a)
    s = report["summary"]
    print(json.dumps({k: s[k] for k in ("status", "reasons", "errors", "tiers", "free_run", "calibration")}, indent=1))
    return {"pass": 0, "fail": 1, "error": 2}[s["status"]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GoldenError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

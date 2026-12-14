#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Find the first decoder layer and stage where two Ergo runs of the same prompt differ.

Why a sweep. The model forward is traced and compiled, so it cannot write files, and the
runner returns only the sampled logits. The tool therefore reads the logits of a
truncated model: ``VLLM_NEURON_ERGO_NUM_LAYERS=N`` keeps the first N layers, and
``VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY=1`` also drops the MLP of layer N-1. The final
norm and LM head then read the hidden state at the end of an attention block ("attn") or
of a whole layer ("mlp"). Run the same prompts at several (N, stage) points on two
configurations (for example FP8 and BF16 global-layer KV), then ``compare`` lines the
points up and reports the first one whose logits differ by more than a threshold.

Nothing here changes the default path: both switches are off unless set, and the server
needs only ``--max-logprobs`` large enough for ``--top-k``.

    layer_trace.py collect --url http://localhost:8000 --model ergo-l4 --label fp8 \\
        --layers 4 --stage attn --out runs/fp8
    layer_trace.py compare --a runs/bf16 --b runs/fp8 --threshold 0.02

``collect`` writes ``<out>/L<N>_<stage>.json``. ``compare`` reads two such folders.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import urllib.request

STAGES = ("attn", "mlp")
# Same shape as the served configuration: a window shorter than the chunk, a prompt
# inside one chunk past the window, and one that needs a second prefill chunk.
DEFAULT_LENGTHS = (300, 1200, 3000)


# -- records -------------------------------------------------------------------------------


def make_prompt(length: int, seed: int, lo: int = 1000, hi: int = 30000) -> list[int]:
    """A deterministic token-id prompt (the same on both runs, no tokenizer needed)."""
    r = random.Random(seed)
    return [r.randrange(lo, hi) for _ in range(length)]


def prompt_digest(tokens: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest()[:16]


def make_record(meta: dict, cases: dict) -> dict:
    """``cases``: name -> {"prompt": [ids], "steps": [(token_id, {token_id: value})]}.

    Step 0 is the prompt's last position (prefill); step s >= 1 is the s-th decode step.
    ``value`` is whatever the server reports per token (log-probability or raw logit).
    """
    out = {}
    for name, c in cases.items():
        out[name] = {
            "prompt_tokens": len(c["prompt"]),
            "prompt_sha": prompt_digest(c["prompt"]),
            "steps": [
                {"token": int(tok), "values": {str(k): float(v) for k, v in vals.items()}}
                for tok, vals in c["steps"]
            ],
        }
    return {"version": 1, "meta": dict(meta), "cases": out}


def record_name(layers: int, attn_only: bool) -> str:
    return f"L{layers}_{'attn' if attn_only else 'mlp'}.json"


def save_record(directory: str, record: dict) -> str:
    os.makedirs(directory, exist_ok=True)
    m = record["meta"]
    path = os.path.join(directory, record_name(m["layers"], m["attn_only"]))
    with open(path, "w") as f:
        json.dump(record, f)
    return path


def load_dir(directory: str) -> dict:
    """{(layers, attn_only): record} for every record file in a folder."""
    out = {}
    for fn in sorted(os.listdir(directory)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(directory, fn)) as f:
            rec = json.load(f)
        m = rec["meta"]
        out[(int(m["layers"]), bool(m["attn_only"]))] = rec
    if not out:
        raise SystemExit(f"no trace records in {directory}")
    return out


def point_order(key: tuple) -> int:
    """Pipeline order of a (layers, attn_only) point: the attention block of layer i
    comes before its MLP, which comes before the attention of layer i + 1."""
    layers, attn_only = key
    return 2 * layers - (1 if attn_only else 0)


# -- collecting from a running server -----------------------------------------------------------


def parse_completion(resp: dict) -> list:
    """The steps of one /v1/completions response made with ``logprobs=K`` and
    ``return_tokens_as_token_ids=true``: [(token_id, {token_id: logprob})]."""
    choice = resp["choices"][0]
    lp = choice["logprobs"]

    def tid(s):
        if not s.startswith("token_id:"):
            raise ValueError(f"token {s!r} is not an id: set return_tokens_as_token_ids")
        return int(s.split(":", 1)[1])

    steps = []
    for tok, top in zip(lp["tokens"], lp["top_logprobs"]):
        steps.append((tid(tok), {tid(k): v for k, v in top.items()}))
    return steps


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def collect(url, model, meta, prompts: dict, steps=4, top_k=20, timeout=3600.0) -> dict:
    cases = {}
    for name, prompt in prompts.items():
        resp = _post(
            url.rstrip("/") + "/v1/completions",
            {
                "model": model, "prompt": prompt, "max_tokens": steps, "temperature": 0,
                "logprobs": top_k, "return_tokens_as_token_ids": True,
            },
            timeout,
        )
        cases[name] = {"prompt": prompt, "steps": parse_completion(resp)}
    return make_record(meta, cases)


# -- comparing ----------------------------------------------------------------------------------


def step_metrics(a: dict, b: dict) -> dict:
    """Distance between two steps over the token ids both runs report.

    ``rel`` = ||a - b|| / ||a - mean(a)||: the logit difference in units of the spread of
    the logits themselves, so a constant shift of the reported scale does not hide it.
    """
    ka, kb = a["values"], b["values"]
    shared = sorted(set(ka) & set(kb), key=int)
    if not shared:
        return {"rel": math.inf, "max_abs": math.inf, "overlap": 0.0, "top1_same": False}
    va = [ka[k] for k in shared]
    vb = [kb[k] for k in shared]
    mean = sum(va) / len(va)
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))
    den = math.sqrt(sum((x - mean) ** 2 for x in va))
    if num == 0.0:
        rel = 0.0
    elif den < 1e-12:
        rel = math.inf
    else:
        rel = num / den
    top = lambda d: max(d, key=d.get)  # noqa: E731
    return {
        "rel": rel,
        "max_abs": max(abs(x - y) for x, y in zip(va, vb)),
        "overlap": len(shared) / max(len(ka), len(kb)),
        "top1_same": top(ka) == top(kb),
    }


def compare_case(ca: dict, cb: dict) -> list[dict]:
    """Per-step metrics while the two runs have produced the same tokens so far. The first
    step whose chosen tokens differ is still compared (same context) and is the last."""
    if ca["prompt_sha"] != cb["prompt_sha"]:
        raise ValueError("the two runs used different prompts")
    rows = []
    for s, (sa, sb) in enumerate(zip(ca["steps"], cb["steps"])):
        m = step_metrics(sa, sb)
        m.update(step=s, kind="prefill" if s == 0 else "decode", same_token=sa["token"] == sb["token"])
        rows.append(m)
        if not m["same_token"]:
            break
    return rows


def describe_layer(idx: int, global_every: int, dense_layers: int) -> str:
    kind = "global" if (idx + 1) % global_every == 0 else "sliding"
    mlp = "dense" if idx < dense_layers else "MoE"
    return f"layer {idx} ({kind}, {mlp})"


def compare(a: dict, b: dict, threshold=0.02, global_every=4, dense_layers=1, chunk_tokens=2048) -> dict:
    """Line up the points of two sweeps and find the first one above ``threshold``."""
    keys = sorted(set(a) & set(b), key=point_order)
    if not keys:
        raise SystemExit("the two folders share no (layers, stage) point")
    points = []
    for key in keys:
        ra, rb = a[key], b[key]
        if set(ra["cases"]) != set(rb["cases"]):
            raise SystemExit(f"point {key}: the case names differ")
        rows = []
        for name in sorted(ra["cases"]):
            for m in compare_case(ra["cases"][name], rb["cases"][name]):
                n = ra["cases"][name]["prompt_tokens"]
                m.update(
                    case=name,
                    pos=n - 1 + m["step"],
                    chunk=(n - 1) // chunk_tokens if m["step"] == 0 else None,
                    chunks=-(-n // chunk_tokens),
                )
                rows.append(m)
        worst = max(rows, key=lambda r: r["rel"])
        layers, attn_only = key
        points.append(
            {
                "layers": layers,
                "stage": "attn" if attn_only else "mlp",
                "where": f"{describe_layer(layers - 1, global_every, dense_layers)}, "
                f"{'attention' if attn_only else 'MLP'} output",
                "max_rel": worst["rel"],
                "worst": {k: worst[k] for k in ("case", "step", "kind", "pos", "chunk", "chunks")},
                "max_rel_prefill": max([r["rel"] for r in rows if r["kind"] == "prefill"], default=None),
                "max_rel_decode": max([r["rel"] for r in rows if r["kind"] == "decode"], default=None),
                "top1_all_same": all(r["top1_same"] for r in rows),
                "min_overlap": min(r["overlap"] for r in rows),
                "rows": rows,
            }
        )
    first = next((p for p in points if p["max_rel"] > threshold), None)
    return {"threshold": threshold, "points": points, "first_above": first}


def format_report(result: dict) -> str:
    lines = [f"{'point':<46} {'rel(prefill)':>12} {'rel(decode)':>12} {'top1':>5} {'overlap':>8}"]
    fmt = lambda x: "-" if x is None else f"{x:.3g}"  # noqa: E731
    for p in result["points"]:
        lines.append(
            f"{p['where']:<46} {fmt(p['max_rel_prefill']):>12} {fmt(p['max_rel_decode']):>12} "
            f"{'same' if p['top1_all_same'] else 'DIFF':>5} {p['min_overlap']:>8.2f}"
        )
    f = result["first_above"]
    if f is None:
        lines.append(f"no point above rel {result['threshold']}")
    else:
        w = f["worst"]
        at = f"{w['case']} step {w['step']} ({w['kind']}, position {w['pos']}"
        if w["chunk"] is not None:
            at += f", prefill chunk {w['chunk']} of {w['chunks']}"
        lines.append(
            f"FIRST ABOVE rel {result['threshold']}: {f['where']}: rel {f['max_rel']:.3g} at {at})"
        )
    return "\n".join(lines)


# -- command line -------------------------------------------------------------------------------


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="query a running server and save one point")
    c.add_argument("--url", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--label", required=True, help="free text, e.g. fp8 or bf16")
    c.add_argument("--layers", type=int, required=True, help="VLLM_NEURON_ERGO_NUM_LAYERS of the server")
    c.add_argument("--stage", choices=STAGES, required=True,
                   help="attn: the server has VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY=1; mlp: it does not")
    c.add_argument("--out", required=True, help="folder of this run's records")
    c.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    c.add_argument("--steps", type=int, default=4, help="tokens per prompt: 1 prefill + decode steps")
    c.add_argument("--top-k", type=int, default=20)
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--timeout", type=float, default=3600.0)

    p = sub.add_parser("compare", help="report the first diverging layer and stage of two sweeps")
    p.add_argument("--a", required=True, help="folder of the reference sweep")
    p.add_argument("--b", required=True, help="folder of the sweep under test")
    p.add_argument("--threshold", type=float, default=0.02)
    p.add_argument("--global-every", type=int, default=4)
    p.add_argument("--dense-layers", type=int, default=1)
    p.add_argument("--chunk-tokens", type=int, default=2048)
    p.add_argument("--json", help="also write the full result here")

    args = ap.parse_args(argv)
    if args.cmd == "collect":
        prompts = {f"len{n}": make_prompt(n, args.seed + n) for n in args.lengths}
        meta = {"label": args.label, "layers": args.layers, "attn_only": args.stage == "attn",
                "top_k": args.top_k, "model": args.model}
        rec = collect(args.url, args.model, meta, prompts, args.steps, args.top_k, args.timeout)
        print(save_record(args.out, rec))
        return 0
    result = compare(
        load_dir(args.a), load_dir(args.b), args.threshold, args.global_every,
        args.dense_layers, args.chunk_tokens,
    )
    print(format_report(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(_main())

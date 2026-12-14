#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record golden continuations from a running reference server.

Run it against the reference configuration (BF16 KV, no speculative decoding, the official stack). For a fixed set of
prompts it records the greedy continuation (N tokens) and, at every position, the top-k logprobs and the margin
(top1 logprob - top2 logprob). golden_gate.py later replays these records against a candidate server.

Prompt set (all deterministic, no files needed):
  short        a few one-line questions
  mid          a needle in a filler text of 1-3K tokens
  long         the same at --long-lengths, up to the served maximum ("max" = largest the server accepts)
  multiturn    one conversation with fixed earlier turns; the last three turns are recorded, each reusing the prefix
               of the one before
  prefix_share three questions after one shared long prefix, recorded back to back
--gsm8k PATH (a JSONL file with a "question" field) replaces the synthetic filler by those questions.
--prompts PATH (JSONL, one object per line: id, kind, and one of messages / text / prompt_ids) replaces the whole set.

Needs only the server's HTTP API: /tokenize, /v1/completions (and /v1/models, /version when present).
Output: JSONL. Line 1 is {"type": "meta", ...} (model, server config, commit, date, settings); every other line is
{"type": "record", ...} with prompt_ids, output_ids, top (per position [[token_id, logprob], ...] best first) and
margins.

Example:
  python golden_record.py --url http://localhost:8000 --model ergo --out golden_bf16.jsonl \\
      --commit $(git rev-parse HEAD) --meta kv=bf16 --meta spec=off --new-tokens 128
"""

import argparse
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden_common import (FORMAT_VERSION, GoldenError, http_json, now_utc, parse_kv, read_jsonl,  # noqa: E402
                           sampled_top_logprobs, single_choice, top_two, write_jsonl)

SHORT_PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "What is 17 multiplied by 23? Give only the number.",
    "Water boils at 100 degrees Celsius at sea level. What is that in Fahrenheit? Give only the number.",
    "What is the 10th Fibonacci number if F1 = 1 and F2 = 1? Give only the number.",
    "Spell the word 'trainium' backwards.",
    "Write a Python function is_prime(n) that returns True if n is prime. Only the code.",
    "Explain in three sentences why the sky is blue.",
]

NAMES = ["Ana", "Ben", "Chen", "Dara", "Eli", "Farah", "Gus", "Hana", "Ivo", "Jun"]
THINGS = ["apples", "pencils", "stamps", "marbles", "books", "coins", "cards", "shells"]


class Server:
    def __init__(self, url, model, timeout):
        self.url, self.model, self.timeout = url, model, timeout
        self.max_model_len = None

    def tokenize_chat(self, messages, think=False):
        r = http_json(self.url, "/tokenize", {"model": self.model, "messages": messages, "add_generation_prompt": True,
                                              "chat_template_kwargs": {"enable_thinking": think}}, self.timeout)
        return self._tokens(r)

    def tokenize_text(self, text):
        return self._tokens(http_json(self.url, "/tokenize", {"model": self.model, "prompt": text}, self.timeout))

    def _tokens(self, r):
        toks = r.get("tokens") if isinstance(r, dict) else None
        if not isinstance(toks, list) or not toks:
            raise GoldenError("/tokenize returned no tokens")
        if isinstance(r.get("max_model_len"), int):
            self.max_model_len = r["max_model_len"]
        return toks


def filler_units(rng, n, questions=None):
    """n filler paragraphs: GSM8K-style questions from a file when given, else synthetic arithmetic problems."""
    if questions:
        return [questions[rng.randrange(len(questions))] for _ in range(n)]
    out = []
    for _ in range(n):
        a, b = rng.sample(NAMES, 2)
        t = rng.choice(THINGS)
        x, y, z = rng.randint(3, 90), rng.randint(2, 40), rng.randint(2, 9)
        out.append(f"{a} has {x} {t}. {b} gives {a} {y} more, then {a} shares them equally among {z} friends. "
                   f"How many {t} does each friend get, and how many are left over?")
    return out


def needle_messages(units, key, depth_unit):
    ctx = list(units)
    ctx.insert(depth_unit, f"The secret passkey for the blue vault is {key}. Remember it.")
    q = ("Below is a long list of math word problems. Somewhere in it is a passkey.\n\n" + "\n\n".join(ctx) +
         "\n\nWhat is the secret passkey for the blue vault? Answer with the number only.")
    return [{"role": "user", "content": q}]


def build_long(server, target, seed, questions=None, tol=0.01):
    """A needle prompt of about `target` tokens (within `tol`), by scaling the number of filler paragraphs from the
    server's own token count of a first guess."""
    rng_key = random.Random(f"{target}-{seed}")
    key = str(rng_key.randint(1_000_000, 9_999_999))
    n_units = max(2, target // 45)
    ids = None
    for _ in range(8):
        units = filler_units(random.Random(f"{target}-{seed}-units"), n_units, questions)
        msgs = needle_messages(units, key, len(units) // 2)
        ids = server.tokenize_chat(msgs)
        if abs(len(ids) - target) <= max(8, tol * target):
            break
        n_units = max(2, int(round(n_units * target / len(ids))))
    return msgs, ids


def build_prompt_set(server, args):
    """The default prompt set: a list of {id, kind, group, prompt_ids, spec}."""
    questions = None
    if args.gsm8k:
        questions = [r["question"] for r in read_jsonl(args.gsm8k)]
    specs = []
    for i, q in enumerate(SHORT_PROMPTS):
        specs.append({"id": f"short{i}", "kind": "short", "prompt_ids": server.tokenize_chat(
            [{"role": "user", "content": q}]), "spec": "short question"})
    if server.max_model_len is None:
        raise GoldenError("/tokenize did not report max_model_len")
    cap = server.max_model_len - args.long_new_tokens - 64
    for kind, lengths in (("mid", args.mid_lengths), ("long", args.long_lengths)):
        for item in [s for s in lengths.split(",") if s]:
            n = cap if item == "max" else int(item)
            if n > cap:
                print(f"skip {kind} {item}: above the served maximum ({cap})", flush=True)
                continue
            msgs, ids = build_long(server, n, args.seed, questions)
            specs.append({"id": f"{kind}_{n}", "kind": kind, "prompt_ids": ids,
                          "spec": f"needle at 50% in filler, target {n} tokens"})
            print(f"built {kind}_{n}: {len(ids)} tokens", flush=True)
    # multi-turn: fixed earlier turns, so the text is the same on every run; each later prompt extends the earlier one
    turns = [("My favourite number is 42. Please remember it.", "Noted. Your favourite number is 42."),
             ("Name three prime numbers larger than 40.", "Three primes larger than 40 are 41, 43 and 47."),
             ("Now add my favourite number to the largest of those primes. Show the sum.", None)]
    msgs = []
    for t, (u, a) in enumerate(turns):
        msgs = msgs + [{"role": "user", "content": u}]
        if t >= 1:
            specs.append({"id": f"multiturn_t{t + 1}", "kind": "multiturn", "group": "mt0",
                          "prompt_ids": server.tokenize_chat(msgs), "spec": f"conversation, turn {t + 1}"})
        if a is not None:
            msgs = msgs + [{"role": "assistant", "content": a}]
    # prefix sharing: one shared long prefix, three different questions
    n = min(args.share_tokens, cap)
    units = filler_units(random.Random(f"share-{args.seed}"), max(2, n // 45), questions)
    prefix = "\n\n".join(units)
    for j, q in enumerate(["How many problems above mention Ana?", "Which item is mentioned most often above?",
                           "Summarise the first problem above in one sentence."]):
        ids = server.tokenize_chat([{"role": "user", "content": prefix + "\n\n" + q}])
        specs.append({"id": f"prefix_share_q{j}", "kind": "prefix_share", "group": "ps0", "prompt_ids": ids,
                      "spec": f"shared prefix about {n} tokens, question {j}"})
    return specs


def load_prompt_file(server, path):
    out = []
    for r in read_jsonl(path):
        if "prompt_ids" in r:
            ids = r["prompt_ids"]
        elif "messages" in r:
            ids = server.tokenize_chat(r["messages"], bool(r.get("think", False)))
        elif "text" in r:
            ids = server.tokenize_text(r["text"])
        else:
            raise GoldenError(f"prompt {r.get('id')!r}: needs prompt_ids, messages or text")
        out.append({"id": r["id"], "kind": r.get("kind", "custom"), "group": r.get("group"), "prompt_ids": ids,
                    "spec": "from file"})
    return out


def record_one(server, spec, new_tokens, topk, decode_checks=True):
    body = {"model": server.model, "prompt": spec["prompt_ids"], "max_tokens": new_tokens, "temperature": 0,
            "logprobs": topk, "return_token_ids": True, "return_tokens_as_token_ids": True,
            "skip_special_tokens": False}
    resp = http_json(server.url, "/v1/completions", body, server.timeout)
    ch = single_choice(resp, spec["id"])
    ids, tops = sampled_top_logprobs(ch, None, spec["id"])
    if not ids:
        raise GoldenError(f"{spec['id']}: empty continuation")
    top, margins = [], []
    for j, (tok, row) in enumerate(zip(ids, tops)):
        best, _, margin = top_two(row)
        if best != tok:
            lp = dict(row)
            if lp.get(tok, float("-inf")) < max(lp.values()):
                raise GoldenError(f"{spec['id']}: position {j}: sampled token {tok} is not the argmax {best}; "
                                  "the server is not decoding greedily")
        top.append([[t, round(lp, 6)] for t, lp in sorted(row, key=lambda p: (-p[1], p[0]))])
        margins.append(round(margin, 6))
    return {"type": "record", "id": spec["id"], "kind": spec["kind"], "group": spec.get("group"),
            "spec": spec.get("spec"), "prompt_ids": spec["prompt_ids"], "output_ids": ids,
            "finish_reason": ch.get("finish_reason"), "top": top, "margins": margins}


def git_commit():
    try:
        return subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def server_info(server):
    info = {}
    for path, key in (("/v1/models", "models"), ("/version", "version")):
        try:
            info[key] = http_json(server.url, path, None, 30)
        except GoldenError:
            pass
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=os.environ.get("GOLDEN_URL", "http://localhost:8000"))
    ap.add_argument("--model", default="ergo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--new-tokens", type=int, default=128, help="N: tokens recorded per prompt (short/mid/multiturn)")
    ap.add_argument("--long-new-tokens", type=int, default=64, help="N for long and prefix_share prompts")
    ap.add_argument("--topk", type=int, default=5, help="logprobs per position (at least 2)")
    ap.add_argument("--mid-lengths", default="1000,3000")
    ap.add_argument("--long-lengths", default="8000,32000,128000", help='comma list; "max" = the served maximum')
    ap.add_argument("--share-tokens", type=int, default=6000)
    ap.add_argument("--seed", default="0")
    ap.add_argument("--gsm8k", help="JSONL with a question field, used as filler")
    ap.add_argument("--prompts", help="JSONL prompt file replacing the default set")
    ap.add_argument("--only", help="comma list of prompt ids to record")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--commit", help="commit of the code the server runs (default: git HEAD of this checkout)")
    ap.add_argument("--meta", action="append", help="key=value, the server configuration (repeatable)")
    ap.add_argument("--config-file", help="JSON file with the server configuration")
    a = ap.parse_args(argv)
    if a.topk < 2:
        ap.error("--topk must be at least 2 (a margin needs the top two)")

    server = Server(a.url, a.model, a.timeout)
    specs = load_prompt_file(server, a.prompts) if a.prompts else build_prompt_set(server, a)
    if a.only:
        keep = set(a.only.split(","))
        specs = [s for s in specs if s["id"] in keep]
    if not specs:
        raise SystemExit("no prompts to record")
    config = parse_kv(a.meta)
    if a.config_file:
        with open(a.config_file, encoding="utf-8") as f:
            config = {**json.load(f), **config}
    meta = {"type": "meta", "format": FORMAT_VERSION, "model": a.model, "url_host": a.url.split("//")[-1].split("/")[0],
            "server_config": config, "commit": a.commit or git_commit(), "date": now_utc(),
            "new_tokens": a.new_tokens, "long_new_tokens": a.long_new_tokens, "topk": a.topk,
            "server_info": server_info(server), "n_prompts": len(specs)}
    rows = [meta]
    for s in specs:
        n = a.long_new_tokens if s["kind"] in ("long", "prefix_share") else a.new_tokens
        rec = record_one(server, s, n, a.topk)
        rows.append(rec)
        print(f"recorded {rec['id']}: prompt {len(rec['prompt_ids'])} tokens, {len(rec['output_ids'])} generated, "
              f"min margin {min(rec['margins']):.3f}", flush=True)
    write_jsonl(a.out, rows)
    print(f"wrote {a.out}: {len(rows) - 1} records", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GoldenError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

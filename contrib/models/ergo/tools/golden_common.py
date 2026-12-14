# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of golden_record.py and golden_gate.py: a small stdlib HTTP client for the OpenAI-compatible
server, JSONL reading and writing, and strict parsers for the logprob fields of the vLLM completions API.

Everything here talks to a served model through its HTTP API only. No model code is imported.
"""

import json
import math
import time
import urllib.error
import urllib.request

FORMAT_VERSION = 1


class GoldenError(Exception):
    """A request failed or a response was malformed or incomplete. Never a pass."""


def http_json(base_url, path, body=None, timeout=3600.0, method=None):
    """POST `body` as JSON (or GET when body is None) and return the decoded JSON object."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + path, data=data, method=method or ("GET" if body is None else "POST"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        detail = e.read()[:300].decode("utf-8", "replace")
        raise GoldenError(f"{path}: HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, OSError) as e:
        raise GoldenError(f"{path}: request failed: {e!r}") from e
    try:
        return json.loads(raw)
    except ValueError as e:
        raise GoldenError(f"{path}: response is not JSON: {raw[:200]!r}") from e


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as e:
                raise GoldenError(f"{path}:{n}: not valid JSON") from e
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def parse_kv(items):
    """['a=b', 'c=d'] -> {'a': 'b', 'c': 'd'} for the --meta arguments."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--meta expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and not math.isnan(x)


def single_choice(resp, what):
    """The one choice of a completions response, or GoldenError."""
    ch = resp.get("choices") if isinstance(resp, dict) else None
    if not isinstance(ch, list) or len(ch) != 1 or not isinstance(ch[0], dict):
        raise GoldenError(f"{what}: response has no single choice")
    return ch[0]


def parse_token_key(key):
    """'token_id:123' (return_tokens_as_token_ids) or '123' -> 123."""
    s = str(key)
    if s.startswith("token_id:"):
        s = s[len("token_id:"):]
    try:
        return int(s)
    except ValueError as e:
        raise GoldenError(f"token key {key!r} is not a token id") from e


def top_two(pairs):
    """pairs: iterable of (token_id, logprob). Return (top1_id, top1_lp, margin) where margin = top1 - top2 logprob.
    Needs at least two distinct tokens, otherwise GoldenError (a margin cannot be formed)."""
    pairs = sorted(pairs, key=lambda p: (-p[1], p[0]))
    if len(pairs) < 2:
        raise GoldenError("fewer than two candidate tokens, cannot form a margin")
    return pairs[0][0], pairs[0][1], pairs[0][1] - pairs[1][1]


def sampled_top_logprobs(choice, n_expected, what):
    """From a completions choice made with logprobs=k, return_tokens_as_token_ids=True: a list with one list of
    (token_id, logprob) per generated token, plus the generated ids. Checks every length."""
    lp = choice.get("logprobs")
    ids = choice.get("token_ids")
    if not isinstance(lp, dict) or not isinstance(ids, list):
        raise GoldenError(f"{what}: response lacks logprobs or token_ids")
    tops = lp.get("top_logprobs")
    if not isinstance(tops, list) or len(tops) != len(ids):
        raise GoldenError(f"{what}: top_logprobs has {None if not isinstance(tops, list) else len(tops)} entries "
                          f"for {len(ids)} tokens")
    if n_expected is not None and len(ids) != n_expected:
        raise GoldenError(f"{what}: got {len(ids)} tokens, expected {n_expected}")
    out = []
    for i, d in enumerate(tops):
        if not isinstance(d, dict) or not d:
            raise GoldenError(f"{what}: position {i} has no top_logprobs")
        row = []
        for k, v in d.items():
            if not is_number(v):
                raise GoldenError(f"{what}: position {i} has a non-numeric logprob")
            row.append((parse_token_key(k), float(v)))
        out.append(row)
    return ids, out

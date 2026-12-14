# SPDX-License-Identifier: Apache-2.0
"""golden_record.py and golden_gate.py against an in-process stub of the vLLM OpenAI server.

The stub is a tiny deterministic language model behind the same HTTP surface (/tokenize, /v1/completions with
logprobs, prompt_logprobs, return_token_ids). A "candidate" is the same stub with a few positions perturbed
(top-1 and top-2 swapped), so each test knows exactly which flips the gate must see.
"""

import copy
import json
import math
import os
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools")
sys.path.insert(0, TOOLS)
import golden_common  # noqa: E402
import golden_gate  # noqa: E402
import golden_record  # noqa: E402

VOCAB = 50
MAX_LEN = 100000


class StubModel:
    def __init__(self, swaps=()):
        self.swaps = set(swaps)  # {key_of(context)} where top-1 and top-2 trade places
        self.mode = "ok"  # failure injection, see Handler

    def logprobs(self, ctx):
        rng = random.Random(hash(tuple(ctx[-4:])))
        lg = [rng.gauss(0, 1.5) for _ in range(VOCAB)]
        order = sorted(range(VOCAB), key=lambda t: -lg[t])
        lg[order[0]] += rng.choice([0.0, 0.0, 1.0, 2.5])  # a mix of near-ties and confident positions
        if key_of(ctx) in self.swaps:
            lg[order[0]], lg[order[1]] = lg[order[1]], lg[order[0]]
        z = math.log(sum(math.exp(x) for x in lg))
        return [x - z for x in lg]

    def argmax(self, lp):
        return max(range(VOCAB), key=lambda t: (lp[t], -t))

    def top(self, lp, k):
        return sorted(range(VOCAB), key=lambda t: (-lp[t], t))[:k]


def tokenize_text(s):
    return [ord(c) % VOCAB for c in s]


def key_of(ctx):
    return (len(ctx), hash(tuple(ctx)))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200, raw=None):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"data": [{"id": "stub"}]} if self.path == "/v1/models" else {"version": "stub"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        m = self.server.model
        if self.path == "/tokenize":
            if "messages" in body:
                text = "".join(f"{x['role']}:{x['content']}\n" for x in body["messages"]) + "assistant:"
            else:
                text = body["prompt"]
            toks = tokenize_text(text)
            return self._send({"count": len(toks), "max_model_len": MAX_LEN, "tokens": toks})
        assert self.path == "/v1/completions"
        if m.mode == "http500":
            return self._send({"error": "boom"}, 500)
        if m.mode == "not_json":
            return self._send(None, raw=b"<html>oops</html>")
        ids = list(body["prompt"])
        choice = {"index": 0, "finish_reason": "length", "text": "", "prompt_token_ids": ids}
        if body.get("prompt_logprobs"):
            k = body["prompt_logprobs"]
            pl = [None]
            for i in range(1, len(ids)):
                lp = m.logprobs(ids[:i])
                ent = {}
                for r, t in enumerate(m.top(lp, k), 1):
                    ent[str(t)] = {"logprob": lp[t], "rank": r, "decoded_token": str(t)}
                if str(ids[i]) not in ent:
                    ent[str(ids[i])] = {"logprob": lp[ids[i]], "rank": 99, "decoded_token": str(ids[i])}
                pl.append(ent)
            if m.mode == "short_prompt_logprobs":
                pl = pl[:-3]
            if m.mode == "empty_entry":
                pl[-2] = {}
            if m.mode == "bad_echo":
                choice["prompt_token_ids"] = ids[:-1] + [(ids[-1] + 1) % VOCAB]
            if m.mode != "no_prompt_logprobs":
                choice["prompt_logprobs"] = pl
        out, tops = [], []
        ctx = list(ids)
        for _ in range(body["max_tokens"]):
            lp = m.logprobs(ctx)
            t = m.argmax(lp)
            out.append(t)
            tops.append({f"token_id:{x}": lp[x] for x in m.top(lp, body.get("logprobs") or 1)})
            ctx.append(t)
        if m.mode == "short_output":
            out, tops = out[: len(out) // 2], tops[: len(out) // 2]
        choice["token_ids"] = out if m.mode != "no_token_ids" else None
        if body.get("logprobs"):
            choice["logprobs"] = {"tokens": [f"token_id:{t}" for t in out], "top_logprobs": tops,
                                  "token_logprobs": [list(d.values())[0] for d in tops]}
        self._send({"id": "x", "choices": [choice]})


class Stub:
    def __init__(self, model):
        self.model = model
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.srv.model = model
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def serve():
    started = []

    def make(swaps=()):
        s = Stub(StubModel(swaps))
        started.append(s)
        return s

    yield make
    for s in started:
        s.close()


RECORD_ARGS = ["--new-tokens", "24", "--long-new-tokens", "24", "--mid-lengths", "300", "--long-lengths", "700",
               "--share-tokens", "400", "--commit", "abc123", "--meta", "kv=bf16"]


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    s = Stub(StubModel())
    path = str(tmp_path_factory.mktemp("g") / "golden.jsonl")
    assert golden_record.main(["--url", s.url, "--out", path, *RECORD_ARGS]) == 0
    s.close()
    return path


def gate(url, golden_path, tmp_path, *extra):
    out = str(tmp_path / "report.json")
    code = golden_gate.main(["--golden", golden_path, "--url", url, "--out", out, *extra])
    with open(out, encoding="utf-8") as f:
        return code, json.load(f)


def positions_by_tier(golden_path, want, kind=None):
    """(record, position) pairs whose golden margin falls in tier `want` (default thresholds)."""
    _, recs = golden_gate.load_golden(golden_path)
    found = []
    for r in recs:
        if kind and r["kind"] != kind:
            continue
        for j, m in enumerate(r["margins"]):
            if golden_gate.tier_of(m, 1.5, 0.5) == want:
                found.append((r, j))
    return found


def swap_key(rec, j):
    ctx = rec["prompt_ids"] + rec["output_ids"][:j]
    return key_of(ctx)


# ---------- golden_record ----------

def test_record_format(golden):
    meta, recs = golden_gate.load_golden(golden)
    assert meta["commit"] == "abc123" and meta["server_config"] == {"kv": "bf16"} and meta["model"] == "ergo"
    assert meta["date"].endswith("Z") and meta["topk"] == 5
    kinds = {r["kind"] for r in recs}
    assert kinds == {"short", "mid", "long", "multiturn", "prefix_share"}
    for r in recs:
        assert len(r["output_ids"]) == len(r["top"]) == len(r["margins"])
        for j, row in enumerate(r["top"]):
            assert row[0][0] == r["output_ids"][j]  # greedy: the recorded token is the best one
            assert r["margins"][j] == pytest.approx(row[0][1] - row[1][1], abs=1e-5)
    # prefix reuse: the three multi-turn / shared-prefix prompts really start the same way
    ps = [r["prompt_ids"] for r in recs if r["kind"] == "prefix_share"]
    assert len(ps) == 3 and ps[0][:300] == ps[1][:300] == ps[2][:300]
    mt = [r["prompt_ids"] for r in recs if r["kind"] == "multiturn"]
    assert len(mt) == 2 and mt[1][:30] == mt[0][:30]
    long_rec = next(r for r in recs if r["kind"] == "long")
    assert abs(len(long_rec["prompt_ids"]) - 700) <= 8


def test_record_rejects_non_greedy_server(serve, tmp_path, monkeypatch):
    s = serve()
    real = golden_record.sampled_top_logprobs

    def tampered(choice, n, what):
        ids, tops = real(choice, n, what)
        ids = [(ids[0] + 1) % VOCAB] + ids[1:]  # sampled token is not the argmax
        return ids, tops

    monkeypatch.setattr(golden_record, "sampled_top_logprobs", tampered)
    with pytest.raises(golden_common.GoldenError, match="not decoding greedily"):
        golden_record.main(["--url", s.url, "--out", str(tmp_path / "g.jsonl"), "--only", "short0", *RECORD_ARGS])


def test_record_server_error_is_exit_2(serve, tmp_path):
    s = serve()
    s.model.mode = "http500"
    p = tmp_path / "prompts.jsonl"
    p.write_text(json.dumps({"id": "p", "text": "hello there"}) + "\n")
    with pytest.raises(golden_common.GoldenError, match="HTTP 500"):
        golden_record.main(["--url", s.url, "--out", str(tmp_path / "g.jsonl"), "--prompts", str(p)])


# ---------- golden_gate: pass and fail ----------

def test_identical_candidate_passes(serve, golden, tmp_path):
    s = serve()
    code, rep = gate(s.url, golden, tmp_path)
    assert code == 0, rep["summary"]
    sm = rep["summary"]
    assert sm["status"] == "pass" and sm["tiers"]["A"]["positions"] > 0
    assert all(sm["tiers"][t]["flips"] == 0 for t in "ABC")
    assert sm["free_run"]["checked"] == sm["records_total"] and sm["free_run"]["diverged"] == 0
    assert sm["records_checked"] == sm["records_total"] > 10
    assert all(r["method"] == "prompt_logprobs" for r in rep["records"])


def test_tier_a_flip_fails(serve, golden, tmp_path):
    rec, j = positions_by_tier(golden, "A", kind="short")[0]
    s = serve(swaps=[swap_key(rec, j)])
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run")  # teacher-forced alone must catch it
    assert code == 1
    sm = rep["summary"]
    assert sm["status"] == "fail" and sm["tiers"]["A"]["flips"] == 1
    assert any("tier A" in r for r in sm["reasons"])
    row = next(r for r in rep["records"] if r["id"] == rec["id"])
    assert row["flips"][0]["pos"] == j and row["flips"][0]["tier"] == "A"


def test_tier_a_flip_fails_in_free_run_report(serve, golden, tmp_path):
    rec, j = positions_by_tier(golden, "A", kind="short")[0]
    s = serve(swaps=[swap_key(rec, j)])
    code, rep = gate(s.url, golden, tmp_path)
    row = next(r for r in rep["records"] if r["id"] == rec["id"])
    assert row["free_run"]["first_divergence"] == j and row["free_run"]["tier"] == "A"
    assert rep["summary"]["free_run"]["tier_a_divergences"] == 1 and code == 1


def test_tier_a_budget_argument(serve, golden, tmp_path):
    rec, j = positions_by_tier(golden, "A", kind="short")[0]
    s = serve(swaps=[swap_key(rec, j)])
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run", "--tier-a-budget", "1")
    assert code == 0 and rep["summary"]["tiers"]["A"]["flips"] == 1


def test_tier_c_flips_pass_and_are_reported(serve, golden, tmp_path):
    cs = [(r, j) for r, j in positions_by_tier(golden, "C", kind="short")]
    assert len(cs) >= 3
    s = serve(swaps=[swap_key(r, j) for r, j in cs[:3]])
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run")
    sm = rep["summary"]
    assert code == 0 and sm["status"] == "pass"
    assert sm["tiers"]["C"]["flips"] == 3 and sm["tiers"]["A"]["flips"] == 0 and sm["tiers"]["B"]["flips"] == 0
    # free-running divergence at a near-tie is reported, not a failure
    code, rep = gate(s.url, golden, tmp_path)
    assert code == 0 and rep["summary"]["free_run"]["diverged"] >= 1
    assert rep["summary"]["free_run"]["tier_a_divergences"] == 0


def test_tier_b_budget(serve, golden, tmp_path):
    bs = positions_by_tier(golden, "B", kind="short")
    assert len(bs) >= 2
    s = serve(swaps=[swap_key(r, j) for r, j in bs[:2]])
    base = ["--no-free-run", "--tier-b-max-rate", "1.0"]
    assert gate(s.url, golden, tmp_path, *base, "--tier-b-max-flips", "2")[0] == 0
    code, rep = gate(s.url, golden, tmp_path, *base, "--tier-b-max-flips", "1")
    assert code == 1 and any("tier B" in r for r in rep["summary"]["reasons"])
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run", "--tier-b-max-rate", "0.0001")
    assert code == 1


def test_thresholds_are_arguments(serve, golden, tmp_path):
    # a flip at margin ~1.6 is tier A by default and tier B once --tier-a-margin is raised above it
    rec, j = next((r, j) for r, j in positions_by_tier(golden, "A", kind="short") if r["margins"][j] < 3.5)
    s = serve(swaps=[swap_key(rec, j)])
    assert gate(s.url, golden, tmp_path, "--no-free-run")[0] == 1
    hi = str(rec["margins"][j] + 0.5)
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run", "--tier-a-margin", hi, "--tier-b-max-rate", "1",
                     "--min-tier-a-positions", "0")
    assert code == 0 and rep["summary"]["tiers"]["B"]["flips"] == 1


def test_report_only_never_fails_on_flips(serve, golden, tmp_path):
    rec, j = positions_by_tier(golden, "A", kind="short")[0]
    s = serve(swaps=[swap_key(rec, j)])
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run", "--report-only")
    assert code == 0
    cal = rep["summary"]["calibration"]
    assert cal["max_flip_margin"] == pytest.approx(rec["margins"][j])
    assert cal["suggested_tier_a_margin"] >= cal["max_flip_margin"] * 1.25


def test_concurrency_matches_sequential(serve, golden, tmp_path):
    s = serve()
    code, rep = gate(s.url, golden, tmp_path, "--concurrency", "4")
    assert code == 0 and rep["summary"]["records_checked"] == rep["summary"]["records_total"]


def test_stepwise_mode_for_long_prompts(serve, golden, tmp_path):
    s = serve()
    code, rep = gate(s.url, golden, tmp_path, "--stepwise-above", "600", "--stepwise-positions", "5", "--no-free-run")
    assert code == 0
    modes = {r["id"]: r["method"] for r in rep["records"]}
    assert modes["long_700"] == "stepwise" and modes["short0"] == "prompt_logprobs"
    long_row = next(r for r in rep["records"] if r["id"] == "long_700")
    assert long_row["checked"] == 5
    # a flip at a checked position is caught there; the stub swaps the top two at that exact context
    _, recs = golden_gate.load_golden(golden)
    lr = next(r for r in recs if r["id"] == "long_700")
    j = long_row["positions"][2]
    s2 = serve(swaps=[swap_key(lr, j)])
    code, rep = gate(s2.url, golden, tmp_path, "--stepwise-above", "600", "--stepwise-positions", "5", "--no-free-run",
                     "--tier-a-margin", "0", "--tier-b-margin", "0")
    assert code == 1
    row = next(r for r in rep["records"] if r["id"] == "long_700")
    assert [f["pos"] for f in row["flips"]] == [j]


# ---------- golden_gate: errors are not passes ----------

@pytest.mark.parametrize("mode", ["short_prompt_logprobs", "no_prompt_logprobs", "empty_entry", "bad_echo",
                                  "http500", "not_json"])
def test_malformed_teacher_forced_response_is_error(serve, golden, tmp_path, mode):
    s = serve()
    s.model.mode = mode
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run", "--only", "short0,short1")
    assert code == 2 and rep["summary"]["status"] == "error"
    assert rep["summary"]["errors"]


@pytest.mark.parametrize("mode", ["short_output", "no_token_ids"])
def test_short_or_malformed_free_run_is_error(serve, golden, tmp_path, mode):
    s = serve()
    s.model.mode = mode
    code, rep = gate(s.url, golden, tmp_path, "--only", "short0,short1")
    assert code == 2 and rep["summary"]["status"] == "error"
    assert all(r["error"] for r in rep["records"])


def test_unreachable_server_is_error(golden, tmp_path):
    code, rep = gate("http://127.0.0.1:9", golden, tmp_path, "--only", "short0", "--timeout", "2")
    assert code == 2 and rep["summary"]["status"] == "error"


def test_gate_with_no_tier_a_positions_is_error(serve, golden, tmp_path):
    s = serve()
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run", "--tier-a-margin", "1000")
    assert code == 2 and any("tier-A positions" in e for e in rep["summary"]["errors"])


def test_one_bad_record_does_not_hide_a_flip_elsewhere(serve, golden, tmp_path):
    rec, j = positions_by_tier(golden, "A", kind="short")[0]
    s = serve(swaps=[swap_key(rec, j)])
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run", "--only", f"{rec['id']},short1")
    assert code == 1  # sanity: a flip alone is a fail, not an error
    s.model.mode = "empty_entry"
    code, rep = gate(s.url, golden, tmp_path, "--no-free-run", "--only", f"{rec['id']},short1")
    assert code == 2 and rep["summary"]["records_checked"] == 0


# ---------- golden files and helpers ----------

def test_load_golden_rejects_record_without_margins(golden, tmp_path):
    rows = golden_common.read_jsonl(golden)
    bad = copy.deepcopy(rows)
    bad[1]["margins"] = bad[1]["margins"][:-1]
    p = str(tmp_path / "bad.jsonl")
    golden_common.write_jsonl(p, bad)
    with pytest.raises(golden_common.GoldenError, match="no margin"):
        golden_gate.load_golden(p)
    bad = copy.deepcopy(rows)
    bad[0]["format"] = 99
    golden_common.write_jsonl(p, bad)
    with pytest.raises(golden_common.GoldenError, match="format"):
        golden_gate.load_golden(p)


def test_judge_exact_tie_is_not_a_flip():
    assert golden_gate.judge([(3, -1.0), (7, -1.0), (9, -2.0)], 7) == (False, 7, -1.0)
    assert golden_gate.judge([(3, -1.0), (7, -1.0), (9, -2.0)], 9)[0] is True
    assert golden_gate.judge([(3, -1.0), (7, -1.5)], 7)[:2] == (True, 3)
    assert golden_gate.judge([(3, -1.0)], 8) == (True, 3, None)  # golden token missing: a flip


def test_top_two_needs_two_tokens():
    assert golden_common.top_two([(1, -0.5), (2, -2.0), (3, -1.0)]) == (1, -0.5, 0.5)
    with pytest.raises(golden_common.GoldenError):
        golden_common.top_two([(1, -0.5)])


def test_suggest_tier_a():
    assert golden_gate.suggest_tier_a(None) is None
    assert golden_gate.suggest_tier_a(1.0) == 1.25
    assert golden_gate.suggest_tier_a(1.01) == 1.3


def test_suggest_from_reports(serve, golden, tmp_path, capsys):
    rec, j = positions_by_tier(golden, "A", kind="short")[0]
    s = serve(swaps=[swap_key(rec, j)])
    out = str(tmp_path / "r.json")
    golden_gate.main(["--golden", golden, "--url", s.url, "--no-free-run", "--report-only", "--out", out])
    capsys.readouterr()
    assert golden_gate.main(["--suggest-from", out]) == 0
    got = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert got["suggested_tier_a_margin"] == golden_gate.suggest_tier_a(rec["margins"][j])

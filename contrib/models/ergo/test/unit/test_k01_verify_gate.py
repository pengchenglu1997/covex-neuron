# SPDX-License-Identifier: Apache-2.0
"""Local test of tools/k01_verify_gate.py against a fake OpenAI-style server (no device, no model).

The fake generates tokens from a hash of the prompt and the position, with a per-token delay that depends on the
"variant". It shows that the gate passes identical tokens and a faster block run, and fails with the right exit code on a
flipped token with a large margin, on a slower block run at long context, and on a malformed response; and that a flip at
a near-tie of the rows run is allowed. It says nothing about the real server.
"""

import copy
import hashlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import k01_verify_gate as gate  # noqa: E402


def _tok(prompt, pos):
    h = hashlib.sha256((str(len(prompt)) + str(prompt[:8]) + str(pos)).encode()).digest()
    return 1000 + int.from_bytes(h[:2], "big") % 20000


def _serve(delay_per_token, flip_at=None, malformed=False):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            p, n = body["prompt"], body["max_tokens"]
            time.sleep(0.002 + delay_per_token(len(p)) * n)
            ids = [_tok(p, j) for j in range(n)]
            if flip_at is not None and n > flip_at:
                ids[flip_at] += 1
            margins = [0.5 + (j % 7) for j in range(n)]
            ch = {"token_ids": ids, "logprobs": {"top_logprobs": [
                {f"token_id:{i}": -0.1, f"token_id:{i + 1}": -0.1 - m} for i, m in zip(ids, margins)]}}
            if malformed:
                del ch["token_ids"]
            data = json.dumps({"choices": [ch]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture
def servers():
    made = []

    def make(*a, **k):
        srv, url = _serve(*a, **k)
        made.append(srv)
        return url

    yield make
    for s in made:
        s.shutdown()


def _record(url, tmp_path, name, new_tokens=12):
    out = tmp_path / name
    assert gate.main(["record", "--url", url, "--out", str(out), "--lengths", "64", "512", "--concurrency", "1", "2",
                      "--new-tokens", str(new_tokens), "--repeats", "2"]) == 0
    return str(out)


def test_identical_tokens_and_faster_block_pass(servers, tmp_path, capsys):
    rows = _record(servers(lambda L: 0.004), tmp_path, "rows.json")
    block = _record(servers(lambda L: 0.002), tmp_path, "block.json")
    assert gate.main(["compare", rows, block]) == 0
    assert "RESULT pass" in capsys.readouterr().out


def test_flip_with_a_large_margin_fails(servers, tmp_path, capsys):
    rows = _record(servers(lambda L: 0.003), tmp_path, "rows.json")
    block = _record(servers(lambda L: 0.002, flip_at=5), tmp_path, "block.json")
    assert gate.main(["compare", rows, block]) == 1  # the rows margin at position 5 is 5.5, no near-tie
    assert "FLIP" in capsys.readouterr().out


def test_flip_at_a_near_tie_of_the_rows_run_is_allowed(servers, tmp_path, capsys):
    rows_path = _record(servers(lambda L: 0.003), tmp_path, "rows.json")
    block = _record(servers(lambda L: 0.002, flip_at=5), tmp_path, "block.json")
    d = json.load(open(rows_path))
    tied = copy.deepcopy(d)
    for c in tied["cells"]:
        c["margins"] = [[0.01] * len(m) for m in c["margins"]]
    tie_path = tmp_path / "rows_tie.json"
    tie_path.write_text(json.dumps(tied))
    assert gate.main(["compare", str(tie_path), block]) == 0
    assert "near-tie" in capsys.readouterr().out


def test_slower_block_at_long_context_fails_the_time_gate(servers, tmp_path, capsys):
    rows = _record(servers(lambda L: 0.002), tmp_path, "rows.json")
    block = _record(servers(lambda L: 0.004 if L >= 512 else 0.002), tmp_path, "block.json")
    assert gate.main(["compare", rows, block]) == 3
    assert "time gate fail" in capsys.readouterr().out


def test_malformed_response_and_mismatched_records_are_errors(servers, tmp_path):
    bad = servers(lambda L: 0.001, malformed=True)
    assert gate.main(["record", "--url", bad, "--out", str(tmp_path / "x.json"), "--lengths", "64",
                      "--concurrency", "1", "--new-tokens", "6", "--repeats", "1"]) == 2
    a = _record(servers(lambda L: 0.002), tmp_path, "a.json")
    b = _record(servers(lambda L: 0.002), tmp_path, "b.json", new_tokens=8)
    assert gate.main(["compare", a, b]) == 2
    assert gate.main(["compare", a, str(tmp_path / "missing.json")]) == 2


def test_prompts_are_fixed():
    assert gate.make_prompt(100, 0) == gate.make_prompt(100, 0)
    assert gate.make_prompt(100, 0) != gate.make_prompt(100, 1)

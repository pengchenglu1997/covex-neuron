# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end test of ``VLLM_NEURON_PREFILL_PASS_TOKENS`` through the real vLLM engine.

A nearly cached request runs between the chunks of a long prompt, so the model runner holds two prompts that have
begun and not ended. The tiny random-weight Ergo runs on the switches of the served configuration (split FP8 pool, host
KV offload, the host-time switches), once with the option and once without. Checked:

* the passing request's chunk really came before the long prompt's last chunk, and did not in the control run;
* the tokens of every prompt are equal in the two runs, with a prefix from HBM and with one from the host tier.

Opt in with ERGO_E2E_PREFILL_PASS=1 (slow marker; minutes per engine start on CPU).
"""

import os

import pytest

pk = pytest.importorskip("test_tiny_e2e_prefill_pack", reason="needs the tiny end-to-end helper")
e2e = pk.e2e

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("ERGO_E2E_PREFILL_PASS") != "1",
        reason="Set ERGO_E2E_PREFILL_PASS=1 to run the engine comparison.",
    ),
]

LONG, SHORT, TAIL_A, TAIL_B = 900, 30, 40, 50
ASYNC_ARMS = [a == "1" for a in os.environ.get("ERGO_E2E_PREFILL_PASS_ASYNC", "0,1").split(",") if a]


def _prompts():
    p = e2e._prompt
    w = p(300, 12)
    return [
        ("warm", [("W", w)]),
        ("hbm", [("S", p(SHORT, 21)), ("L", p(LONG, 22)), ("H", w[:256] + p(TAIL_A, 23))]),
        ("evict", [(f"F{i}", p(300, 100 + i)) for i in range(16)]),
        ("host", [("S2", p(SHORT + 1, 31)), ("L2", p(LONG, 32)), ("H2", w[:256] + p(TAIL_B, 33))]),
    ]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return e2e.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ergo_prefill_pass")), same_experts=True)


def _flow(ckpt, tag, pass_tokens, async_sched):
    """The engine of the packing test with packing off and prompts that arrive together."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pk, "_prompts", _prompts)
        m.setattr(pk, "PACK", 1)  # one request per chunk
        m.setattr(pk, "MAX_MODEL_LEN", 1024)
        m.setattr(pk, "GLOBAL_BLOCKS", 64)
        m.setattr(pk, "SLIDING_BLOCKS", 120)
        switches = dict(pk.SWITCHES)
        switches.pop("VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT")
        switches["VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS"] = "120"
        switches["VLLM_NEURON_WAITING_ORDER"] = "fcfs"  # the long prompt starts first
        switches["VLLM_NEURON_PREFILL_PASS_TOKENS"] = str(pass_tokens)
        m.setattr(pk, "SWITCHES", switches)
        return pk._flow(ckpt, tag, pack=True, async_sched=async_sched)


@pytest.fixture(scope="module", params=ASYNC_ARMS, ids=lambda a: "async" if a else "sync")
def runs(request, ckpt):
    name = "async" if request.param else "sync"
    return (
        _flow(ckpt, f"pass_off_{name}", 0, request.param),
        _flow(ckpt, f"pass_on_{name}", pk.CHUNK, request.param),
    )


def _prefill_tokens(run):
    return [s["tokens"] for s in run["_steps"] if s["kind"] == "prefill"]


def _passed(run, tail):
    """Whether the chunk of ``tail`` tokens came before the last chunk of the long prompt of its round."""
    toks = _prefill_tokens(run)
    last = LONG % pk.CHUNK
    ends = [i for i, t in enumerate(toks) if t == last]
    assert len(ends) == 2, toks
    return toks.index(tail) < ends[0 if tail == TAIL_A else 1]


def test_the_cached_request_passed(runs):
    off, on = runs
    print("prefill chunks, off:", _prefill_tokens(off))
    print("prefill chunks, on: ", _prefill_tokens(on))
    for run in runs:
        assert run["H"]["cached"] == 256 and run["H2"]["cached"] == 256
    assert not _passed(off, TAIL_A) and not _passed(off, TAIL_B)
    assert _passed(on, TAIL_A) and _passed(on, TAIL_B)


def test_tokens_are_the_same(runs):
    off, on = runs
    names = [n for n in off if not n.startswith("_")]
    wrong = {n: (off[n]["tokens"], on[n]["tokens"]) for n in names if off[n]["tokens"] != on[n]["tokens"]}
    detail = {n: pk._compare(off[n], on[n]) for n in wrong}
    assert not wrong, f"{wrong}\n{detail}"

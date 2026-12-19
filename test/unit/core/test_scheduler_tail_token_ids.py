# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the output tail in the cached-request data (``VLLM_NEURON_TAIL_TOKEN_IDS``).

The runner reads ``all_token_ids[req_id][-num_output_tokens:]`` of a request that it does not
hold. The tail must give it the same list as the full copy, for every such request of a run
with decode and prefill steps interleaved, and must stay a snapshot. Everything else in the
scheduler outputs must be equal with the switch on or off.

Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import pytest

pytest.importorskip("vllm")

from vllm.v1.outputs import ModelRunnerOutput

from test_scheduler_prefill_decode_interleave import (  # same folder (rootdir import)
    run_async_until_idle,
    run_until_idle,
)
from test_scheduler_ttft_guard import (  # same folder (rootdir import)
    make_request,
    make_scheduler,
    model_dir,  # noqa: F401  (fixture)
    tokens,
)

WORKLOAD = [(40, 12), (700, 5), (1500, 9), (90, 20), (300, 6), (1200, 4)]


def run(model_dir, monkeypatch, value, async_mode):
    """Run the workload; return the cached-request data of every step, copied at schedule time."""
    monkeypatch.setenv("VLLM_NEURON_TAIL_TOKEN_IDS", value)
    s = make_scheduler(
        model_dir, async_scheduling=async_mode, prefill_chunks_per_decode_step=1
    )
    # The V1 runner's scheduler. Another test can leave the runner decision cached as V2,
    # which sends no token lists at all.
    s.use_v2_model_runner = False
    steps = []
    real = s.schedule

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        c = out.scheduled_cached_reqs
        steps.append(
            {
                "req_ids": list(c.req_ids),
                "resumed": set(c.resumed_req_ids),
                "new_token_ids": [list(x) for x in c.new_token_ids],
                "new_block_ids": [
                    None if b is None else [list(x) for x in b] for b in c.new_block_ids
                ],
                "num_computed": list(c.num_computed_tokens),
                "num_output": list(c.num_output_tokens),
                "all_token_ids": {k: list(v) for k, v in c.all_token_ids.items()},
                "scheduled": dict(out.num_scheduled_tokens),
                "new": [r.req_id for r in out.scheduled_new_reqs],
            }
        )
        return out

    s.schedule = spy
    for i, (n, out) in enumerate(WORKLOAD):
        s.add_request(make_request(f"r{i}", tokens(i + 1, n), out))
    (run_async_until_idle if async_mode else run_until_idle)(s)
    return steps


@pytest.mark.parametrize("async_mode", [False, True])
def test_the_runner_reads_the_same_tail_and_nothing_else_changes(
    model_dir, monkeypatch, async_mode
):
    stock = run(model_dir, monkeypatch, "0", async_mode)
    tail = run(model_dir, monkeypatch, "1", async_mode)
    assert len(stock) == len(tail) > 30
    shorter = 0
    for a, b in zip(stock, tail, strict=True):
        for key in a:
            if key != "all_token_ids":
                assert a[key] == b[key], key
        assert a["all_token_ids"].keys() == b["all_token_ids"].keys()
        for req_id, full in a["all_token_ids"].items():
            idx = a["req_ids"].index(req_id)
            n = a["num_output"][idx]
            if n > 0:  # the runner reads nothing for n == 0
                assert b["all_token_ids"][req_id][-n:] == full[-n:]
                assert len(b["all_token_ids"][req_id]) == n
            if len(b["all_token_ids"][req_id]) < len(full):
                shorter += 1
    # The check above must have met requests with an output that the runner does not hold.
    assert any(
        n > 0
        for a in stock
        for req_id in a["all_token_ids"]
        for n in [a["num_output"][a["req_ids"].index(req_id)]]
    )
    assert shorter > 0


def test_switch_off_keeps_the_full_copy(model_dir, monkeypatch):
    stock = run(model_dir, monkeypatch, "0", False)
    full = [
        len(v) for a in stock for v in a["all_token_ids"].values()
    ]
    assert full and max(full) >= 1500  # a whole prompt: the base behaviour


def test_the_tail_is_a_snapshot(model_dir, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_TAIL_TOKEN_IDS", "1")
    s = make_scheduler(model_dir, prefill_chunks_per_decode_step=1)
    s.use_v2_model_runner = False
    s.add_request(make_request("a", tokens(1, 40), 30))
    s.add_request(make_request("b", tokens(2, 900), 3))
    found = None
    for _ in range(200):
        out = s.schedule()
        c = out.scheduled_cached_reqs
        for req_id, tail in c.all_token_ids.items():
            n = c.num_output_tokens[c.req_ids.index(req_id)]
            if n > 0 and not found:
                found = (req_id, tail, list(tail))
        ids = list(out.num_scheduled_tokens)
        s.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=ids,
                req_id_to_index={r: k for k, r in enumerate(ids)},
                sampled_token_ids=[
                    [7]
                    if s.requests[r].num_computed_tokens + out.num_scheduled_tokens[r]
                    >= s.requests[r].num_prompt_tokens
                    else []
                    for r in ids
                ],
            ),
        )
        if found or not s.requests:
            break
    assert found, "no request came back with an output"
    req_id, tail, before = found
    request = s.requests.get(req_id)
    if request is not None:
        request._all_token_ids.extend([1, 2, 3])
        assert tail == before  # later tokens do not change the snapshot
        assert tail is not request._all_token_ids


@pytest.mark.parametrize(
    "value, expected", [(None, False), ("1", True), ("0", False), ("false", False)]
)
def test_the_environment_variable(monkeypatch, value, expected):
    from vllm_neuron import envs

    if value is None:
        monkeypatch.delenv("VLLM_NEURON_TAIL_TOKEN_IDS", raising=False)
    else:
        monkeypatch.setenv("VLLM_NEURON_TAIL_TOKEN_IDS", value)
    assert envs.VLLM_NEURON_TAIL_TOKEN_IDS is expected

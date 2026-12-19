# SPDX-License-Identifier: Apache-2.0
"""The verify-step row and context fields of the host step trace (VLLM_NEURON_HOST_TRACE).

The row fields come from the real row planner of DSparkRowsRunnerMixin; the flash rounds from the decode kernel's
round size in the Ergo model file. With the variable unset nothing is wrapped; with it set the fields before the new
ones are the same as a line written without the accounting.
"""

import json
import math
import os
import re
import types

import numpy as np
import pytest

from vllm_neuron.vllm.spec_decode import dspark_rows as dr
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin

from vllm_neuron.vllm.worker import host_step_trace as NEW

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

K = 7
GRAPHS = (32, 64)
BUCKETS = (32,)
DCP = 8


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance_ms(self, ms):
        self.t += ms / 1e3


class _Batch:
    def __init__(self, ctxs):
        self.req_id_to_index = {f"r{i}": i for i in range(len(ctxs))}
        self.num_computed_tokens_cpu = np.array(ctxs, dtype=np.int32)
        self.num_reqs = len(ctxs)


class _Runner(DSparkRowsRunnerMixin):
    """The real row planner of the mixin; the other step methods spend fake time."""

    def __init__(self, clock, ctxs, rows=True):
        self.clock = clock
        self._rows_graphs_cache = GRAPHS if rows else ()
        self.speculative_config = types.SimpleNamespace(method="dspark", num_speculative_tokens=K)
        self.input_batch = _Batch(ctxs)
        self._dcp_size = DCP
        self.extra_calls = 0

    def _materialize_pending_async_output(self, why):
        self.clock.advance_ms(1)

    def _update_states(self, out):
        self.clock.advance_ms(1)

    def _prepare_model_input(self, out):
        self.clock.advance_ms(1)
        sched = np.array(list(out.num_scheduled_tokens.values()), dtype=np.int64)
        self._rows_plan_step(sched, BUCKETS[-1], bool(out.scheduled_spec_decode_tokens), False)
        return "inputs"

    def _execute_model_forward(self, inputs):
        self.clock.advance_ms(2.3456)  # fractional, so a changed rounding of an old field shows

    def execute_model(self, out):
        self._materialize_pending_async_output("c")
        self._update_states(out)
        self._prepare_model_input(out)
        self._execute_model_forward("i")
        return None

    def sample_tokens(self, g):
        self.clock.advance_ms(1)
        return "sampled"


def _output(drafts, spec=True):
    sched = {f"r{i}": 1 + d for i, d in enumerate(drafts)}
    return types.SimpleNamespace(
        num_scheduled_tokens=sched,
        total_num_scheduled_tokens=sum(sched.values()),
        scheduled_spec_decode_tokens={f"r{i}": [0] * d for i, d in enumerate(drafts)} if spec else {},
    )


def _run(module, prefix, drafts_list, ctxs, rows=True, spec=True):
    clock = _Clock()
    runner = _Runner(clock, ctxs, rows)
    trace = module.install(runner, prefix, clock)
    for drafts in drafts_list:
        runner.execute_model(_output(drafts, spec))
        runner.sample_tokens(None)
        clock.advance_ms(5)
    return trace


def _lines(prefix):
    with open(f"{prefix}.{os.getpid()}.jsonl") as f:
        return [json.loads(line) for line in f]


def _planned_drafts(n):
    plan = dr.plan_step([K] * n, K, GRAPHS, BUCKETS)
    return list(plan.drafts)


# (1) graph_rows / live_rows of crafted batches, expected from graph_rows_for, not from the layout.
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
def test_rows_fields_match_the_row_rule(n, tmp_path):
    drafts = _planned_drafts(n)
    prefix = str(tmp_path / "ht")
    _run(NEW, prefix, [drafts], [1000] * n)
    (line,) = _lines(prefix)
    assert line["graph_rows"] == dr.graph_rows_for(32 + sum(drafts), GRAPHS)
    assert line["padded_reqs"] == 32
    assert line["live_rows"] == n + sum(drafts)
    assert line["n_running"] == n


def test_eight_requests_log_64_rows_and_40_live(tmp_path):
    drafts = _planned_drafts(8)
    assert sum(drafts) == 32  # 8 slots x 7 drafts do not fit 64 rows: the rows are shared, 4 each
    prefix = str(tmp_path / "ht")
    _run(NEW, prefix, [drafts], [1000] * 8)
    (line,) = _lines(prefix)
    assert (line["graph_rows"], line["live_rows"]) == (64, 40)


def test_no_row_layout_gives_null_row_fields(tmp_path):
    prefix = str(tmp_path / "ht")
    _run(NEW, prefix, [[0, 0]], [500, 600], rows=False, spec=False)  # plain decode of 2 requests
    (line,) = _lines(prefix)
    assert (line["graph_rows"], line["padded_reqs"], line["live_rows"]) == (None, None, None)
    assert line["ctx_max_tokens"] == 601 and line["n_running"] == 2


def test_a_stale_layout_is_not_reported():
    # a layout left from an earlier 16-row verify step, now a 1-token step: its rows do not match the tokens
    stale = types.SimpleNamespace(live_rows=16, graph_rows=32, padded_reqs=32)
    runner = types.SimpleNamespace(_rows_step=stale, input_batch=_Batch([5]), _dcp_size=8)
    acct = NEW.step_accounting(runner, _output([0], spec=False), tokens=1)
    assert acct["live_rows"] is None and acct["graph_rows"] is None
    fresh = NEW.step_accounting(runner, _output([15], spec=True), tokens=16)
    assert (fresh["live_rows"], fresh["graph_rows"]) == (16, 32)


# (2) flash rounds from contexts.
@pytest.mark.parametrize(
    "ctx, rounds", [(1, 1), (131072, 1), (131073, 2), (524288, 4)]
)
def test_flash_rounds(ctx, rounds, tmp_path):
    assert rounds == math.ceil(math.ceil(ctx / 8) / 16384)  # the formula of the spec, computed here
    prefix = str(tmp_path / "ht")
    _run(NEW, prefix, [[0]], [ctx - 1])  # scheduled 1 token: computed + scheduled = ctx
    (line,) = _lines(prefix)
    assert line["ctx_max_tokens"] == ctx
    assert line["local_slots_max"] == math.ceil(ctx / 8)
    assert line["flash_rounds"] == rounds
    assert NEW.flash_rounds(ctx, 8) == rounds


def test_ctx_max_is_over_scheduled_requests(tmp_path):
    prefix = str(tmp_path / "ht")
    _run(NEW, prefix, [[7, 0]], [100, 200000])
    (line,) = _lines(prefix)
    assert line["ctx_max_tokens"] == 200001  # computed 200000 + 1 scheduled, not 100 + 8


def test_round_slots_constant_matches_the_model_file():
    src = open(os.path.join(WORKTREE, "contrib/models/ergo/src/attention.py"), encoding="utf-8").read()
    m = re.search(r"^_FLASH_ROUND_SLOTS = (\d+) \* (\d+)$", src, re.M)
    assert m and NEW.FLASH_ROUND_SLOTS == int(m.group(1)) * int(m.group(2)) == 16384


# (3) off: nothing wrapped, no extra call; on: the old fields are the old line byte for byte.
def test_off_without_the_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_NEURON_HOST_TRACE", raising=False)
    clock = _Clock()
    runner = _Runner(clock, [10])
    before = dict(vars(runner))
    assert NEW.install(runner) is None
    assert vars(runner) == before
    calls = []
    runner.input_batch = None  # any read of the batch would now raise
    for name in ("_rows_plan_step",):
        orig = getattr(runner, name)
        setattr(runner, name, lambda *a, _o=orig, **k: (calls.append(1), _o(*a, **k))[1])
    runner.execute_model(_output([7]))
    assert calls == [1]  # the one call the runner itself makes; the trace adds none
    assert list(tmp_path.iterdir()) == []


def test_old_fields_are_byte_identical(tmp_path, monkeypatch):
    monkeypatch.setattr("time.monotonic", lambda: 123.0)
    old_p, new_p = str(tmp_path / "old"), str(tmp_path / "new")
    _run(NEW, new_p, [[7]], [1000])
    with monkeypatch.context() as m:  # the line as it was before the accounting: the fields are never added
        m.setattr(NEW.HostStepTrace, "observe", lambda self, runner, out: None)
        m.setattr(NEW, "_NULL_ACCOUNTING", {})
        _run(NEW, old_p, [[7]], [1000])
    old_lines = open(f"{old_p}.{os.getpid()}.jsonl").read().splitlines()
    new_lines = open(f"{new_p}.{os.getpid()}.jsonl").read().splitlines()
    assert len(old_lines) == len(new_lines) == 1
    for o, n in zip(old_lines, new_lines):
        assert n.startswith(o[:-1] + ", ")  # old line unchanged, new keys appended after it
        new_keys = list(json.loads(n))[len(json.loads(o)) :]
        assert new_keys == [
            "graph_rows", "padded_reqs", "live_rows", "n_running",
            "ctx_max_tokens", "local_slots_max", "flash_rounds",
        ]


def test_accounting_error_does_not_fail_the_step(tmp_path):
    prefix = str(tmp_path / "ht")
    clock = _Clock()
    runner = _Runner(clock, [10])
    runner.input_batch = types.SimpleNamespace(num_reqs=1)  # no req_id_to_index: the read raises
    NEW.install(runner, prefix, clock)
    runner.execute_model(_output([0]))
    runner.sample_tokens(None)
    (line,) = _lines(prefix)
    assert line["ctx_max_tokens"] is None and line["total_ms"] > 0

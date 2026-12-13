# SPDX-License-Identifier: Apache-2.0
"""CPU tests for switching the eviction log and the step trace from the scheduler
control file (keys ``eviction_log`` and ``step_trace``: a path to switch on, ``off`` to
switch off), so one server can run a measured stretch with both logs off and a
diagnostic stretch with both on, with no restart.

Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import json

import pytest

pytest.importorskip("vllm")

from test_scheduler_eviction_log import of_type, read
from test_scheduler_prefill_decode_interleave import (  # same folder (rootdir import)
    ControlFile,
    run_async_until_idle,
    run_until_idle,
    step,
)
from test_scheduler_ttft_guard import (  # noqa: F401  (model_dir is a fixture)
    LENGTHS,
    MAX_TOKENS,
    finish,
    make_request,
    make_scheduler,
    model_dir,
    tokens,
)

EVICTION = "VLLM_NEURON_EVICTION_LOG"
STEP = "VLLM_NEURON_STEP_TRACE"
CONTROL = "VLLM_NEURON_SCHEDULER_CONTROL_FILE"
OWNER = "_eviction_log_owner"
SCHED_LOGGER = "vllm_neuron.vllm.core.scheduler"


@pytest.fixture(autouse=True)
def logs_off_in_the_environment(monkeypatch):
    monkeypatch.delenv(EVICTION, raising=False)
    monkeypatch.delenv(STEP, raising=False)


def make_ctl(model_dir, tmp_path, monkeypatch, text=None, **options):
    """A scheduler reading tmp_path/control, with a clock that moves 2 s per call so that
    every schedule() may re-read the file. (drive() replaces it by a clock that moves per
    schedule() call, which logging cannot change.)"""
    ctl = ControlFile(tmp_path / "control")
    if text is not None:
        ctl.write(text)
    monkeypatch.setenv(CONTROL, str(ctl.path))
    s = make_scheduler(model_dir, **options)
    ticks = iter(range(0, 10**9, 2))
    s._clock = lambda: float(next(ticks))
    return s, ctl


def drive(s, async_scheduling, actions=None):
    """Run the mixed workload to the end. actions: {schedule() call number: fn} run just
    before that call. Returns what each schedule() call decided."""
    calls = [0]
    s._clock = lambda: 2.0 * calls[0]
    seen = []
    orig = s.schedule

    def recording(*a, **k):
        calls[0] += 1
        if actions and calls[0] in actions:
            actions[calls[0]]()
        out = orig(*a, **k)
        seen.append(
            (
                sorted(out.num_scheduled_tokens.items()),
                [
                    (n.req_id, n.num_computed_tokens, n.block_ids)
                    for n in out.scheduled_new_reqs
                ],
                list(out.finished_req_ids),
            )
        )
        return out

    s.schedule = recording
    for i, (pl, mt) in enumerate(zip(LENGTHS, MAX_TOKENS)):
        s.add_request(make_request(f"r{i}", tokens(i // 2, pl), mt))
    (run_async_until_idle if async_scheduling else run_until_idle)(s)
    return seen


OPTIONS = dict(
    num_blocks=400,
    waiting_order="uncached_first",
    waiting_order_age_s=3,
    prefix_refresh_s=0.5,
)


def hooked(s):
    pool = s.kv_cache_manager.block_pool
    return any(
        hasattr(getattr(pool, name), OWNER)
        for name in ("get_new_blocks", "free_blocks", "_maybe_evict_cached_block")
    )


def write_ctl(ctl, **keys):
    ctl.write("".join(f"{k}={v}\n" for k, v in keys.items()))


# ------------------------------------------------------------- never on


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_never_on_is_the_same_schedule_and_creates_no_file(
    model_dir, tmp_path, monkeypatch, async_scheduling
):
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    base = make_scheduler(model_dir, async_scheduling=async_scheduling, **OPTIONS)
    want = drive(base, async_scheduling)
    assert len(want) > 20
    for text in (None, "", "eviction_log=off\nstep_trace=\n"):
        s, ctl = make_ctl(
            model_dir,
            tmp_path,
            monkeypatch,
            text,
            async_scheduling=async_scheduling,
            **OPTIONS,
        )
        assert drive(s, async_scheduling) == want
        assert s._eviction_log is None and s._step_trace is None
        assert not hooked(s)
    assert list(work.iterdir()) == []


# ------------------------------------------------------------- on / off / on


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_on_off_on_cycle_keeps_the_schedule_and_writes_each_stretch(
    model_dir, tmp_path, monkeypatch, async_scheduling
):
    want = drive(
        make_scheduler(model_dir, async_scheduling=async_scheduling, **OPTIONS),
        async_scheduling,
    )
    ev, st = tmp_path / "diag" / "evict.jsonl", tmp_path / "diag" / "step.jsonl"
    s, ctl = make_ctl(
        model_dir,
        tmp_path,
        monkeypatch,
        "",
        async_scheduling=async_scheduling,
        **OPTIONS,
    )
    states = {}

    def snap(name):
        def f():
            states[name] = (s._eviction_log, s._step_trace, hooked(s))

        return f

    def on():
        write_ctl(ctl, eviction_log=ev, step_trace=st)

    def off():
        write_ctl(ctl, eviction_log="off", step_trace="off")

    # A write at call N is read by that call (the clock has moved on); the snapshot at
    # the next call shows the state after it.
    actions = {
        6: on,
        7: snap("on1"),
        16: off,
        17: snap("off"),
        26: on,
        27: snap("on2"),
    }
    got = drive(s, async_scheduling, actions)
    assert got == want
    assert (
        states["on1"][0] is not None
        and states["on1"][1] is not None
        and states["on1"][2]
    )
    assert states["off"] == (None, None, False)
    assert states["on2"][0] is not states["on1"][0] and states["on2"][2]
    assert s._eviction_log is not None and s._step_trace is not None

    evict_lines = read(ev)
    headers = of_type(evict_lines, "header")
    assert len(headers) == 2 and all(h["mid_run"] for h in headers)
    assert [h["t"] for h in headers] == [2.0 * 6, 2.0 * 26]
    assert len(of_type(evict_lines, "stop")) == 1
    # Stretch 1 ends with its stop line; stretch 2 follows with a fresh header.
    kinds = [x["type"] for x in evict_lines]
    stop_at = kinds.index("stop")
    assert kinds[0] == "header" and kinds.index("header", 1) > stop_at
    first, second = evict_lines[:stop_at], evict_lines[stop_at + 1 :]
    # steps counts every step the log saw; evict and admit lines exist only for some.
    assert max(x["step"] for x in first if "step" in x) <= evict_lines[stop_at]["steps"]
    assert evict_lines[stop_at]["steps"] == 10  # calls 6 to 15 were seen
    assert second[0]["type"] == "header"
    assert min(x["step"] for x in second if "step" in x) >= 1
    # Every request has an admit line in the stretch that was on when it was admitted,
    # none while the log was off.
    admitted = [x["req"] for x in of_type(evict_lines, "admit")]
    assert len(admitted) == len(set(admitted))
    off_admits = {n[0] for call in got[15:25] for n in call[1]}
    assert off_admits and not off_admits & set(admitted)
    assert all(
        x["req"] in {n[0] for call in got for n in call[1]}
        for x in of_type(evict_lines, "admit")
    )

    steps = read(st)
    assert steps
    restarts = [i for i in range(1, len(steps)) if steps[i]["step"] == 0]
    assert len(restarts) == 1
    assert [r["step"] for r in steps[: restarts[0]]] == list(range(restarts[0]))
    assert {r["kind"] for r in steps} <= {"prefill", "decode", "mixed"}


def test_switch_on_mid_run_marks_what_the_log_did_not_see(
    model_dir, tmp_path, monkeypatch, caplog
):
    ev = tmp_path / "ev.jsonl"
    s, ctl = make_ctl(
        model_dir, tmp_path, monkeypatch, "", max_num_seqs=2, num_seqs_buckets=[1, 2]
    )
    for i, n in enumerate([400, 400, 200, 100]):
        s.add_request(make_request(f"r{i}", tokens(i + 1, n), 3))
    for _ in range(3):
        step(s)
    running = {r.request_id for r in s.running}
    waiting = {r.request_id for r in s.waiting}
    assert running and waiting
    write_ctl(ctl, eviction_log=ev)
    assert not ev.exists()
    with caplog.at_level("INFO", logger=SCHED_LOGGER):
        step(s)
    assert ev.exists()  # opened by the switch-on, before any line
    assert any(
        f"eviction_log={ev} step_trace=off" in r.getMessage() for r in caplog.records
    )
    s.add_request(make_request("late", tokens(9, 100), 3))
    run_until_idle(s)
    lines = read(ev)
    header = of_type(lines, "header")
    assert len(header) == 1
    assert header[0]["mid_run"] is True
    assert header[0]["running_at_start"] == len(running)
    assert header[0]["waiting_at_start"] == len(waiting)
    admits = {x["req"]: x for x in of_type(lines, "admit")}
    # Requests that were running had their admission before the log: no line.
    assert not running & set(admits)
    assert waiting <= set(admits)
    assert all(admits[r].get("pre_start") is True for r in waiting)
    assert "pre_start" not in admits["late"]
    # Their wait began before the log, and it is the whole wait.
    assert all(admits[r]["waited_s"] > 0 for r in waiting)


def test_blocks_freed_before_switch_on_count_as_age_unknown(
    model_dir, tmp_path, monkeypatch
):
    ev = tmp_path / "ev.jsonl"
    s, ctl = make_ctl(model_dir, tmp_path, monkeypatch, "", num_blocks=64)
    for i, rid in enumerate("ABC"):
        finish(s, make_request(rid, tokens(i + 1, 320), 1))
    write_ctl(ctl, eviction_log=ev)
    finish(s, make_request("D", tokens(4, 320), 1))  # takes 17 of A's cached blocks
    lines = read(ev)
    evs = of_type(lines, "evict")
    assert sum(x["blocks"] for x in evs) == 17
    assert sum(x["age_unknown"] for x in evs) == 17
    assert all(x["age_s"] is None for x in evs)
    # After the log is on, a release is seen: E's own blocks have a known idle age.
    finish(s, make_request("E", tokens(5, 320), 1))
    finish(s, make_request("F", tokens(6, 320), 1))
    finish(s, make_request("G", tokens(7, 320), 1))
    evs = of_type(read(ev), "evict")
    assert sum(x["blocks"] - x["age_unknown"] for x in evs) > 0


# ------------------------------------------------------------- bad input


def test_bad_path_is_logged_and_the_other_options_still_apply(
    model_dir, tmp_path, monkeypatch, caplog
):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    st = tmp_path / "step.jsonl"
    s, ctl = make_ctl(model_dir, tmp_path, monkeypatch, "")
    write_ctl(
        ctl,
        decode_steps_per_prefill=3,
        eviction_log=blocker / "log.jsonl",
        step_trace=st,
    )
    with caplog.at_level("INFO", logger=SCHED_LOGGER):
        finish(s, make_request("A", tokens(1, 100), 2))
    assert s.decode_steps_per_prefill == 3
    assert s._eviction_log is None and not hooked(s)
    assert s._step_trace is not None and read(st)
    messages = [r.getMessage() for r in caplog.records]
    assert any("cannot be opened" in m and "log.jsonl" in m for m in messages)
    assert any(f"eviction_log=off step_trace={st}" in m for m in messages)
    assert not any("ignored" in m for m in messages)
    # The same bad path is not tried again at every read of the file.
    n = sum("cannot be opened" in m for m in messages)
    write_ctl(ctl, eviction_log=blocker / "log.jsonl", step_trace=st)
    finish(s, make_request("B", tokens(2, 100), 2))
    assert sum("cannot be opened" in r.getMessage() for r in caplog.records) == n


def test_an_unknown_key_ignores_the_whole_file_including_the_logs(
    model_dir, tmp_path, monkeypatch, caplog
):
    ev, st = tmp_path / "ev.jsonl", tmp_path / "st.jsonl"
    s, ctl = make_ctl(model_dir, tmp_path, monkeypatch, "")
    write_ctl(ctl, eviction_log=ev, step_trace=st)
    finish(s, make_request("A", tokens(1, 100), 2))
    log, trace = s._eviction_log, s._step_trace
    assert log is not None and trace is not None
    ctl.write("eviction_log=off\nstep_trace=off\nno_such_key=1\n")
    with caplog.at_level("WARNING", logger=SCHED_LOGGER):
        finish(s, make_request("B", tokens(2, 100), 2))
    assert any(
        "ignored" in r.getMessage() and "no_such_key" in r.getMessage()
        for r in caplog.records
    )
    assert s._eviction_log is log and s._step_trace is trace


def test_rank_other_than_zero_never_writes(model_dir, tmp_path, monkeypatch, caplog):
    ev, st = tmp_path / "ev.jsonl", tmp_path / "st.jsonl"
    s, ctl = make_ctl(model_dir, tmp_path, monkeypatch, "")
    s._eviction_rank = 1
    write_ctl(ctl, eviction_log=ev, step_trace=st)
    with caplog.at_level("INFO", logger=SCHED_LOGGER):
        finish(s, make_request("A", tokens(1, 100), 2))
    assert s._eviction_log is None and not hooked(s) and not ev.exists()
    messages = [r.getMessage() for r in caplog.records]
    assert any("only data-parallel rank 0" in m for m in messages)
    assert any(f"eviction_log=off step_trace={st}" in m for m in messages)


# ------------------------------------------------------------- env start


def test_env_on_then_control_file_off_and_back_to_the_start_value(
    model_dir, tmp_path, monkeypatch
):
    ev, st = tmp_path / "ev.jsonl", tmp_path / "st.jsonl"
    monkeypatch.setenv(EVICTION, str(ev))
    monkeypatch.setenv(STEP, str(st))
    s, ctl = make_ctl(model_dir, tmp_path, monkeypatch, "")  # keys absent: env values
    log, trace = s._eviction_log, s._step_trace
    assert log is not None and trace is not None
    finish(s, make_request("A", tokens(1, 300), 2))
    assert (
        s._eviction_log is log and s._step_trace is trace
    )  # an empty file changes nothing
    pool = s.kv_cache_manager.block_pool
    assert hooked(s)
    write_ctl(ctl, eviction_log="off", step_trace="off")
    finish(s, make_request("B", tokens(2, 300), 2))
    assert s._eviction_log is None and s._step_trace is None and not hooked(s)
    size = (ev.stat().st_size, st.stat().st_size)
    finish(s, make_request("C", tokens(3, 300), 2))
    assert (ev.stat().st_size, st.stat().st_size) == size  # nothing written while off
    assert of_type(read(ev), "stop")
    assert pool is s.kv_cache_manager.block_pool
    # The key leaves the file: the start-up value (the environment) is back on.
    ctl.write("")
    finish(s, make_request("D", tokens(4, 300), 2))
    assert s._eviction_log is not None and s._step_trace is not None
    assert s._eviction_log is not log and hooked(s)
    assert len(of_type(read(ev), "header")) == 2
    assert [r["step"] for r in read(st)][-1] >= 0


def test_a_log_that_failed_at_start_can_be_switched_on_again(
    model_dir, tmp_path, monkeypatch
):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv(EVICTION, str(blocker / "log.jsonl"))
    s, ctl = make_ctl(model_dir, tmp_path, monkeypatch, "")
    finish(s, make_request("A", tokens(1, 300), 2))
    assert "eviction_log" in s._optional_failed
    ev = tmp_path / "ev.jsonl"
    write_ctl(ctl, eviction_log=ev)
    finish(s, make_request("B", tokens(2, 300), 2))
    assert "eviction_log" not in s._optional_failed
    assert of_type(read(ev), "admit")


def test_off_stops_a_log_that_something_else_wrapped_over(
    model_dir, tmp_path, monkeypatch
):
    ev = tmp_path / "ev.jsonl"
    s, ctl = make_ctl(model_dir, tmp_path, monkeypatch, "")
    write_ctl(ctl, eviction_log=ev)
    finish(s, make_request("A", tokens(1, 300), 1))
    pool = s.kv_cache_manager.block_pool
    inner = pool.free_blocks
    calls = []

    def outer(blocks):
        calls.append(1)
        return inner(blocks)

    pool.free_blocks = outer
    write_ctl(ctl, eviction_log="off")
    finish(s, make_request("B", tokens(2, 300), 1))
    assert s._eviction_log is None
    assert pool.free_blocks is outer and calls  # the outer wrapper was not undone
    size = ev.stat().st_size
    finish(s, make_request("C", tokens(3, 300), 1))
    assert ev.stat().st_size == size  # the inner one passes through, records nothing
    assert json.loads(ev.read_text().splitlines()[-1])["type"] == "stop"


def test_read_line_keeps_both_log_paths_within_the_ctl_line_cut(
    model_dir, tmp_path, monkeypatch, caplog
):
    """The kit cuts the read line with cut -c1-400; the two log words sit right after
    the first key, so both paths survive the cut."""
    s, ctl = make_ctl(model_dir, tmp_path, monkeypatch)
    long_dir = tmp_path / ("d" * 20) / ("e" * 20)
    long_dir.mkdir(parents=True)
    ev, st = long_dir / "evict.jsonl", long_dir / "step.jsonl"
    write_ctl(ctl, eviction_log=ev, step_trace=st)
    with caplog.at_level("INFO", logger=SCHED_LOGGER):
        step(s)
    line = next(r.getMessage() for r in caplog.records if " read: " in r.getMessage())
    tail = line[line.index("read:") :]
    assert tail.startswith("read: prefill_chunks_per_decode_step=")
    assert f"eviction_log={ev} step_trace={st}" in tail[:400]
    assert "waiting_order_age_s=" in tail and "waiting_order_boost=" in tail

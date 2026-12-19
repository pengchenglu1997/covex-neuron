# SPDX-License-Identifier: Apache-2.0
"""CPU tests: decode/prefill interleave (``prefill_chunks_per_decode_step``, ``decode_target_ms``)
with speculative decoding on (DSpark on Ergo verifies drafts as extra rows of the decode step).

The scheduler sees DSpark like any other draft method: ``num_speculative_tokens`` > 0, draft ids on
the requests, ``scheduled_spec_decode_tokens`` in the step. These tests use an n-gram speculative
config (no draft model) and a fake device that holds each request's true state:

* the fake target model generates ``gen(rid, L)`` for a context of L tokens, so the right output of
  every request is known in advance and does not depend on how the steps were cut;
* the fake drafter proposes the next ``k`` tokens and gets a varying number of them right;
* a verify row takes the longest prefix of drafts that matches and emits one token more.

They check that every request ends with exactly its tokens (equal to the spec-off run), that decodes
get steps between prefill chunks, that verify rows carry their drafts, that no step mixes a prefill
chunk with verify rows, and that a verify step counts as a decode step in the step-time averages
(``decode_target_ms`` picks M from them).

Needs vLLM 0.32 (CPU is enough); no Neuron device or compiler.
"""

import zlib

import pytest

pytest.importorskip("vllm")

from test_scheduler_prefill_decode_interleave import (  # same folder (rootdir import)
    CHUNK,
    longest_wait,
    make_request,
    make_scheduler,
    model_dir,  # noqa: F401  (fixture)
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput

K = 3  # num_speculative_tokens
# Drafts right per draft pass, cycling: all, none, one, two.
RIGHT_PATTERN = (K, 0, 1, 2)


def gen(rid, length):
    """The token the fake target generates for a context of `length` tokens."""
    return zlib.crc32(f"{rid}:{length}".encode()) % 900 + 1


class FakeDevice:
    """Executes a SchedulerOutput the way the Neuron runner does: prefill chunks or decode/verify
    rows, never both in a step (asserted). Holds the true state; with async scheduling the
    scheduler's draft ids are placeholders, so the device uses its own drafts and compares
    them with the scheduler's only when the scheduler holds real ids."""

    def __init__(self, prompt_lens, spec):
        self.prompt_len = dict(prompt_lens)
        self.spec = spec
        self.seq = {}  # rid -> generated tokens
        self.done = {}  # rid -> computed tokens
        self.drafts = {}  # rid -> drafts proposed after the last row
        self.passes = {}  # rid -> draft passes so far
        self.verify_rows = 0  # decode rows with drafts
        self.verify_steps = 0
        self.rows_by_step = []  # (kind, {rid: tokens})

    def _draft(self, rid):
        if not self.spec:
            return []
        n = self.passes.get(rid, 0)
        self.passes[rid] = n + 1
        right = RIGHT_PATTERN[n % len(RIGHT_PATTERN)]
        base = self.prompt_len[rid] + len(self.seq[rid])
        return [gen(rid, base + i) + (0 if i < right else 1) for i in range(K)]

    def execute(self, out, check_drafts=False):
        """Returns (req_ids, sampled token lists, kind)."""
        req_ids = list(out.num_scheduled_tokens)
        sampled, kinds = [], set()
        for rid in req_ids:
            n = out.num_scheduled_tokens[rid]
            plen = self.prompt_len[rid]
            done = self.done.get(rid, 0)
            if done < plen:
                kinds.add("prefill")
                assert rid not in out.scheduled_spec_decode_tokens, (
                    "a prefill chunk carries drafts"
                )
                self.done[rid] = done + n
                if done + n >= plen:
                    self.seq[rid] = [gen(rid, plen)]
                    self.drafts[rid] = self._draft(rid)
                    sampled.append(list(self.seq[rid]))
                else:
                    sampled.append([])
                continue
            kinds.add("decode")
            ks = n - 1
            sched = out.scheduled_spec_decode_tokens.get(rid, [])
            assert len(sched) == ks, f"{rid}: {n} tokens but {len(sched)} drafts"
            if not self.spec:
                assert ks == 0
            used = self.drafts[rid][:ks]
            if check_drafts and ks:
                assert list(sched) == used, f"{rid}: scheduled {sched}, device {used}"
            base = plen + len(self.seq[rid])
            assert done == base - 1, f"{rid}: computed {done}, context {base}"
            emitted = [gen(rid, base)]
            for i, d in enumerate(used):
                if d != emitted[i]:
                    break
                emitted.append(gen(rid, base + i + 1))
            self.seq[rid] += emitted
            self.done[rid] = done + len(emitted)
            self.drafts[rid] = self._draft(rid)
            if ks:
                self.verify_rows += 1
            sampled.append(emitted)
        assert len(kinds) <= 1, f"mixed batch: {kinds}"
        kind = kinds.pop() if kinds else None
        if kind == "decode" and any(
            out.num_scheduled_tokens[r] > 1 for r in req_ids
        ):
            self.verify_steps += 1
        self.rows_by_step.append((kind, dict(out.num_scheduled_tokens)))
        return req_ids, sampled, kind


class Run:
    """Drives a scheduler with a FakeDevice, sync or with `depth` steps in flight."""

    def __init__(self, scheduler, requests, spec, depth=1, clock=None):
        self.s = scheduler
        self.dev = FakeDevice({r: pl for r, (pl, _) in requests.items()}, spec)
        self.spec = spec
        self.got = {r: [] for r in requests}
        self.depth = depth
        self.clock = clock
        self.trace = []  # (prefill ids, decode ids, decodes ready before the step)
        for rid, (pl, mt) in requests.items():
            scheduler.add_request(make_request(rid, pl, mt))

    def _deliver(self, out, req_ids, sampled):
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
        )
        if self.clock is not None:
            self.clock.finish(out)
        engine_outputs = self.s.update_from_output(out, mro)
        for eco in engine_outputs.values():
            for o in eco.outputs:
                self.got[o.request_id] += list(o.new_token_ids)
        if not self.s.scheduler_config.async_scheduling and self.spec:
            # Sync scheduling: the drafts reach the scheduler after the step.
            live = [
                r for r in req_ids if r in self.s.requests and r in self.dev.drafts
            ]
            self.s.update_draft_token_ids(
                DraftTokenIds(live, [list(self.dev.drafts[r]) for r in live])
            )

    def run(self, max_steps=20_000):
        inflight = []
        sync = not self.s.scheduler_config.async_scheduling
        for _ in range(max_steps):
            if not self.s.requests and not inflight:
                return self
            out = None
            if len(inflight) < self.depth and self.s.requests:
                ready = [
                    r.request_id
                    for r in self.s.running
                    if r.num_computed_tokens >= r.num_prompt_tokens
                ]
                out = self.s.schedule()
                if out.total_num_scheduled_tokens > 0:
                    if self.clock is not None:
                        self.clock.start(out)
                    ids, sampled, kind = self.dev.execute(out, check_drafts=sync)
                    self.trace.append(
                        (
                            ids if kind == "prefill" else [],
                            ids if kind == "decode" else [],
                            ready,
                        )
                    )
                    assert kind != "prefill" or len(ids) <= 1, ids
                    inflight.append((out, ids, sampled))
                else:
                    out = None
            if out is None or len(inflight) >= self.depth:
                if not inflight:
                    continue
                self._deliver(*inflight.pop(0))
        raise AssertionError("did not drain")


class StepClock:
    """Fake clock: a step with a prefill chunk takes prefill_s, a decode or verify step decode_s.
    The kind comes from the device (rows past the prompt), not from token counts."""

    def __init__(self, scheduler, dev, prefill_s, decode_s):
        self.now = 0.0
        self.dev = dev
        self.prefill_s = prefill_s
        self.decode_s = decode_s
        self.pending = {}
        scheduler._clock = lambda: self.now

    def start(self, out):
        rid = next(iter(out.num_scheduled_tokens))
        in_prefill = self.dev.done.get(rid, 0) < self.dev.prompt_len[rid]
        self.pending[id(out)] = self.prefill_s if in_prefill else self.decode_s

    def finish(self, out):
        self.now += self.pending.pop(id(out))


LENGTHS = [40, 700, 1500, 90, 2600, 300, 1200, 50, 3000, 512, 33, 1800]
MAX_TOKENS = [30, 5, 12, 60, 3, 25, 8, 40, 2, 16, 50, 9]


def workload():
    return {f"r{i}": (pl, mt) for i, (pl, mt) in enumerate(zip(LENGTHS, MAX_TOKENS))}


def expected(requests):
    return {
        rid: [gen(rid, pl + i) for i in range(mt)] for rid, (pl, mt) in requests.items()
    }


def drive(model_dir, spec, async_scheduling=False, n=1, m=None, target_ms=None, reqs=None):
    reqs = reqs or workload()
    s = make_scheduler(
        model_dir,
        interleave=n,
        decodes=m,
        target_ms=target_ms,
        async_scheduling=async_scheduling,
        spec_tokens=K if spec else 0,
    )
    assert s.num_spec_tokens == (K if spec else 0)
    return Run(s, reqs, spec, depth=2 if async_scheduling else 1).run()


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("n", [1, 3])
def test_every_request_gets_its_exact_tokens_and_equals_spec_off(
    model_dir, n, async_scheduling  # noqa: F811
):
    reqs = workload()
    on = drive(model_dir, True, async_scheduling, n=n)
    off = drive(model_dir, False, async_scheduling, n=n)
    want = expected(reqs)
    assert on.got == want
    assert off.got == want
    assert on.got == off.got
    # Drafts were verified in decode steps, and some were rejected (RIGHT_PATTERN).
    assert on.dev.verify_rows > 0
    assert off.dev.verify_rows == 0
    # Fewer decode steps with speculation: a verify row can emit several tokens.
    n_decode = lambda r: sum(1 for k, _ in r.dev.rows_by_step if k == "decode")  # noqa: E731
    assert n_decode(on) < n_decode(off)


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("n, m", [(1, 1), (2, 2)])
def test_decodes_get_steps_between_prefill_chunks(model_dir, n, m, async_scheduling):  # noqa: F811
    run = drive(model_dir, True, async_scheduling, n=n, m=m)
    assert run.got == expected(workload())
    assert longest_wait(run.trace) <= n
    # With the option off the decodes wait for whole prompts.
    base = drive(model_dir, True, async_scheduling, n=0)
    assert longest_wait(base.trace) > n


def test_verify_rows_carry_their_drafts_and_chunks_carry_none(model_dir):  # noqa: F811
    seen = []
    s = make_scheduler(model_dir, interleave=1, spec_tokens=K)
    reqs = {"a": (40, 60), "b": (50, 60), "long": (CHUNK * 4, 6)}
    run = Run(s, {k: v for k, v in reqs.items() if k != "long"}, True)
    # a and b reach decode first, then a long prompt arrives.
    while not all(len(run.dev.seq.get(r, [])) > 3 for r in ("a", "b")):
        run.depth = 1
        out = s.schedule()
        ids, sampled, kind = run.dev.execute(out, check_drafts=True)
        run._deliver(out, ids, sampled)
    run.dev.prompt_len["long"] = reqs["long"][0]
    run.got["long"] = []
    s.add_request(make_request("long", *reqs["long"]))
    for _ in range(40):
        if not s.requests:
            break
        out = s.schedule()
        ids, sampled, kind = run.dev.execute(out, check_drafts=True)
        seen.append((kind, dict(out.num_scheduled_tokens), dict(out.scheduled_spec_decode_tokens)))
        run._deliver(out, ids, sampled)
    verify = [x for x in seen if x[0] == "decode" and x[2]]
    chunks = [x for x in seen if x[0] == "prefill"]
    assert verify and chunks
    for _, tokens, drafts in verify:
        assert set(drafts) == set(tokens)
        for rid, d in drafts.items():
            assert tokens[rid] == 1 + len(d) == 1 + K
    for _, tokens, drafts in chunks:
        assert not drafts and "long" in tokens
    # decode steps came between the chunks of "long"
    kinds = "".join("P" if x[0] == "prefill" else "D" for x in seen)
    assert "PDP" in kinds, kinds
    assert run.got["long"] == expected({"long": reqs["long"]})["long"]


def test_verify_step_is_measured_as_a_decode_step(model_dir):  # noqa: F811
    # A verify step has more tokens than rows, like a prefill chunk; it must count as decode.
    run = drive(model_dir, True, n=1, target_ms=300)
    ema = run.s._step_time_ema
    assert set(ema) == {"prefill", "decode"}
    s = make_scheduler(model_dir, interleave=1, target_ms=300, spec_tokens=K)
    r = Run(s, {"a": (40, 40), "b": (50, 40)}, True)
    while not all(len(r.dev.seq.get(x, [])) > 2 for x in ("a", "b")):
        out = s.schedule()
        ids, sampled, _ = r.dev.execute(out, check_drafts=True)
        r._deliver(out, ids, sampled)
    out = s.schedule()
    assert out.scheduled_spec_decode_tokens, "expected a verify step"
    assert out.total_num_scheduled_tokens > len(out.num_scheduled_tokens)
    s._note_step_scheduled(out)
    assert s._pending_step_kinds[id(out)][0] == "decode"


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    "prefill_s, decode_s, target_ms, floor, want",
    [
        # every verify step gives 2 tokens (one draft right):
        # (1 x 0.5 + M x 0.1) / (2 x M) <= 0.15 -> M >= 2.5 -> 3
        (0.5, 0.1, 150, 1, 3),
        # the same target per step, not per token, would give 5
        (0.5, 0.1, 200, 1, 2),
        # target far above: the floor holds
        (0.5, 0.1, 2000, 2, 2),
        # target below a decode step's time per token: 0.5 / (0.25 x 0.1) = 20 -> cap 16
        (0.5, 0.1, 40, 1, 16),
    ],
)
def test_m_follows_measured_step_times_with_speculation(
    model_dir, monkeypatch, async_scheduling, prefill_s, decode_s, target_ms, floor, want  # noqa: F811
):
    monkeypatch.setitem(globals(), "RIGHT_PATTERN", (1,))
    reqs = {f"d{i}": (32, 400) for i in range(3)}
    reqs["long"] = (CHUNK * 4, 4)
    s = make_scheduler(
        model_dir,
        interleave=1,
        decodes=floor,
        target_ms=target_ms,
        async_scheduling=async_scheduling,
        spec_tokens=K,
    )
    # d0..d2 first, "long" joins once they decode.
    first = {k: v for k, v in reqs.items() if k != "long"}
    run = Run(s, first, True, depth=2 if async_scheduling else 1)
    run.clock = StepClock(s, run.dev, prefill_s, decode_s)
    run.depth = 1
    while not all(len(run.dev.seq.get(r, [])) > 60 for r in first):
        out = s.schedule()
        run.clock.start(out)
        ids, sampled, _ = run.dev.execute(out, check_drafts=not async_scheduling)
        run._deliver(out, ids, sampled)
    run.dev.prompt_len["long"] = reqs["long"][0]
    run.got["long"] = []
    s.add_request(make_request("long", *reqs["long"]))
    kinds = []
    while "long" in s.requests and s.requests["long"].num_output_tokens == 0:
        out = s.schedule()
        run.clock.start(out)
        ids, sampled, kind = run.dev.execute(out, check_drafts=not async_scheduling)
        kinds.append("P" if kind == "prefill" else "D")
        run._deliver(out, ids, sampled)
    kinds = kinds[kinds.index("P") :]
    assert kinds.count("P") == 4
    runs, cur = [], 0
    for k in kinds:
        if k == "D":
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    assert runs == [want] * 3, runs
    # Verify steps (more tokens than rows) went into the decode average, not the prefill one.
    assert run.dev.verify_steps > 0
    assert s._step_time_ema["prefill"] == pytest.approx(prefill_s)
    assert s._step_time_ema["decode"] == pytest.approx(decode_s)
    assert s._decode_tokens_ema == pytest.approx(2.0, abs=0.01)


@pytest.mark.parametrize(
    "tokens, drafts, want",
    [
        ({"a": 4, "b": 4}, {"a": [1, 2, 3], "b": [4, 5, 6]}, "decode"),  # verify rows
        ({"a": 2, "b": 3}, {"a": [1]}, "prefill"),  # a chunk row stays a prefill
        ({"a": 2, "b": 2}, {"a": [1]}, "prefill"),  # drafts are taken off once, not twice
        ({"a": 1, "b": 1}, None, "decode"),
        ({"a": 5}, {}, "prefill"),
    ],
)
def test_step_kind_takes_each_draft_off_the_count_once(model_dir, tokens, drafts, want):  # noqa: F811
    from types import SimpleNamespace

    s = make_scheduler(model_dir, interleave=1, target_ms=300, spec_tokens=K)
    out = SimpleNamespace(
        num_scheduled_tokens=tokens,
        total_num_scheduled_tokens=sum(tokens.values()),
        scheduled_spec_decode_tokens=drafts,
    )
    s._note_step_scheduled(out)
    assert s._pending_step_kinds[id(out)][0] == want

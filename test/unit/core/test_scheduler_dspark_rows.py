# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the scheduler shares the verify rows among the running requests (``VLLM_NEURON_DSPARK_ROWS``).

The tests drive a NeuronScheduler (real KV cache manager, a real DSpark speculative config) with a toy model. The
token after position ``i`` is ``f(i)``, whatever came before, so plain decode of a request is the stream
``f(L), f(L + 1), ...`` (L the prompt length). The toy drafter proposes K drafts after every step; request r gets
its first ``good[r]`` drafts right and the rest wrong. The toy target verifies the rows the scheduler sent exactly
as the greedy rejection sampler does: it accepts the drafts while they equal ``f`` and emits the accepted ones plus
one token.

What the tests hold the scheduler to, on every step:

* the rows of a verify step (the live requests' rows, one for each padding slot of the request bucket) fit a listed
  graph, and the (request bucket, graph) pair is one the warm-up compiles;
* drafts the scheduler sends are a prefix of what the drafter proposed, and what a request is accepted is
  ``min(drafts sent, good)``;
* after the step every decoding request holds one token not yet computed (rejected drafts rolled back, a request at a
  time);
* the output of every request equals plain decode.
"""

import pytest
from test_scheduler_dcp_prefix_align_spec import (  # noqa: F401  (fixtures and helpers of the same harness)
    K,
    _dcp_row_verify,
    make_request,
    make_scheduler,
    model_dirs,
    prompt,
)

from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from vllm_neuron.vllm.spec_decode import dspark_rows as dr


def f(i):
    return (i * 31 + 5) % 900 + 1


class Toy:
    def __init__(self, s, good=None, default_good=K):
        self.s = s
        self.good = good or {}
        self.default_good = default_good
        self.graphs = s._rows_graphs
        self.reachable = set(dr.reachable_graphs(K, self.graphs, s.num_seqs_buckets, s.max_num_seqs))
        self.out = {}
        self.proposed = {}  # rid -> the drafts proposed after the last step
        self.steps = []  # (n decode rows, drafts per request, graph rows, padded requests)
        self.by_req = []  # per decode step: {request id: drafts sent}
        self.fault = []  # what broke an invariant
        self.accepted = {}  # rid -> [(sent, accepted)]
        self.sched = []  # the scheduler outputs, one per step

    def add(self, rid, n, max_tokens, seed=None):
        self.s.add_request(make_request(rid, prompt(seed or len(rid) + n, n), max_tokens))

    def _good(self, rid):
        return self.good.get(rid, self.default_good)

    def step(self):
        s = self.s
        out = s.schedule()
        if out.total_num_scheduled_tokens == 0:
            return False
        computed = {nr.req_id: nr.num_computed_tokens for nr in out.scheduled_new_reqs}
        cached = out.scheduled_cached_reqs
        for rid, n in zip(cached.req_ids, cached.num_computed_tokens):
            computed[rid] = n
        drafts = out.scheduled_spec_decode_tokens or {}
        req_ids = list(out.num_scheduled_tokens)
        self.sched.append(out)
        in_prefill = {computed[r] < s.requests[r].num_prompt_tokens for r in req_ids}
        if len(in_prefill) == 2:  # a request computing its prompt (a last-token recompute too) beside decodes
            self.fault.append(("prefill beside decode", {r: out.num_scheduled_tokens[r] for r in req_ids}))
        decode_only = all(computed[r] >= s.requests[r].num_prompt_tokens for r in req_ids)
        if decode_only:
            sent = [len(drafts.get(r, ())) for r in req_ids]
            n = len(req_ids)
            bucket = dr.padded_requests(n, s.num_seqs_buckets)
            rows = bucket + sum(sent)
            graph = dr.graph_rows_for(rows, self.graphs)
            if sum(sent):
                if graph is None:
                    self.fault.append(("rows above the budget", rows, sent))
                elif (bucket, graph) not in self.reachable:
                    self.fault.append(("graph not warmed", bucket, graph))
            self.steps.append((n, sent, graph, bucket))
            self.by_req.append(dict(zip(req_ids, sent)))
        sampled = []
        for rid in req_ids:
            req = s.requests[rid]
            nsch = out.num_scheduled_tokens[rid]
            start = computed[rid]
            if start < req.num_prompt_tokens:
                sampled.append([f(req.num_prompt_tokens)] if start + nsch >= req.num_prompt_tokens else [])
                continue
            L = req.num_tokens
            d = list(drafts.get(rid, ()))
            assert nsch == 1 + len(d), (rid, nsch, len(d))
            if d and self.proposed.get(rid, [])[: len(d)] != d:
                self.fault.append(("drafts are not a prefix of the proposal", rid, d))
            a = 0
            while a < len(d) and d[a] == f(L + a):
                a += 1
            self.accepted.setdefault(rid, []).append((len(d), a))
            if a != min(len(d), self._good(rid)):
                self.fault.append(("accepted count", rid, len(d), a, self._good(rid)))
            sampled.append([f(L + j) for j in range(a + 1)])
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
        )
        for eco in s.update_from_output(out, mro).values():
            for o in eco.outputs:
                self.out.setdefault(o.request_id, []).extend(o.new_token_ids)
        live = [r for r in req_ids if r in s.requests]
        for rid in live:
            req = s.requests[rid]
            if req.num_computed_tokens >= req.num_prompt_tokens and req.num_computed_tokens != req.num_tokens - 1:
                self.fault.append(("rollback", rid, req.num_computed_tokens, req.num_tokens))
        props = []
        for rid in live:
            L = s.requests[rid].num_tokens
            g = self._good(rid)
            props.append([f(L + j) if j < g else 0 for j in range(K)])
            self.proposed[rid] = props[-1]
        s.update_draft_token_ids(DraftTokenIds(live, props))
        return True

    def run(self, until, limit=5000):
        for _ in range(limit):
            if until():
                return
            if not self.step() and not until():
                raise AssertionError("the scheduler has nothing to run")
        raise AssertionError("did not finish")

    def done(self, *rids):
        return lambda: all(r not in self.s.requests for r in rids)

    def expect_plain(self, rid, prompt_len, n):
        assert self.out[rid] == [f(prompt_len + i) for i in range(n)], rid


@pytest.fixture
def rows(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "16,32")


def test_greedy_output_is_plain_decode_with_different_draft_lengths(model_dirs, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "12")  # six requests in 8 slots: 4 draft rows, two requests plain
    s = make_scheduler(model_dirs)
    assert s._rows_graphs == (12,)
    good = {f"r{i}": g for i, g in enumerate([0, 1, 2, 3, 5, 7])}
    toy = Toy(s, good)
    for i in range(6):
        toy.add(f"r{i}", 40 + i, 30)
    toy.run(toy.done(*good))
    for i in range(6):
        toy.expect_plain(f"r{i}", 40 + i, 30)
    assert toy.fault == []
    # six requests share 12 rows (bucket 8: 8 slots + 4 drafts): the lengths differ inside one step
    mixed = [sent for _, sent, _, _ in toy.steps if len(set(sent)) > 1]
    assert mixed, toy.steps
    assert any(0 in sent and max(sent) > 0 for sent in mixed)  # one request decodes plain next to drafting ones


def test_rows_never_above_the_budget_and_every_graph_was_warmed(model_dirs, rows):
    s = make_scheduler(model_dirs)
    toy = Toy(s)
    for i in range(8):
        toy.add(f"q{i}", 30 + i, 25)
    toy.run(toy.done(*[f"q{i}" for i in range(8)]))
    assert toy.fault == []
    graphs_seen = {(b, g) for _, sent, g, b in toy.steps if sum(sent)}
    assert len(graphs_seen) >= 2, graphs_seen  # more than one graph was used
    for i in range(8):
        toy.expect_plain(f"q{i}", 30 + i, 25)


def test_requests_join_and_leave_while_others_decode(model_dirs, rows):
    s = make_scheduler(model_dirs)
    toy = Toy(s, {"a": 7, "b": 2, "c": 0, "d": 5, "e": 4})
    toy.add("a", 50, 60)
    toy.add("b", 51, 6)  # leaves early
    toy.run(lambda: len(toy.out.get("a", ())) >= 10)
    toy.add("c", 52, 20)  # joins while a decodes
    toy.add("d", 53, 8)
    toy.run(lambda: "b" not in s.requests and len(toy.out.get("c", ())) >= 5)
    toy.add("e", 54, 15)
    toy.run(toy.done("a", "b", "c", "d", "e"))
    assert toy.fault == []
    for rid, n, m in [("a", 50, 60), ("b", 51, 6), ("c", 52, 20), ("d", 53, 8), ("e", 54, 15)]:
        toy.expect_plain(rid, n, m)


def test_abort_leaves_the_others_untouched(model_dirs, rows):
    s = make_scheduler(model_dirs)
    toy = Toy(s, {"x": 3, "y": 6, "z": 1})
    for rid, n in [("x", 60), ("y", 61), ("z", 62)]:
        toy.add(rid, n, 40)
    toy.run(lambda: len(toy.out.get("y", ())) >= 9)
    s.finish_requests("y", RequestStatus.FINISHED_ABORTED)
    assert "y" not in s.requests
    toy.run(toy.done("x", "z"))
    assert toy.fault == []
    toy.expect_plain("x", 60, 40)
    toy.expect_plain("z", 62, 40)
    assert len(toy.out["y"]) < 40  # it was stopped


def test_rejected_drafts_roll_back_one_request_at_a_time(model_dirs, rows):
    """Request i is right for its first i drafts: the step ends with a different rollback for each."""
    s = make_scheduler(model_dirs)
    ids = [f"w{i}" for i in range(5)]
    toy = Toy(s, {rid: i for i, rid in enumerate(ids)})
    for i, rid in enumerate(ids):
        toy.add(rid, 70 + i, 20)
    toy.run(toy.done(*ids))
    assert toy.fault == []  # the rollback check ran after every step
    # requests were cut at different places: the steps rejected different numbers of drafts
    assert len({sent - a for rid in ids for sent, a in toy.accepted[rid]}) >= 3
    for i, rid in enumerate(ids):
        toy.expect_plain(rid, 70 + i, 20)


def test_more_requests_than_rows_leave_drafts_for_decode_plain_then_speculation_resumes(model_dirs, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "8")  # 8 requests fill all 8 rows: no draft fits
    s = make_scheduler(model_dirs)
    toy = Toy(s)
    # six leave early, two stay: once the bucket shrinks the survivors draft again
    for i in range(8):
        toy.add(f"p{i}", 40 + i, 30 if i < 6 else 90)
    toy.run(toy.done(*[f"p{i}" for i in range(8)]))
    assert toy.fault == []
    eight = [st for st in toy.steps if st[0] == 8]
    assert eight and all(sum(st[1]) == 0 for st in eight), toy.steps  # the full bucket: plain steps, no draft
    assert any(st[0] < 8 and sum(st[1]) > 0 for st in toy.steps)  # speculation came back once requests left
    for i in range(8):
        toy.expect_plain(f"p{i}", 40 + i, 30 if i < 6 else 90)


def test_a_request_whose_last_block_was_fully_accepted_goes_first(model_dirs, monkeypatch):
    """Eight requests share 4 draft rows: the two that accept every draft keep getting them, nobody starves."""
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "12")  # 8 request slots + 4 drafts
    s = make_scheduler(model_dirs)
    ids = [f"g{i}" for i in range(8)]
    toy = Toy(s, {rid: (K if rid in ("g5", "g6") else 0) for rid in ids})
    for rid in ids:
        toy.add(rid, 40, 40)
    toy.run(lambda: len([b for b in toy.by_req if len(b) == 8]) >= 12)
    assert toy.fault == []
    full = [b for b in toy.by_req if len(b) == 8]
    for b in full:
        assert sum(b.values()) <= 4  # the rows of the graph
    for b in full[2:12]:  # once the first block of each request has been judged
        assert b["g5"] >= 1 and b["g6"] >= 1, b
    for rid in ids:  # the others take turns on the remaining rows
        assert any(b[rid] > 0 for b in full[:6]), (rid, full[:6])




# --- a request that joins ----------------------------------------------------------------------------------------


def add_recompute(toy, rid, n, max_tokens, seed):
    """A waiting request whose KV is all there but its last token (a finished load from the host tier, or a full
    prefix hit): the base scheduler gives it one token to compute, and pads that to 1 + K rows beside decodes."""
    toy.add(rid, n, max_tokens, seed=seed)
    toy.s.requests[rid].num_computed_tokens = n - 1


def seven_decoding(model_dirs, order="fcfs"):
    s = make_scheduler(model_dirs)
    s.waiting_order = order
    toy = Toy(s)
    ids = [f"d{i}" for i in range(7)]  # seven requests: with 16 or 32 rows the verify step is already cut to fit
    for i, rid in enumerate(ids):
        toy.add(rid, 40 + i, 80)
    toy.run(lambda: all(len(toy.out.get(r, ())) >= 4 for r in ids))
    return s, toy, ids


@pytest.mark.parametrize("order", ["fcfs", "hit_first"])
def test_a_one_token_recompute_joins_alone_never_beside_a_verify_step(model_dirs, rows, order):
    """_share_verify_rows plans the running requests only. The base scheduler pads a joining one-token recompute to
    1 + K placeholder rows when it runs beside decodes, which the plan does not hold. NeuronScheduler._schedule hides
    the decodes in the step that admits a waiter (branch 3.2), so the request runs alone and its padding is dropped
    (_drop_lone_spec_padding): no step mixes the two."""
    s, toy, ids = seven_decoding(model_dirs, order)
    seen = len(toy.sched)
    add_recompute(toy, "hit", 257, 12, seed=3)
    toy.run(toy.done("hit"))
    joined = [o for o in toy.sched[seen:] if "hit" in o.num_scheduled_tokens]
    assert joined and dict(joined[0].num_scheduled_tokens) == {"hit": 1}, joined[0].num_scheduled_tokens
    assert not joined[0].scheduled_spec_decode_tokens
    assert toy.fault == []
    toy.run(toy.done(*ids))
    toy.expect_plain("hit", 257, 12)
    for i, rid in enumerate(ids):
        toy.expect_plain(rid, 40 + i, 80)


def test_the_check_sees_a_waiter_that_joins_beside_decodes(model_dirs, rows, monkeypatch):
    """The test above is not vacuous: when the decodes are kept (what a pure KV consumer does for a pull), the same
    request joins the verify step padded to 1 + K rows, and the check reports it."""
    s, toy, ids = seven_decoding(model_dirs)
    monkeypatch.setattr(s, "_is_async_kv_pull", lambda request: True)
    s._skip_decode_holdback = True
    seen = len(toy.sched)
    add_recompute(toy, "hit", 257, 12, seed=3)
    toy.step()
    joined = toy.sched[seen]
    assert joined.num_scheduled_tokens["hit"] == 1 + K and len(joined.num_scheduled_tokens) > 1
    assert any(fault[0] == "prefill beside decode" for fault in toy.fault)


def test_the_decode_holdback_skip_is_off_with_the_row_budget(monkeypatch):
    """A pure KV consumer keeps its decodes beside a joining request; with the row budget that is the step above."""
    from types import SimpleNamespace

    from vllm_neuron.vllm.core.scheduler import skip_decode_holdback

    consumer = SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
    both = SimpleNamespace(is_kv_consumer=True, is_kv_producer=True)
    assert skip_decode_holdback(consumer, ()) is True
    assert skip_decode_holdback(consumer, (32, 64)) is False
    assert skip_decode_holdback(both, ()) is False
    assert skip_decode_holdback(None, ()) is False


def test_drafts_cut_for_a_request_the_step_leaves_out_come_back(model_dirs, rows):
    """The plan cuts every running request's drafts, but the base scheduler may not reach the last requests (the
    token budget runs out). Nothing proposes for a request that did not run, so it would carry the cut list on."""
    s, toy, ids = seven_decoding(model_dirs)
    assert all(len(s.requests[r].spec_token_ids) == K for r in ids)
    s.max_num_scheduled_tokens = 12  # the first request or two use it up
    out = s.schedule()
    left_out = [r for r in ids if r not in out.num_scheduled_tokens]
    assert left_out and len(left_out) < len(ids)
    for r in left_out:
        assert len(s.requests[r].spec_token_ids) == K, (r, s.requests[r].spec_token_ids)
    for r in out.num_scheduled_tokens:  # the ones that ran gave their drafts to the step
        assert not s.requests[r].spec_token_ids

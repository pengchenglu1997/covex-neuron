# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the DSpark row budget (``VLLM_NEURON_DSPARK_ROWS``): the sharing rule, the graphs a server can
reach, the layout of one step, and the runner's step builders.

A verify step has a fixed number of rows (one graph for each listed count). The rows are shared among the running
requests: the same number of drafts each while they fit, else the requests whose last block was fully accepted first.
"""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_neuron.nn.rejection_sampler import rejection_sampler
from vllm_neuron.vllm.spec_decode import dspark_rows as dr
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin

K = 7
GRAPHS = (32, 64, 128)
BUCKETS = (1, 2, 4, 8, 16, 32, 64)


# --- parse ---------------------------------------------------------------------------------------------------


def test_parse_rows():
    assert dr.parse_rows("") == ()
    assert dr.parse_rows(" 32, 64,128 ") == (32, 64, 128)
    for bad in ("32,16", "32,32", "abc", "0,32", "1", "32,256", "-4"):
        with pytest.raises(ValueError):
            dr.parse_rows(bad)


# --- sharing rule --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "caps, free, expect",
    [
        ([7, 7, 7], 30, [7, 7, 7]),
        ([7, 7, 7, 7], 10, [4, 2, 2, 2]),
        ([7, 7, 7, 7], 4, [1, 1, 1, 1]),
        ([7, 7, 7, 7, 7, 7], 26, [6, 4, 4, 4, 4, 4]),
        ([7, 7, 7], 2, [1, 1, 0]),
        ([0, 7, 2], 6, [0, 4, 2]),
        ([7, 7], 0, [0, 0]),
        ([], 5, []),
    ],
)
def test_share_rows_examples(caps, free, expect):
    assert dr.share_rows(caps, free) == expect


def test_share_rows_properties():
    """Never above the cap or the rows; no row left while someone can still take one; levels differ by one."""
    for caps in itertools.product([0, 1, 3, 7], repeat=4):
        for free in range(0, 30):
            got = dr.share_rows(list(caps), free)
            assert all(0 <= g <= c for g, c in zip(got, caps))
            assert sum(got) <= free
            assert sum(got) == min(free, sum(caps))
            # of two requests with the same cap the better ranked (earlier) one never gets less
            for (g1, c1), (g2, c2) in itertools.combinations(list(zip(got, caps)), 2):
                assert c1 != c2 or g1 >= g2
            if sum(caps) <= free:
                assert got == list(caps)


# --- plan: the budget -----------------------------------------------------------------------------------------


def rows_of(plan, n):
    return n + sum(plan.drafts) + (plan.padded_reqs - n)


def test_plan_examples():
    p = dr.plan_step([7], K, GRAPHS, BUCKETS)
    assert (p.graph_rows, p.padded_reqs, p.drafts) == (32, 1, (7,))
    p = dr.plan_step([7] * 24, K, GRAPHS, BUCKETS)
    assert (p.graph_rows, p.padded_reqs) == (128, 32)
    assert sum(p.drafts) + 32 == 128 and set(p.drafts) == {4}
    # more requests than rows leave a draft for: the plain decode step
    assert dr.plan_step([7] * 40, K, (64,), (64,)) is None
    # nothing drafted yet
    assert dr.plan_step([0, 0], K, GRAPHS, BUCKETS) is None


def test_plan_rows_never_above_the_budget():
    """Every request count, every draft supply: the step fits its graph, the graph is a listed one."""
    rng = np.random.default_rng(0)
    for graphs in [(32, 64, 128), (16,), (12, 40), (64,)]:
        for n in range(1, 70):
            for _ in range(6):
                avail = rng.integers(0, K + 1, size=n).tolist()
                plan = dr.plan_step(avail, K, graphs, BUCKETS)
                if plan is None:
                    continue
                assert plan.graph_rows in graphs
                assert rows_of(plan, n) <= plan.graph_rows, (n, avail, plan)
                assert plan.padded_reqs >= n
                assert all(0 <= d <= min(K, a) for d, a in zip(plan.drafts, avail))
                assert sum(plan.drafts) > 0


def test_plan_equal_while_they_fit_and_rank_when_they_do_not():
    g = (12,)
    # 8 requests, 12 rows: 4 free rows, so four drafts of one; the first in rank order take them
    p = dr.plan_step([7] * 8, K, g, (8,), rank=[5, 6, 7, 0, 1, 2, 3, 4])
    assert [i for i, d in enumerate(p.drafts) if d] == [0, 5, 6, 7]  # rank order: 5, 6, 7, then 0
    # all fit: ranks do not matter, everyone takes what it has
    p = dr.plan_step([2, 3], K, (32,), (2,), rank=[1, 0])
    assert p.drafts == (2, 3)


def test_plan_takes_the_smallest_graph_that_holds_the_step():
    assert dr.plan_step([7] * 4, K, GRAPHS, BUCKETS).graph_rows == 32  # 4 + 28 = 32
    assert dr.plan_step([7] * 5, K, GRAPHS, BUCKETS).graph_rows == 64  # bucket 8: 8 + 35 = 43
    assert dr.plan_step([1] * 5, K, GRAPHS, BUCKETS).graph_rows == 32  # bucket 8: 8 + 5 = 13


# --- reachable graphs -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("graphs", [(32, 64, 128), (16, 32), (24,), (40, 80, 128)])
def test_every_step_the_scheduler_can_plan_is_warmed(graphs):
    """Whatever the draft supply, the (request bucket, graph rows) of a planned step is in the warm-up list."""
    max_seqs = 40
    buckets = (1, 2, 4, 8, 16, 32, 40)
    warmed = set(dr.reachable_graphs(K, graphs, buckets, max_seqs))
    rng = np.random.default_rng(1)
    seen = set()
    for n in range(1, max_seqs + 1):
        for trial in range(40):
            avail = rng.integers(0, K + 1, size=n).tolist() if trial else [K] * n
            plan = dr.plan_step(avail, K, graphs, buckets)
            if plan is not None:
                seen.add((plan.padded_reqs, plan.graph_rows))
                assert (plan.padded_reqs, plan.graph_rows) in warmed, (n, avail, plan)
    assert seen  # the test saw steps


def test_reachable_graphs_example_and_no_waste():
    got = dr.reachable_graphs(K, GRAPHS, (1, 2, 4, 8, 16, 32), 32)
    assert got == [(1, 32), (2, 32), (4, 32), (8, 32), (8, 64), (16, 32), (16, 64), (16, 128), (32, 64), (32, 128)]
    # a bucket with no free row never holds a draft: no graph for it
    assert dr.reachable_graphs(K, (32,), (1, 32, 64), 64) == [(1, 32)]


# --- layout --------------------------------------------------------------------------------------------------


def test_layout_example():
    lay = dr.build_layout([2, 0, 1], 4, 12)
    assert lay.row_req.tolist() == [0, 0, 0, 1, 2, 2, 3, 3, 3, 3, 3, 3]
    assert lay.num_draft.tolist() == [2, 0, 1, 0]
    assert lay.cu_draft.tolist() == [2, 2, 3, 3]
    assert lay.bonus.tolist() == [2, 3, 5, 6]
    assert lay.live_rows == 3 + 3
    with pytest.raises(ValueError):
        dr.build_layout([7, 7], 2, 10)  # 16 rows do not fit 10


def test_layout_shapes_depend_on_the_graph_only():
    a = dr.build_layout([3, 1], 4, 16)
    b = dr.build_layout([0, 0], 4, 16)
    for name in ("row_req", "num_draft", "cu_draft", "cu_sampled", "bonus", "target"):
        assert getattr(a, name).shape == getattr(b, name).shape, name


class Fake(DSparkRowsRunnerMixin):
    def __init__(self, k=K, graphs="32,64,128", buckets=(1, 2, 4, 8, 16, 32)):
        self.speculative_config = SimpleNamespace(num_speculative_tokens=k, method="dspark")
        self.neuron_config = SimpleNamespace(num_seqs_buckets=list(buckets))
        self._rows_graphs_cache = dr.parse_rows(graphs)
        self.input_batch = SimpleNamespace(
            block_table=SimpleNamespace(
                block_tables=[SimpleNamespace(slot_mapping=SimpleNamespace(np=np.arange(1, 257, dtype=np.int64)))]
            )
        )


def test_rejection_sampler_on_a_ragged_step():
    """Requests with 3, 0, 1 and 7 drafts on one graph: accepted tokens and bonus tokens land on the right rows."""
    f = Fake()
    drafts = [3, 0, 1, 7]
    lay = dr.build_layout(drafts, 4, 32)
    # input ids: [last, d1.., last, last, d1, last, d1..d7]
    ids, row = [], 0
    expect = []
    target = np.zeros(32, dtype=np.int64)
    for i, d in enumerate(drafts):
        base = 100 * (i + 1)
        ids += [base] + [base + 1 + j for j in range(d)]
        # request i's target row j predicts the token after row j: draft j matches for j < good, else wrong
        good = [3, 0, 0, 5][i]
        for j in range(d + 1):
            target[row + j] = base + 1 + j if j < good or j == d else 7777
        # accepted: first `good` drafts then the target token at the first reject (or the bonus)
        acc = [base + 1 + j for j in range(min(good, d))]
        acc.append(target[row + min(good, d)])
        expect.append(acc)
        row += d + 1
    md = f._rows_spec_metadata(lay, torch.tensor(ids, dtype=torch.int32))
    assert md.max_spec_len == K
    assert md.logits_indices.shape[0] == 32
    out = rejection_sampler(md, torch.from_numpy(target))
    assert out.shape == (4, K + 1)
    for i, exp in enumerate(expect):
        got = [t for t in out[i].tolist() if t >= 0]
        assert got == [int(x) for x in exp], (i, got, exp)


def test_spec_metadata_has_fixed_shapes_per_graph():
    f = Fake()
    a = f._rows_spec_metadata(dr.build_layout([3, 1], 4, 16), torch.arange(6, dtype=torch.int32))
    b = f._rows_spec_metadata(dr.build_layout([0, 0], 4, 16), torch.arange(2, dtype=torch.int32))
    for name in ("draft_token_ids", "cu_num_draft_tokens", "cu_num_sampled_tokens", "target_logits_indices",
                 "bonus_logits_indices", "logits_indices"):
        assert getattr(a, name).shape == getattr(b, name).shape, name
    assert a.max_spec_len == b.max_spec_len == K


# --- runner step builders ---------------------------------------------------------------------------------------


def test_plan_step_of_the_runner():
    f = Fake()
    assert f._rows_plan_step(np.array([1, 1]), 2, False, False) is None  # no drafts: the plain step
    assert f._rows_step is None
    lay = f._rows_plan_step(np.array([4, 1, 8]), 4, True, False)
    assert lay.graph_rows == 32 and lay.padded_reqs == 4
    assert lay.num_draft.tolist() == [3, 0, 7, 0]
    assert f._rows_step is lay
    assert f._rows_plan_step(np.array([4]), 1, True, True) is None  # a prefill step is not a verify step
    assert f._rows_step is None
    with pytest.raises(RuntimeError, match="needs more rows"):
        f._rows_plan_step(np.array([8] * 20), 32, True, False)  # 32 + 140 rows


def test_slot_mapping_after_the_live_rows_goes_to_the_null_block():
    f = Fake()
    lay = f._rows_plan_step(np.array([3, 2]), 4, True, False)  # 5 live rows, 4 slots, 32 rows
    total = f._rows_pad_slot_mapping(lay, 0)
    sm = f.input_batch.block_table.block_tables[0].slot_mapping.np
    assert total == 32
    assert (sm[:5] != 0).all() and (sm[5:32] == 0).all() and sm[32] != 0


def test_params_follow_the_rows():
    f = Fake()
    lay = f._rows_plan_step(np.array([3, 1]), 4, True, False)
    md = f._rows_spec_metadata(lay, torch.arange(4, dtype=torch.int32))
    params = torch.tensor([[0, 1.0, 0.5], [0, 1.0, 0.7], [0, 1.0, 0.9], [0, 1.0, 1.1]])
    out = f._rows_replicate_params(params, md)
    assert out.shape == (32, 3)
    assert out[:, 2].tolist()[:4] == pytest.approx([0.5, 0.5, 0.5, 0.7])
    assert out[:, 2].tolist()[4:6] == pytest.approx([0.9, 1.1])
    assert f._rows_replicate_params(params, SimpleNamespace()) is None


def test_graphs_of_a_bucket_and_plain_only_buckets():
    f = Fake(graphs="32,64", buckets=(1, 8, 16, 32, 64))
    assert f._rows_graphs_for_bucket(1) == [32]
    assert f._rows_graphs_for_bucket(8) == [32, 64]
    assert f._rows_graphs_for_bucket(16) == [32, 64]
    assert f._rows_graphs_for_bucket(32) == [64]
    assert f._rows_graphs_for_bucket(64) == []
    assert [f._rows_plain_only(b) for b in (16, 32, 64)] == [False, False, True]


# --- the switch: platform and compile-cache key ----------------------------------------------------------------------


def _server(max_num_seqs, rows="32,64,128", async_scheduling=False, dp=1, method="dspark"):
    spec = SimpleNamespace(
        method=method,
        num_speculative_tokens=8,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(block_size=8)),
    )
    return SimpleNamespace(
        speculative_config=spec,
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs, async_scheduling=async_scheduling),
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        additional_config={"neuron_config": {}},
    )


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("VLLM_NEURON_DSPARK_ROWS", "VLLM_NEURON_DSPARK_K_TABLE", "VLLM_NEURON_DSPARK_VERIFY_BUCKETS"):
        monkeypatch.delenv(name, raising=False)


def test_the_platform_keeps_k_whatever_max_num_seqs_when_rows_are_on(monkeypatch, clean_env):
    from vllm_neuron.vllm.platform import NeuronPlatform

    server = _server(64)  # 64 x 9 rows would lower K to 3 without the row budget
    NeuronPlatform._fit_dspark_draft_length(server)
    assert server.speculative_config.num_speculative_tokens == 3
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64,128")
    server = _server(64)
    NeuronPlatform._fit_dspark_draft_length(server)
    assert server.speculative_config.num_speculative_tokens == 8


@pytest.mark.parametrize(
    "kwargs, env, match",
    [
        (dict(async_scheduling=True), {}, "synchronous"),
        (dict(dp=2), {}, "data parallelism"),
        (dict(method="eagle3"), {}, "method dspark"),
        ({}, {"VLLM_NEURON_DSPARK_K_TABLE": "default"}, "replaces VLLM_NEURON_DSPARK_K_TABLE"),
        ({}, {"VLLM_NEURON_DSPARK_ROWS": "32,256"}, "at most 128"),
    ],
)
def test_the_platform_refuses_what_the_row_budget_cannot_run_with(monkeypatch, clean_env, kwargs, env, match):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match=match):
        dr.validate_config(_server(8, **kwargs))


def test_off_means_off(monkeypatch, clean_env):
    assert dr.validate_config(_server(8, async_scheduling=True)) is False  # not asked for: nothing is checked
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64")
    assert dr.validate_config(_server(8)) is True


def test_the_row_list_enters_the_compile_cache_key(monkeypatch, clean_env):
    import vllm_neuron.vllm.inductor_cache as IC

    for name in ("VLLM_NEURON_ERGO_HEAD_ROWS", "VLLM_NEURON_ERGO_ROUTE_LOCAL", "VLLM_NEURON_ERGO_EMBED_DTYPE",
                 "VLLM_NEURON_ERGO_VERIFY_ATTN"):
        monkeypatch.delenv(name, raising=False)
    for name, value in dict(
        _collect_buckets={"b": [1]}, _kv_cache_sizing={}, _prefix_match_unit=128, _platform_target="trn2",
        _compiler_options={}, _versions={}, _neff_cache_dir="",
    ).items():
        monkeypatch.setattr(IC, name, lambda *a, _v=value, **k: _v)

    def key(rows, k=7, method="dspark"):
        if rows is None:
            monkeypatch.delenv("VLLM_NEURON_DSPARK_ROWS", raising=False)
        else:
            monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", rows)
        spec = SimpleNamespace(method=method, num_speculative_tokens=k)
        inputs = IC.build_fingerprint_inputs(SimpleNamespace(compute_hash=lambda: "h", speculative_config=spec), None)
        return inputs, IC.compute_fingerprint(inputs)

    base_inputs, base = key(None)
    assert "model_switches" not in base_inputs  # off: the key does not change
    on, a = key("32,64,128")
    _, b = key("32,64")
    _, c = key("32,64,128", k=3)
    assert on["model_switches"]["VLLM_NEURON_DSPARK_ROWS"] == "32,64,128"
    assert len({base, a, b, c}) == 4
    assert key("32,64,128", method="eagle3")[1] == base  # only DSpark has row graphs


def test_only_the_step_just_planned_gets_the_row_to_slot_tensor():
    """Metadata of another step (jump-forward, warm-up) must not pick up the layout of an earlier verify step."""
    f = Fake()
    lay = f._rows_plan_step(np.array([3, 2]), 4, True, False)  # 32 rows
    got = f._rows_row_req_for(lay.graph_rows, "cpu")
    assert got is not None and got.tolist() == lay.row_req.tolist()
    assert f._rows_row_req_for(8, "cpu") is None  # a step of other rows (the layout is stale for it)
    f._rows_plan_step(np.array([1, 1]), 4, False, False)  # a plain step clears the layout
    assert f._rows_row_req_for(lay.graph_rows, "cpu") is None


# --- the graphs the start compiles in parallel are the graphs the warm-up runs -------------------------------------


class TraceRunner(Fake):
    """A runner whose graph builders only record what they were asked for."""

    drafter = SimpleNamespace(warmup="drafter.warmup")

    def __init__(self, k=K, graphs="32,64,128", buckets=(1, 2, 4, 8, 16, 32), pack=1):
        super().__init__(k=k, graphs=graphs, buckets=buckets)
        self._pack = pack

    def _drafter_prefill_slots(self):
        return max(1, self._pack)

    def _build_decode_synthetic_inputs(self, batch_size, context_len=256, spec_decode_enabled=False,
                                       decode_token_threshold=None, ctx_bucket=None, device=None,
                                       compiled_graph_input=False, null_kv=False, rows_graph=None):
        tokens = batch_size * (1 + self._rows_k()) if spec_decode_enabled else batch_size
        return {"batch": batch_size, "ctx": ctx_bucket, "spec": spec_decode_enabled,
                "tokens": rows_graph if rows_graph is not None else tokens}

    def _build_warmup_attention_metadata(self, num_tokens, num_reqs, ctx_bucket=None, device=None, rows_layout=None,
                                         **_):
        return {"tokens": num_tokens, "reqs": num_reqs, "ctx": ctx_bucket,
                "layout_rows": None if rows_layout is None else rows_layout.graph_rows}

    def _build_prefill_synthetic_inputs(self, bucket_size, kv_seg_size, device=None):
        return {"attn_metadata": {"prefill": bucket_size, "kv": kv_seg_size}}


def _worker(runner):
    import types

    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    w = NeuronWorker.__new__(NeuronWorker)
    w.model_runner = runner
    w.vllm_config = SimpleNamespace(use_v2_model_runner=False)
    w._build_trace_job = types.MethodType(lambda self, inp, **kw: ("target", inp), w)
    return w


def _warmup_shapes(runner, batch_size, ctx_bucket):
    """What runner.warmup_decode runs for a bucket beside the plain graphs: target kwargs and drafter calls."""
    targets, drafts = [], []
    runner._rows_run_variants(
        batch_size, 256, ctx_bucket, None, targets.append, lambda n, md, rows: drafts.append((n, batch_size, md, rows))
    )
    return targets, drafts


@pytest.mark.parametrize("k", [7, 8])
@pytest.mark.parametrize("graphs", ["32,64,128", "16"])
def test_trace_jobs_are_the_shapes_the_warmup_runs(k, graphs):
    runner = TraceRunner(k=k, graphs=graphs, buckets=BUCKETS[:-1] + (32,))
    buckets = [1, 2, 4, 8, 16, 32]
    decode_targets = [(b, ctx) for b in buckets for ctx in (4096, 8192)]
    worker = _worker(runner)
    jobs = worker._build_decode_trace_jobs(decode_targets)
    spec_jobs = sorted((j[1]["batch"], j[1]["ctx"], j[1]["tokens"]) for j in jobs if j[1]["spec"])
    plain_jobs = sorted((j[1]["batch"], j[1]["ctx"], j[1]["tokens"]) for j in jobs if not j[1]["spec"])
    want_spec, want_draft = [], []
    for b, ctx in decode_targets:
        targets, drafts = _warmup_shapes(runner, b, ctx)
        want_spec += [(t["batch"], t["ctx"], t["tokens"]) for t in targets]
        want_draft += [(n, r, md, rows) for n, r, md, rows in drafts]
    assert spec_jobs == sorted(want_spec)
    assert plain_jobs == sorted((b, ctx, b) for b, ctx in decode_targets)  # the one plain graph of each target
    assert want_spec  # the comparison saw verify graphs

    drafter_jobs = worker._build_drafter_trace_jobs([], decode_targets)
    got_draft = sorted(
        (j[1]["num_tokens"], j[1]["num_reqs"], j[1]["attn_metadata"]["ctx"], j[1]["spec_rows"],
         j[1]["attn_metadata"]["layout_rows"]) for j in drafter_jobs
    )
    assert got_draft == sorted((n, r, md["ctx"], rows, md["layout_rows"]) for n, r, md, rows in want_draft)
    # the plain-only buckets (no free row beside the largest graph) have the drafter's plain graph and no verify graph
    top = runner._rows_graphs_cfg()[-1]
    assert {(j[1]["num_tokens"], j[1]["spec_rows"]) for j in drafter_jobs if j[1]["num_reqs"] >= top} == {
        (b, False) for b in buckets if b >= top
    }


@pytest.mark.parametrize("k", [7, 8])
def test_every_bucket_up_to_32_has_exactly_the_warmups_graphs(k):
    """The old list named 256 and 288 rows for bucket 32; with the list 32,64,128 no graph is above 128 rows."""
    runner = TraceRunner(k=k)
    worker = _worker(runner)
    jobs = worker._build_decode_trace_jobs([(b, 4096) for b in range(1, 33)])
    assert max(j[1]["tokens"] for j in jobs) <= 128


def test_the_xla_route_extracts_the_same_drafter_graphs():
    runner = TraceRunner()
    worker = _worker(runner)
    calls = []
    runner.drafter = SimpleNamespace(
        warmup="drafter.warmup", graph_extract=lambda **kw: calls.append(kw)
    )
    decode_targets = [(1, 4096), (8, 4096), (32, 4096)]
    worker._extract_decode_drafter_graphs(decode_targets)
    jobs = worker._build_drafter_trace_jobs([], decode_targets)
    key = lambda kw: (kw["num_tokens"], kw["num_reqs"], kw["attn_metadata"]["layout_rows"], kw["spec_rows"])
    assert sorted(map(key, calls)) == sorted(key(j[1]) for j in jobs)
    worker._extract_prefill_drafter_graphs([(512, 0)])
    assert calls[-1]["num_reqs"] == 1


@pytest.mark.parametrize("pack", [1, 4])
def test_drafter_prefill_job_has_the_slots_of_the_warmup(pack):
    runner = TraceRunner(pack=pack)
    worker = _worker(runner)
    jobs = worker._build_drafter_trace_jobs([(512, 0), (1024, 0)], [])
    assert [(j[1]["num_tokens"], j[1]["num_reqs"]) for j in jobs] == [(1024, pack), (512, pack)]
    calls = []
    runner.drafter = SimpleNamespace(warmup="w", graph_extract=lambda **kw: calls.append(kw))
    worker._extract_prefill_drafter_graphs([(512, 0)])
    assert calls[0]["num_reqs"] == pack


def test_switch_off_keeps_the_jobs_as_they_were():
    runner = TraceRunner(graphs="")
    worker = _worker(runner)
    targets = [(1, 4096), (8, 8192)]
    jobs = worker._build_decode_trace_jobs(targets)
    got = [(j[1]["batch"], j[1]["spec"], j[1]["tokens"]) for j in jobs]
    assert got == [(8, True, 64), (8, False, 8), (1, True, 8), (1, False, 1)]
    drafter_jobs = worker._build_drafter_trace_jobs([(512, 0)], targets)
    assert [j[1] for j in drafter_jobs] == [
        {"num_tokens": 512, "num_reqs": 1, "attn_metadata": {"prefill": 512, "kv": 0}},
        {"num_tokens": 64, "num_reqs": 8, "attn_metadata": {"tokens": 64, "reqs": 8, "ctx": 8192, "layout_rows": None}},
        {"num_tokens": 8, "num_reqs": 1, "attn_metadata": {"tokens": 8, "reqs": 1, "ctx": 4096, "layout_rows": None}},
    ]

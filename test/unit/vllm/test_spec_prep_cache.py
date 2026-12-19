# SPDX-License-Identifier: Apache-2.0
"""``VLLM_NEURON_SPEC_PREP_CACHE``: the input preparation of a DSpark verify step gives the old tensors.

The real ``NeuronModelRunner._prepare_model_input`` runs on CPU over a real persistent batch (block tables,
slot mappings, token rows). Two runners get the same steps, one with the switch off and one with it on, and every
tensor of every step is compared for equal values, dtype and shape. The steps have requests joining and leaving (the
batch is condensed), blocks added and, for the sliding-window groups, dropped, draft counts that change from step to
step, and a context that crosses from one decode context bucket to the next.

A cache that is made stale on purpose must fail the same comparison (the two ``stale`` tests).

    pytest test/unit/vllm/test_spec_prep_cache.py
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec
from vllm.v1.worker.gpu_input_batch import CachedRequestState

from vllm_neuron import envs
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker import dspark_rows_runner as drr
from vllm_neuron.vllm.worker import neuron_model_runner as nmr
from vllm_neuron.vllm.worker.neuron_input_batch import NeuronInputBatch

ENV = "VLLM_NEURON_SPEC_PREP_CACHE"
DCP = 8
SBLOCK, GBLOCK = 16, 32
WINDOW = 128
MAX_LEN = 8192
SLOTS = 8
K = 3
ROWS = (8, 16)
BUCKETS = [1024, 4096]
N_SWA = 3


@pytest.fixture(autouse=True)
def lnc2(monkeypatch):
    monkeypatch.setattr(nmr, "get_logical_nc_config", lambda: 2)
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", ",".join(str(r) for r in ROWS))
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(DEMAND, raising=False)


def make_runner():
    """A runner of the 12-17 layout in small: three sliding-window groups (block 16) and one DCP-sharded global group."""
    sw = SlidingWindowSpec(
        block_size=SBLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=WINDOW, dcp_sharded=False
    )
    gl = FullAttentionSpec(block_size=GBLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    specs = [KVCacheGroupSpec([f"layers.{g}.{i}.attn" for i in range(2)], sw) for g in range(N_SWA)]
    specs.append(KVCacheGroupSpec([f"layers.g.{i}.attn" for i in range(2)], gl))
    widths = []
    for s in specs:
        bs = s.kv_cache_spec.block_size
        n = -(-MAX_LEN // (bs * (DCP if isinstance(s.kv_cache_spec, FullAttentionSpec) else 1)))
        a = 128 // bs
        widths.append(-(-n // a) * a)
    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r.device = "cpu"
    r.max_model_len = MAX_LEN
    r.max_num_reqs = SLOTS
    r.vocab_size = 262144
    r.max_num_batched_tokens = 1024
    r.cp_world_size = DCP
    r._dcp_size = DCP
    r._cp_rank = 1
    r.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=K)
    r.drafter = None
    r.is_dflash_spec = False
    r._pack = 1
    r.uses_mrope = False
    r.mm_encoder_only = False
    r.supports_mm_inputs = False
    r.encoder_cache = None
    r.enable_prompt_embeds = False
    r._is_synthetic_model = False
    r.use_async_scheduling = False
    r.lora_enabled = False
    r._kv_snapshot_enabled = False
    r.requests = {}
    r._dp_padding_cache = None
    r._jf_active_tokens = None
    r.arange_np = np.arange(max(SLOTS + 1, MAX_LEN, 1024), dtype=np.int64)
    r.vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(data_parallel_size=1, enable_expert_parallel=False),
        cache_config=SimpleNamespace(block_size=GBLOCK),
    )
    r.neuron_config = SimpleNamespace(
        max_jump_forward_tokens=0,
        num_seqs_buckets=[SLOTS],
        decode_context_length_buckets=list(BUCKETS),
        decode_grid_buckets=None,
        kv_segment_size_buckets=None,
        enable_structured_outputs=False,
    )
    r.kv_cache_config = SimpleNamespace(kv_cache_groups=specs)
    r.input_batch = NeuronInputBatch(
        max_num_reqs=SLOTS,
        max_model_len=MAX_LEN,
        max_num_batched_tokens=1024,
        device=torch.device("cpu"),
        vocab_size=262144,
        block_sizes=[s.kv_cache_spec.block_size for s in specs],
        max_num_blocks_per_req=widths,
        logitsprocs=None,
        logitsprocs_need_output_token_ids=False,
        is_pooling_model=False,
    )
    r._block_table_groups = {}
    r._constant_tensors = {}
    r._swa_groups = {}
    r._rows_step = None
    return r


class Sim:
    """One runner and the steps of a serving run: requests join and leave, accept tokens, grow blocks."""

    def __init__(self, runner, seed=0):
        self.r = runner
        self.rng = np.random.default_rng(seed)
        self.next_id = 0
        self.blocks_used = 10

    def _alloc(self, n):
        out = list(range(self.blocks_used, self.blocks_used + n))
        self.blocks_used += n
        return out

    @staticmethod
    def _span(spec):
        return spec.block_size * (DCP if isinstance(spec, FullAttentionSpec) else 1)

    def add(self, ctx_len):
        rid = f"r{self.next_id}"
        self.next_id += 1
        sp = SamplingParams(ignore_eos=True, max_tokens=64)
        sp.update_from_generation_config({}, 0)
        blocks = tuple(
            self._alloc(-(-(ctx_len + 8) // self._span(g.kv_cache_spec))) for g in self.r.kv_cache_config.kv_cache_groups
        )
        prompt = [(self.next_id * 31 + j * 7) % 250000 + 1 for j in range(min(ctx_len, 64))]
        st = CachedRequestState(
            req_id=rid,
            prompt_token_ids=prompt,
            mm_features=[],
            sampling_params=sp,
            generator=None,
            block_ids=blocks,
            num_computed_tokens=ctx_len,
            output_token_ids=[],
            pooling_params=None,
        )
        self.r.input_batch.add_request(st)
        self.r.requests[rid] = SimpleNamespace(num_computed_tokens=ctx_len, num_prompt_tokens=len(prompt))
        self.r.input_batch.refresh_metadata()
        return rid

    def remove(self, rid):
        self.r.input_batch.remove_request(rid)
        self.r.requests.pop(rid, None)
        self.r.input_batch.condense()
        self.r.input_batch.refresh_metadata()

    def advance(self, rid, n):
        """The request accepted ``n`` tokens: a block is added when needed; a window group drops the blocks it left."""
        ib = self.r.input_batch
        i = ib.req_id_to_index[rid]
        ib.num_computed_tokens_cpu[i] += n
        ctx = int(ib.num_computed_tokens_cpu[i])
        for gi, g in enumerate(self.r.kv_cache_config.kv_cache_groups):
            table = ib.block_table.block_tables[gi]
            span = self._span(g.kv_cache_spec)
            have = int(table.num_blocks_per_row[i])
            want = -(-(ctx + 8) // span)
            if want > have:
                table.append_row(self._alloc(want - have), i)
            if isinstance(g.kv_cache_spec, SlidingWindowSpec):
                dropped = max(0, (ctx - 2 * WINDOW) // span)
                table.block_table.np[i, :dropped] = 0  # the null block

    def sched(self, drafts):
        """A verify step: each live request schedules its last token and ``drafts[i]`` drafts."""
        ids = list(self.r.input_batch.req_ids)
        n, spec = {}, {}
        ib = self.r.input_batch
        for i, rid in enumerate(ids):
            d = drafts[i]
            n[rid] = 1 + d
            if d:
                spec[rid] = [int(x) for x in self.rng.integers(1, 1000, size=d)]
            c = int(ib.num_computed_tokens_cpu[ib.req_id_to_index[rid]])
            ib.token_ids_cpu[ib.req_id_to_index[rid], c : c + n[rid]] = self.rng.integers(1, 1000, size=n[rid])
        return SimpleNamespace(
            num_scheduled_tokens=dict(n),
            num_scheduled_tokens_padded=dict(n),
            scheduled_spec_decode_tokens=spec,
            total_num_scheduled_tokens=int(sum(n.values())),
        )


def flat(out):
    """Every tensor of a prepared step, by name; the metadata of a group once (its layers share the dict)."""
    input_ids, positions, logits_indices, attn, spec_md, rot, mm = out
    res = {"input_ids": input_ids, "positions": positions, "logits_indices": logits_indices}
    if spec_md is not None:  # a step with no draft at all is a plain decode step
        for name in (
            "draft_token_ids",
            "cu_num_draft_tokens",
            "cu_num_sampled_tokens",
            "target_logits_indices",
            "bonus_logits_indices",
            "logits_indices",
        ):
            res["spec." + name] = getattr(spec_md, name)
        res["spec.num_draft_tokens"] = torch.tensor(list(spec_md.num_draft_tokens))
    seen = set()
    for layer, md in attn.items():
        if id(md) in seen:
            continue
        seen.add(id(md))
        for k, v in md.items():
            res[f"{layer}.{k}"] = v if isinstance(v, torch.Tensor) else torch.tensor(int(v))
    return res


def assert_same(a, b, where):
    assert a.keys() == b.keys(), where
    for k in a:
        x, y = a[k], b[k]
        assert x.dtype == y.dtype and x.shape == y.shape, f"{where}: {k}: {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}"
        assert x.stride() == y.stride(), f"{where}: {k}: stride {x.stride()} vs {y.stride()}"
        assert torch.equal(x, y), f"{where}: {k} differs"


def assert_distinct_objects(out, where):
    """A graph input appears once: no tensor object is shared by two groups or by two keys of one group."""
    attn = out[3]
    seen = {}
    for layer, md in {id(m): (l, m) for l, m in attn.items()}.values():
        for k, v in md.items():
            if isinstance(v, torch.Tensor):
                assert id(v) not in seen, f"{where}: {layer}.{k} is {seen[id(v)]}"
                seen[id(v)] = f"{layer}.{k}"


def run_step(runner, sim, drafts, on, monkeypatch):
    monkeypatch.setenv(ENV, "1" if on else "0")
    return runner._prepare_model_input(sim.sched(drafts))


class Twin:
    """The same serving steps on a runner with the switch off and one with it on, compared after each step."""

    def __init__(self, monkeypatch, seed=7):
        self.mp = monkeypatch
        self.off = Sim(make_runner(), seed)
        self.on = Sim(make_runner(), seed)
        self.steps = 0
        self.ctx_blocks = set()
        self.layouts = set()

    def add(self, ctx):
        a, b = self.off.add(ctx), self.on.add(ctx)
        assert a == b
        return a

    def remove(self, rid):
        self.off.remove(rid)
        self.on.remove(rid)

    def advance(self, rid, n):
        self.off.advance(rid, n)
        self.on.advance(rid, n)

    def live(self):
        return list(self.off.r.input_batch.req_ids)

    def step(self, drafts):
        # the scheduler shares the rows of the largest graph; callers pass what fits
        o = run_step(self.off.r, self.off, drafts, False, self.mp)
        n = run_step(self.on.r, self.on, drafts, True, self.mp)
        where = f"step {self.steps}"
        assert_same(flat(o), flat(n), where)
        assert_distinct_objects(n, where)
        assert_distinct_objects(o, where)
        self.steps += 1
        md = n[3]
        self.ctx_blocks.add(md["layers.g.0.attn"]["max_blocks_per_seq"])
        self.layouts.add(tuple(drafts))
        return o, n


def fit(n_live, rng):
    """Draft counts for ``n_live`` requests that the largest row graph holds, as the scheduler would share them."""
    free = ROWS[-1] - SLOTS
    caps = [int(rng.integers(0, K + 1)) for _ in range(n_live)]
    return dspark_rows.share_rows(caps, free)


def scenario(twin, steps=140):
    """Requests join and leave, accept 1..K+1 tokens a step, and the context crosses the first context bucket."""
    rng = np.random.default_rng(3)
    twin.add(900)
    twin.add(300)
    for t in range(steps):
        live = twin.live()
        if t == 12:
            twin.add(40)
        if t == 30 and len(live) > 2:
            twin.remove(live[1])  # a request leaves; the batch is condensed
        if t == 45:
            twin.add(1500)
        if t == 60:
            twin.remove(twin.live()[0])
            twin.add(2200)
        if t in (80, 81):
            twin.add(10)
        if t == 100:
            for rid in twin.live()[:-1]:
                twin.remove(rid)
        live = twin.live()
        twin.step(fit(len(live), rng) if t % 3 else [min(K, SLOTS // max(len(live), 1))] * len(live))
        for rid in live:
            twin.advance(rid, int(rng.integers(1, K + 2)))


def test_steps_give_the_old_tensors(monkeypatch):
    twin = Twin(monkeypatch)
    scenario(twin)
    # the run covered what the cache has to follow: more than one context bucket and several row layouts
    assert len(twin.ctx_blocks) >= 2, twin.ctx_blocks
    assert len(twin.layouts) >= 6


def test_unchanged_tables_reuse_the_tensors_and_a_new_upload_ends_them(monkeypatch):
    sim = Sim(make_runner())
    sim.add(700)
    sim.add(300)
    drafts = [2, 2]

    def prep():
        monkeypatch.setenv(ENV, "1")
        return sim.r._prepare_model_input(sim.sched(drafts))[3]

    first = prep()
    names = ("full_block_table_tensor", "block_table_tensor", "swa_kv_pos_offset", "verify_row_req")
    group0, group3 = "layers.0.0.attn", "layers.g.0.attn"
    # nothing changed in the tables: the same objects come back (a no-op step; tokens do not enter any of them)
    second = prep()
    for layer in (group0, group3):
        for k in names:
            assert second[layer][k] is first[layer][k], (layer, k)
    # a block table change gives new tensors for that upload
    sim.advance(sim.r.input_batch.req_ids[0], 200)
    third = prep()
    assert third[group3]["full_block_table_tensor"] is not first[group3]["full_block_table_tensor"]
    # the object of a group is never the object of another group
    assert second[group0]["full_block_table_tensor"] is not second["layers.1.0.attn"]["full_block_table_tensor"]
    assert second[group0]["verify_row_req"] is not second["layers.1.0.attn"]["verify_row_req"]


def test_off_builds_each_step_as_before(monkeypatch):
    sim = Sim(make_runner())
    sim.add(700)
    sim.add(300)
    monkeypatch.setenv(ENV, "0")
    a = sim.r._prepare_model_input(sim.sched([2, 2]))[3]
    b = sim.r._prepare_model_input(sim.sched([2, 2]))[3]
    for layer in ("layers.0.0.attn", "layers.g.0.attn"):
        assert b[layer]["full_block_table_tensor"] is not a[layer]["full_block_table_tensor"]
        assert b[layer]["verify_row_req"] is not a[layer]["verify_row_req"]
    assert not sim.r._row_req_cache
    assert all(not s.derived and s.version == 0 for s in sim.r._block_table_groups.values())
    assert all(s.table_version == 0 and s.rows is not None for s in sim.r._swa_groups.values())


def test_the_remap_is_the_old_remap_for_every_value(monkeypatch):
    """Block id 0 (the null block) becomes -1 and nothing else changes: the two remaps agree on every int32."""
    rng = np.random.default_rng(5)
    for value in (None,):
        raw = rng.integers(0, 2**31 - 1, size=(8, 256), dtype=np.int32)
        raw[rng.random(raw.shape) < 0.4] = 0
        raw[0, :] = 0
        raw[1, 0] = np.iinfo(np.int32).max
        outs = []
        for on in ("0", "1"):
            monkeypatch.setenv(ENV, on)
            r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
            r.device = "cpu"
            r._block_table_groups = {}
            buf = SimpleNamespace(np=raw.copy(), cpu=torch.from_numpy(raw.copy()))
            outs.append(r._block_table_device_tensor(0, buf))
        assert outs[0].dtype == outs[1].dtype == torch.int32
        assert torch.equal(outs[0], outs[1])
        expect = np.where(raw == 0, -1, raw).astype(np.int32)
        assert np.array_equal(outs[1].numpy(), expect)


def test_the_row_to_request_store_is_bounded(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(drr, "_ROW_REQ_CACHE_LIMIT", 4)
    sim = Sim(make_runner())
    sim.add(100)
    sim.add(100)
    rng = np.random.default_rng(1)
    for _ in range(40):
        sim.r._prepare_model_input(sim.sched([int(rng.integers(0, K + 1)) for _ in range(2)]))
    assert 0 < len(sim.r._row_req_cache) <= 4


@pytest.mark.parametrize("value, expected", [(None, False), ("1", True), ("0", False), ("false", False)])
def test_the_environment_variable(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert envs.VLLM_NEURON_SPEC_PREP_CACHE is expected


# -- the comparison must see a stale cache -------------------------------------------------------------------------


def test_stale_derived_tensors_fail_the_comparison(monkeypatch):
    """Derived tensors that outlive their upload (the store is never emptied) change the tensors: the twin run fails."""
    stores = {}

    def never_empty(self, group_id, blk_table):
        if not self._block_tables_fresh:
            return None
        return stores.setdefault((id(self), group_id), {})

    monkeypatch.setattr(nmr.NeuronModelRunner, "_derived_tensors", never_empty)
    with pytest.raises(AssertionError):
        scenario(Twin(monkeypatch))


def test_a_stale_window_table_fails_the_comparison(monkeypatch):
    """A window-table check that says 'same' whatever the table did (a version that is never compared) fails too."""
    monkeypatch.setattr(
        nmr._SwaGroupState,
        "hits_version",
        lambda self, gather_index, table_version: self.trimmed_table is not None,
    )
    with pytest.raises(AssertionError):
        scenario(Twin(monkeypatch))


def test_a_stale_row_to_request_tensor_fails_the_comparison(monkeypatch):
    """A row-to-request store keyed without the rows (only the group and the graph) returns another layout's tensor."""

    def coarse(self, total_tokens, device, group_id=None):
        layout = self._rows_step
        if layout is None or layout.graph_rows != total_tokens:
            return None
        if not envs.VLLM_NEURON_SPEC_PREP_CACHE:
            return self._rows_row_req_tensor(layout, device)
        store = getattr(self, "_row_req_cache", None) or {}
        self._row_req_cache = store
        key = (group_id, layout.graph_rows)
        if key not in store:
            store[key] = self._rows_row_req_tensor(layout, device)
        return store[key]

    monkeypatch.setattr(drr.DSparkRowsRunnerMixin, "_rows_row_req_for", coarse)
    with pytest.raises(AssertionError):
        scenario(Twin(monkeypatch))


# -- VLLM_NEURON_SWA_TABLE_ON_DEMAND ---------------------------------------------------------------------------------

DEMAND = "VLLM_NEURON_SWA_TABLE_ON_DEMAND"
SWA_LAYERS = [f"layers.{g}.0.attn" for g in range(N_SWA)]


class DemandTwin(Twin):
    """The twin run with the on-demand switch on the second runner; ``cache`` adds VLLM_NEURON_SPEC_PREP_CACHE there.

    Everything must be equal but the whole table of a sliding-window group, which no decode graph reads: that one is
    a constant with the dtype, shape and stride of the old tensor.
    """

    def __init__(self, monkeypatch, cache=False):
        super().__init__(monkeypatch)
        self.cache = cache

    def step(self, drafts, prefill=None):
        outs = []
        for sim, on in ((self.off, False), (self.on, True)):
            self.mp.setenv(DEMAND, "1" if on else "0")
            self.mp.setenv(ENV, "1" if on and self.cache else "0")
            outs.append(sim.r._prepare_model_input(sim.sched(drafts) if prefill is None else prefill(sim)))
        o, n = (flat(x) for x in outs)
        where = f"step {self.steps}"
        assert_distinct_objects(outs[1], where)
        for layer in SWA_LAYERS if prefill is None else ():
            old, new = o.pop(f"{layer}.full_block_table_tensor"), n.pop(f"{layer}.full_block_table_tensor")
            assert (old.dtype, old.shape, old.stride()) == (new.dtype, new.shape, new.stride()), where
            assert bool((new == -1).all()), where
        assert_same(o, n, where)
        self.steps += 1
        return outs


@pytest.mark.parametrize("cache", [False, True])
def test_on_demand_changes_only_the_table_nothing_reads(monkeypatch, cache):
    scenario(DemandTwin(monkeypatch, cache))


def test_on_demand_decode_uploads_no_whole_window_table(monkeypatch):
    uploads = []
    real = nmr.NeuronModelRunner._block_table_device_tensor

    def count(self, group_id, buffer):
        uploads.append(group_id)
        return real(self, group_id, buffer)

    monkeypatch.setattr(nmr.NeuronModelRunner, "_block_table_device_tensor", count)
    for value, groups in (("0", set(range(N_SWA + 1))), ("1", {N_SWA})):
        monkeypatch.setenv(DEMAND, value)
        uploads.clear()
        sim = Sim(make_runner())
        sim.add(700)
        for _ in range(5):
            sim.r._prepare_model_input(sim.sched([2]))
            sim.advance(sim.r.input_batch.req_ids[0], 4)
        assert set(uploads) == groups


def prefill_of(rid_index, tokens):
    """One request schedules ``tokens`` prompt tokens: a step that reads the whole table."""

    def make(sim):
        rid = sim.r.input_batch.req_ids[rid_index]
        n = {rid: tokens}
        return SimpleNamespace(
            num_scheduled_tokens=dict(n),
            num_scheduled_tokens_padded=dict(n),
            scheduled_spec_decode_tokens={},
            total_num_scheduled_tokens=tokens,
        )

    return make


@pytest.mark.parametrize("cache", [False, True])
def test_on_demand_prefill_gets_the_table_as_it_is_now(monkeypatch, cache):
    """Decode steps change the tables without an upload; the next prefill must see all of it."""
    twin = DemandTwin(monkeypatch, cache)
    rid = twin.add(512)
    for tokens in (256, 256, 128):
        out = twin.step(None, prefill=prefill_of(0, tokens))
        table = out[1][3][SWA_LAYERS[0]]["full_block_table_tensor"]
        assert bool((table != -1).any())
        for _ in range(6):
            twin.step([2])
            twin.advance(rid, 16)
        twin.advance(rid, int(-twin.on.r.input_batch.num_computed_tokens_cpu[0]) % 256)


def test_on_demand_does_nothing_while_the_graph_corrects_positions(monkeypatch):
    """Async speculative decoding reads the whole table on the device: the switch must not take it away."""
    monkeypatch.setattr(nmr.NeuronModelRunner, "_model_is_async_spec_decoded", lambda self: True)
    r = make_runner()
    monkeypatch.setenv(DEMAND, "1")
    assert r._swa_table_on_demand() is False
    sim = Sim(r)
    sim.add(700)
    r._save_block_table_to_device()
    assert all(t.block_table.gpu is not None for t in r.input_batch.block_table.block_tables)


def test_a_stale_window_fails_the_on_demand_comparison(monkeypatch):
    """A window check that always says 'same' is caught by the comparison."""
    real = nmr._SwaGroupState.hits

    def stale(self, gather_index, rows):
        if rows.shape == gather_index.shape:  # the on-demand runner: it compares the window, not the table
            return self.trimmed_table is not None
        return real(self, gather_index, rows)

    monkeypatch.setattr(nmr._SwaGroupState, "hits", stale)
    with pytest.raises(AssertionError):
        scenario(DemandTwin(monkeypatch))

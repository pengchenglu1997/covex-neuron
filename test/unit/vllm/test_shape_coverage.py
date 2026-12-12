# SPDX-License-Identifier: Apache-2.0
"""Every scheduler output maps to a graph that warmup compiled.

``graph_key`` turns one scheduler output into the key of the graph the runner
dispatches: kind, padded batch, decode context bucket, Q (padded tokens) and KV
segment. The bucket picks are the runner's own: ``get_decode_padded_batch_size``,
``NeuronModelRunner._decode_ctx_bucket_from_max_decode_ctx_len``,
``NeuronModelRunner._pick_step_kv_segment_size`` and the scheduler's
``_calculate_padded_count``, bound to a stand-in that holds only the config they read.
The compiled set comes from ``NeuronWorker._decode_compile_targets`` and
``_prefill_compile_targets``, run the same way.

Three checks:

* a grid: every batch size, every context length around each bucket edge, and every Q
  length with every cached length near a chunk edge;
* real ``NeuronScheduler`` runs (fake model, fake clock) of AgentX-like traces, c1 to c32,
  prompts 2K to 200K, interleave with ``decode_target_ms``, prefix hits, chunked prefill
  tails;
* the checker itself: a pruned compile list is reported with the exact key.

    pytest test/unit/vllm/test_shape_coverage.py

CPU only. Decode keys use the compile width ``_decode_token_threshold()`` (1, or ``1 + k``
with spec decode), not each step's own query width. In a spec config the runner also warms a
separate non-spec decode graph (width 1) for steps where it strips the drafts; that graph is
not modelled here, so spec coverage is checked only for the ``1 + k`` verify width. The
speculative verify shape of the DSpark branch, which this branch does not have, is not
covered. The real-scheduler traces run without spec decode.
"""

import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from vllm_neuron.utils.bucket_utils import (
    get_bucket_for_count,
    get_decode_padded_batch_size,
)
from vllm_neuron.vllm.core.scheduler import NeuronScheduler
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


@dataclass(frozen=True)
class GraphKey:
    kind: str  # "prefill" or "decode"
    batch: int  # padded requests; a prefill is one request
    ctx: int | None  # decode context bucket (max_model_len when unbucketed), None for prefill
    q: int  # prefill: padded tokens; decode: query width per request (1 + k with spec)
    segment: int | None  # prefill KV segment size, 0 = full prefill; None for decode


# Ergo launch config of the AgentX runs.
ERGO = dict(
    max_model_len=524288,
    num_seqs=[1, 8, 16, 32],
    q=[2048],
    seg=[2048],
    ctx=[65536, 262144],
)
# Planned variants: all six batch buckets; small Q buckets with one 2048 segment.
ERGO_ALL_BATCH = dict(ERGO, num_seqs=[1, 2, 4, 8, 16, 32])
ERGO_SMALL_Q = dict(ERGO, q=[512, 1024, 2048])
CONFIGS = {"ergo": ERGO, "ergo-6-batch": ERGO_ALL_BATCH, "ergo-small-q": ERGO_SMALL_Q}


class Setup:
    """The runner, worker and scheduler pieces the picks read, for one config."""

    def __init__(self, cfg, num_spec_tokens=0, dflash=False):
        self.cfg = cfg
        self.max_model_len = cfg["max_model_len"]
        nc = SimpleNamespace(
            num_seqs_buckets=cfg["num_seqs"],
            num_batched_tokens_buckets=cfg["q"],
            kv_segment_size_buckets=cfg["seg"],
            decode_context_length_buckets=cfg["ctx"],
            max_jump_forward_tokens=0,
        )
        spec = (
            SimpleNamespace(num_speculative_tokens=num_spec_tokens)
            if num_spec_tokens
            else None
        )
        runner = SimpleNamespace(
            neuron_config=nc,
            max_model_len=self.max_model_len,
            is_dflash_spec=dflash,
            speculative_config=spec,
        )
        for name in (
            "_decode_ctx_bucket_from_max_decode_ctx_len",
            "_pick_step_kv_segment_size",
            "_decode_token_threshold",
        ):
            setattr(runner, name, types.MethodType(getattr(NeuronModelRunner, name), runner))
        self.runner = runner
        worker = SimpleNamespace(model_runner=runner)
        worker._prefill_buckets = types.MethodType(NeuronWorker._prefill_buckets, worker)
        self.worker = worker

    def compiled(self):
        """Keys warmup compiles."""
        threshold = self.runner._decode_token_threshold()
        keys = {
            GraphKey("decode", b, ctx, threshold, None)
            for b, ctx in NeuronWorker._decode_compile_targets(self.worker)
        }
        keys |= {
            GraphKey("prefill", 1, None, q, seg)
            for q, seg in NeuronWorker._prefill_compile_targets(self.worker)
        }
        return keys

    def pad_q(self, n):
        """The scheduler's padding of a prefill chunk."""
        stand_in = SimpleNamespace(num_batched_tokens_buckets=self.cfg["q"])
        return NeuronScheduler._calculate_padded_count(stand_in, n)


def graph_key(out, setup):
    """The graph the runner dispatches for a scheduler output.

    Follows ``NeuronModelRunner._prepare_inputs``: a step is decode when the longest
    padded query is within the decode threshold; the batch pads by
    ``get_decode_padded_batch_size``; the context bucket comes from the largest
    ``num_computed_tokens`` and the largest draft count; a prefill dispatches on its
    padded token total and the KV segment picked from the largest ``num_computed_tokens``.
    """
    runner = setup.runner
    computed = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs}
    cached = out.scheduled_cached_reqs
    if cached is not None:
        computed.update(zip(cached.req_ids, cached.num_computed_tokens))
    req_ids = list(out.num_scheduled_tokens)
    padded = [out.num_scheduled_tokens_padded[r] for r in req_ids]
    max_query_len = max(padded)
    threshold = runner._decode_token_threshold()
    if max_query_len <= threshold:
        batch = get_decode_padded_batch_size(
            len(req_ids),
            max_query_len,
            runner.neuron_config.num_seqs_buckets,
            decode_token_threshold=threshold,
        )
        spec = out.scheduled_spec_decode_tokens
        max_draft = max((len(spec.get(r, ())) for r in req_ids), default=0)
        ctx = runner._decode_ctx_bucket_from_max_decode_ctx_len(
            max(computed[r] for r in req_ids), max_draft
        )
        if ctx is None:
            ctx = runner.max_model_len
        return GraphKey("decode", batch, ctx, threshold, None)
    total = sum(padded)
    segment = runner._pick_step_kv_segment_size(
        total, max(computed[r] for r in req_ids)
    )
    return GraphKey("prefill", len(req_ids), None, total, segment)


def describe(out):
    """The scheduler state of a step, for a failure message."""
    computed = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs}
    if out.scheduled_cached_reqs is not None:
        computed.update(
            zip(out.scheduled_cached_reqs.req_ids, out.scheduled_cached_reqs.num_computed_tokens)
        )
    return {
        r: dict(
            computed=computed[r],
            scheduled=out.num_scheduled_tokens[r],
            padded=out.num_scheduled_tokens_padded[r],
        )
        for r in out.num_scheduled_tokens
    }


def fake_output(setup, reqs, spec=None):
    """A scheduler output from [(computed, scheduled)]; prefill chunks padded as the
    scheduler pads them, one-token decodes left alone."""
    ids = [f"r{i}" for i in range(len(reqs))]
    prefill = len(reqs) == 1 and reqs[0][1] > 1 and not spec
    sched = {i: n for i, (_c, n) in zip(ids, reqs)}
    padded = {i: (setup.pad_q(n) if prefill else n) for i, (_c, n) in zip(ids, reqs)}
    return SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=ids, num_computed_tokens=[c for c, _n in reqs]
        ),
        num_scheduled_tokens=sched,
        num_scheduled_tokens_padded=padded,
        scheduled_spec_decode_tokens=spec or {},
    )


# --------------------------------------------------------------------------- the grid


def edges(buckets, max_len):
    """Values on and next to each bucket edge, and the ends."""
    vals = {0, 1, max_len - 1}
    for b in list(buckets) + [max_len]:
        vals.update({b - 2, b - 1, b, b + 1})
    return sorted(v for v in vals if 0 <= v < max_len)


@pytest.mark.parametrize("name", CONFIGS)
def test_every_decode_batch_and_context_is_compiled(name):
    s = Setup(CONFIGS[name])
    compiled = s.compiled()
    max_seqs = max(s.cfg["num_seqs"])
    for n in range(1, max_seqs + 1):
        for ctx_len in edges(s.cfg["ctx"], s.max_model_len):
            out = fake_output(s, [(ctx_len, 1)] * n)
            key = graph_key(out, s)
            assert key in compiled, (key, describe(out))


@pytest.mark.parametrize("name", CONFIGS)
def test_every_prefill_chunk_is_compiled(name):
    s = Setup(CONFIGS[name])
    compiled = s.compiled()
    q_max = max(s.cfg["q"])
    # Chunk widths: every width up to a few past each bucket, so each padding branch runs.
    widths = sorted(
        {1, 2, 127, 128, 129, q_max}
        | {b + d for b in s.cfg["q"] for d in (-1, 0, 1)}
        | set(range(1, 130))
    )
    for width in (w for w in widths if 1 <= w <= q_max):
        for cached in edges(s.cfg["seg"], s.max_model_len - q_max):
            out = fake_output(s, [(cached, width)])
            key = graph_key(out, s)
            assert key in compiled, (key, describe(out))


def test_spec_decode_context_headroom_stays_compiled():
    # Eagle-style 1 + k verify: the picker adds 2k of headroom, which can push a context
    # that fits a bucket as plain decode into the next one. Each pick is still a compiled
    # (batch, ctx) pair.
    k = 3
    s = Setup(ERGO, num_spec_tokens=k)
    compiled = s.compiled()
    assert all(key.q == 1 + k for key in compiled if key.kind == "decode")
    for n in (1, 5, 8, 17, 32):
        for ctx_len in edges(s.cfg["ctx"], s.max_model_len - 8):
            reqs = [(ctx_len, 1 + k)] * n
            spec = {f"r{i}": [7] * k for i in range(n)}
            out = fake_output(s, reqs, spec)
            key = graph_key(out, s)
            assert key in compiled, (key, describe(out))
    # The headroom does move a pick: 65535 + 6 crosses the 65536 edge.
    plain = graph_key(fake_output(Setup(ERGO), [(65535, 1)]), Setup(ERGO))
    spec_key = graph_key(
        fake_output(s, [(65535, 1 + k)], {"r0": [7] * k}), s
    )
    assert (plain.ctx, spec_key.ctx) == (65536, 262144)


# --------------------------------------------------------------------------- the checker


def test_a_pruned_decode_pair_is_reported_with_its_key():
    # The runner picks the batch and the context independently, so it has no step that
    # falls back from a dropped (batch, ctx) pair to a larger context graph: dropping a
    # pair leaves its steps without a compiled graph. The check names the key.
    s = Setup(ERGO)
    dropped = GraphKey("decode", 16, 65536, 1, None)
    compiled = s.compiled() - {dropped}
    out = fake_output(s, [(1000, 1)] * 12)  # 12 requests pad to 16, context bucket 65536
    key = graph_key(out, s)
    assert key == dropped
    assert key not in compiled


def test_a_missing_prefill_pair_is_reported():
    s = Setup(ERGO_SMALL_Q)
    compiled = s.compiled() - {GraphKey("prefill", 1, None, 512, 2048)}
    key = graph_key(fake_output(s, [(4096, 300)]), s)  # 300 tokens pad to 512
    assert key == GraphKey("prefill", 1, None, 512, 2048)
    assert key not in compiled


# --------------------------------------------------------------------------- real scheduler traces

BLOCK = 64
MAX_LEN = ERGO["max_model_len"]
EOS = 0


def make_scheduler(model_dir, num_blocks, cfg, interleave=1, target_ms=300):
    import torch
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.structured_output import StructuredOutputManager

    model_config = ModelConfig(
        model=model_dir,
        dtype="float16",
        seed=0,
        skip_tokenizer_init=True,
        max_model_len=MAX_LEN,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max(cfg["num_seqs"]),
        max_num_batched_tokens=max(cfg["q"]),
        max_model_len=MAX_LEN,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    neuron_config = {
        "num_batched_tokens_buckets": cfg["q"],
        "kv_segment_size_buckets": cfg["seg"],
        "num_seqs_buckets": cfg["num_seqs"],
        "decode_context_length_buckets": cfg["ctx"],
        "kv_cache_overcommit": True,
        "prefill_chunks_per_decode_step": interleave,
        "decode_target_ms": target_ms,
    }
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        additional_config={"neuron_config": neuron_config},
    )
    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    return NeuronScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


@pytest.fixture
def model_dir(tmp_path):
    import json

    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 1,
        "vocab_size": 1000,
        "max_position_embeddings": MAX_LEN * 2,
        "torch_dtype": "float16",
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


_hash_ready = False


def make_request(rid, prefix_id, prefix_len, prompt_len, max_tokens, own_key=None):
    """A prompt of prefix_len tokens shared by every request with this prefix_id, then
    tokens only this request has."""
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    global _hash_ready
    if not _hash_ready:
        init_none_hash(sha256)
        _hash_ready = True
    # Two requests with the same own_key have the same prompt (a repeat).
    own = (sum(map(ord, own_key or rid)) % 500) + 400
    prefix_len = min(prefix_len, prompt_len)
    tokens = [prefix_id + 1] * prefix_len + [own] * (prompt_len - prefix_len)
    params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    params.update_from_generation_config({}, EOS)
    return Request(
        request_id=rid,
        prompt_token_ids=tokens,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


class Clock:
    """A prefill chunk step takes 0.45 s, a decode step 0.08 s, so decode_target_ms
    raises the number of decode steps per turn above one."""

    def __init__(self, scheduler):
        self.now = 0.0
        scheduler._clock = lambda: self.now

    def advance(self, out):
        if out.total_num_scheduled_tokens > len(out.num_scheduled_tokens):
            self.now += 0.45
        elif out.total_num_scheduled_tokens:
            self.now += 0.08


def run_trace(scheduler, clients, setup, max_steps=200_000):
    """Drive the scheduler with `clients` closed-loop clients, each with its own list of
    (prefix_id, prefix_len, prompt_len, max_tokens[, own_key]) requests. Returns the observed keys
    (key -> first output's state), step counts and the interleave count."""
    from vllm.v1.outputs import ModelRunnerOutput

    clock = Clock(scheduler)
    queues = {c: list(reqs) for c, reqs in enumerate(clients)}
    live = {}  # client -> request id
    counter = 0
    seen = {}
    stats = dict(
        prefill=0, decode=0, interleaved=0, finished=0, max_batch=0, repeat_tail=0
    )
    first_step_done = set()

    def submit(client):
        nonlocal counter
        if not queues[client]:
            return
        prefix_id, prefix_len, prompt_len, max_tokens, *own = queues[client].pop(0)
        rid = f"c{client}-{counter}"
        counter += 1
        scheduler.add_request(
            make_request(rid, prefix_id, prefix_len, prompt_len, max_tokens, *own)
        )
        live[client] = rid

    for c in queues:
        submit(c)
    for _ in range(max_steps):
        if not scheduler.requests:
            break
        out = scheduler.schedule()
        if out.total_num_scheduled_tokens == 0:
            raise AssertionError("scheduler made no progress")
        clock.advance(out)
        key = graph_key(out, setup)
        seen.setdefault(key, describe(out))
        prefill_in_progress = any(
            r.num_computed_tokens < r.num_prompt_tokens for r in scheduler.running
        )
        if key.kind == "prefill":
            stats["prefill"] += 1
        else:
            stats["decode"] += 1
            stats["max_batch"] = max(stats["max_batch"], len(out.num_scheduled_tokens))
            if prefill_in_progress:
                stats["interleaved"] += 1
        pre = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs}
        c = out.scheduled_cached_reqs
        pre.update(zip(c.req_ids, c.num_computed_tokens))
        req_ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid in req_ids:
            req = scheduler.requests[rid]
            reaches_end = pre[rid] + out.num_scheduled_tokens[rid] >= req.num_prompt_tokens
            if (
                rid not in first_step_done
                and pre[rid] > 0
                and reaches_end
                and out.num_scheduled_tokens[rid] <= BLOCK
            ):
                # A request whose first step starts from cached blocks and ends the
                # prompt within one block: the full-prompt repeat (the scheduler always
                # recomputes the last block).
                stats["repeat_tail"] += 1
            first_step_done.add(rid)
            sampled.append([7] if reaches_end else [])
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
        )
        scheduler.update_from_output(out, mro)
        for client, rid in list(live.items()):
            if rid not in scheduler.requests:
                del live[client]
                stats["finished"] += 1
                submit(client)
    else:
        raise AssertionError("trace did not drain")
    return seen, stats


# Prompt lengths around the AgentX range, with edges of the 65,536 context bucket and a
# prompt whose chunks end short of a full chunk.
LENGTHS = [2048, 2100, 5000, 32768, 65520, 65536, 100000, 131072, 200000]


def agentx_trace(concurrency, seed):
    """Per client: a 2K turn, then longer turns that share a growing prefix with the last
    one (prefix hits), a repeat of the identical prompt (all but the last block cached), and
    decode lengths that cross the context edge for the prompts near 65,536."""
    clients = []
    for c in range(concurrency):
        a = LENGTHS[(c + seed) % len(LENGTHS)]
        b = LENGTHS[(c * 3 + seed + 1) % len(LENGTHS)]
        pid = c % 4  # four prompt families share prefixes across clients
        clients.append(
            [
                (pid, 0, 2048, 200),
                (pid, min(a, 2048 * 8), a, 40 if a >= 65000 else 300),
                (pid, min(a, b), b, 40 if b >= 65000 else 300, f"own{c}"),
                # The same prompt again (same own_key): all but the last block cached.
                (pid, min(a, b), b, 100, f"own{c}"),
            ]
        )
    # Client 0 also sends a prompt 6 tokens short of the 65,536 edge with 40 output tokens
    # (decode starts in the 65,536 graph and leaves it), a prompt with a 900 token tail
    # (pads to 1024 with small Q buckets), then a 200K prompt.
    clients[0] += [(0, 0, 65530, 40), (0, 0, 2948, 5), (0, 2048, 200000, 50)]
    return clients


NUM_BLOCKS = 120_000  # 7.7M tokens at 64 per block: room for 32 x 200K


@pytest.mark.parametrize("name", ["ergo", "ergo-small-q"])
@pytest.mark.parametrize("concurrency", [1, 4, 8, 16, 24, 32])
def test_agentx_like_trace_maps_to_compiled_graphs(model_dir, concurrency, name):
    s = Setup(CONFIGS[name])
    compiled = s.compiled()
    sched = make_scheduler(model_dir, NUM_BLOCKS, CONFIGS[name])
    seen, stats = run_trace(sched, agentx_trace(concurrency, seed=concurrency), s)
    missing = {k: v for k, v in seen.items() if k not in compiled}
    assert not missing, f"graphs not warmed: {missing}"
    assert stats["finished"] == 4 * concurrency + 3
    # The repeated prompts hit the prefix cache up to the last block, so the trace has
    # first steps of at most one block that start from a cache hit.
    assert stats["repeat_tail"] > 0, "no full-prompt repeat reached a short cached tail"
    assert {k.kind for k in seen} == {"prefill", "decode"}
    # The trace reached the decode context edge and, from c8 up, the big batch buckets.
    assert {k.ctx for k in seen if k.kind == "decode"} == {65536, 262144}
    if concurrency >= 16:
        assert any(k.kind == "decode" and k.batch >= 16 for k in seen)
    if concurrency >= 4:
        assert stats["interleaved"] > 0, "no decode step ran between prefill chunks"
    if name == "ergo-small-q":
        # Chunk tails of the 2100 and 5000 token prompts land in the small Q buckets.
        assert {k.q for k in seen if k.kind == "prefill"} >= {512, 1024, 2048}


def test_prompt_past_the_largest_context_bucket_uses_the_max_model_len_graph(model_dir):
    s = Setup(ERGO)
    sched = make_scheduler(model_dir, NUM_BLOCKS, ERGO)
    seen, _stats = run_trace(sched, [[(0, 0, 300000, 20)]], s)
    assert GraphKey("decode", 1, MAX_LEN, 1, None) in seen
    assert set(seen) <= s.compiled()

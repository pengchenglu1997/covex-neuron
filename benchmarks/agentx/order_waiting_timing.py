"""CPU cost of NeuronScheduler._order_waiting() at the AgentX shape: N waiting requests of LEN tokens
whose prompt prefixes are in the prefix cache (block 16, real sha256 block hashes).

    python3 benchmarks/agentx/order_waiting_timing.py [--waiting 24] [--tokens 100000] [--repeats 200]

Needs vLLM 0.32 on CPU (VLLM_NEURON_CPU_MODE=1) and this checkout on PYTHONPATH. No device.

Two populations are timed, because the scheduler memoises each request's uncached-token count for 5 s:

* cold: the scheduler clock moves 6 s between calls, so every call walks the block hashes of every
  waiting request again (the worst call, one per request per 5 s);
* memo: the clock does not move, so a call only sorts (what the steps between two lookups pay);
* staggered: the lookups are spread over the 5 s window (waiters that arrived one by one) and a step
  takes --step-s, so each call re-walks the few requests whose memo ran out (a model of the steady
  state: 60 s of steps).

For each of waiting_order = uncached_first and aged_cost it prints p50 / p90 / max milliseconds.
A cache hit of the whole prompt makes each lookup walk every block, so this is the longest walk.
One real schedule() with the step trace on is timed too, so the trace's order_waiting_ms is shown
against the direct call.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time

import torch
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

BLOCK = 16
CHUNK = 16384
MML = 131072


def percentile(data, p):
    ordered = sorted(data)
    rank = (len(ordered) - 1) * p / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def build(order, waiting, tokens):
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    d = tempfile.mkdtemp()
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 1,
        "vocab_size": 32000,
        "max_position_embeddings": MML,
        "torch_dtype": "float16",
    }
    with open(f"{d}/config.json", "w") as handle:
        handle.write(json.dumps(cfg))
    mc = ModelConfig(
        model=d, dtype="float16", seed=0, skip_tokenizer_init=True, max_model_len=MML
    )
    sc = SchedulerConfig(
        max_num_seqs=32,
        max_num_batched_tokens=CHUNK,
        max_model_len=MML,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
    )
    cc = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    nc = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [CHUNK],
        "num_seqs_buckets": [1, 8, 32],
        "kv_cache_overcommit": True,
        "waiting_order": order,
    }
    vc = VllmConfig(
        scheduler_config=sc,
        model_config=mc,
        cache_config=cc,
        additional_config={"neuron_config": nc},
    )
    num_blocks = (waiting * tokens) // BLOCK + 4096
    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    cc.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vc)
    s = NeuronScheduler(
        vllm_config=vc,
        kv_cache_config=kv,
        block_size=BLOCK,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(vc),
    )
    clock = [0.0]
    s._clock = lambda: clock[0]
    return s, clock


def run(order, waiting, tokens, repeats, step_s):
    s, clock = build(order, waiting, tokens)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK, sha256)

    def req(rid, toks):
        p = SamplingParams(ignore_eos=True, max_tokens=1)
        p.update_from_generation_config({}, 0)
        return Request(
            request_id=rid,
            prompt_token_ids=toks,
            sampling_params=p,
            pooling_params=None,
            block_hasher=hasher,
        )

    prompts = [
        [(i * 7919 + j * 31) % 31991 + 1 for j in range(tokens)] for i in range(waiting)
    ]
    # Cache every prompt: run it to the end, so the blocks stay in the prefix cache.
    for i in range(waiting):
        s.add_request(req(f"a{i}", prompts[i]))
    while s.requests:
        out = s.schedule()
        ids = list(out.num_scheduled_tokens)
        sampled = [
            [7]
            if s.requests[r].num_computed_tokens >= s.requests[r].num_prompt_tokens
            else []
            for r in ids
        ]
        s.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=ids,
                req_id_to_index={r: k for k, r in enumerate(ids)},
                sampled_token_ids=sampled,
            ),
        )
    # The waiting requests: the cached prompt plus a new tail, in reverse arrival order of
    # their cost so the sort has work to do.
    for i in range(waiting):
        s.add_request(req(f"b{i}", prompts[i] + [5] * (1 + (i * 37) % 900)))
    cold, memo = [], []
    for _ in range(repeats):
        clock[0] += 6.0
        t = time.perf_counter()
        s._order_waiting()
        cold.append((time.perf_counter() - t) * 1e3)
        for _ in range(3):
            t = time.perf_counter()
            s._order_waiting()
            memo.append((time.perf_counter() - t) * 1e3)
    # Staggered: each request's lookup is a different fraction of the 5 s memo old (waiters that
    # arrived over time), and a step takes step_s. This is the per-step cost once the lookups have
    # spread out, which is a model of the steady state and not a measurement of one.
    ids = [r.request_id for r in s.waiting]
    now = clock[0]
    s._uncached_tokens = {
        rid: (s._uncached_tokens[rid][0], now - 5.0 * i / len(ids))
        for i, rid in enumerate(ids)
    }
    staggered = []
    for _ in range(int(60 / step_s)):
        clock[0] += step_s
        t = time.perf_counter()
        s._order_waiting()
        staggered.append((time.perf_counter() - t) * 1e3)
    # One real schedule() with the step trace on, the clock moved so that every lookup runs.
    from vllm_neuron.vllm.core.step_trace import StepTrace

    trace_path = tempfile.mkstemp(suffix=".jsonl")[1]
    s._step_trace = StepTrace(trace_path)
    clock[0] += 6.0
    out = s.schedule()
    ids = list(out.num_scheduled_tokens)
    s.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={r: k for k, r in enumerate(ids)},
            sampled_token_ids=[[] for _ in ids],
        ),
    )
    with open(trace_path) as handle:
        record = json.loads(handle.readline())
    return s, cold, memo, staggered, record


def stats(values):
    return {
        "n": len(values),
        "p50": round(percentile(values, 50), 3),
        "p90": round(percentile(values, 90), 3),
        "max": round(max(values), 3),
        "mean": round(statistics.fmean(values), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--waiting", type=int, default=24)
    parser.add_argument("--tokens", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--step-s", type=float, default=0.2, help="step time of the staggered run")
    args = parser.parse_args()
    result = {"waiting": args.waiting, "tokens": args.tokens, "block": BLOCK, "ms": {}}
    for order in ("uncached_first", "aged_cost"):
        _, cold, memo, staggered, record = run(
            order, args.waiting, args.tokens, args.repeats, args.step_s
        )
        result["ms"][order] = {
            "cold": stats(cold),
            "memo": stats(memo),
            "staggered": stats(staggered),
            "one_traced_schedule": {
                key: record[key] for key in ("sched_ms", "order_waiting_ms", "kind", "rows", "tokens")
            },
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.exit(main())

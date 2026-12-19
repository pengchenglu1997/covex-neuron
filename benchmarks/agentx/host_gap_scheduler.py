"""Host time of the scheduler loop at the served shape (CPU only, no device).

    python3 benchmarks/agentx/host_gap_scheduler.py [--reqs 64] [--tokens 125000] [--steps 4600] [--profile]

Needs vLLM 0.32 on CPU (VLLM_NEURON_CPU_MODE=1) and this checkout on PYTHONPATH. 64 requests of
--tokens prompt tokens, block 16, chunk 2048, one prefill chunk per decode step. Prints the intake
time of a request (block hashing included), then p50 / p90 / max milliseconds of schedule() and
update_from_output() for the steps of each kind, and with --profile a cProfile table. Run it with
VLLM_NEURON_TAIL_TOKEN_IDS=0 and =1 to see the switch.
"""

import argparse
import cProfile
import json
import pstats
import sys
import tempfile
import time

import torch
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

BLOCK = 16
CHUNK = 2048
MML = 131072


def pct(data, p):
    o = sorted(data)
    r = (len(o) - 1) * p / 100.0
    lo = int(r)
    hi = min(lo + 1, len(o) - 1)
    return o[lo] + (o[hi] - o[lo]) * (r - lo)


def build(nreq, tokens):
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    d = tempfile.mkdtemp()
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64,
        "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 4,
        "num_hidden_layers": 1, "vocab_size": 32000, "max_position_embeddings": MML,
        "torch_dtype": "float16",
    }
    with open(f"{d}/config.json", "w") as h:
        h.write(json.dumps(cfg))
    mc = ModelConfig(model=d, dtype="float16", seed=0, skip_tokenizer_init=True, max_model_len=MML)
    sc = SchedulerConfig(
        max_num_seqs=nreq, max_num_batched_tokens=CHUNK, max_model_len=MML,
        enable_chunked_prefill=True, is_encoder_decoder=False,
    )
    cc = CacheConfig(block_size=BLOCK, gpu_memory_utilization=0.9, cache_dtype="auto",
                     enable_prefix_caching=True)
    nc = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [CHUNK],
        "num_seqs_buckets": [1, 8, 32, nreq],
        "kv_cache_overcommit": True,
        "prefill_chunks_per_decode_step": 1,
    }
    vc = VllmConfig(scheduler_config=sc, model_config=mc, cache_config=cc,
                    additional_config={"neuron_config": nc})
    num_blocks = (nreq * (tokens + 600)) // BLOCK + 4096
    spec = FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[],
                       kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)])
    cc.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vc)
    return NeuronScheduler(vllm_config=vc, kv_cache_config=kv, block_size=BLOCK, log_stats=False,
                           structured_output_manager=StructuredOutputManager(vc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reqs", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=125000)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    s = build(a.reqs, a.tokens)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK, sha256)
    prompts = [[(i * 7919 + j * 31) % 31991 + 1 for j in range(a.tokens)] for i in range(a.reqs)]
    reqs = []
    t0 = time.perf_counter()
    for i in range(a.reqs):
        p = SamplingParams(ignore_eos=True, max_tokens=4000)
        p.update_from_generation_config({}, 0)
        reqs.append(Request(request_id=f"r{i}", prompt_token_ids=prompts[i], sampling_params=p,
                            pooling_params=None, block_hasher=hasher))
    t_make = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    for r in reqs:
        s.add_request(r)
    t_add = (time.perf_counter() - t0) * 1e3

    from vllm_neuron.vllm.core.step_trace import step_kind

    rec = {"prefill": [], "decode": [], "mixed": [], "decode_full": []}
    upd = {"prefill": [], "decode": [], "mixed": [], "decode_full": []}
    pr = cProfile.Profile() if a.profile else None
    n = 0
    if pr:
        pr.enable()
    while n < a.steps:
        t = time.perf_counter()
        out = s.schedule()
        ts = (time.perf_counter() - t) * 1e3
        if out.total_num_scheduled_tokens == 0:
            break
        kind = step_kind(s, out)
        ids = list(out.num_scheduled_tokens)
        sampled = []
        for r in ids:
            q = s.requests[r]
            done = q.num_computed_tokens + out.num_scheduled_tokens[r] >= q.num_prompt_tokens
            sampled.append([7] if done else [])
        mro = ModelRunnerOutput(req_ids=ids, req_id_to_index={r: k for k, r in enumerate(ids)},
                                sampled_token_ids=sampled)
        t = time.perf_counter()
        s.update_from_output(out, mro)
        tu = (time.perf_counter() - t) * 1e3
        rec[kind].append(ts)
        upd[kind].append(tu)
        if kind == "decode" and len(s.running) >= a.reqs - 2:
            rec["decode_full"].append(ts)
            upd["decode_full"].append(tu)
        n += 1
    if pr:
        pr.disable()
    res = {"reqs": a.reqs, "tokens": a.tokens, "steps": n,
           "intake_ms": {"request_make_total_hash_included": round(t_make, 1),
                         "per_request": round(t_make / a.reqs, 2),
                         "add_request_total": round(t_add, 2)}, "ms": {}}
    for k in rec:
        if rec[k]:
            res["ms"][k] = {
                "n": len(rec[k]),
                "schedule_p50": round(pct(rec[k], 50), 3), "schedule_p90": round(pct(rec[k], 90), 3),
                "schedule_max": round(max(rec[k]), 3),
                "update_p50": round(pct(upd[k], 50), 3), "update_p90": round(pct(upd[k], 90), 3),
            }
    print(json.dumps(res, indent=1))
    if pr:
        st = pstats.Stats(pr)
        st.sort_stats("tottime").print_stats(25)
        st.print_callers("copy")


if __name__ == "__main__":
    sys.exit(main())

"""CPU time of the runner's persistent batch at the served shape: stock vs caching batch.

    python3 benchmarks/agentx/host_gap_batch.py [--reqs 64] [--tokens 125000] [--dcp 8]

Needs vLLM 0.32 on CPU (VLLM_NEURON_CPU_MODE=1) and this checkout on PYTHONPATH. Prints the first
add of 64 requests and the evict-all then re-add-all that a decode/prefill interleave switch causes
(median of 5), for the stock InputBatch and for NeuronInputBatch (VLLM_NEURON_INPUT_BATCH_CACHE).
"""

import argparse
import json
import statistics
import time

import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

from vllm_neuron.vllm.worker.neuron_input_batch import NeuronInputBatch


def ms(f):
    t = time.perf_counter()
    f()
    return (time.perf_counter() - t) * 1e3


def one(cls, a):
    mml = 131072
    nblk_row = -(-mml // (a.block * a.dcp))
    nblk_used = -(-a.tokens // (a.block * a.dcp))
    groups = 2
    ib = cls(
        max_num_reqs=a.reqs, max_model_len=mml, max_num_batched_tokens=2048,
        device=torch.device("cpu"), vocab_size=100000, block_sizes=[a.block] * groups,
        max_num_blocks_per_req=[nblk_row] * groups, logitsprocs=None,
        logitsprocs_need_output_token_ids=False, is_pooling_model=False,
    )
    sp = SamplingParams(ignore_eos=True, max_tokens=10)
    sp.update_from_generation_config({}, 0)
    states = []
    for i in range(a.reqs):
        prompt = [(i * 7919 + j * 31) % 31991 + 1 for j in range(a.tokens)]
        states.append(CachedRequestState(
            req_id=f"r{i}", prompt_token_ids=prompt, mm_features=[], sampling_params=sp,
            generator=None,
            block_ids=tuple(list(range(1 + k, 1 + k + nblk_used)) for k in range(groups)),
            num_computed_tokens=a.tokens, output_token_ids=[7] * 300, pooling_params=None,
        ))

    def add_all():
        for s in states:
            ib.add_request(s)

    def evict_all():
        for s in states:
            ib.remove_request(s.req_id)
        ib.condense()
        ib.refresh_metadata()

    res = {"first_add_all_ms": round(ms(add_all), 2)}
    readd = []
    for _ in range(5):
        ib.refresh_metadata()
        evict_all()
        readd.append(ms(add_all))
    res["readd_all_ms_median"] = round(statistics.median(readd), 2)
    res["readd_all_ms_min"] = round(min(readd), 2)
    res["readd_per_request_ms"] = round(statistics.median(readd) / a.reqs, 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reqs", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=125000)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--dcp", type=int, default=8)
    a = ap.parse_args()
    out = {"reqs": a.reqs, "tokens": a.tokens, "blocks_per_row": -(-a.tokens // (a.block * a.dcp))}
    out["stock"] = one(InputBatch, a)
    out["cached"] = one(NeuronInputBatch, a)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

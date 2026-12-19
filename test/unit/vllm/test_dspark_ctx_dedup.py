# SPDX-License-Identifier: Apache-2.0
"""DSpark drafter ignores paged-KV attn_metadata, so multi-ctx and multi-kv-seg warmup/capture deduplicate."""

from types import SimpleNamespace

import torch

from test_dspark_rows import TraceRunner, _worker
from vllm_neuron.vllm.spec_decode.dflash import DFlashProposer
from vllm_neuron.vllm.spec_decode.dspark import DSparkProposer


def test_dspark_proposer_strips_attn_metadata_and_dflash_keeps_it():
    assert DFlashProposer.uses_attn_metadata is True
    assert DSparkProposer.uses_attn_metadata is False

    seen = []

    class DummyModel:
        def __init__(self):
            self.model = SimpleNamespace(config=SimpleNamespace(block_size=8))

        def __call__(self, **kwargs):
            seen.append(kwargs["attn_metadata"])
            b = kwargs["last_token_indices"].shape[0]
            return torch.zeros(b, 4, dtype=torch.int32), torch.zeros(b, 3, dtype=torch.int32)

    p = object.__new__(DSparkProposer)
    p.model = DummyModel()
    p.num_speculative_tokens = 3
    p.num_slots = 8
    p.scratch_slot = 8
    p._slot_of = {}
    p._free_slots = list(range(8))
    p._batch_req_ids = None
    p.speculative_config = SimpleNamespace(model="dspark")
    p.vllm_config = SimpleNamespace()

    inputs = dict(
        target_token_ids=torch.ones(4, dtype=torch.int32),
        target_positions=torch.arange(4, dtype=torch.long),
        target_hidden_states=torch.zeros(4, 16, dtype=torch.bfloat16),
        last_token_indices=torch.tensor([3], dtype=torch.long),
        raw_sampled_token_ids=torch.ones(1, 4, dtype=torch.int32),
        is_warmup=True,
    )
    p.propose(attn_metadata={"block_table": torch.zeros(1, 2048)}, **inputs)
    p.propose(attn_metadata={"block_table": torch.zeros(1, 8192)}, **inputs)
    assert seen == [{}, {}]


def test_dspark_trace_jobs_deduplicate_across_ctx_and_kv_seg():
    runner = TraceRunner(k=7, graphs="32,64", buckets=(4, 8, 16, 32))
    runner.drafter = SimpleNamespace(
        warmup="drafter.warmup",
        graph_extract=lambda **kw: None,
        uses_attn_metadata=False,
    )
    worker = _worker(runner)

    prefill_buckets = [(2048, 1024), (2048, 2048), (1024, 1024), (512, 512)]
    decode_targets = [(b, ctx) for b in (4, 8, 16, 32) for ctx in (65536, 262144, 524288)]

    jobs = worker._build_drafter_trace_jobs(prefill_buckets, decode_targets)
    prefill_jobs = [j[1] for j in jobs if "spec_rows" not in j[1]]
    decode_jobs = [j[1] for j in jobs if "spec_rows" in j[1]]

    # 3 distinct prefill token buckets (2048 deduplicated across kv_seg 1024/2048).
    assert [(j["num_tokens"], j["num_reqs"]) for j in prefill_jobs] == [
        (2048, 1),
        (1024, 1),
        (512, 1),
    ]
    # 6 distinct (num_tokens, num_reqs, spec_rows) decode graphs instead of 6 * 3 = 18!
    assert len(decode_jobs) == 6
    assert sorted((j["num_reqs"], j["num_tokens"], j["spec_rows"]) for j in decode_jobs) == [
        (4, 32, True),
        (8, 32, True),
        (8, 64, True),
        (16, 32, True),
        (16, 64, True),
        (32, 64, True),
    ]


def test_dspark_non_rows_decode_jobs_deduplicate_across_ctx():
    runner = TraceRunner(k=3, graphs="", buckets=(4, 8, 16))
    runner.drafter = SimpleNamespace(
        warmup="drafter.warmup",
        graph_extract=lambda **kw: None,
        uses_attn_metadata=False,
    )
    worker = _worker(runner)
    decode_targets = [(b, ctx) for b in (4, 8, 16) for ctx in (65536, 262144, 524288)]
    jobs = worker._build_drafter_trace_jobs([], decode_targets)
    assert [(j[1]["num_reqs"], j[1]["num_tokens"]) for j in jobs] == [
        (16, 64),
        (8, 32),
        (4, 16),
    ]


def test_dflash_keeps_all_ctx_and_kv_seg_drafter_jobs():
    runner = TraceRunner(k=3, graphs="", buckets=(4, 8))
    runner.drafter = SimpleNamespace(
        warmup="drafter.warmup",
        graph_extract=lambda **kw: None,
        uses_attn_metadata=True,
    )
    worker = _worker(runner)
    jobs = worker._build_drafter_trace_jobs(
        [(2048, 1024), (2048, 2048)],
        [(4, 65536), (4, 262144), (8, 65536), (8, 262144)],
    )
    assert len(jobs) == 6

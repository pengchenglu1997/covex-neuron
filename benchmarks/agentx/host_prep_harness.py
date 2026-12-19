# SPDX-License-Identifier: Apache-2.0
"""Drives the real _prepare_model_input_impl of NeuronModelRunner on CPU for a DSpark verify step.

The runner object is built without __init__ (NeuronModelRunner.__new__) and gets only the attributes the
preparation reads. The persistent batch is the real NeuronInputBatch / InputBatch, so the block tables,
slot mappings and token rows are the real ones.

Layout of the 12-17 server: 4 KV groups, block sizes [16, 16, 16, 32] (three sliding-window groups, one
global group sharded over DCP 8), max_model_len 524288, 32 request slots, K = 7 drafts, rows 32,64.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import torch

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.worker.gpu_input_batch import CachedRequestState  # noqa: E402

from vllm_neuron import envs  # noqa: E402
from vllm_neuron.vllm.worker import neuron_model_runner as nmr  # noqa: E402
from vllm_neuron.vllm.worker.neuron_input_batch import NeuronInputBatch  # noqa: E402

DCP = 8
SLOTS = 32
K = 7
SBLOCK, GBLOCK = 16, 32
WINDOW = 512


def make_runner(
    max_len=524288,
    slots=SLOTS,
    k=K,
    rows="32,64",
    buckets=(65536, 262144),
    n_swa_groups=3,
    layers_per_group=16,
    dcp=DCP,
    device="cpu",
):
    """A stand-in runner of the 12-17 layout. ``device`` is what every ``.to(device)`` of the preparation targets."""
    os.environ["VLLM_NEURON_DSPARK_ROWS"] = rows
    specs = []
    sw = SlidingWindowSpec(
        block_size=SBLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=WINDOW, dcp_sharded=False
    )
    gl = FullAttentionSpec(block_size=GBLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    for g in range(n_swa_groups):
        specs.append(KVCacheGroupSpec([f"layers.{g}.{i}.self_attn" for i in range(layers_per_group)], sw))
    specs.append(KVCacheGroupSpec([f"layers.g.{i}.self_attn" for i in range(layers_per_group)], gl))
    block_sizes = [s.kv_cache_spec.block_size for s in specs]
    widths = []
    for s in specs:
        bs = s.kv_cache_spec.block_size
        div = bs * (dcp if isinstance(s.kv_cache_spec, FullAttentionSpec) else 1)
        n = -(-max_len // div)
        a = 128 // bs
        widths.append(-(-n // a) * a)

    r = nmr.NeuronModelRunner.__new__(nmr.NeuronModelRunner)
    r.device = device
    r.max_model_len = max_len
    r.max_num_reqs = slots
    r.vocab_size = 262144
    r.max_num_batched_tokens = 1024
    r.cp_world_size = dcp
    r._dcp_size = dcp
    r._cp_rank = 1
    r.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=k)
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
    r.arange_np = np.arange(max(slots + 1, max_len, 1024), dtype=np.int64)
    r.vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(data_parallel_size=1, enable_expert_parallel=False),
        cache_config=SimpleNamespace(block_size=GBLOCK),
    )
    r.neuron_config = SimpleNamespace(
        max_jump_forward_tokens=0,
        num_seqs_buckets=[slots],
        decode_context_length_buckets=list(buckets),
        decode_grid_buckets=None,
        kv_segment_size_buckets=None,
        enable_structured_outputs=False,
    )
    r.kv_cache_config = SimpleNamespace(kv_cache_groups=specs)
    r.input_batch = NeuronInputBatch(
        max_num_reqs=slots,
        max_model_len=max_len,
        max_num_batched_tokens=1024,
        device=torch.device("cpu"),
        vocab_size=262144,
        block_sizes=block_sizes,
        max_num_blocks_per_req=widths,
        logitsprocs=None,
        logitsprocs_need_output_token_ids=False,
        is_pooling_model=False,
    )
    # the runner resets these in initialize_kv_cache
    r._block_table_groups = {}
    r._constant_tensors = {}
    r._swa_groups = {}
    r._rows_step = None
    return r


class Sim:
    """Requests that join, decode with drafts, grow blocks and leave, on one runner."""

    def __init__(self, runner, seed=0):
        self.r = runner
        self.rng = np.random.default_rng(seed)
        self.next_id = 0
        self.blocks_used = 10
        self.live = {}  # req_id -> dict(prompt_len)
        self.step = 0

    def _alloc(self, n):
        out = list(range(self.blocks_used, self.blocks_used + n))
        self.blocks_used += n
        return out

    def add(self, ctx_len):
        """A request with ``ctx_len`` tokens already computed (a decoding request)."""
        rid = f"r{self.next_id}"
        self.next_id += 1
        sp = SamplingParams(ignore_eos=True, max_tokens=64)
        sp.update_from_generation_config({}, 0)
        groups = self.r.kv_cache_config.kv_cache_groups
        block_ids = []
        for g in groups:
            bs = g.kv_cache_spec.block_size * (DCP if isinstance(g.kv_cache_spec, FullAttentionSpec) else 1)
            block_ids.append(self._alloc(-(-(ctx_len + 8) // bs)))
        prompt = [(self.next_id * 31 + j * 7) % 250000 + 1 for j in range(min(ctx_len, 64))]
        st = CachedRequestState(
            req_id=rid,
            prompt_token_ids=prompt,
            mm_features=[],
            sampling_params=sp,
            generator=None,
            block_ids=tuple(block_ids),
            num_computed_tokens=ctx_len,
            output_token_ids=[],
            pooling_params=None,
        )
        self.r.input_batch.add_request(st)
        self.r.requests[rid] = SimpleNamespace(num_computed_tokens=ctx_len, num_prompt_tokens=len(prompt))
        self.live[rid] = st
        self._refresh()
        return rid

    def remove(self, rid):
        self.r.input_batch.remove_request(rid)
        self.r.requests.pop(rid, None)
        self.live.pop(rid, None)
        self.r.input_batch.condense()
        self._refresh()

    def _refresh(self):
        self.r.input_batch.refresh_metadata()

    def advance(self, rid, n):
        """The request accepted n tokens: computed count grows, and a block is added when it is needed."""
        ib = self.r.input_batch
        i = ib.req_id_to_index[rid]
        ib.num_computed_tokens_cpu[i] += n
        need = int(ib.num_computed_tokens_cpu[i]) + 8
        for gi, g in enumerate(self.r.kv_cache_config.kv_cache_groups):
            bs = g.kv_cache_spec.block_size * (DCP if isinstance(g.kv_cache_spec, FullAttentionSpec) else 1)
            have = int(ib.block_table.block_tables[gi].num_blocks_per_row[i])
            want = -(-need // bs)
            if want > have:
                ib.block_table.block_tables[gi].append_row(self._alloc(want - have), i)

    def sched(self, draft_counts=None):
        """A scheduler output of one verify step: each live request schedules 1 + drafts tokens."""
        from vllm_neuron.vllm.spec_decode import dspark_rows

        ids = list(self.r.input_batch.req_ids)
        if draft_counts is None:  # the scheduler's sharing of the rows of the largest graph
            share = dspark_rows.share_rows([K] * len(ids), 64 - SLOTS)
            draft_counts = dict(zip(ids, share))
        n = {}
        spec = {}
        for rid in ids:
            d = K if draft_counts is None else draft_counts.get(rid, K)
            n[rid] = 1 + d
            if d:
                spec[rid] = [int(x) for x in self.rng.integers(1, 1000, size=d)]
        # token rows: the sampled token and the drafts of the step sit at the request's positions
        ib = self.r.input_batch
        for rid in ids:
            i = ib.req_id_to_index[rid]
            c = int(ib.num_computed_tokens_cpu[i])
            ib.token_ids_cpu[i, c : c + n[rid]] = self.rng.integers(1, 1000, size=n[rid])
        return SimpleNamespace(
            num_scheduled_tokens=dict(n),
            num_scheduled_tokens_padded=dict(n),
            scheduled_spec_decode_tokens=spec,
            total_num_scheduled_tokens=int(sum(n.values())),
        )


def tensors_of(out):
    """Flatten the result of _prepare_model_input into named CPU tensors for an exact comparison."""
    input_ids, positions, logits_indices, attn, spec_md, rot, mm = out
    flat = {"input_ids": input_ids, "positions": positions, "logits_indices": logits_indices}
    if spec_md is not None:
        for name in (
            "draft_token_ids",
            "cu_num_draft_tokens",
            "cu_num_sampled_tokens",
            "target_logits_indices",
            "bonus_logits_indices",
            "logits_indices",
        ):
            flat["spec." + name] = getattr(spec_md, name)
        flat["spec.num_draft_tokens"] = torch.tensor(list(spec_md.num_draft_tokens))
    seen = {}
    for layer, md in attn.items():
        key = id(md)
        if key in seen:
            continue
        seen[key] = layer
        for k, v in md.items():
            if isinstance(v, torch.Tensor):
                flat[f"attn[{layer}].{k}"] = v
            else:
                flat[f"attn[{layer}].{k}"] = torch.tensor(int(v))
    return flat


def same(a, b):
    """(True, '') when both flat dicts hold equal tensors of equal dtype and shape; else (False, first difference)."""
    if a.keys() != b.keys():
        return False, f"keys differ: {sorted(set(a) ^ set(b))[:4]}"
    for k in a:
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            return False, f"{k}: dtype/shape {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}"
        if not torch.equal(x, y):
            return False, f"{k}: values differ"
    return True, ""

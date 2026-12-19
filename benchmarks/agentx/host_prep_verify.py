# SPDX-License-Identifier: Apache-2.0
"""CPU micro-benchmark of the host preparation of one DSpark verify step (the real _prepare_model_input_impl).

    python3 benchmarks/agentx/host_prep_verify.py [--reqs 1,8,12] [--ctx 60000,200000] [--steps 300]
        [--cache 0|1] [--count 0|1] [--out file.json]

Needs vLLM 0.32 on CPU (VLLM_NEURON_CPU_MODE=1) and this checkout on PYTHONPATH. ``--cache`` sets
VLLM_NEURON_SPEC_PREP_CACHE. The harness (host_prep_harness.py) builds the runner of the 12-17 DSpark server
in the shape that matters here: 4 KV groups of block sizes 16, 16, 16, 32, max_model_len 524288, 32 request
slots, rows 32,64, K = 7.

* time per sub-part: exclusive milliseconds of every wrapped method of the runner (mean per step), split into
  steps where a request's block table or window start changed ("change" steps) and steps where nothing changed
  ("same" steps), because the 12-17 trace is bimodal in exactly that way.
* --count 1: every ``.to(device)`` / ``torch.tensor(device=)`` of the preparation is counted (calls and bytes) and
  every operation on a device-side tensor is counted (clone, index_select, slicing). The device is a stand-in:
  an upload is a CPU copy, so these are COUNTS, not device times.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch

torch.set_num_threads(1)

import host_prep_harness as h
from vllm_neuron.vllm.worker import neuron_model_runner as nmr

FAKE = torch.device("cpu")  # identity marks "the device" when --count is on


class DevTensor(torch.Tensor):
    """A tensor that 'lives on the device'; every op on it is counted."""

    ops = defaultdict(int)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        if name not in ("__get__", "__set__", "size", "dim", "shape", "numel", "__len__", "stride", "is_contiguous", "dtype"):
            DevTensor.ops[name] += 1
        return super().__torch_function__(func, types, args, kwargs)


class Counters:
    def __init__(self):
        self.reset()

    def reset(self):
        self.up_calls = 0
        self.up_bytes = 0
        self.up_big = 0  # uploads of 1 MB or more
        DevTensor.ops.clear()


COUNT = Counters()
_real_to = torch.Tensor.to
_real_tensor = torch.tensor


def _is_fake(args, kwargs):
    dev = kwargs.get("device", args[0] if args else None)
    return dev is FAKE


def install_count():
    def to(self, *args, **kwargs):
        if _is_fake(args, kwargs):
            COUNT.up_calls += 1
            COUNT.up_bytes += self.numel() * self.element_size()
            COUNT.up_big += int(self.numel() * self.element_size() >= (1 << 20))
            kw = {k: v for k, v in kwargs.items() if k != "device"}
            a = args[1:] if args and args[0] is FAKE else args
            out = _real_to(self, *a, **kw).clone()  # a real copy: the stand-in of an upload
            return out.as_subclass(DevTensor)
        return _real_to(self, *args, **kwargs)

    def tensor(*args, **kwargs):
        if kwargs.get("device") is FAKE:
            kwargs = dict(kwargs)
            kwargs.pop("device")
            out = _real_tensor(*args, **kwargs)
            COUNT.up_calls += 1
            COUNT.up_bytes += out.numel() * out.element_size()
            return out.clone().as_subclass(DevTensor)
        return _real_tensor(*args, **kwargs)

    torch.Tensor.to = to
    torch.tensor = tensor


class Prof:
    """Exclusive time of nested wrapped calls."""

    def __init__(self):
        self.tot = defaultdict(float)
        self.calls = defaultdict(int)
        self.stack = []

    def wrap(self, obj, name, label=None):
        fn = getattr(obj, name)
        label = label or name
        prof = self

        def w(*a, **k):
            t0 = time.perf_counter()
            prof.stack.append(0.0)
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                child = prof.stack.pop()
                prof.tot[label] += dt - child
                prof.calls[label] += 1
                if prof.stack:
                    prof.stack[-1] += dt

        setattr(obj, name, w)

    def take(self):
        t, c = dict(self.tot), dict(self.calls)
        self.tot.clear()
        self.calls.clear()
        return t, c


WRAPS = [
    "_get_dp_padding",
    "_save_block_table_to_device",
    "_block_table_device_tensor",
    "_create_padded_inputs",
    "_rows_plan_step",
    "_rows_pad_slot_mapping",
    "_save_slot_mapping_to_device",
    "_compute_cached_seq_len",
    "_build_attention_metadata",
    "_compute_swa_decode_tensors",
    "_rows_spec_metadata",
    "_rows_pad_inputs",
    "_validate_token_ids",
    "_is_decode",
    "_get_cumsum_and_arange",
    "_decode_ctx_blocks_from_max_decode_ctx_len",
    "_rows_row_req_for",
    "_apply_decode_slot_mapping_padding",
]


def run_case(reqs, ctx, steps, cache, count, seed=1, warm=20):
    os.environ["VLLM_NEURON_SPEC_PREP_CACHE"] = "1" if cache else "0"
    r = h.make_runner(device=FAKE if count else "cpu")
    sim = h.Sim(r, seed=seed)
    for i in range(reqs):
        sim.add(ctx + 997 * i)
    prof = Prof()
    for name in WRAPS:
        prof.wrap(r, name)
    prof.wrap(nmr, "_compute_slot_mapping_cpu", "compute_slot_mapping_cpu")
    prof.wrap(torch, "index_select", "torch.index_select")
    rng = np.random.default_rng(seed + 100)
    rows = []
    allocated_before = 0
    for step in range(warm + steps):
        sched = sim.sched()
        blocks_before = sim.blocks_used
        COUNT.reset()
        t0 = time.perf_counter()
        out = r._prepare_model_input(sched)
        total = time.perf_counter() - t0
        t, c = prof.take()
        if step >= warm:
            rows.append(
                dict(
                    total=total,
                    parts=t,
                    calls=c,
                    up_calls=COUNT.up_calls,
                    up_bytes=COUNT.up_bytes,
                    up_big=COUNT.up_big,
                    ops=dict(DevTensor.ops),
                    changed=bool(getattr(sim, "changed", False)),
                )
            )
        # the step is verified: every request accepts 1..8 tokens
        sim.changed = False
        before = sim.blocks_used
        starts = {}
        for rid in list(sim.live):
            i = r.input_batch.req_id_to_index[rid]
            starts[rid] = (int(r.input_batch.num_computed_tokens_cpu[i]) + 7) // 16
            sim.advance(rid, int(rng.integers(1, 9)))
        if sim.blocks_used != before:
            sim.changed = True
        for rid in list(sim.live):
            i = r.input_batch.req_id_to_index[rid]
            if (int(r.input_batch.num_computed_tokens_cpu[i]) + 7) // 16 != starts[rid]:
                sim.changed = True
    return rows


def summarize(rows):
    out = {}
    for label, sel in (("all", rows), ("change", [x for x in rows if x["changed"]]), ("same", [x for x in rows if not x["changed"]])):
        if not sel:
            continue
        parts = defaultdict(float)
        for x in sel:
            for k, v in x["parts"].items():
                parts[k] += v
        n = len(sel)
        total = np.array([x["total"] for x in sel]) * 1e3
        top = sum(parts.values())
        entry = dict(
            n=n,
            total_mean_ms=float(total.mean()),
            total_p50_ms=float(np.median(total)),
            parts_ms={k: round(v / n * 1e3, 3) for k, v in sorted(parts.items())},
            other_ms=round(float(total.mean()) - top / n * 1e3, 3),
            up_calls=float(np.mean([x["up_calls"] for x in sel])),
            up_mb=float(np.mean([x["up_bytes"] for x in sel])) / 1e6,
            up_big=float(np.mean([x["up_big"] for x in sel])),
        )
        ops = defaultdict(float)
        for x in sel:
            for k, v in x["ops"].items():
                ops[k] += v
        entry["dev_ops"] = {k: round(v / n, 2) for k, v in sorted(ops.items())}
        out[label] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reqs", default="1,8,12")
    ap.add_argument("--ctx", default="60000,200000")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--cache", type=int, default=0)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.count:
        install_count()
    res = {}
    for ctx in [int(x) for x in a.ctx.split(",")]:
        for reqs in [int(x) for x in a.reqs.split(",")]:
            rows = run_case(reqs, ctx, a.steps, a.cache, a.count)
            res[f"ctx{ctx}_req{reqs}"] = summarize(rows)
            s = res[f"ctx{ctx}_req{reqs}"]
            line = f"ctx {ctx:>6} reqs {reqs:>2} cache {a.cache} count {a.count}:"
            for lab in ("all", "same", "change"):
                if lab in s:
                    line += f" | {lab} n={s[lab]['n']} {s[lab]['total_mean_ms']:.2f} ms"
                    if a.count:
                        line += f" up={s[lab]['up_calls']:.0f}/{s[lab]['up_mb']:.1f}MB"
            print(line, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

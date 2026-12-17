# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark of the decode KV-cache write of the Ergo global layers, write only.

What it times: one compiled graph that does the cache write of L global layers (default 16,
sharing one slot mapping, as the layers of one KV cache group do) for one decode step, and
nothing else: no attention kernel, no MoE, no model. It answers how much of a decode step the
write costs and which write variant is cheapest, with the real ``ErgoAttention._decode_write``
code and the real switches:

    noop                 the same graph without any write (launch and sync floor)
    bf16                 BF16 cache: two index_put_ (what the BF16 layers do)
    fp8_current          FP8 cache, one-pass K write + decode clamp (what the FP8 server runs)
    fp8_clamp_narrow     + VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW=1
    fp8_hoist_index      + VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX=1
    fp8_lane_scatter     + VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER=1
    fp8_all_three        all three switches together

at N cache blocks (default 1024 and 7200) and decode batch B (default 1, 8, 32), 200 timed
iterations after the warm-up (the warm-up includes the compile). It prints a table and writes
JSON.

Run on one NeuronCore (needs a trn2 box; this path has not been run, see the notes below):

    NEURON_RT_VISIBLE_CORES=0 python contrib/models/ergo/tools/fp8_write_bench.py --json out.json

Run on every logical core of a chip at once, as the full model does (the cores share the chip's
HBM bandwidth). ``--cores N`` first runs the single-core measurement above, then starts N worker
processes, worker i pinned with NEURON_RT_VISIBLE_CORES=i and NEURON_LOGICAL_NC_CONFIG=2, all
running the same variant at the same shape; a barrier makes them start the timed loop together.
The output gets a second table with every core's median and the max over cores:

    python contrib/models/ergo/tools/fp8_write_bench.py --preset served --cores 8 --json out.json

Per-rank served shapes: ``--preset served`` is one KV head per rank, block 32 for the FP8 caches
and 16 for the BF16 cache, 10,295 and 17,492 blocks per core (the block-id counts of the shared-pool
FP8 build and of the split pool at MEM 0.82). The preset is printed in the header and written to
the JSON. ``--preset default`` (block 32 for both, 1024 and 7200 blocks) is what the bench always ran.

K and V timed apart: ``--parts both k v`` (default ``both``) runs every variant as the full write,
as the K write alone (``name@k``: the V cache is replaced by a stand-in whose ``index_put_`` does
nothing) and as the V write alone (``name@v``: the K write functions are no-ops). The two parts
show which of the two scatters costs the time (the packed K write is the suspect). ``--cache u8`` supports
``both`` only.

Correctness, on every run: for every variant that writes, a step on fresh caches whose block 0 is
filled with a poison pattern and whose slot mapping has dead rows (slot 0, the padding and
non-owned rows) is compared with a plain-torch CPU reference built from the same rows and slots.
The row records ``cpu_reference`` (``ok``, mismatching bytes of K and of V in blocks above 0) and
``block0`` (``unchanged``, ``lane0_zeroed`` for the lane scatter, or ``VIOLATION`` when anything else
in block 0 moved). A ``@k`` row also checks that the V cache is untouched, an ``@v`` row the K cache.

Compare with an earlier run and with the full model (for the day record):

    ... --compare-to earlier.json --g2-delta-ms 1.8 --json out.json

``--compare-to`` prints, per variant and shape, the change since that JSON. ``--g2-delta-ms X`` is
the full-model G2 step-time difference (``--g2-variant`` minus ``--g2-baseline``, default
fp8_current minus bf16); the bench prints its own difference for the same pair (the max over
cores when ``--cores`` ran, else the single core), the ratio bench/G2, and a note when the ratio
is off by more than 30%.

Dry run on CPU (no device; the numbers are CPU eager timings, not device numbers); with
``--cores N`` the N workers are CPU processes, so the barrier and the aggregation run too:

    python contrib/models/ergo/tools/fp8_write_bench.py --cpu --blocks 1024 --batch 1 8 --iters 20

Notes:
 - Every number is wall time per step of the whole graph launch, host overhead and device sync
   included. The ``noop`` row is that overhead; subtract it to get the write.
 - One KV head per core (the decode path assumes it), head dim 128, block size 32 (BF16: 16 with
   ``--preset served``).
 - ``--cache plain_fp8`` (default) is the separate_fp8 binding (a plain FP8 cache);
   ``--cache u8`` is the uint8 carrier. BF16 is always a plain BF16 cache.
 - Each FP8 variant is checked once on fresh caches: its written bytes (blocks above 0) must
   equal the fp8_current bytes. Block 0 is excluded (the lane scatter writes zeros there).
 - On a device the compile of each variant is a separate graph and takes minutes; the table
   reports it as compile_s. ``--cpu-compile`` traces the same functions under dynamo fullgraph
   (aot_eager) on CPU, to check the graph builds.
 - With ``--cores N`` the parent process never opens the device; the single-core pass runs in
   one worker pinned to core 0. If a worker fails, the barrier is aborted and the run stops.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import multiprocessing
import os
import queue
import statistics
import sys
import time
import traceback

import torch
import torch.nn as nn

FP8 = torch.float8_e4m3fn
D, BS = 128, 32  # head dim and FP8 block size of the global layers (one KV head per core)
PRESETS = {
    "default": {
        "blocks": [1024, 7200], "batch": [1, 8, 32], "block_fp8": 32, "block_bf16": 32,
        "desc": "block 32 for FP8 and BF16 (what the bench always ran)",
    },
    "served": {
        # 10,295 = block ids of the shared-pool FP8 build at MEM 0.76; 17,492 = the global ids of the split pool at
        # MEM 0.82 (notes/2026-12-13-fp8-kv-capacity-design.md). These are the counts the full model serves, so the
        # write sees the real scatter target size (the 1,024 / 7,200 of the default preset are bench sizes).
        "blocks": [10295, 17492], "batch": [1, 8, 32], "block_fp8": 32, "block_bf16": 16,
        "desc": "per-rank served shapes: 1 KV head per rank, block 32 FP8 / 16 BF16, 10,295 and 17,492 blocks per core",
    },
}
G2_TOLERANCE = 0.30  # DEVICE_WORKFLOW 3b: a bench/G2 gap above about 30% means the bench misses something
FP8_FLAG_NAMES = {
    "clamp": "_FP8_DECODE_CLAMP",
    "one_pass": "_FP8_DECODE_ONE_PASS",
    "narrow": "_FP8_DECODE_CLAMP_NARROW",
    "hoist": "_FP8_DECODE_HOIST_INDEX",
    "lane": "_FP8_DECODE_LANE_SCATTER",
}


def _fp8_flags(narrow=False, hoist=False, lane=False):
    return {"clamp": True, "one_pass": True, "narrow": narrow, "hoist": hoist, "lane": lane}


VARIANTS = {
    "noop": {"kind": "noop"},
    "bf16": {"kind": "bf16"},
    "fp8_current": {"kind": "fp8", "flags": _fp8_flags()},
    "fp8_clamp_narrow": {"kind": "fp8", "flags": _fp8_flags(narrow=True)},
    "fp8_hoist_index": {"kind": "fp8", "flags": _fp8_flags(hoist=True)},
    "fp8_lane_scatter": {"kind": "fp8", "flags": _fp8_flags(lane=True)},
    "fp8_all_three": {"kind": "fp8", "flags": _fp8_flags(narrow=True, hoist=True, lane=True)},
}


def _load_ergo():
    """Import ``ergo_neuron.attention`` (the module that holds ErgoAttention and the write switches), from the source tree if needed."""
    try:
        return importlib.import_module("ergo_neuron.attention")
    except ImportError:
        pass
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    spec = importlib.util.spec_from_file_location(
        "ergo_neuron", os.path.join(src, "__init__.py"), submodule_search_locations=[src]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ergo_neuron"] = mod
    spec.loader.exec_module(mod)
    return importlib.import_module("ergo_neuron.attention")


def block_size_for(preset, kind):
    """Block size of the cache a variant kind writes (noop writes nothing and takes the FP8 size)."""
    return PRESETS[preset]["block_bf16" if kind == "bf16" else "block_fp8"]


def make_layer(M, kind, num_blocks, device, cache, bs=BS):
    """An ErgoAttention carrying only what the decode write reads: a global layer with its caches."""
    a = M.ErgoAttention.__new__(M.ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank, a.head_dim = 1, D
    a.sliding_window = None
    a._kv_view = None
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
    if kind == "bf16":
        a.k_cache = torch.zeros(num_blocks, 1, bs, D, dtype=torch.bfloat16, device=device)
        a.v_cache = torch.zeros(num_blocks, 1, bs, D, dtype=torch.bfloat16, device=device)
        a.fp8_packed = False
    elif cache == "plain_fp8":
        a.k_cache = torch.zeros(num_blocks, 1, bs // 2, D, 2, dtype=FP8, device=device)
        a.v_cache = torch.zeros(num_blocks, 1, bs, D, dtype=FP8, device=device)
        a.fp8_packed = True
    else:  # uint8 carrier: caches are uint8 graph inputs, rows are bitcast onto them
        a._k_store = torch.zeros(num_blocks, 1, bs // 2, D, 2, dtype=torch.uint8, device=device)
        a._v_store = torch.zeros(num_blocks, 1, bs, D, dtype=torch.uint8, device=device)
        a.k_cache, a.v_cache = a._k_store, a._v_store
        a._kv_view = (FP8, True)
        a.fp8_packed = True
    return a


class _NullCache:
    """Stand-in for a cache whose write is left out of a K-only or V-only timing: the dtype and shape of the real
    cache, and an ``index_put_`` that does nothing. The real tensor stays on the layer as ``_k_real`` / ``_v_real``."""

    def __init__(self, real):
        self.dtype, self.shape = real.dtype, real.shape

    def index_put_(self, *args, **kwargs):
        return None


# module-level K writers of ergo_neuron.attention; replaced by no-ops for a V-only timing of an FP8 cache
_K_WRITERS = (
    "_write_packed_k",
    "_write_packed_k_words",
    "_write_packed_k_bytes",
    "_write_packed_k_bytes_one_pass",
    "_write_packed_k_bytes_one_pass_hoisted",
    "_write_packed_k_bytes_lane_scatter",
)


def _no_write(*args, **kwargs):
    return None


def split_variant(name):
    """``"fp8_current@k"`` -> ``("fp8_current", "k")``; a name without ``@`` is the full write (``"both"``)."""
    base, _, part = name.partition("@")
    return base, (part or "both")


def apply_part(layers, kind, part, cache):
    """Leave one of the two writes out of a layer set: ``k`` swaps the V cache for a stand-in, ``v`` swaps the K
    cache of a BF16 layer (an FP8 layer's K writers are patched out by ``flags``, which the packed K cache needs)."""
    if part == "both" or kind == "noop":
        return
    if cache == "u8" and kind == "fp8":
        raise NotImplementedError("--parts k and v need --cache plain_fp8 (the uint8 carrier writes both in one function)")
    for a in layers:
        if part == "k":
            a._v_real, a.v_cache = a.v_cache, _NullCache(a.v_cache)
        elif kind == "bf16":
            a._k_real, a.k_cache = a.k_cache, _NullCache(a.k_cache)


def cache_bytes(a):
    k = a._k_store if getattr(a, "_kv_view", None) is not None else getattr(a, "_k_real", a.k_cache)
    v = a._v_store if getattr(a, "_kv_view", None) is not None else getattr(a, "_v_real", a.v_cache)
    to_u8 = lambda t: t.view(torch.uint8) if t.dtype != torch.bfloat16 else t.view(torch.int16)
    return to_u8(k).clone(), to_u8(v).clone()


def make_slot_pool(n_blocks, batch, pool, seed, bs=BS):
    """Per step: one live row per request, each in its own block above 0, any position (odd and even)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(pool):
        blocks = torch.randperm(n_blocks - 1, generator=g)[:batch] + 1
        out.append(blocks * bs + torch.randint(0, bs, (batch,), generator=g))
    return out


def step_fn(layers, k, v, slots, fp8_kv, noop, bs=BS):
    """The graph under test: the write section of one decode step for every layer of one group."""
    if not noop:
        md = {"slot_mapping": slots, "block_size": bs}
        for a in layers:
            a._decode_write(k, v, md, slots, bs, 1, fp8_kv)
    return k.sum()  # small output the host can wait on


def _sync(device, out):
    if device.type == "cpu":
        return
    out.cpu()  # one graph launch is in order: the output is ready when the whole graph, writes included, is


class flags:
    """Set the module-level switches of ergo_neuron.attention for one variant, restore on exit."""

    def __init__(self, M, spec, part="both"):
        self.M, self.spec, self.part, self.saved = M, spec, part, {}

    def __enter__(self):
        for key, name in FP8_FLAG_NAMES.items():
            self.saved[name] = getattr(self.M, name)
            if self.spec["kind"] == "fp8":
                setattr(self.M, name, self.spec["flags"][key])
            else:
                setattr(self.M, name, False if key in ("narrow", "hoist", "lane") else self.saved[name])
        if self.part == "v" and self.spec["kind"] == "fp8":  # V write alone: the K writers do nothing
            for name in _K_WRITERS:
                if hasattr(self.M, name):
                    self.saved[name] = getattr(self.M, name)
                    setattr(self.M, name, _no_write)
        return self

    def __exit__(self, *exc):
        for name, val in self.saved.items():
            setattr(self.M, name, val)


POISON_U8, POISON_BF16 = 0x55, 3.0  # finite in e4m3fn and bf16, and not what the rows below write


def _real_caches(a):
    if getattr(a, "_kv_view", None) is not None:
        return a._k_store, a._v_store
    return getattr(a, "_k_real", a.k_cache), getattr(a, "_v_real", a.v_cache)


def _poison_block0(a):
    """Fill block 0 of a layer's real caches with the poison pattern (every other block is zero)."""
    for t in _real_caches(a):
        if t.dtype == torch.bfloat16:
            t[0].fill_(POISON_BF16)
        else:
            t.view(torch.uint8)[0].fill_(POISON_U8)


def _ref_caches(kind, n_blocks, bs):
    """CPU reference caches of one layer, in the layout ``make_layer`` builds (plain FP8 or BF16)."""
    if kind == "bf16":
        k = torch.zeros(n_blocks, 1, bs, D, dtype=torch.bfloat16)
        v = torch.zeros(n_blocks, 1, bs, D, dtype=torch.bfloat16)
        k[0].fill_(POISON_BF16)
        v[0].fill_(POISON_BF16)
        return k, v
    k = torch.zeros(n_blocks, 1, bs // 2, D, 2, dtype=torch.uint8)
    v = torch.zeros(n_blocks, 1, bs, D, dtype=torch.uint8)
    k[0].fill_(POISON_U8)
    v[0].fill_(POISON_U8)
    return k.view(FP8), v.view(FP8)


def _ref_apply(kind, part, kc, vc, slots, k_rows, v_rows, bs, clamp_max):
    """One decode step on the reference caches, written the plain way: row i goes to block slot // bs, position
    slot % bs; rows of block 0 (padding and not-owned rows) are skipped. FP8 rows are clamped to the largest
    finite FP8 value and cast; packed K puts position p in slot p // 2, lane p % 2."""
    for i, s in enumerate(slots.tolist()):
        blk, pos = divmod(s, bs)
        if blk == 0:
            continue
        if kind == "bf16":
            if part != "v":
                kc[blk, 0, pos] = k_rows[i]
            if part != "k":
                vc[blk, 0, pos] = v_rows[i]
            continue
        if part != "v":
            kc[blk, 0, pos // 2, :, pos % 2] = k_rows[i].float().clamp(-clamp_max, clamp_max).to(FP8)
        if part != "k":
            vc[blk, 0, pos] = v_rows[i].float().clamp(-clamp_max, clamp_max).to(FP8)


def _u8(t):
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.uint8)


def _block0_state(got, init, slot_dim=1):
    """``unchanged``, ``slot0_only`` (only slot 0 of block 0 moved: the null slot padding rows write to), or
    ``VIOLATION`` (anything else in block 0 moved)."""
    g, i = got[0], init[0]
    if torch.equal(g, i):
        return "unchanged"
    # block 0 of every layout here is [1, slots, ...]: dim 1 is the slot (packed K: slot = position // 2)
    if torch.equal(g.narrow(slot_dim, 1, g.shape[slot_dim] - 1), i.narrow(slot_dim, 1, i.shape[slot_dim] - 1)):
        return "slot0_only"
    return "VIOLATION"


def check_against_cpu(M, kind, part, n_blocks, batch, args, device, fn, bs, k, v, pool):
    """Two steps on fresh caches with a poisoned block 0, the first with dead rows (slot 0) among the live ones,
    against a plain-torch CPU reference. Returns the fields stored on the result row. ``fn`` is called inside the
    caller's ``flags`` block, so the variant's switches are on."""
    fp8_kv = kind == "fp8"
    chk = [make_layer(M, kind, n_blocks, device, args.cache, bs) for _ in range(2)]
    apply_part(chk, kind, part, args.cache)
    for a in chk:
        _poison_block0(a)
    init = [_u8(t).clone().cpu() for t in _real_caches(chk[0])]
    s1 = pool[0].clone()
    s1[::2] = 0  # dead rows: padding and not-owned rows point at the null block (a batch of 1 is all dead)
    steps = [s1, pool[1 % len(pool)]]
    for s in steps:
        _sync(device, fn(chk, k, v, s, fp8_kv, False, bs))
    got = [_u8(t).clone().cpu() for t in _real_caches(chk[0])]
    kc, vc = _ref_caches(kind, n_blocks, bs)
    kr, vr = k.reshape(-1, D).cpu(), v.reshape(-1, D).cpu()
    for s in steps:
        _ref_apply(kind, part, kc, vc, s.cpu(), kr, vr, bs, M.FP8_CLAMP_MAX)
    exp = [_u8(kc), _u8(vc)]
    k_bad = int((got[0][1:] != exp[0][1:]).sum())
    v_bad = int((got[1][1:] != exp[1][1:]).sum())
    kinds = {}
    for name, g, i in (("k", got[0], init[0]), ("v", got[1], init[1])):
        kinds[name] = _block0_state(g, i)
    slot0 = got[1][0, 0]  # V slot 0 of block 0, the null slot padding rows write to: must stay finite
    slot0 = slot0.view(torch.bfloat16) if kind == "bf16" else slot0.view(FP8)
    return {
        "cpu_reference": {"ok": k_bad == 0 and v_bad == 0, "k_mismatch_bytes": k_bad, "v_mismatch_bytes": v_bad},
        "block0": {**kinds, "null_slot_finite": bool(torch.isfinite(slot0.float()).all())},
    }


def run_variant(M, name, spec, n_blocks, batch, args, device, backend, ref_bytes=None, barrier=None):
    """Time one variant at one shape. ``barrier``: all cores of a concurrent run wait on it after their
    warm-up (the compile included), so the timed loops start together. ``name`` may end in ``@k`` or ``@v``
    (the K write alone, the V write alone)."""
    kind = spec["kind"]
    part = split_variant(name)[1]
    preset = getattr(args, "preset", "default")
    bs = block_size_for(preset, kind)
    torch.manual_seed(0)
    layers = [make_layer(M, kind, n_blocks, device, args.cache, bs) for _ in range(args.layers)]
    apply_part(layers, kind, part, args.cache)
    fp8_kv = kind == "fp8"
    noop = kind == "noop"
    pool = [s.to(device) for s in make_slot_pool(n_blocks, batch, args.pool, seed=n_blocks * 131 + batch, bs=bs)]
    k = (torch.randn(1, batch, D) * 100).to(torch.bfloat16).to(device)  # some rows above 240 and 448
    v = (torch.randn(1, batch, D) * 100).to(torch.bfloat16).to(device)
    result = {"variant": name, "blocks": n_blocks, "batch": batch, "layers": args.layers, "block_size": bs}
    result["part"] = part
    with flags(M, spec, part):
        if backend is None:
            fn = step_fn
        else:
            torch._dynamo.reset()
            fn = torch.compile(step_fn, backend=backend, fullgraph=True)
        t0 = time.perf_counter()
        out = fn(layers, k, v, pool[0], fp8_kv, noop, bs)  # first call: compile (device) and one step
        _sync(device, out)
        result["compile_s"] = round(time.perf_counter() - t0, 3)
        if fp8_kv and ref_bytes is not None and part == "both":  # bytes of one step on fresh caches, blocks above 0
            chk = [make_layer(M, kind, n_blocks, device, args.cache, bs) for _ in range(2)]
            _sync(device, fn(chk, k, v, pool[0], fp8_kv, noop, bs))
            got = [t[1:] for t in cache_bytes(chk[0])]
            result["bytes_equal_to_fp8_current"] = all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(got, ref_bytes))
        if not noop and getattr(args, "check", True):  # CPU reference and the block-0 poison test
            result.update(check_against_cpu(M, kind, part, n_blocks, batch, args, device, fn, bs, k, v, pool))
        for i in range(args.warmup):
            _sync(device, fn(layers, k, v, pool[i % len(pool)], fp8_kv, noop, bs))
        if barrier is not None:
            barrier.wait(getattr(args, "barrier_timeout", 3600))
        times = []
        for i in range(args.iters):
            s = pool[i % len(pool)]
            t = time.perf_counter()
            out = fn(layers, k, v, s, fp8_kv, noop, bs)
            _sync(device, out)
            times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    pct = lambda p: times[min(len(times) - 1, int(p * len(times)))]
    result.update(
        iters=len(times),
        median_ms=round(statistics.median(times), 4),
        mean_ms=round(statistics.fmean(times), 4),
        p10_ms=round(pct(0.10), 4),
        p90_ms=round(pct(0.90), 4),
        min_ms=round(times[0], 4),
        per_layer_us=round(statistics.median(times) * 1e3 / args.layers, 2),
    )
    return result


def fp8_reference_bytes(M, n_blocks, batch, args, device):
    """Bytes (blocks above 0) that the fp8_current write leaves on fresh caches after one step."""
    spec = VARIANTS["fp8_current"]
    bs = block_size_for(getattr(args, "preset", "default"), "fp8")
    pool = make_slot_pool(n_blocks, batch, args.pool, seed=n_blocks * 131 + batch, bs=bs)
    torch.manual_seed(0)
    layer = make_layer(M, "fp8", n_blocks, device, args.cache, bs)
    torch.manual_seed(0)
    k = (torch.randn(1, batch, D) * 100).to(torch.bfloat16).to(device)
    v = (torch.randn(1, batch, D) * 100).to(torch.bfloat16).to(device)
    with flags(M, spec):
        step_fn([layer, layer], k, v, pool[0].to(device), True, False, bs)
    return [t[1:].cpu() for t in cache_bytes(layer)]


# ---------------------------------------------------------------- measuring (one process, one core)


def measure(args, barrier=None, tag=""):
    """Run every variant at every shape on this process's device. Returns (results, measured_on)."""
    os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1" if args.cpu else "0")
    M = _load_ergo()
    if args.cpu:
        device, backend = torch.device("cpu"), ("aot_eager" if args.cpu_compile else None)
        measured_on = "CPU, DRY RUN (eager, not a device measurement)" + (" with dynamo aot_eager" if args.cpu_compile else "")
    else:
        from vllm_neuron import envs

        device = torch.device("neuron:0")
        backend = envs.get_compile_backend_name()
        measured_on = "one NeuronCore (neuron:0), backend " + backend
    names = [n for n in args.variants if n != "noop"]
    parts = getattr(args, "parts", None) or ["both"]
    names = (["noop"] if "noop" in args.variants else []) + [n if p == "both" else f"{n}@{p}" for n in names for p in parts]
    results = []
    for n_blocks in args.blocks:
        for batch in args.batch:
            ref = fp8_reference_bytes(M, n_blocks, batch, args, device)
            for name in names:
                r = run_variant(M, name, VARIANTS[split_variant(name)[0]], n_blocks, batch, args, device, backend, ref, barrier)
                results.append(r)
                print(f"{tag}done {name} N={n_blocks} B={batch}: median {r['median_ms']:.3f} ms", file=sys.stderr, flush=True)
    return results, measured_on


# ---------------------------------------------------------------- concurrent run (one process per core)


def _worker_main(rank, argdict, barrier, q):
    """Entry of one worker process; it must be importable by name for the spawn start method."""
    try:
        args = argparse.Namespace(**argdict)
        results, measured_on = measure(args, barrier, tag=f"[core {rank}] ")
        info = {"measured_on": measured_on, "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES"),
                "logical_nc_config": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "pid": os.getpid()}
        q.put(("ok", rank, results, info))
    except BaseException:  # a worker that fails must not leave the others waiting on the barrier
        try:
            barrier.abort()
        except Exception:
            pass
        q.put(("err", rank, traceback.format_exc(), None))


def run_phase(args, n_cores):
    """Run the whole measurement in ``n_cores`` worker processes at once, worker i on logical core i.

    Returns (per-core result lists, per-core info dicts), both ordered by core. The parent never
    opens the device.
    """
    if getattr(sys.modules.get(__name__), "_worker_main", None) is not _worker_main:
        raise RuntimeError(f"--cores needs this file registered as module {__name__!r} in sys.modules (spawn pickles the worker by name)")
    tool_dir = os.path.dirname(os.path.abspath(__file__))
    if tool_dir not in sys.path:
        sys.path.insert(0, tool_dir)  # the spawned workers import this module by name
    ctx = multiprocessing.get_context("spawn")
    barrier, q = ctx.Barrier(n_cores), ctx.Queue()
    argdict = {k: v for k, v in vars(args).items()}
    saved = {k: os.environ.get(k) for k in ("NEURON_RT_VISIBLE_CORES", "NEURON_LOGICAL_NC_CONFIG")}
    procs = []
    try:
        for rank in range(n_cores):
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(rank)  # a spawned child inherits the environment of its start
            os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
            p = ctx.Process(target=_worker_main, args=(rank, argdict, barrier, q), name=f"fp8wb-core{rank}")
            p.start()
            procs.append(p)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    got = {}
    while len(got) < n_cores:
        try:
            msg = q.get(timeout=2)
        except queue.Empty:
            if all(not p.is_alive() for p in procs):
                try:
                    msg = q.get(timeout=5)
                except queue.Empty:
                    break
            else:
                continue
        got[msg[1]] = msg
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()
    errs = [m for m in got.values() if m[0] == "err"]
    if errs or len(got) < n_cores:
        real = [m for m in errs if "BrokenBarrierError" not in m[2]] or errs
        detail = real[0][2] if real else "the workers exited without a result"
        raise RuntimeError(f"worker run on {n_cores} core(s) failed (core {real[0][1] if real else '?'}):\n{detail}")
    order = sorted(got)
    return [got[r][2] for r in order], [got[r][3] for r in order]


def aggregate(per_core):
    """One dict per measured row from the per-core result lists: every core's median, the max over cores."""
    n = len(per_core)
    out = []
    for i, r0 in enumerate(per_core[0]):
        rows = [pc[i] for pc in per_core]
        for r in rows:
            if (r["variant"], r["blocks"], r["batch"]) != (r0["variant"], r0["blocks"], r0["batch"]):
                raise RuntimeError("cores measured different rows; their results cannot be aggregated")
        med = [r["median_ms"] for r in rows]
        p90 = [r["p90_ms"] for r in rows]
        oks = [r["bytes_equal_to_fp8_current"] for r in rows if "bytes_equal_to_fp8_current" in r]
        out.append({
            "cores": n,
            "per_core_median_ms": med,
            "max_median_ms": max(med),
            "min_median_ms": min(med),
            "per_core_p90_ms": p90,
            "max_p90_ms": max(p90),
            "bytes_equal_all": all(oks) if oks else None,
        })
    return out


# ---------------------------------------------------------------- reports


def _key(r):
    return (r["variant"], r["blocks"], r["batch"])


def print_table(results, measured_on, preset="default", cores=1):
    shapes = PRESETS[preset]
    print(f"\nDecode KV-write microbench, measured on: {measured_on}")
    print(f"preset: {preset} ({shapes['desc']}); block size FP8 {shapes['block_fp8']}, BF16 {shapes['block_bf16']}")
    if cores > 1:
        print(f"concurrent: {cores} worker processes, one per logical core (NEURON_RT_VISIBLE_CORES=0..{cores - 1}, "
              "NEURON_LOGICAL_NC_CONFIG=2), same variant at the same time behind a start barrier")
    print("median ms per step (L layers in one graph); 'minus noop' is the write alone; 'vs current' compares fp8 rows\n")
    hdr = f"{'variant':<18}{'blocks':>7}{'batch':>6}{'median':>10}{'p10':>9}{'p90':>9}{'minus noop':>12}{'per layer us':>14}{'vs current':>12}{'bytes ok':>10}{'cpu ref':>9}{'block 0':>12}{'compile s':>11}"
    if cores > 1:
        print("single core (the other cores idle):")
    print(hdr)
    print("-" * len(hdr))
    base = {(r["blocks"], r["batch"]): r["median_ms"] for r in results if r["variant"] == "noop"}
    cur = {(r["variant"], r["blocks"], r["batch"]): r["median_ms"] for r in results if split_variant(r["variant"])[0] == "fp8_current"}
    for r in results:
        key = (r["blocks"], r["batch"])
        net = r["median_ms"] - base[key] if key in base else float("nan")
        ckey = ("fp8_current" + ("@" + split_variant(r["variant"])[1] if "@" in r["variant"] else ""),) + key
        vs = f"{(r['median_ms'] - cur[ckey]) / cur[ckey] * 100:+.1f}%" if ckey in cur and r["variant"].startswith("fp8") else "-"
        ok = {True: "yes", False: "NO"}.get(r.get("bytes_equal_to_fp8_current"), "-")
        cref = {True: "ok", False: "MISMATCH"}.get((r.get("cpu_reference") or {}).get("ok"), "-")
        b0 = r.get("block0")
        b0s = "-" if b0 is None else ("VIOLATION" if "VIOLATION" in (b0["k"], b0["v"]) or not b0["null_slot_finite"]
                                      else ("slot0" if "slot0_only" in (b0["k"], b0["v"]) else "unchanged"))
        print(f"{r['variant']:<18}{r['blocks']:>7}{r['batch']:>6}{r['median_ms']:>10.3f}{r['p10_ms']:>9.3f}{r['p90_ms']:>9.3f}"
              f"{net:>12.3f}{r['per_layer_us']:>14.1f}{vs:>12}{ok:>10}{cref:>9}{b0s:>12}{r['compile_s']:>11.1f}")
    if cores > 1:
        print_concurrent(results, cores)


def print_concurrent(results, cores):
    print(f"\nall {cores} cores at once: per-core median ms, and the max over cores (the number to set beside G2)\n")
    hdr = f"{'variant':<18}{'blocks':>7}{'batch':>6}{'single':>10}{'max':>10}{'max-single':>12}{'max minus noop':>16}{'bytes ok':>10}  per-core medians"
    print(hdr)
    print("-" * len(hdr))
    base = {(r["blocks"], r["batch"]): r["concurrent"]["max_median_ms"] for r in results
            if r["variant"] == "noop" and "concurrent" in r}
    for r in results:
        c = r.get("concurrent")
        if c is None:
            continue
        net = c["max_median_ms"] - base[(r["blocks"], r["batch"])] if (r["blocks"], r["batch"]) in base else float("nan")
        ok = {True: "yes", False: "NO"}.get(c["bytes_equal_all"], "-")
        per = " ".join(f"{m:.3f}" for m in c["per_core_median_ms"])
        print(f"{r['variant']:<18}{r['blocks']:>7}{r['batch']:>6}{r['median_ms']:>10.3f}{c['max_median_ms']:>10.3f}"
              f"{c['max_median_ms'] - r['median_ms']:>12.3f}{net:>16.3f}{ok:>10}  {per}")


def _net(results, rec):
    """Median minus the noop median of the same shape (None if there is no noop row)."""
    for r in results:
        if r["variant"] == "noop" and (r["blocks"], r["batch"]) == (rec["blocks"], rec["batch"]):
            return rec["median_ms"] - r["median_ms"]
    return None


def compare_runs(old, results, meta, path):
    """The change per variant and shape against an earlier JSON of this bench (``old`` = its parsed content)."""
    old_res = {_key(r): r for r in old["results"]}
    new_res = {_key(r): r for r in results}
    om, warnings = old.get("meta", {}), []
    oa, na = om.get("args", {}), meta.get("args", {})
    for label, o, n in (
        ("preset", oa.get("preset", "default"), na.get("preset", "default")),
        ("layers", oa.get("layers"), na.get("layers")),
        ("cache", oa.get("cache"), na.get("cache")),
        ("device_numbers", om.get("device_numbers"), meta.get("device_numbers")),
    ):
        if o != n:
            warnings.append(f"{label} differs: earlier run {o!r}, this run {n!r}; the differences below mix two setups")
    old_list, new_list = old["results"], results
    rows = []
    for r in results:
        o = old_res.get(_key(r))
        if o is None:
            continue
        on, nn_ = _net(old_list, o), _net(new_list, r)
        oc, nc = (o.get("concurrent") or {}).get("max_median_ms"), (r.get("concurrent") or {}).get("max_median_ms")
        rows.append({
            "variant": r["variant"], "blocks": r["blocks"], "batch": r["batch"],
            "old_median_ms": o["median_ms"], "new_median_ms": r["median_ms"],
            "delta_ms": round(r["median_ms"] - o["median_ms"], 4),
            "delta_pct": round((r["median_ms"] - o["median_ms"]) / o["median_ms"] * 100, 2) if o["median_ms"] else None,
            "delta_minus_noop_ms": round(nn_ - on, 4) if on is not None and nn_ is not None else None,
            "old_concurrent_max_ms": oc, "new_concurrent_max_ms": nc,
            "delta_concurrent_max_ms": round(nc - oc, 4) if oc is not None and nc is not None else None,
        })
    return {
        "file": path,
        "earlier_measured_on": om.get("measured_on"),
        "warnings": warnings,
        "rows": rows,
        "only_in_earlier": sorted(set(old_res) - set(new_res)),
        "only_in_this_run": sorted(set(new_res) - set(old_res)),
    }


def print_compare(cmp):
    print(f"\nChange since {cmp['file']} (this run minus earlier run; earlier measured on: {cmp['earlier_measured_on']})")
    for w in cmp["warnings"]:
        print(f"WARNING: {w}")
    hdr = f"{'variant':<18}{'blocks':>7}{'batch':>6}{'earlier':>10}{'now':>10}{'diff ms':>10}{'diff %':>9}{'diff minus noop':>17}{'diff conc max':>15}"
    print(hdr)
    print("-" * len(hdr))
    f = lambda x, w, spec: (f"{x:{spec}}" if x is not None else "-").rjust(w)
    for r in cmp["rows"]:
        print(f"{r['variant']:<18}{r['blocks']:>7}{r['batch']:>6}{r['old_median_ms']:>10.3f}{r['new_median_ms']:>10.3f}"
              f"{r['delta_ms']:>+10.3f}{f(r['delta_pct'], 9, '+.1f')}{f(r['delta_minus_noop_ms'], 17, '+.3f')}"
              f"{f(r['delta_concurrent_max_ms'], 15, '+.3f')}")
    if not cmp["rows"]:
        print("(no variant and shape in common)")
    for label, keys in (("only in the earlier run", cmp["only_in_earlier"]), ("only in this run", cmp["only_in_this_run"])):
        if keys:
            print(f"{label}: " + ", ".join(f"{v} N={b} B={n}" for v, b, n in keys))


def g2_check(results, g2_delta_ms, variant="fp8_current", baseline="bf16", tol=G2_TOLERANCE):
    """Set the bench's own difference (variant minus baseline) beside the full-model G2 difference.

    The bench difference is the max over cores of the per-core medians when the run was concurrent
    (the full model runs every core at once), else the single-core median. ratio = bench / G2.
    """
    by = {_key(r): r for r in results}
    shapes = sorted({(r["blocks"], r["batch"]) for r in results})
    per = []
    for blocks, batch in shapes:
        a, b = by.get((variant, blocks, batch)), by.get((baseline, blocks, batch))
        row = {"blocks": blocks, "batch": batch}
        if a is None or b is None:
            row.update(bench_delta_ms=None, ratio=None, off=None, basis=None,
                       note=f"{variant} or {baseline} was not run at this shape")
            per.append(row)
            continue
        conc = a.get("concurrent") is not None and b.get("concurrent") is not None
        bench = (a["concurrent"]["max_median_ms"] - b["concurrent"]["max_median_ms"]) if conc else a["median_ms"] - b["median_ms"]
        row["basis"] = "max over cores (all cores at once)" if conc else "single core"
        row["bench_delta_ms"] = round(bench, 4)
        if g2_delta_ms == 0:
            row.update(ratio=None, off=True, note="G2 difference is 0, so bench/G2 is undefined")
        else:
            ratio = bench / g2_delta_ms
            off = abs(ratio - 1) > tol
            row["ratio"], row["off"] = round(ratio, 3), off
            row["note"] = (
                f"bench/G2 = {ratio:.2f}, off by {abs(ratio - 1) * 100:.0f}% (more than {tol * 100:.0f}%): the bench misses "
                "something (overlap, contention, a different lowering); look into it before trusting L0 to drop candidates"
                if off else f"bench/G2 = {ratio:.2f}, within {tol * 100:.0f}%"
            )
        per.append(row)
    return {"g2_delta_ms": g2_delta_ms, "variant": variant, "baseline": baseline, "tolerance": tol, "per_shape": per}


def print_g2(g2):
    print(f"\nBench vs full-model G2: {g2['variant']} minus {g2['baseline']}, G2 difference {g2['g2_delta_ms']:+.3f} ms per step")
    for r in g2["per_shape"]:
        head = f"  N={r['blocks']} B={r['batch']}: "
        if r["bench_delta_ms"] is None:
            print(head + r["note"])
        else:
            ratio = "n/a" if r["ratio"] is None else f"{r['ratio']:.2f}"
            print(head + f"bench {r['bench_delta_ms']:+.3f} ms ({r['basis']}), ratio bench/G2 {ratio}")
            print(("  NOTE: " if r["off"] else "    ") + r["note"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cpu", action="store_true", help="dry run on CPU (eager); numbers are not device numbers")
    p.add_argument("--cpu-compile", action="store_true", help="with --cpu: trace under dynamo fullgraph (aot_eager)")
    p.add_argument("--preset", choices=list(PRESETS), default="default",
                   help="shapes: 'served' = per-rank served shapes (block 32 FP8 / 16 BF16, 1024 and 7200 blocks); "
                        "--blocks and --batch override the preset's lists")
    p.add_argument("--blocks", type=int, nargs="+", default=None, help="cache size N in blocks (default: the preset's)")
    p.add_argument("--batch", type=int, nargs="+", default=None, help="decode batch (default: the preset's)")
    p.add_argument("--layers", type=int, default=16, help="global layers written in one graph")
    p.add_argument("--iters", type=int, default=200, help="timed iterations")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--pool", type=int, default=8, help="distinct slot mappings cycled through")
    p.add_argument("--cache", choices=["plain_fp8", "u8"], default="plain_fp8")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--parts", nargs="+", default=["both"], choices=["both", "k", "v"],
                   help="time the full write (both), the K write alone (k) and/or the V write alone (v) of every variant")
    p.add_argument("--no-check", dest="check", action="store_false",
                   help="skip the CPU-reference and block-0 poison check of every variant (saves one compile per variant on a device)")
    p.add_argument("--cores", type=int, default=1,
                   help="N > 1: also run N worker processes, one per logical core, all at once behind a start barrier")
    p.add_argument("--barrier-timeout", type=float, default=3600, help="seconds a core waits for the others (compiles included)")
    p.add_argument("--compare-to", default=None, help="JSON of an earlier run of this bench; print the difference per variant")
    p.add_argument("--g2-delta-ms", type=float, default=None,
                   help="full-model G2 step-time difference (--g2-variant minus --g2-baseline), to set beside the bench")
    p.add_argument("--g2-variant", choices=list(VARIANTS), default="fp8_current")
    p.add_argument("--g2-baseline", choices=list(VARIANTS), default="bf16")
    p.add_argument("--json", default=None, help="write the results here")
    args = p.parse_args(argv)
    if args.cores < 1:
        p.error("--cores must be at least 1")
    args.blocks = args.blocks if args.blocks is not None else list(PRESETS[args.preset]["blocks"])
    args.batch = args.batch if args.batch is not None else list(PRESETS[args.preset]["batch"])
    old = None
    if args.compare_to:
        with open(args.compare_to) as f:
            old = json.load(f)

    cores_info = None
    if args.cores == 1:
        results, measured_on = measure(args)
    else:
        solo, solo_info = run_phase(args, 1)  # one core alone on the chip
        per_core, cores_info = run_phase(args, args.cores)  # all cores at once
        results, measured_on = solo[0], solo_info[0]["measured_on"]
        for r, c in zip(results, aggregate(per_core)):
            r["concurrent"] = c
    print_table(results, measured_on, args.preset, args.cores)
    meta = {
        "measured_on": measured_on,
        "device_numbers": not args.cpu,
        "torch": torch.__version__,
        "preset": args.preset,
        "preset_desc": PRESETS[args.preset]["desc"],
        "args": {k: v for k, v in vars(args).items() if k != "json"},
        "note": "wall time per graph launch incl. host overhead and sync; subtract the noop row",
        "device_numbers_status": "to be measured" if args.cpu else "measured",
    }
    if cores_info is not None:
        meta["concurrent"] = {"cores": args.cores, "workers": cores_info}
    doc = {"meta": meta, "results": results}
    if old is not None:
        doc["compare_to"] = compare_runs(old, results, meta, args.compare_to)
        print_compare(doc["compare_to"])
    if args.g2_delta_ms is not None:
        doc["g2"] = g2_check(results, args.g2_delta_ms, args.g2_variant, args.g2_baseline)
        print_g2(doc["g2"])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(doc, f, indent=1)
        print(f"wrote {args.json}")
    return results


if __name__ == "__main__":
    main()

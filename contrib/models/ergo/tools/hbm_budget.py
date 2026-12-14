#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HBM budget of one logical NeuronCore for a served Ergo configuration, computed on CPU.

Run it before a device start. It needs no device, no torch and no vLLM; only the checkpoint's
``config.json`` (and, if given, its ``model.safetensors.index.json``) and the serving settings.

It adds up, per logical core and in bytes:

* weights: the shard the fork loads (TP over heads and the dense and shared MLPs, expert parallel over
  the routed experts, vocabulary-sharded embedding and head), plus the DSpark drafter and its ring;
* KV pool: vLLM's own rule. The worker budget is ``min(HBM * mem - weights, 0.3 * HBM * mem)``; the pool
  holds ``budget // bytes_per_block`` blocks; the "KV cache size" tokens are
  ``num_blocks / blocks_per_max_len_request * max_model_len``;
* compiled graphs (code and spill), scratchpad and rings: not knowable from the config. They come from
  the memory tables the runtime printed when past starts failed, kept in ``hbm_calibration.json``
  (graph count x measured MiB per graph + scratchpad + rings).

Then it compares the total with the usable HBM and prints ``fits`` or ``does-not-fit`` with the margin.

    python hbm_budget.py --config /path/Ergo/config.json --mem 0.78 \
        --additional-config '{"neuron_config": {"num_seqs_buckets": [32]}}' \
        --spec dspark --drafter-config /path/ergo-dspark/config.json

    python hbm_budget.py --calibrate      # reproduce the past runs in hbm_calibration.json

Accuracy: the weights, the KV block count and the "KV cache size" tokens reproduce the logged values of
six past starts exactly (see ``--calibrate``). The compiled-graph part is an average over measured graphs
(about 3 % error on the runs it was fitted on); graphs of other shapes can differ.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field

GIB = 2**30
MIB = 2**20
DEFAULT_CALIBRATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hbm_calibration.json")

# Defaults of the released Ergo config (the fork's ErgoHFConfig); a config.json overrides them.
ERGO_DEFAULTS = dict(
    vocab_size=262144,
    hidden_size=8192,
    num_hidden_layers=64,
    num_attention_heads=64,
    num_key_value_heads=8,
    head_dim=128,
    first_dense_intermediate_size=32768,
    num_dense_blocks=1,
    moe_intermediate_size=4096,
    shared_intermediate_size=8192,
    num_experts=256,
    num_experts_per_tok=8,
    sliding_window=512,
    global_attention_every_n_layers=4,
)


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def round_up(a: int, b: int) -> int:
    return cdiv(a, b) * b


# --------------------------------------------------------------------------------------- configs


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def ergo_config(raw: dict | None) -> dict:
    """Ergo fields from a config.json dict, with the released defaults for what is missing."""
    cfg = dict(ERGO_DEFAULTS)
    raw = dict(raw or {})
    if "local_attention_window" in raw and "sliding_window" not in raw:
        raw["sliding_window"] = raw["local_attention_window"]
    cfg.update({k: raw[k] for k in ERGO_DEFAULTS if k in raw})
    n = cfg["global_attention_every_n_layers"]
    layer_types = raw.get("layer_types") or [
        "sliding_attention" if (i + 1) % n else "full_attention" for i in range(cfg["num_hidden_layers"])
    ]
    if len(layer_types) != cfg["num_hidden_layers"]:
        raise ValueError(f"layer_types has {len(layer_types)} entries for {cfg['num_hidden_layers']} layers")
    cfg["layer_types"] = list(layer_types)
    return cfg


def check_index(index: dict, cfg: dict) -> list[str]:
    """Warnings where a safetensors index disagrees with the config (layer and expert counts)."""
    keys = list(index.get("weight_map", {}))
    warns = []
    layers = {int(m.group(1)) for k in keys if (m := re.search(r"layers\.(\d+)\.", k))}
    if layers and len(layers) != cfg["num_hidden_layers"]:
        warns.append(f"index names {len(layers)} layers, config has {cfg['num_hidden_layers']}")
    gates = {int(m.group(1)) for k in keys if (m := re.search(r"layers\.(\d+)\..*gate_kernel", k))}
    want = cfg["num_hidden_layers"] - cfg["num_dense_blocks"]
    if gates and len(gates) != want:
        warns.append(f"index has routers in {len(gates)} layers, config implies {want} MoE layers")
    if not keys:
        warns.append("index has an empty weight_map")
    return warns


# --------------------------------------------------------------------------------------- weights


def target_weight_bytes(cfg: dict, tp: int) -> dict[str, int]:
    """Bytes of the target model's parameters and buffers on one rank, by category.

    Mirrors the fork's modules: bf16 projections, an fp32 embedding table and fp32 norms and gates,
    FP8 routed experts with fp32 scales, ``num_experts // tp`` experts per rank.
    """
    H, V, hd = cfg["hidden_size"], cfg["vocab_size"], cfg["head_dim"]
    nq, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    if nq % tp:
        raise ValueError(f"{nq} query heads do not split over TP={tp}")
    kv_per_rank = 1 if tp >= nkv else nkv // tp
    if tp >= nkv and tp % nkv:
        raise ValueError(f"TP={tp} is not a multiple of the {nkv} KV heads")
    q_size, kv_size = nq // tp * hd, kv_per_rank * hd
    n_layers, n_dense = cfg["num_hidden_layers"], cfg["num_dense_blocks"]
    n_moe = n_layers - n_dense
    E, I, Is = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["shared_intermediate_size"]
    for what, n in (("experts", E), ("shared intermediate size", Is), ("vocabulary", V),
                    ("dense intermediate size", cfg["first_dense_intermediate_size"])):
        if n % tp:
            raise ValueError(f"{what} ({n}) does not split over TP={tp}")
    El = E // tp
    bf, f32, f8 = 2, 4, 1

    out = {
        "embedding (fp32, vocab-sharded)": V * H * f32 // tp,
        "lm_head (bf16)": V * H * bf // tp,
        "attention": n_layers * ((H * (q_size + 2 * kv_size) + q_size * H) * bf + 2 * hd * bf),
        "norms and residual gates (fp32)": n_layers * 8 * H * f32 + H * f32,
        "dense mlp (layer 0..)": n_dense * 2 * H * (cfg["first_dense_intermediate_size"] // tp) * bf,
        "routed experts (fp8 + scales + norm)": n_moe * (2 * El * H * I * f8 + (El * I + El * H) * f32 + El * H * f32),
        "router": n_moe * (H * E * bf + E * f32),
        "shared expert": n_moe * (2 * H * (Is // tp) * bf + H * f32),
        "rope tables (fp32 buffers)": 4 * 1024 * (hd // 2) * f32,
    }
    return out


def drafter_weight_bytes(dcfg: dict, tp: int, vocab_size: int, hidden_size: int) -> dict[str, int]:
    """Parameters of a DSpark drafter on one rank (its embedding and head are bf16 placeholders)."""
    H = dcfg.get("hidden_size", hidden_size)
    nq, nkv, hd = dcfg["num_attention_heads"], dcfg["num_key_value_heads"], dcfg.get("head_dim", 128)
    L = dcfg["num_hidden_layers"]
    inter = dcfg["intermediate_size"]
    kv_per_rank = 1 if tp >= nkv else nkv // tp
    q_size, kv_size = nq // tp * hd, kv_per_rank * hd
    bf = 2
    n_target = len((dcfg.get("dflash_config") or {}).get("target_layer_ids") or [])
    rank = dcfg.get("markov_rank") or (dcfg.get("dflash_config") or {}).get("markov_rank", 0)
    V = dcfg.get("vocab_size", vocab_size)
    return {
        "drafter layers": L * ((H * (q_size + 2 * kv_size) + q_size * H + 3 * H * (inter // tp)) * bf + 2 * H * bf + 2 * hd * bf),
        "drafter fc": n_target * H * (H // tp) * bf,
        "drafter norms": 2 * H * bf,
        "drafter embedding (bf16 placeholder)": V * H * bf // tp,
        "drafter lm_head (bf16 placeholder)": V * H * bf // tp,
        "drafter markov heads": 2 * (V // tp) * rank * bf,
    }


def dspark_ring_bytes(dcfg: dict, tp: int, slots: int, window: int | None) -> tuple[int, int, int]:
    """(ring bytes, fused context K/V weight bytes, ring length) of the DSpark KV ring on one rank."""
    hd = dcfg.get("head_dim", 128)
    nkv = dcfg["num_key_value_heads"]
    kv_per_rank = 1 if tp >= nkv else nkv // tp
    trained = dcfg.get("sliding_window")
    w = window if window is not None else trained
    if w is None:
        raise ValueError("DSpark needs a window: the drafter config has no sliding_window; pass --dspark-window")
    if w <= 0:
        raise ValueError(f"DSpark window must be positive, got {w}")
    w = min(w, trained) if trained else w
    ring_len = w + dcfg["block_size"]
    L = dcfg["num_hidden_layers"]
    kv = 2 * L * (slots + 1) * ring_len * kv_per_rank * hd * 2
    pos = (slots + 1) * ring_len * 4
    fused = L * 2 * kv_per_rank * hd * dcfg.get("hidden_size", 8192) * 2
    return kv + pos, fused, ring_len


# --------------------------------------------------------------------------------------- KV pool


@dataclass
class KVPlan:
    block_size: int
    kv_dtype: str  # "bf16" or "fp8-global"
    bytes_per_block: int
    blocks_per_request: int
    n_global: int
    n_sliding: int
    group_layers: int
    groups: list[tuple[str, int, int]] = field(default_factory=list)  # (kind, block tokens, layers)
    page_bytes: dict[str, int] = field(default_factory=dict)


def plan_kv(cfg: dict, tp: int, dcp: int, block_size: int, kv_dtype: str, max_model_len: int,
            max_in_flight_tokens: int) -> KVPlan:
    """Groups, bytes per block and blocks per max-length request, as vLLM 0.32 builds them for Ergo."""
    kinds = cfg["layer_types"]
    n_global = sum(t == "full_attention" for t in kinds)
    n_sliding = len(kinds) - n_global
    hd, nkv = cfg["head_dim"], cfg["num_key_value_heads"]
    kv_per_rank = 1 if tp >= nkv else nkv // tp
    window = cfg["sliding_window"]
    bpt_bf16 = 2 * kv_per_rank * hd * 2
    bpt_fp8 = 2 * kv_per_rank * hd * 1
    if kv_dtype == "bf16":
        g_bpt = s_bpt = bpt_bf16
        g_bs = s_bs = block_size
    elif kv_dtype == "fp8-global":
        # Sliding layers keep BF16 with a smaller block so every layer has the same page (the runner's rule).
        g_bpt, s_bpt = bpt_fp8, bpt_bf16
        page = block_size * min(g_bpt, s_bpt)
        g_bs, s_bs = page // g_bpt, page // s_bpt
        if page % s_bpt or s_bs < 16:
            raise ValueError(f"block size {block_size} gives a sliding block of {page / s_bpt} tokens")
    else:
        raise ValueError(f"unknown KV dtype {kv_dtype!r}")
    g_page, s_page = g_bs * g_bpt, s_bs * s_bpt
    if n_global and n_sliding and g_page != s_page:
        raise ValueError(f"global page {g_page} B and sliding page {s_page} B differ; vLLM needs one page size")
    # vLLM's grouping of two attention types: the group size is the smaller count, or the larger one
    # when the counts are within a factor of 1.5.
    counts = [c for c in (n_global, n_sliding) if c]
    group_size = min(counts)
    if max(counts) < min(counts) * 1.5:
        group_size = max(counts)
    groups: list[tuple[str, int, int]] = []
    per_request = 0
    if n_global:
        n = cdiv(n_global, group_size)
        groups += [("global", g_bs * dcp, group_size)] * n
        per_request += n * cdiv(cdiv(max_model_len, dcp), g_bs)
    if n_sliding:
        n = cdiv(n_sliding, group_size)
        groups += [("sliding", s_bs, group_size)] * n
        tokens = min(window - 1 + max_in_flight_tokens, max_model_len)
        per_request += n * (cdiv(tokens, s_bs) + 1)
    page = g_page if n_global else s_page
    return KVPlan(block_size, kv_dtype, group_size * page, per_request, n_global, n_sliding, group_size, groups,
                  {"global": g_page, "sliding": s_page})


# --------------------------------------------------------------------------------------- the budget


@dataclass
class Settings:
    cfg: dict
    tp: int = 64
    dcp: int = 8
    mem: float = 0.8
    max_model_len: int = 524288
    block_size: int = 32
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 2048
    num_seqs_buckets: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    decode_context_buckets: list[int] = field(default_factory=lambda: [65536, 262144])
    kv_dtype: str = "bf16"
    fp8_carrier: str = "alias"  # "separate" adds one FP8 buffer per global layer
    drafter_cfg: dict | None = None
    dspark_window: int | None = 4096
    max_concurrent_batches: int | None = None  # default: 1 with a drafter, 2 without (async scheduling)
    kv_cap_fraction: float = 0.30
    reserved_headroom_gib: float | None = None
    hbm_gib: float = 24.0
    shares_head: bool = True  # the drafter's embedding and head alias the target's tables


def graph_count(s: Settings, prof: dict) -> dict[str, int]:
    ctx = sorted(set(s.decode_context_buckets) | {s.max_model_len})
    targets = len(s.num_seqs_buckets) * len(ctx)
    return {
        "decode_targets": targets,
        "graphs_per_target": prof["graphs_per_decode_target"],
        "prefill_graphs": prof["prefill_graphs"],
        "total": targets * prof["graphs_per_decode_target"] + prof["prefill_graphs"],
    }


def compute_budget(s: Settings, calib: dict) -> dict:
    """All figures of one rank in bytes, plus the vLLM-visible KV numbers and the verdict."""
    spec = s.drafter_cfg is not None
    prof = calib["profiles"]["dspark" if spec else "bf16"]
    weights = target_weight_bytes(s.cfg, s.tp)
    drafter: dict[str, int] = {}
    if spec:
        drafter = drafter_weight_bytes(s.drafter_cfg, s.tp, s.cfg["vocab_size"], s.cfg["hidden_size"])
        ring, fused, ring_len = dspark_ring_bytes(s.drafter_cfg, s.tp, s.max_num_seqs, s.dspark_window)
        drafter["dspark ring (K, V, positions)"] = ring
        drafter["dspark fused context K/V weight"] = fused
    w_target, w_draft = sum(weights.values()), sum(drafter.values())
    w_acc = w_target + w_draft  # what the worker subtracts from the KV budget

    in_flight = s.max_concurrent_batches or (1 if spec else 2)
    plan = plan_kv(s.cfg, s.tp, s.dcp, s.block_size, s.kv_dtype, s.max_model_len, in_flight * s.max_num_batched_tokens)
    hbm = int(s.hbm_gib * GIB)
    if s.reserved_headroom_gib is None:
        total_budget = int(hbm * s.mem)
        budget = max(min(max(total_budget - w_acc, 0), int(total_budget * s.kv_cap_fraction)), 0)
    else:
        budget = max(hbm - w_acc - int(s.reserved_headroom_gib * GIB), 0)
    num_blocks = budget // plan.bytes_per_block
    kv_pool = num_blocks * plan.bytes_per_block
    kv_tokens = int(num_blocks / plan.blocks_per_request * s.max_model_len)
    carrier = 0
    if s.kv_dtype == "fp8-global" and s.fp8_carrier == "separate":
        carrier = num_blocks * plan.n_global * plan.page_bytes["global"]

    graphs = graph_count(s, prof)
    graph_bytes = int(graphs["total"] * prof["graph_mib"] * MIB)
    scratch = int(prof["scratch_mib"] * MIB)
    rings = int(prof["rings_mib"] * MIB)
    extra = int(prof["extra_tensors_mib"] * MIB)

    cats = {
        "weights shard (target)": w_target,
        "drafter (weights + ring + fused K/V)": w_draft,
        "KV pool": kv_pool,
        "FP8 separate carriers": carrier,
        "runtime tensors, aliasing (measured)": extra,
        "compiled graphs: code + spill": graph_bytes,
        "scratchpad": scratch,
        "DMA rings": rings,
    }
    total = sum(cats.values())
    usable = int(calib["usable_gib"] * GIB)
    margin = usable - total
    return {
        "categories": cats,
        "weights_detail": weights,
        "drafter_detail": drafter,
        "weights_accounted": w_acc,
        "kv": {
            "budget": budget, "num_blocks": num_blocks, "bytes_per_block": plan.bytes_per_block,
            "blocks_per_request": plan.blocks_per_request, "tokens": kv_tokens,
            "groups": plan.groups, "max_in_flight_tokens": in_flight * s.max_num_batched_tokens,
        },
        "graphs": graphs,
        "tensors": w_target + w_draft + kv_pool + carrier + extra,
        "nontensor": graph_bytes + scratch + rings,
        "total": total,
        "usable": usable,
        "margin": margin,
        "verdict": "fits" if margin >= 0 else "does-not-fit",
        "tight": 0 <= margin < int(0.5 * GIB),
    }


def render(res: dict, label: str = "") -> str:
    g = lambda b: f"{b / GIB:8.3f} GiB"  # noqa: E731
    lines = [f"HBM budget per logical core{(' - ' + label) if label else ''}"]
    for k, v in res["categories"].items():
        if v:
            lines.append(f"  {k:<42}{g(v)}")
    lines.append(f"  {'total':<42}{g(res['total'])}")
    lines.append(f"  {'usable (HBM less runtime reserve)':<42}{g(res['usable'])}")
    kv, gr = res["kv"], res["graphs"]
    lines.append(f"  KV: {kv['num_blocks']} blocks of {kv['bytes_per_block']} B, "
                 f"{kv['blocks_per_request']} blocks per max-length request, {kv['tokens']:,} tokens")
    lines.append(f"  graphs: {gr['decode_targets']} decode targets x {gr['graphs_per_target']} + "
                 f"{gr['prefill_graphs']} prefill = {gr['total']}")
    word = res["verdict"] + (" (tight, under 0.5 GiB)" if res["tight"] else "")
    lines.append(f"VERDICT: {word}, margin {res['margin'] / GIB:+.3f} GiB")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------- calibration


def settings_for_run(run: dict, cfg: dict, drafter_cfg: dict | None) -> Settings:
    return Settings(
        cfg=cfg, mem=run["mem"], max_model_len=run["max_model_len"], max_num_seqs=run["max_num_seqs"],
        num_seqs_buckets=run["num_seqs_buckets"], decode_context_buckets=run["decode_context_length_buckets"],
        kv_dtype=run["kv"], fp8_carrier=run.get("fp8_carrier", "alias"),
        drafter_cfg=drafter_cfg if run.get("spec") == "dspark" else None,
    )


# The released DSpark drafter's config.json fields that the budget reads.
DSPARK_DRAFTER = dict(
    hidden_size=8192, num_attention_heads=64, num_key_value_heads=8, head_dim=128, num_hidden_layers=5,
    intermediate_size=16384, block_size=8, sliding_window=32768, vocab_size=262144, markov_rank=256,
    dflash_config={"target_layer_ids": [1, 16, 31, 46, 61]},
)


def calibrate(calib: dict, cfg: dict, drafter_cfg: dict) -> tuple[list[dict], bool]:
    """Compare the model with every logged run. Returns (rows, all_ok)."""
    rows, ok = [], True
    for run in calib["runs"]:
        res = compute_budget(settings_for_run(run, cfg, drafter_cfg), calib)
        m = run["measured"]
        row = {"run": run["label"], "checks": []}

        def check(name, predicted, measured, tol, unit):
            good = abs(predicted - measured) <= tol
            row["checks"].append({"name": name, "predicted": predicted, "measured": measured, "tol": tol,
                                  "unit": unit, "ok": good})
            return good

        allgood = True
        allgood &= check("KV tokens", res["kv"]["tokens"], m["kv_tokens"], 0, "tokens")
        allgood &= check("weights", round(res["weights_accounted"] / GIB, 2), m["weights_gib"], 0.0001, "GiB")
        allgood &= check("KV budget", round(res["kv"]["budget"] / GIB, 2), m["kv_budget_gib"], 0.0001, "GiB")
        if "tensors_gib" in m:
            allgood &= check("tensors on device", round(res["tensors"] / GIB, 3), m["tensors_gib"], 0.012, "GiB")
        if "nontensor_mib" in m:
            n_loaded = m["graphs_loaded"]
            prof = calib["profiles"]["dspark" if run.get("spec") else "bf16"]
            pred = n_loaded * prof["graph_mib"] + prof["scratch_mib"] + prof["rings_mib"]
            allgood &= check(f"non-tensor at {n_loaded} graphs", round(pred, 1), m["nontensor_mib"],
                             0.05 * m["nontensor_mib"], "MiB")
        verdict_ok = (res["verdict"] == "fits") == run["expect_fit"]
        row["checks"].append({"name": "verdict", "predicted": res["verdict"],
                              "measured": "fits" if run["expect_fit"] else "does-not-fit",
                              "tol": 0, "unit": "", "ok": verdict_ok, "margin_gib": round(res["margin"] / GIB, 3),
                              "outcome": run["outcome"]})
        row["ok"] = bool(allgood and verdict_ok)
        ok &= row["ok"]
        rows.append(row)
    return rows, ok


def render_calibration(rows: list[dict]) -> str:
    out = []
    for r in rows:
        out.append(f"{r['run']}: {'ok' if r['ok'] else 'MISMATCH'}")
        for c in r["checks"]:
            flag = "ok " if c["ok"] else "BAD"
            extra = f" (margin {c['margin_gib']:+.3f} GiB, past outcome: {c['outcome']})" if "margin_gib" in c else ""
            out.append(f"    {flag} {c['name']:<28} predicted {c['predicted']} measured {c['measured']}"
                       f" tol {c['tol']} {c['unit']}{extra}")
    return "\n".join(out)


# --------------------------------------------------------------------------------------- CLI


def _int_list(text: str) -> list[int]:
    return [int(x) for x in text.replace(" ", "").split(",") if x]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calibrate", action="store_true", help="reproduce the logged runs in the calibration file")
    p.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    p.add_argument("--config", help="checkpoint config.json (the released defaults when omitted)")
    p.add_argument("--index", help="checkpoint model.safetensors.index.json, checked against the config")
    p.add_argument("--tp", type=int, default=64)
    p.add_argument("--dcp", type=int, default=8)
    p.add_argument("--mem", type=float, default=0.8, help="--gpu-memory-utilization")
    p.add_argument("--max-model-len", type=int, default=524288)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--max-num-batched-tokens", type=int, default=2048)
    p.add_argument("--num-seqs-buckets", type=_int_list)
    p.add_argument("--decode-context-buckets", type=_int_list)
    p.add_argument("--additional-config", help="the --additional-config JSON; its neuron_config sets the buckets")
    p.add_argument("--kv-cache-dtype", choices=["auto", "fp8_e4m3"], default="auto",
                   help="fp8_e4m3 means FP8 on the global layers only (the supported layout)")
    p.add_argument("--fp8-carrier", choices=["alias", "separate"], default="alias",
                   help="VLLM_NEURON_FP8_KV_CARRIER=separate gives each FP8 layer its own buffer")
    p.add_argument("--spec", choices=["none", "dspark"], default="none")
    p.add_argument("--drafter-config", help="drafter config.json (the released DSpark defaults when omitted)")
    p.add_argument("--dspark-window", type=int, default=4096, help="VLLM_NEURON_DSPARK_WINDOW")
    p.add_argument("--max-concurrent-batches", type=int,
                   help="in-flight batches the sliding-window reservation counts (default 2, or 1 with a drafter)")
    p.add_argument("--kv-cap-fraction", type=float, default=0.30, help="VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION")
    p.add_argument("--reserved-headroom-gib", type=float, help="VLLM_NEURON_RESERVED_HEADROOM_GIB")
    p.add_argument("--min-margin-gib", type=float, default=0.0, help="exit 1 unless the margin is at least this")
    p.add_argument("--json", action="store_true")
    return p


def settings_from_args(a: argparse.Namespace) -> tuple[Settings, list[str]]:
    cfg = ergo_config(load_json(a.config) if a.config else None)
    warns = check_index(load_json(a.index), cfg) if a.index else []
    nc = {}
    if a.additional_config:
        nc = (json.loads(a.additional_config).get("neuron_config")) or {}
    buckets = a.num_seqs_buckets or nc.get("num_seqs_buckets") or [1, 2, 4, 8, 16, 32]
    ctx = a.decode_context_buckets or nc.get("decode_context_length_buckets") or [65536, 262144]
    drafter = None
    if a.spec == "dspark":
        drafter = dict(DSPARK_DRAFTER)
        if a.drafter_config:
            raw = load_json(a.drafter_config)
            drafter.update({k: v for k, v in raw.items() if k in DSPARK_DRAFTER or k == "dflash_config"})
    s = Settings(
        cfg=cfg, tp=a.tp, dcp=a.dcp, mem=a.mem, max_model_len=a.max_model_len, block_size=a.block_size,
        max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_num_batched_tokens,
        num_seqs_buckets=list(buckets), decode_context_buckets=list(ctx),
        kv_dtype="fp8-global" if a.kv_cache_dtype == "fp8_e4m3" else "bf16", fp8_carrier=a.fp8_carrier,
        drafter_cfg=drafter, dspark_window=a.dspark_window, max_concurrent_batches=a.max_concurrent_batches,
        kv_cap_fraction=a.kv_cap_fraction, reserved_headroom_gib=a.reserved_headroom_gib,
    )
    return s, warns


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    calib = load_json(a.calibration)
    if a.calibrate:
        rows, ok = calibrate(calib, ergo_config(None), DSPARK_DRAFTER)
        print(json.dumps(rows, indent=1) if a.json else render_calibration(rows))
        return 0 if ok else 1
    s, warns = settings_from_args(a)
    res = compute_budget(s, calib)
    if a.json:
        print(json.dumps({**res, "warnings": warns}, indent=1, default=str))
    else:
        for w in warns:
            print(f"warning: {w}", file=sys.stderr)
        print(render(res))
    return 0 if res["margin"] >= int(a.min_margin_gib * GIB) else 1


if __name__ == "__main__":
    sys.exit(main())

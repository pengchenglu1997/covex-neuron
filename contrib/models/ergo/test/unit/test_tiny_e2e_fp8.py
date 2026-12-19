# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end test of Ergo with the FP8 global-KV configuration, through the real vLLM engine.

Reproduces (or rules out) the device failure of 2026-12-13: with ``--kv-cache-dtype fp8_e4m3
--kv-cache-dtype-skip-layers sliding_window``, ``fp8_packed_kv`` and prefix caching, prompts
that need several prefill chunks answered with a degenerate repeat from the first token,
while short prompts and the BF16 server were fine.

The test builds a random-weight tiny Ergo (``ergo_tiny_ckpt``): 4 layers (sliding, global,
sliding, global), 1 KV head, TP 2, DCP 2 on the global layers, sliding window 32, block
size 32, 512-token KV segments. It runs ``LLM()`` with greedy sampling and raw logits for

  * ``bf16``: the BF16 KV cache;
  * ``fp8`` arms: ``kv_cache_dtype="fp8_e4m3"``, ``kv_cache_dtype_skip_layers=["sliding_window"]``,
    ``fp8_packed_kv``, ``VLLM_NEURON_FP8_KV_CARRIER`` in {separate, separate_fp8, uint8}, and the
    global-prefill read either through the BF16 copy (the branch's fix) or through the packed-FP8
    kernel read (``VLLM_NEURON_ERGO_FP8_PREFILL_BF16=0``, the code path the device failed on),

on prompts shorter than the window, between the window and a chunk, and spanning 2-3+ chunks,
then the short prompt again after the long ones (state check), then a concurrent batch.
FP8 logits are compared with the BF16 logits of the same prompt. Every attention path that ran
(NKI kernel in the simulator, or the torch fallback) is logged to ``<out>/paths_<arm>.jsonl``.

How the arm toggles reach the engine workers. The workers are separate processes (``mp`` backend;
vLLM forces ``spawn`` under WSL, ``fork`` elsewhere). A module global or a monkeypatch set in the pytest
process reaches a forked worker but not a spawned one, so nothing here depends on that:

  * every toggle is an environment variable (``VLLM_NEURON_FP8_KV_CARRIER``, ``VLLM_NEURON_ERGO_FP8_PREFILL_BF16``,
    ``VLLM_NEURON_ERGO_MOE_REFERENCE``), read by the worker at its own import of ``ergo_neuron``;
  * the path probes are installed in every worker by a ``sitecustomize`` written to ``<out>/hook`` and put
    first on ``PYTHONPATH``: it installs a post-import hook on ``ergo_neuron.model`` that loads this file
    and calls ``_install_path_probe`` (idempotent);
  * after each arm ``_assert_arm_effective`` reads ``paths_<arm>.jsonl`` and fails unless every worker
    reported the toggles of the arm and its global prefill read the cache the arm asks for (BF16 copy for
    ``p1``, packed FP8 for ``p0``, BF16 cache for ``bf16``). An arm that never reached the workers
    cannot pass: empty paths fail too.

Run (CPU box, never touches the Neuron devices):
    ERGO_E2E_OUT=/some/dir pytest contrib/models/ergo/test/unit/test_tiny_e2e_fp8.py -s
Select: -k "chunk512 and sep"  (see ARMS and CHUNKS).
"""

import collections
import contextlib
import functools
import json
import os
import random
import time

import pytest
import torch

from vllm_neuron import envs

from ergo_tiny_ckpt import ARCHITECTURE, TINY, make_tiny_checkpoint  # noqa: F401

pytestmark = [
    pytest.mark.slow,  # minutes per arm: run with `-m slow` or `scripts/cpu-tests.sh e2e`
    pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."),
]

_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

VOCAB = TINY["vocab_size"]
WINDOW = TINY["sliding_window"]
BLOCK = 32
SEG = 512
TP, DCP = 2, 2
MAX_TOKENS = int(os.environ.get("ERGO_E2E_MAX_TOKENS", "6"))
OUT = os.environ.get("ERGO_E2E_OUT", "/tmp/ergo_e2e_out")

# (name, carrier, prefill_bf16). BF16 is the reference arm of every comparison.
ARMS = {
    "bf16": dict(kv="auto", carrier=None, prefill_bf16=None),
    "fp8_sep_p1": dict(kv="fp8_e4m3", carrier="separate", prefill_bf16=True),
    "fp8_sep_p0": dict(kv="fp8_e4m3", carrier="separate", prefill_bf16=False),
    "fp8_sep8_p1": dict(kv="fp8_e4m3", carrier="separate_fp8", prefill_bf16=True),
    "fp8_sep8_p0": dict(kv="fp8_e4m3", carrier="separate_fp8", prefill_bf16=False),
    "fp8_u8_p0": dict(kv="fp8_e4m3", carrier="uint8", prefill_bf16=False),
}
# Prefill chunk (num_batched_tokens bucket). 128: the global-layer prefill runs the torch fallback
# of segmented_attention_cp (the NKI CP kernel needs the Q chunk to be a multiple of a supported
# segment size). 512: the NKI kernel in the simulator, as on device (2048 there).
CHUNKS = {"chunk128": 128, "chunk256": 256, "chunk512": 512}
# chunk256 puts the prefill MoE above 128 tokens, so the CTE kernel runs (moe.py: T >= 129 takes it) without the
# chunk 512 case; chunk128 stays in the TKG band (T <= 128). See notes/2026-12-14-moe-assert-and-mem.md.


def _prompt(n: int, seed: int) -> list[int]:
    r = random.Random(seed)
    return [r.randrange(3, VOCAB) for _ in range(n)]


def _prompts(chunk: int):
    """name -> token ids. Sequential phase, then the concurrent batch."""
    short, mid = 20, 100  # shorter than the window; between the window and a chunk (for chunk 128: ~one chunk)
    mid = min(mid, chunk - 28)
    two, three = 2 * chunk + 70, 3 * chunk + 100
    seq = [("short", _prompt(short, 1)), ("mid", _prompt(mid, 2)), ("two_chunks", _prompt(two, 3)),
           ("three_chunks", _prompt(three, 4)), ("short_again", _prompt(short, 1))]
    conc = [("c_short", _prompt(short + 4, 5)), ("c_mid", _prompt(mid, 6)),
            ("c_three_chunks", _prompt(three - 40, 7)), ("c_short_again", _prompt(short, 1)),
            ("c_three_chunks_apc", _prompt(three, 4))]  # same tokens as a sequential prompt: prefix-cache hit
    return seq, conc


@contextlib.contextmanager
def _env(overrides):
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update({k: v for k, v in overrides.items() if v is not None})
    for k, v in overrides.items():
        if v is None:
            os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --- which attention / MoE path ran ------------------------------------------------------------


def _install_path_probe(path: str) -> list:
    """Wrap the kernel-or-fallback predicates so every call appends one JSON line (any process).

    Returns the undo list. The wrappers are installed in this process before the engine forks its
    workers, so the TP workers log too (pid in each line).
    """
    import vllm_neuron.functional.attention.attention_cte as cte
    import vllm_neuron.functional.attention.attention_decode as dec
    import vllm_neuron.functional.attention.attention_segmented_cte as seg
    import ergo_neuron.moe as moe

    import vllm_neuron.functional as _nf

    if getattr(_nf, "_e2e_probe_path", None) is not None:
        return []  # already installed in this process (parent before a fork, or the worker hook)
    undo = []

    def log(rec):
        with open(path, "a") as f:
            f.write(json.dumps({"pid": os.getpid(), **rec}) + "\n")

    def wrap_pred(mod, name, describe):
        orig = getattr(mod, name)

        @functools.wraps(orig)
        def w(*a, **k):
            r = orig(*a, **k)
            log({"fn": name, "nki": bool(r), **describe(*a, **k)})
            return r

        setattr(mod, name, w)
        undo.append((mod, name, orig))

    wrap_pred(seg, "_can_use_segmented_kernel",
              lambda q, **k: {"role": "swa_prefill_segmented", "q": list(q.shape), "seg": k.get("kv_segment_size"),
                              "block": k.get("block_size"), "window": k.get("sliding_window")})
    wrap_pred(seg, "_can_use_segmented_cp_kernel",
              lambda q, **k: {"role": "global_prefill_dcp", "q": list(q.shape), "fp8_packed": k.get("fp8_packed"),
                              "k_scale": k.get("k_scale") is not None})
    wrap_pred(dec, "_can_use_attention_block_kernel",
              lambda X, V_cache, active_blocks_table=None, **k: {"role": "decode", "x": list(X.shape),
                                                              "v": str(V_cache.dtype), "dcp": k.get("dcp_size")})
    if hasattr(cte, "_can_use_flash_attention_kernel"):
        wrap_pred(cte, "_can_use_flash_attention_kernel", lambda *a, **k: {"role": "flash_prefill"})
    for name in ("_routed_tkg", "_routed_blocksparse", "_routed_reference"):
        orig = getattr(moe.ErgoMoE, name)

        @functools.wraps(orig)
        def w(self, x, comb, _n=name, _o=orig):
            log({"fn": _n, "role": "moe", "nki": _n != "_routed_reference", "t": x.shape[0]})
            return _o(self, x, comb)

        setattr(moe.ErgoMoE, name, w)
        undo.append((moe.ErgoMoE, name, orig))

    # NaN probe: where a NaN first appears (layer, sublayer), per process.
    import ergo_neuron.model as em
    import ergo_neuron.attention as ergo_attention

    def nan_count(t):
        if isinstance(t, tuple):
            t = t[0]
        return int(torch.isnan(t.float()).sum()) if torch.is_tensor(t) else -1

    def nan_blocks(t):
        """Ids (first 8) of the cache blocks that hold a NaN: a block of another layer read as FP8 shows here."""
        if not torch.is_tensor(t):
            return []
        return torch.isnan(t.float()).flatten(1).any(1).nonzero().flatten().tolist()[:8]

    import vllm_neuron.functional as NF

    orig_cp = NF.segmented_attention_cp

    @functools.wraps(orig_cp)
    def cp_wrapped(q, k_cache, v_cache, block_tables, prior_tokens=None, **kw):
        out = orig_cp(q, k_cache, v_cache, block_tables, prior_tokens=prior_tokens, **kw)
        log({"fn": "segmented_attention_cp", "role": "cpdiag", "nki": True, "q": list(q.shape),
             "k": [str(k_cache.dtype)] + list(k_cache.shape), "prior": None if prior_tokens is None else prior_tokens.flatten()[:2].tolist(),
             "fp8_packed": bool(kw.get("fp8_packed")),
             "nan_k_blocks": nan_blocks(k_cache), "nan_v_blocks": nan_blocks(v_cache),
             "bt_blocks": sorted(set(block_tables.flatten().tolist()))[:16], "bt": list(block_tables.shape), "bt_nonzero": int((block_tables > 0).sum()),
             "nan_q": nan_count(q), "nan_k": nan_count(k_cache), "nan_v": nan_count(v_cache), "nan_out": nan_count(out),
             "rank": int(kw["cp_rank"].flatten()[0])})
        return out

    NF.segmented_attention_cp = cp_wrapped
    undo.append((NF, "segmented_attention_cp", orig_cp))
    NF._e2e_probe_path = path
    undo.append((NF, "_e2e_probe_path", None))
    # What this process sees of the arm toggles (read from its own env / module globals).
    log({"fn": "toggle", "role": "toggle", "nki": False,
         "fp8_prefill_bf16": bool(ergo_attention._FP8_PREFILL_BF16), "moe_reference": bool(moe._REFERENCE),
         "carrier": os.environ.get("VLLM_NEURON_FP8_KV_CARRIER"),
         "env_prefill": os.environ.get("VLLM_NEURON_ERGO_FP8_PREFILL_BF16")})

    for cls, meth, role in ((em.ErgoAttention, "forward_prefill", "attn_prefill"),
                            (em.ErgoAttention, "forward_decode", "attn_decode"),
                            (em.ErgoDecoderLayer, "forward", "layer")):
        orig = getattr(cls, meth)

        @functools.wraps(orig)
        def w(self, *a, _o=orig, _r=role, **k):
            nin = nan_count(a[0])
            out = _o(self, *a, **k)
            log({"fn": _r, "role": "nan", "nki": False, "layer": self.layer_idx, "tokens": int(a[0].shape[0]),
                 "nan_in": nin, "nan_out": nan_count(out)})
            return out

        setattr(cls, meth, w)
        undo.append((cls, meth, orig))
    return undo


def _summarize_paths(path: str) -> dict:
    c = collections.Counter()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r["role"] == "toggle":
                continue
            if r["role"] in ("nan", "cpdiag"):
                if r["role"] == "nan" and r["nan_out"] > 0 and r["nan_in"] == 0:
                    c[("FIRST-NAN", f"layer{r['layer']}", r["fn"])] += 1
                continue
            c[(r["role"], "NKI" if r["nki"] else "torch", r["fn"])] += 1
    return {f"{role}/{kind}/{fn}": n for (role, kind, fn), n in sorted(c.items())}


# --- reaching the workers ----------------------------------------------------------------------

_HOOK_SRC = """\
import os, sys
if os.environ.get("ERGO_E2E_PROBE_PATH") and os.environ.get("ERGO_E2E_TESTFILE"):
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "ergo_neuron.model":
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    break
            else:
                return None
            loader, orig = spec.loader, spec.loader.exec_module

            def exec_module(module, _orig=orig):
                _orig(module)
                import importlib.util as u
                tf = os.environ["ERGO_E2E_TESTFILE"]
                sys.path.insert(0, os.path.dirname(tf))
                s = u.spec_from_file_location("ergo_e2e_worker_probe", tf)
                m = u.module_from_spec(s)
                s.loader.exec_module(m)
                m._install_path_probe(os.environ["ERGO_E2E_PROBE_PATH"])

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
"""


def _write_worker_hook() -> str:
    d = os.path.join(OUT, "hook")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "sitecustomize.py"), "w") as f:
        f.write(_HOOK_SRC)
    return d


def _read_paths(path: str) -> list:
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def _assert_arm_effective(arm: str, cfg: dict, path_log: str) -> None:
    """The recorded paths of a finished arm prove its toggles took effect in the engine workers."""
    recs = _read_paths(path_log)
    me = os.getpid()
    work = [r for r in recs if r["role"] != "toggle" and r["pid"] != me]
    pids = {r["pid"] for r in work}
    assert len(pids) >= TP, (f"{arm}: only {len(pids)} worker process(es) logged paths (need {TP}); "
                             f"the probes did not reach the workers: {path_log}")
    toggles = [r for r in recs if r["role"] == "toggle"]
    # An empty list would let every check below pass without looking at anything (found in the 12-14 review).
    assert toggles, f"{arm}: no process logged the arm's toggles, so nothing was checked: {path_log}"
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == "spawn":
        # spawned workers install the probe themselves: each one must have reported its toggles
        assert pids <= {r["pid"] for r in toggles}, f"{arm}: workers {pids} without a toggle record"
    for t in toggles:
        if cfg["prefill_bf16"] is not None:
            assert t["fp8_prefill_bf16"] is bool(cfg["prefill_bf16"]), f"{arm}: prefill toggle not in effect: {t}"
            assert t["carrier"] == cfg["carrier"], f"{arm}: carrier toggle not in effect: {t}"
    cp = [r for r in work if r["role"] == "cpdiag"]
    assert {r["pid"] for r in cp} == pids, f"{arm}: not every worker ran the global-layer prefill"
    for r in cp:
        kdt = r["k"][0]
        if cfg["kv"] == "auto":
            assert not r["fp8_packed"] and kdt == "torch.bfloat16", f"{arm}: BF16 arm read {kdt}, packed={r['fp8_packed']}"
        elif cfg["prefill_bf16"]:  # p1: the prefill reads the BF16 copy of the FP8 cache
            assert not r["fp8_packed"] and kdt == "torch.bfloat16", f"{arm}: p1 prefill read {kdt}, packed={r['fp8_packed']}"
        else:  # p0: packed FP8 read, never the BF16 copy
            assert r["fp8_packed"] and kdt != "torch.bfloat16", f"{arm}: p0 prefill read {kdt}, packed={r['fp8_packed']}"


# --- engine run --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ergo_e2e")))


def _generate(llm, prompts):
    from vllm import SamplingParams

    outs = llm.generate(
        [{"prompt_token_ids": p} for _, p in prompts],
        SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=VOCAB),
    )
    res = {}
    for (name, _), o in zip(prompts, outs):
        c = o.outputs[0]
        toks = list(c.token_ids)
        assert c.logprobs is not None and len(c.logprobs) == len(toks)
        logits = torch.stack([
            torch.tensor([lp[i].logprob for i in range(VOCAB)], dtype=torch.float32) for lp in c.logprobs
        ])
        res[name] = {"tokens": toks, "logits": logits}
    return res


def _run_arm(ckpt: str, arm: str, chunk_name: str) -> dict:
    from vllm import LLM

    import ergo_neuron
    import ergo_neuron.model as ergo_model
    import ergo_neuron.attention as ergo_attention

    cfg, chunk = ARMS[arm], CHUNKS[chunk_name]
    os.makedirs(OUT, exist_ok=True)
    tag = f"{chunk_name}_{arm}"
    path_log = os.path.join(OUT, f"paths_{tag}.jsonl")
    if os.path.exists(path_log):
        os.remove(path_log)
    neuron_config = {
        "num_batched_tokens_buckets": [chunk],
        "kv_segment_size_buckets": [SEG],
        "num_seqs_buckets": [1, 2, 4],
        "on_device_sampling_config": {"all_greedy": True},
    }
    kwargs = {}
    env = dict(_ENV_OVERRIDES)
    if cfg["kv"] != "auto":
        neuron_config["fp8_packed_kv"] = True
        kwargs = dict(kv_cache_dtype=cfg["kv"], kv_cache_dtype_skip_layers=["sliding_window"])
        env["VLLM_NEURON_FP8_KV_CARRIER"] = cfg["carrier"]
        env["VLLM_NEURON_ERGO_FP8_PREFILL_BF16"] = "1" if cfg["prefill_bf16"] else "0"
    if os.environ.get("ERGO_E2E_MOE_REFERENCE") == "1":
        env["VLLM_NEURON_ERGO_MOE_REFERENCE"] = "1"
    seq, conc = _prompts(chunk)
    t0 = time.time()
    env["ERGO_E2E_PROBE_PATH"] = path_log
    env["ERGO_E2E_TESTFILE"] = os.path.abspath(__file__)
    env["PYTHONPATH"] = _write_worker_hook() + os.pathsep + os.environ.get("PYTHONPATH", "")
    with _env(env):
        # The env vars above reach spawned workers (they import ergo_neuron afresh). Setting the module
        # globals too serves forked workers, which inherit this process's modules.
        old_flag = ergo_attention._FP8_PREFILL_BF16
        if cfg["prefill_bf16"] is not None:
            ergo_attention._FP8_PREFILL_BF16 = bool(cfg["prefill_bf16"])
        undo = _install_path_probe(path_log)
        import ergo_neuron.moe as ergo_moe

        old_ref = ergo_moe._REFERENCE  # read once at import
        if env.get("VLLM_NEURON_ERGO_MOE_REFERENCE") == "1":
            ergo_moe._REFERENCE = True
        llm = LLM(
            model=ckpt,
            dtype="bfloat16",
            max_num_seqs=4,
            max_model_len=2048,
            max_num_batched_tokens=chunk,
            block_size=BLOCK,
            tensor_parallel_size=TP,
            decode_context_parallel_size=DCP,
            distributed_executor_backend="mp",
            enforce_eager=True,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            skip_tokenizer_init=True,
            num_gpu_blocks_override=256,
            max_logprobs=-1,
            logprobs_mode="raw_logits",
            async_scheduling=False,
            additional_config={"neuron_config": neuron_config},
            **kwargs,
        )
        try:
            print(f"[{tag}] engine up in {time.time() - t0:.0f}s; ergo_neuron.model={ergo_model.__file__}", flush=True)
            res = {}
            for name, p in seq:  # one request at a time
                res.update(_generate(llm, [(name, p)]))
                print(f"[{tag}] {name} len={len(p)} tokens={res[name]['tokens']} t={time.time() - t0:.0f}s", flush=True)
            res.update(_generate(llm, conc))  # all at once
            for name, p in conc:
                print(f"[{tag}] {name} len={len(p)} tokens={res[name]['tokens']}", flush=True)
        finally:
            llm.llm_engine.engine_core.shutdown()
            ergo_attention._FP8_PREFILL_BF16 = old_flag
            ergo_moe._REFERENCE = old_ref
            for mod, name, orig in undo:
                setattr(mod, name, orig)
    _assert_arm_effective(arm, cfg, path_log)
    res["_paths"] = _summarize_paths(path_log)
    res["_lens"] = {n: len(p) for n, p in seq + conc}
    print(f"[{tag}] paths: {json.dumps(res['_paths'], indent=1)}", flush=True)
    return res


_CACHE: dict = {}


def _arm(ckpt, arm, chunk_name):
    key = (arm, chunk_name)
    if key not in _CACHE:
        _CACHE[key] = _run_arm(ckpt, arm, chunk_name)
    return _CACHE[key]


# --- comparison ---------------------------------------------------------------------------------


def _cmp(a: dict, b: dict) -> dict:
    """b (FP8) against a (BF16): step 0 compares the same context; later steps while tokens agree."""
    la, lb = a["logits"], b["logits"]
    n = 0
    while n < len(a["tokens"]) and a["tokens"][n] == b["tokens"][n]:
        n += 1
    steps = min(len(a["tokens"]), n + 1)  # the first diverging step still has the same context
    scale = la.abs().max().item()
    linf = [(la[i] - lb[i]).abs().max().item() for i in range(steps)]
    cos = [torch.nn.functional.cosine_similarity(la[i], lb[i], dim=0).item() for i in range(steps)]
    top2 = torch.topk(la[0], 2).values
    return {
        "same_tokens": a["tokens"] == b["tokens"],
        "first_div": n if n < len(a["tokens"]) else None,
        "rel_linf0": linf[0] / scale,
        "cos0": cos[0],
        "rel_linf_max": max(linf) / scale,
        "margin0": (top2[0] - top2[1]).item(),
        "logit_scale": scale,
        "degenerate": len(set(b["tokens"])) == 1 and len(set(a["tokens"])) > 1,
        "ref_tokens": a["tokens"],
        "fp8_tokens": b["tokens"],
    }


@pytest.mark.parametrize("chunk_name", list(CHUNKS))
def test_bf16_reference_is_self_consistent(tiny_checkpoint, chunk_name):
    """BF16 KV: the short prompt gives the same tokens and logits before and after the long ones,
    and a repeated prompt in the concurrent batch (prefix-cache hit) gives the same answer."""
    r = _arm(tiny_checkpoint, "bf16", chunk_name)
    for n in ("short", "mid", "two_chunks", "three_chunks", "short_again"):
        assert len(r[n]["tokens"]) == MAX_TOKENS
    for x, y in (("short", "short_again"), ("short", "c_short_again"), ("three_chunks", "c_three_chunks_apc")):
        c = _cmp(r[x], r[y])
        print(f"[bf16 {chunk_name}] {x} vs {y}: same_tokens={c['same_tokens']} rel_linf0={c['rel_linf0']:.4f}")
        assert c["rel_linf0"] < 0.05, f"BF16 {x} vs {y} differ: {c}"
    assert len({tuple(r[n]["tokens"]) for n in ("short", "mid", "two_chunks", "three_chunks")}) > 1


# fp8_u8_p0: the uint8 carrier read as packed FP8 (no BF16 copy) gives NaN logits and all-zero tokens in this tiny
# engine, also on the base before the batch. The carrier is not what the device serves (separate_fp8 is). Likely
# cause, not ablated: block 0, the null block that padding rows read and write, holds BF16 bytes shared with the
# uint8 carrier, and the torch fallback of the prefill kernel reads those bytes as e4m3 (0x7F / 0xFF are NaN). Not
# strict: a fix shows up as XPASS under -rx.
FP8_ARMS = [
    pytest.param(
        a,
        marks=pytest.mark.xfail(
            a == "fp8_u8_p0",
            reason="uint8 carrier read as FP8 gives NaN logits (block 0 holding BF16 bytes, not ablated); not served",
            strict=False,
        ),
    )
    for a in ARMS
    if a != "bf16"
]


@pytest.mark.parametrize("arm", FP8_ARMS)
@pytest.mark.parametrize("chunk_name", list(CHUNKS))
def test_fp8_matches_bf16(tiny_checkpoint, arm, chunk_name):
    """FP8 global KV: logits stay near the BF16 logits for short and long prompts."""
    ref = _arm(tiny_checkpoint, "bf16", chunk_name)
    got = _arm(tiny_checkpoint, arm, chunk_name)
    table = {n: _cmp(ref[n], got[n]) for n in got["_lens"]}
    print(f"\n[{arm} {chunk_name}] FP8 vs BF16 (rel = linf / max|BF16 logit|; step 0 = the first token)")
    for n, c in table.items():
        print(f"  {n:20s} len={got['_lens'][n]:5d} same_tokens={c['same_tokens']!s:5} first_div={c['first_div']} "
              f"rel_linf0={c['rel_linf0']:.4f} cos0={c['cos0']:.5f} margin0={c['margin0']:.2f} "
              f"degenerate={c['degenerate']} fp8={c['fp8_tokens']} bf16={c['ref_tokens']}")
    with open(os.path.join(OUT, f"cmp_{chunk_name}_{arm}.json"), "w") as f:
        json.dump({"table": table, "paths": got["_paths"]}, f, indent=1)
    short_err = max(table["short"]["rel_linf0"], table["mid"]["rel_linf0"])
    bound = max(0.15, 4 * short_err)  # FP8 KV noise, calibrated on the prompts that fit one chunk
    bad = {n: c for n, c in table.items()
           if c["degenerate"] or c["rel_linf0"] > bound or c["cos0"] < 0.98}
    assert not bad, f"{arm}/{chunk_name}: FP8 differs from BF16 beyond noise (bound {bound:.3f}): " + \
        json.dumps({n: {k: c[k] for k in ("rel_linf0", "cos0", "degenerate", "fp8_tokens", "ref_tokens")}
                    for n, c in bad.items()})
    # state check inside the FP8 arm: short prompt again after the long ones
    assert got["short"]["tokens"] == got["short_again"]["tokens"] == got["c_short_again"]["tokens"]

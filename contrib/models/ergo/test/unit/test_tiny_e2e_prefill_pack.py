# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end test of packed prefill (``VLLM_NEURON_PREFILL_PACK``) through the real vLLM engine.

Several requests share one prefill chunk. The test runs the tiny random-weight Ergo (``ergo_tiny_ckpt``: TP 2, DCP 2,
block 32, so the ownership stride is 64) on the switches of the served configuration:

  split FP8 pool, host KV offload in sync mode with batched copies, ``VLLM_NEURON_PREFILL_TAIL_BUCKETS=128`` (the
  chunk is 256 rows), ``..._ERGO_HEAD_ROWS``, ``..._ERGO_ROUTE_LOCAL``, ``..._ERGO_DECODE_FLAT``,
  ``..._ERGO_DECODE_EXACT``, ``..._ERGO_PREFILL_GLOBAL_FLAT``, ``waiting_order=hit_first``, decode/prefill interleave
  and the two host-time switches (``VLLM_NEURON_INPUT_BATCH_CACHE``, ``VLLM_NEURON_TAIL_TOKEN_IDS``).

Prompts go in as rounds; the packed engine takes every round in one ``generate`` call, the control engine (same
switches, no ``VLLM_NEURON_PREFILL_PACK``) takes the same prompts one at a time:

  1. cold: a prompt shorter than the tail bucket (100 rows), one longer than the chunk (300), and two mid ones;
  2. a prompt that shares the first 192 tokens with a prompt of round 1 (prefix served from HBM) and two new ones;
  3. fillers that push the earlier blocks out of the small global pool;
  4. the first two prompts again: their prefix comes back from the host tier, and the short tails run together in
     the tail bucket.

What is checked:

* the tokens of every prompt equal those of the control engine;
* a step really packed more than one request, read from the model inputs in the workers (``prefill_query_lens``
  holds more than one non-zero entry) and from the scheduler's step trace;
* a packed step ran in the tail bucket (128 rows) and one in the full chunk (256 rows);
* round 2 hit the prefix in HBM and round 4 got a prefix from the host tier (the control engine's cached length of
  round 4 is read too);
* nothing compiles while serving: the warm-up of the worker runs on the CPU too (it is skipped in eager mode, the
  probe calls it), and every input signature seen while serving (tensor shapes and dtypes, switches of the
  metadata) was seen in the warm-up.

Opt in with ERGO_E2E_PREFILL_PACK=1 (slow marker; minutes per engine start on CPU). ERGO_E2E_PREFILL_PACK_ASYNC=0 or
1 selects only the sync or only the async-scheduling run of the packed engine (default both).

    ERGO_E2E_PREFILL_PACK=1 VLLM_NEURON_CPU_MODE=1 ERGO_E2E_OUT=/some/dir pytest -m slow \
        contrib/models/ergo/test/unit/test_tiny_e2e_prefill_pack.py -s
"""

import collections
import functools
import glob
import json
import os

import pytest
import torch

e2e = pytest.importorskip("test_tiny_e2e_fp8", reason="needs the tiny end-to-end helper")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("ERGO_E2E_PREFILL_PACK") != "1",
        reason="Set ERGO_E2E_PREFILL_PACK=1 to run the engine comparison.",
    ),
]

CHUNK = 256
TAIL = 128
STRIDE = e2e.BLOCK * e2e.DCP  # 64 tokens: one global block of the DCP group
SEG = 512
PACK = 4
GLOBAL_BLOCKS = int(os.environ.get("ERGO_E2E_PREFILL_PACK_GLOBAL", "40"))
SLIDING_BLOCKS = int(os.environ.get("ERGO_E2E_PREFILL_PACK_SLIDING", "60"))
N_FILLERS = int(os.environ.get("ERGO_E2E_PREFILL_PACK_FILLERS", "10"))
HOST_BYTES = 256 << 20
MAX_MODEL_LEN = 512  # worst case per request is 8 global blocks, so the pool of 40 admits 4 requests at once
ASYNC_ARMS = [a == "1" for a in os.environ.get("ERGO_E2E_PREFILL_PACK_ASYNC", "0,1").split(",") if a]

# The switches of the box run that the engine test turns on (the pack size is added for the packed engine only).
SWITCHES = {
    "VLLM_NEURON_FP8_KV_CARRIER": "separate_fp8",
    "VLLM_NEURON_ERGO_FP8_PREFILL_BF16": "1",
    "VLLM_NEURON_KV_SPLIT_POOL": "1",
    "VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS": str(SLIDING_BLOCKS),
    "VLLM_NEURON_PREFILL_TAIL_BUCKETS": str(TAIL),
    "VLLM_NEURON_ERGO_HEAD_ROWS": "1",
    "VLLM_NEURON_ERGO_ROUTE_LOCAL": "1",
    "VLLM_NEURON_ERGO_DECODE_FLAT": "1",
    "VLLM_NEURON_ERGO_DECODE_EXACT": "1",
    "VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT": "1",
    "VLLM_NEURON_WAITING_ORDER": "hit_first",
    "VLLM_NEURON_INPUT_BATCH_CACHE": "1",
    "VLLM_NEURON_TAIL_TOKEN_IDS": "1",
}


def _prompts() -> list[tuple[str, list]]:
    """Rounds of (name, token ids)."""
    p = e2e._prompt
    a, b, d, e = p(100, 11), p(300, 12), p(180, 13), p(90, 14)
    g, h = p(200, 16), p(70, 17)
    return [
        ("cold", [("A", a), ("B", b), ("D", d), ("E", e)]),
        # C shares the first 256 tokens (four strides) with B: an HBM hit (a sliding-window layer keeps the last
        # window of a finished request only, so the hit is at the end of B's full blocks)
        ("hbm", [("C", b[:256] + p(40, 15)), ("G", g), ("H", h)]),
        ("evict", [(f"F{i}", p(300, 100 + i)) for i in range(N_FILLERS)]),
        # the blocks left the small pool: the host tier has them; tails of 36, 44, 52 and 8 rows share one chunk
        ("host", [("A2", a), ("B2", b), ("D2", d), ("G2", g)]),
        ("host2", [("E2", e), ("H2", h)]),  # tails of 26 and 6 rows: one tail bucket holds both
    ]


# --- what the workers saw -----------------------------------------------------------------------

_STATE = {"phase": "serve"}


def _describe(v):
    """Shape-level description of a model input (what a compiled graph is specialised on)."""
    if torch.is_tensor(v):
        return ["T", list(v.shape), str(v.dtype)]
    if isinstance(v, dict):
        return ["D", {str(k): _describe(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}]
    if isinstance(v, (list, tuple)):
        return ["L", [_describe(x) for x in v]]
    if v is None or isinstance(v, (bool, int, float, str)):
        return ["V", v]
    return ["O", type(v).__name__]


# Metadata the Ergo model never reads (only the speculative-decoding correction does). Dynamo guards the inputs a
# graph reads, so these do not decide whether a graph is compiled again, and the warm-up sizes this one differently.
_UNREAD = {"full_block_table_tensor"}


def _signature(kwargs: dict) -> str:
    out = {}
    for k, v in sorted(kwargs.items()):
        if k == "attn_metadata" and isinstance(v, dict):
            # one description per distinct per-group metadata (layers of a group share it)
            out[k] = sorted(
                {json.dumps(_describe({a: b for a, b in md.items() if a not in _UNREAD}), sort_keys=True) for md in v.values()}
            )
        else:
            out[k] = _describe(v)
    return json.dumps(out, sort_keys=True)


def _install_path_probe(path: str) -> list:
    """Worker side: log every model call (rows, request lengths, signature) and run the warm-up the CPU skips.

    Called by the sitecustomize hook of the fp8 test when ``ergo_neuron.model`` is imported in a worker.
    """
    import ergo_neuron.model as em
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    if getattr(em, "_e2e_pack_probe", None) is not None:
        return []
    em._e2e_pack_probe = path

    def log(rec):
        # one file per process: appends from several processes to one file lose records on a shared mount
        with open(f"{path}.{os.getpid()}", "a") as f:
            f.write(json.dumps({"pid": os.getpid(), "phase": _STATE["phase"], **rec}) + "\n")

    orig_fwd = em.ErgoForCausalLM.forward

    @functools.wraps(orig_fwd)
    def fwd(self, *a, **kw):
        input_ids = kw["input_ids"] if "input_ids" in kw else a[0]
        md = kw.get("attn_metadata")
        md_g = md["layers.1.self_attn"] if md else {}
        qlens = md_g.get("prefill_query_lens") if md else None
        full = dict(kw)
        full.setdefault("input_ids", input_ids)
        log(
            {
                "rows": int(input_ids.shape[0]),
                "decode": int(md_g.get("max_query_len", 0)) <= int(md_g.get("decode_token_threshold", 0)),
                "qlens": None if qlens is None else [int(x) for x in qlens.tolist()],
                "sig": _signature(full),
            }
        )
        return orig_fwd(self, *a, **kw)

    em.ErgoForCausalLM.forward = fwd

    orig_warm = NeuronWorker._compile_or_warm_up_model

    @functools.wraps(orig_warm)
    def warm(self):
        out = orig_warm(self)
        if os.environ.get("ERGO_E2E_WARMUP") == "1":
            _STATE["phase"] = "warmup"
            try:
                self._warmup_prefill()
                self._warmup_decode()
            finally:
                _STATE["phase"] = "serve"
        return out

    NeuronWorker._compile_or_warm_up_model = warm
    log({"role": "toggle"})
    return [(em.ErgoForCausalLM, "forward", orig_fwd), (NeuronWorker, "_compile_or_warm_up_model", orig_warm)]


def _read(path: str) -> list:
    out = []
    for f in sorted(glob.glob(glob.escape(path) + "*")):
        out += [json.loads(line) for line in open(f)]
    return out


# --- one engine ---------------------------------------------------------------------------------


def _flow(ckpt: str, tag: str, pack: bool, async_sched: bool, drop=()) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    import ergo_neuron.attention as ergo_attention
    import ergo_neuron.moe as ergo_moe
    from vllm_neuron.vllm.patches import split_kv_pool_patch as sp

    os.makedirs(e2e.OUT, exist_ok=True)
    probe = os.path.join(e2e.OUT, f"pack_probe_{tag}.jsonl")
    trace = os.path.join(e2e.OUT, f"pack_steps_{tag}.jsonl")
    for f in glob.glob(glob.escape(probe) + "*") + glob.glob(glob.escape(trace) + "*"):
        os.remove(f)
    env = dict(e2e._ENV_OVERRIDES)
    env.update(SWITCHES)
    for name in drop:  # a switch left out (to find which one a difference comes from)
        env.pop(name, None)
    if pack:
        env["VLLM_NEURON_PREFILL_PACK"] = str(PACK)
    env["VLLM_NEURON_STEP_TRACE"] = trace
    env["ERGO_E2E_PROBE_PATH"] = probe
    env["ERGO_E2E_TESTFILE"] = os.path.abspath(__file__)
    env["ERGO_E2E_WARMUP"] = "1"
    env["PYTHONPATH"] = e2e._write_worker_hook() + os.pathsep + os.environ.get("PYTHONPATH", "")
    if os.environ.get("ERGO_E2E_MOE_REFERENCE") == "1":
        env["VLLM_NEURON_ERGO_MOE_REFERENCE"] = "1"
    neuron_config = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [SEG],
        "num_seqs_buckets": [1, 2, 4],
        "on_device_sampling_config": {"all_greedy": True},
        "fp8_packed_kv": True,
        "prefill_chunks_per_decode_step": 2,
    }
    kv_transfer = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={
            "cpu_bytes_to_use": HOST_BYTES,
            "xfer_mode": "sync",
            "batched_copy": True,
            "async_staging_bytes": 8 << 20,
            "verify": True,
            "verify_host_hash": True,
        },
    )
    res = {}
    calls = []
    real_split = sp.split_kv_cache_configs

    def counted(vllm_config, configs, **kw):
        out = real_split(vllm_config, configs, **kw)
        calls.append([(c.num_blocks, c.sliding_num_blocks) for c in out])
        return out

    # the engine returns no logprobs with async scheduling: that arm compares tokens only
    params = dict(temperature=0.0, max_tokens=e2e.MAX_TOKENS, ignore_eos=True, logprobs=None if async_sched else e2e.VOCAB)
    with e2e._env(env):
        old_ref, old_flag = ergo_moe._REFERENCE, ergo_attention._FP8_PREFILL_BF16
        ergo_attention._FP8_PREFILL_BF16 = True
        if env.get("VLLM_NEURON_ERGO_MOE_REFERENCE") == "1":
            ergo_moe._REFERENCE = True
        sp.split_kv_cache_configs = counted
        assert sp.apply_split_kv_pool_patch()
        try:
            llm = LLM(
                model=ckpt,
                dtype="bfloat16",
                max_num_seqs=4,
                max_model_len=MAX_MODEL_LEN,
                max_num_batched_tokens=CHUNK,
                block_size=e2e.BLOCK,
                tensor_parallel_size=e2e.TP,
                decode_context_parallel_size=e2e.DCP,
                distributed_executor_backend="mp",
                enforce_eager=True,
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
                skip_tokenizer_init=True,
                num_gpu_blocks_override=GLOBAL_BLOCKS + SLIDING_BLOCKS,
                max_logprobs=-1,
                logprobs_mode="raw_logits",
                async_scheduling=async_sched,
                disable_log_stats=False,
                kv_cache_dtype="fp8_e4m3",
                kv_cache_dtype_skip_layers=["sliding_window"],
                kv_transfer_config=kv_transfer,
                additional_config={"neuron_config": neuron_config},
            )
            try:

                def record(name, out, rnd):
                    c = out.outputs[0]
                    logits = None
                    if not async_sched:
                        logits = torch.stack(
                            [torch.tensor([lp[i].logprob for i in range(e2e.VOCAB)], dtype=torch.float32) for lp in c.logprobs]
                        )
                    res[name] = {"tokens": list(c.token_ids), "logits": logits, "cached": out.num_cached_tokens, "round": rnd}
                    print(f"[{tag}] {rnd}/{name}: cached={out.num_cached_tokens} tokens={list(c.token_ids)}", flush=True)

                for rnd, items in _prompts():
                    batch = [{"prompt_token_ids": ids} for _, ids in items]
                    if pack:
                        outs = llm.generate(batch, SamplingParams(**params))
                    else:
                        outs = [llm.generate([b], SamplingParams(**params))[0] for b in batch]
                    for (name, _), out in zip(items, outs):
                        record(name, out, rnd)
                res["_metrics"] = {m.name: getattr(m, "value", None) for m in llm.get_metrics() if "offload" in m.name}
                print(f"[{tag}] offload metrics: {res['_metrics']}", flush=True)
            finally:
                llm.llm_engine.engine_core.shutdown()
        finally:
            sp.split_kv_cache_configs = real_split
            sp.remove_split_kv_pool_patch()
            ergo_moe._REFERENCE, ergo_attention._FP8_PREFILL_BF16 = old_ref, old_flag
    if not async_sched:
        torch.save({n: r["logits"] for n, r in res.items() if not n.startswith("_")}, os.path.join(e2e.OUT, f"pack_logits_{tag}.pt"))
    res["_split_calls"] = calls
    res["_probe"] = _read(probe)
    res["_steps"] = _read(trace)
    return res


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    # the experts are copies of one: a rounding-level difference between the packed and the unpacked run may flip a
    # router near-tie (margins of 0.005 occur), and with random experts that would move the whole output of a token
    return e2e.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ergo_prefill_pack")), same_experts=True)


@pytest.fixture(scope="module")
def control(ckpt):
    return _flow(ckpt, "control", pack=False, async_sched=False)


@pytest.fixture(scope="module")
def sync_run(ckpt, control):
    run = _flow(ckpt, "packed_sync", pack=True, async_sched=False)
    _dump("sync", control, run)
    return run


@pytest.fixture(scope="module")
def async_run(ckpt, control):
    run = _flow(ckpt, "packed_async", pack=True, async_sched=True)
    _dump("async", control, run)
    return run


def _dump(arm, control, run):
    with open(os.path.join(e2e.OUT, f"pack_flows_{arm}.json"), "w") as f:
        json.dump(
            {
                k: {n: {"cached": r["cached"], "tokens": r["tokens"]} for n, r in v.items() if not n.startswith("_")}
                for k, v in (("control", control), ("packed", run))
            },
            f,
            indent=1,
        )


@pytest.fixture(scope="module", params=ASYNC_ARMS, ids=lambda a: "async" if a else "sync")
def packed(request, control, sync_run):
    """(control run, packed run) of the arm: without and with async scheduling."""
    return control, request.getfixturevalue("async_run" if request.param else "sync_run")


# --- checks -------------------------------------------------------------------------------------


def _serving(run):
    return [r for r in run["_probe"] if "rows" in r and r["phase"] == "serve"]


def _prefill_calls(run):
    return [r for r in _serving(run) if not r["decode"]]


def test_the_control_engine_does_not_pack(control):
    assert all(r["qlens"] is None for r in _serving(control)), "the control engine ran a packed chunk"
    assert control["_split_calls"] == [[(GLOBAL_BLOCKS, SLIDING_BLOCKS)] * e2e.TP]


def _first_div(a: list, b: list) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def _compare(c: dict, r: dict) -> dict:
    """Packed run ``r`` against control ``c`` for one prompt (logits in the runs without async scheduling)."""
    n = _first_div(c["tokens"], r["tokens"])
    out = {"same": n is None, "first_div": n}
    cl, rl = c["logits"], r["logits"]
    if cl is not None and rl is not None:
        scale = cl.abs().max().item()
        k = len(c["tokens"]) if n is None else n + 1  # the first diverging step still has the same context
        diffs = [(cl[i] - rl[i]).abs().max().item() for i in range(k)]
        out["rel_diff"] = [round(d / scale, 4) for d in diffs]
        if n is not None:
            top2 = torch.topk(cl[n], 2).values
            out["gap"] = round((top2[0] - top2[1]).item() / scale, 4)
            # a flip is the numerics only if both top logits could have moved far enough to swap
            out["explained"] = (top2[0] - top2[1]).item() <= 2 * diffs[n]
    return out


def test_tokens_equal_the_unpacked_run(packed, sync_run):
    """Greedy tokens of every prompt equal those of the unpacked engine.

    The two engines do not round alike: with packing the sliding layers take the flat window kernel and the global
    layers the flat kernel, without it the segmented kernel, and the logits leave the head in BF16, where a random
    model has ties and near ties. A token may differ only where the control's two best logits are closer than twice
    the measured difference of the two engines' logits at that step, and the logits must stay close (5 % of their
    scale). The async run must give, for every prompt, the tokens of the control or of the synchronous packed run.
    """
    control, run = packed
    names = [n for n in control if not n.startswith("_")]
    assert names and set(names) == {n for n in run if not n.startswith("_")}
    table = {n: _compare(control[n], run[n]) for n in names}
    for n, c in table.items():
        print(f"compare {n}: {c}")
    if run is sync_run:
        flips = {n: c for n, c in table.items() if not c["same"]}
        print(f"tokens differ for {len(flips)} of {len(names)} prompts: {sorted(flips)}")
        unexplained = {n: (control[n]["tokens"], run[n]["tokens"], c) for n, c in flips.items() if not c["explained"]}
        assert not unexplained, f"tokens differ from the unpacked run where the logits do not explain it: {unexplained}"
        far = {n: c["rel_diff"] for n, c in table.items() if max(c["rel_diff"]) >= 0.05}
        assert not far, f"logits differ from the unpacked run by more than 5% of their scale: {far}"
    else:
        wrong = {
            n: (control[n]["tokens"], sync_run[n]["tokens"], run[n]["tokens"])
            for n in names
            if run[n]["tokens"] not in (control[n]["tokens"], sync_run[n]["tokens"])
        }
        assert not wrong, f"async tokens equal neither the unpacked nor the synchronous packed run: {wrong}"


def test_a_step_really_packed_requests(packed):
    _, run = packed
    steps = _prefill_calls(run)
    packed_steps = [r for r in steps if r["qlens"] is not None and sum(1 for q in r["qlens"] if q > 0) > 1]
    assert packed_steps, f"no model call carried more than one request: {[(r['rows'], r['qlens']) for r in steps]}"
    # the scheduler saw it too: a prefill step of several requests
    trace = [s for s in run["_steps"] if s["kind"] == "prefill" and s["rows"] > 1]
    assert trace, f"the step trace has no prefill step of more than one request: {run['_steps']}"
    most = max(sum(1 for q in r["qlens"] if q > 0) for r in packed_steps)
    print(f"most requests in one chunk: {most}; packed model calls: {len(packed_steps)}")
    assert most >= 3, "a round of four prompts never put three into one chunk"


def test_a_tail_bucket_and_the_full_chunk_were_used(packed):
    _, run = packed
    packed_steps = [r for r in _prefill_calls(run) if r["qlens"] is not None and sum(1 for q in r["qlens"] if q > 0) > 1]
    rows = collections.Counter(r["rows"] for r in packed_steps)
    print(f"rows of packed chunks: {dict(rows)}")
    assert rows.get(TAIL, 0) > 0, f"no packed chunk ran in the {TAIL}-row tail bucket: {dict(rows)}"
    assert rows.get(CHUNK, 0) > 0, f"no packed chunk filled the {CHUNK}-row chunk: {dict(rows)}"
    assert set(rows) <= {TAIL, CHUNK}, rows
    alone = [r for r in _prefill_calls(run) if r["rows"] == TAIL]
    assert alone and all(sum(r["qlens"]) <= TAIL for r in alone)


def test_the_prefixes_came_from_hbm_and_from_the_host(packed):
    control, run = packed
    assert run["C"]["cached"] == 4 * STRIDE, f"C cached {run['C']['cached']}: the shared prefix was not an HBM hit"
    host = {"A2": 64, "B2": 256, "D2": 128, "G2": 192, "E2": 64, "H2": 64}
    for n, want in host.items():
        assert run[n]["cached"] == want, (n, run[n]["cached"], want)
        # the control engine's pool is the same size: the blocks left it there too, so a hit is from the host tier
        assert control[n]["cached"] == want, (n, control[n]["cached"], want)
    print(f"cached after eviction: { {n: run[n]['cached'] for n in host} }")


def test_nothing_compiles_while_serving(packed):
    _, run = packed
    warm = {r["sig"] for r in run["_probe"] if "rows" in r and r["phase"] == "warmup"}
    assert warm, "the warm-up did not run in the workers, so nothing was compared"
    unseen = collections.Counter(r["sig"] for r in _serving(run) if r["sig"] not in warm)
    assert not unseen, "model inputs seen while serving that the warm-up never ran:\n" + "\n".join(
        f"{n}x {s[:1500]}" for s, n in unseen.items()
    )
    serving_rows = {(r["rows"], r["decode"]) for r in _serving(run)}
    print(f"warm-up signatures: {len(warm)}; serving row counts: {sorted(serving_rows)}")

# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end test of DSpark on the served stack, through the real vLLM engine (``VLLM_NEURON_DSPARK_STACK=1``).

The tiny random-weight Ergo of ``ergo_tiny_ckpt`` (TP 2, DCP 2, KV block 32, so one DCP stride is 64 tokens) runs
with everything the served server turns on, in three engines over the same requests in the same order:

  * ``plain``: no speculation (the reference);
  * ``k7``: DSpark, 7 drafts per step, with a drafter whose Markov head follows the target's own greedy bigrams
    (``ergo_tiny_dspark_ckpt``), so several drafts are accepted per step and a rejection falls in the middle of a
    block;
  * ``k7_rows``: the same drafter with ``VLLM_NEURON_DSPARK_ROWS=16``, so four decoding requests share 16 verify rows
    (``k7`` gives them 32) and their blocks have unequal lengths;
  * ``k7_group``: ``k7_rows`` with a drafter of one KV head, which both ranks replicate, and its ring slots split over
    them (``VLLM_NEURON_DSPARK_GROUP_RING=1``). Not in the default list;
  * ``k7_kv``: ``k7_rows``, but a verify step stores for its sliding-window rows the K/V that the decode kernel itself
    computes, as plain decode does (a patch of this test, not a mode of the product). The product computes a verify
    block's K/V in torch before the rows read them, and the two formulas round differently (up to two BF16 steps).
    With that one difference removed the tokens must equal ``plain`` exactly, with no allowance for a near tie.

``ERGO_E2E_DSPARK_STACK_RUNS=plain,k7,k3`` picks the engines; ``k3`` is a random drafter (nothing is accepted).

Both engines have: the FP8 global KV with the BF16 sliding KV in a split pool (``VLLM_NEURON_KV_SPLIT_POOL``), the
host KV tier through the offloading connector in the batched sync copy mode (every copied block read back and
compared), ``waiting_order=hit_first``, a tail bucket (``VLLM_NEURON_PREFILL_TAIL_BUCKETS``), flat and exact decode
(``VLLM_NEURON_ERGO_DECODE_FLAT``, ``VLLM_NEURON_ERGO_DECODE_EXACT``), the sampled-rows head
(``VLLM_NEURON_ERGO_HEAD_ROWS``) and packed prefill (``VLLM_NEURON_PREFILL_PACK=2``, which needs
``VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT``).

The requests are

  * ``wave``: four prompts of 40, 100, 200 and 330 tokens sent together (packed chunks, then four decoding requests,
    so the verify step has 4 x 8 rows);
  * ``host``: prompt A, A again (a device hit), fillers that evict A from the small global pool, then A together with
    a new short prompt: A comes back from the host tier and shares a packed chunk with the new request.

Checked: (1) the greedy tokens of ``k7_kv`` equal those of ``plain`` for every request; those of the other DSpark runs
equal them or first differ where the plain run's top two logits are closer than the rounding of the two K/V formulas
moves them (``TIE_REL``); (2) the host prompt really came
from the host (cached tokens above 0 after the eviction, 0 without the connector in the control of
``test_tiny_e2e_split_offload``), the same number in both engines; (3) the workers ran a packed chunk of two requests
and the exact decode kernel; (4) the drafter proposed and the target accepted drafts; (5) the split pool was on.

Opt in with ERGO_E2E_DSPARK_STACK=1 and ``-m slow`` (two or three engine starts, tens of minutes on CPU).

    ERGO_E2E_DSPARK_STACK=1 VLLM_NEURON_CPU_MODE=1 ERGO_E2E_OUT=/some/dir pytest -m slow \
        contrib/models/ergo/test/unit/test_tiny_e2e_dspark_stack.py -s
"""

import json
import os
import time
import traceback

import pytest

e2e = pytest.importorskip("test_tiny_e2e_fp8", reason="needs the tiny end-to-end helper")
dspark_e2e = pytest.importorskip("test_tiny_e2e_dspark", reason="needs the tiny DSpark end-to-end helper")

from ergo_tiny_dspark_ckpt import make_tiny_dspark_checkpoint  # noqa: E402

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("ERGO_E2E_DSPARK_STACK") != "1", reason="Set ERGO_E2E_DSPARK_STACK=1 to run the engines."
    ),
]

CHUNK = 256
TAIL_BUCKET = 128  # a bucket below the chunk: a multiple of 128 and of the DCP stride (64)
SEG = 512
MAX_NUM_SEQS = 4
NUM_SEQS_BUCKET = 4
WINDOW = 256
GLOBAL_BLOCKS = int(os.environ.get("ERGO_E2E_DSPARK_STACK_GLOBAL", "40"))
SLIDING_BLOCKS = int(os.environ.get("ERGO_E2E_DSPARK_STACK_SLIDING", "160"))
N_FILLERS = int(os.environ.get("ERGO_E2E_DSPARK_STACK_FILLERS", "6"))
PROMPT_LEN = 484  # prompt A and the fillers: two chunks, the second one a tail
MAX_TOKENS = dspark_e2e.MAX_TOKENS
HOST_BYTES = 256 << 20
OUT = e2e.OUT

RUNS = {"plain": (None, None), "k7": (7, "bigram"), "k7_rows": (7, "bigram"), "k7_group": (7, "bigram"), "k7_kv": (7, "bigram"),
        "k3": (3, "random")}
RUN_NAMES = [r for r in os.environ.get("ERGO_E2E_DSPARK_STACK_RUNS", "plain,k7,k7_rows,k7_kv").split(",") if r]
ROW_BUDGET = 16
RUN_ENV = {
    "k7_rows": {"VLLM_NEURON_DSPARK_ROWS": str(ROW_BUDGET)},
    "k7_group": {"VLLM_NEURON_DSPARK_ROWS": str(ROW_BUDGET), "VLLM_NEURON_DSPARK_GROUP_RING": "1"},
}
DRAFT_KV_HEADS = {"k7_group": 1}
KERNEL_KV = "ERGO_TEST_VERIFY_KERNEL_KV"
RUN_ENV["k7_kv"] = RUN_ENV["k7_rows"] | {KERNEL_KV: "1"}

# The runs whose verify step computes the sliding layers' K/V in torch: how far the plain run's choice and theirs may lie
# apart, as a fraction of the row's largest logit. Measured with the expert kernels on (59 rows of ``wave`` with equal
# context): one logit moves by at most 0.1875 at a largest logit of 18.5, so two of them can trade places over a gap of
# 0.375, 2 % of it. ``k7_kv`` has no such allowance.
TIE_REL = 0.02

STACK_ENV = {
    "VLLM_NEURON_FP8_KV_CARRIER": "separate_fp8",
    "VLLM_NEURON_ERGO_FP8_PREFILL_BF16": "1",
    "VLLM_NEURON_KV_SPLIT_POOL": "1",
    "VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS": str(SLIDING_BLOCKS),
    "VLLM_NEURON_ERGO_DECODE_FLAT": "1",
    "VLLM_NEURON_ERGO_HEAD_ROWS": "1",
    "VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT": "1",
    "VLLM_NEURON_PREFILL_PACK": "2",
    "VLLM_NEURON_PREFILL_TAIL_BUCKETS": str(TAIL_BUCKET),
    "VLLM_NEURON_DSPARK_STACK": "1",
    "VLLM_NEURON_DSPARK_WINDOW": str(WINDOW),
    "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",  # collective_rpc of the probes sends a function
}


def _p(n, seed):
    return e2e._prompt(n, seed)


def _waves(flow: str):
    """Yield the waves of a flow: each wave is a list of (label, token ids, cache_salt or None) sent together."""
    if flow == "wave":
        yield [(f"w{n}", _p(n, 300 + n), None) for n in (40, 100, 200, 330)]
    elif flow == "host":
        yield [("A_cold", _p(PROMPT_LEN, 11), None)]
        yield [("A_device_hit", _p(PROMPT_LEN, 11), None)]
        for i in range(0, N_FILLERS, 2):
            yield [(f"F{j}", _p(PROMPT_LEN, 100 + j), None) for j in range(i, min(i + 2, N_FILLERS))]
        yield [("A_after_eviction", _p(PROMPT_LEN, 11), None), ("new_short", _p(90, 77), None)]
    else:
        raise ValueError(flow)


# -- probes in the workers ------------------------------------------------------------------------------------------


def _worker_install_probes(worker):
    """Count, in this worker: calls of flat decode attention, and the most requests one prefill
    chunk carried."""
    import ergo_neuron.attention as ea

    from vllm_neuron.model.qwen3.dspark_model import DSparkQwen3Model
    from vllm_neuron.utils import prefill_pack

    if getattr(ea, "_stack_probe", None) is not None:
        return True
    ea._stack_probe = {"flat_calls": 0, "flat_rows": 0, "max_packed": 0, "pack_vectors": 0, "split_ring_steps": 0}
    real_decode = ea.ErgoAttention._attention_decode_call
    real_vectors = prefill_pack.request_vectors

    def decode_call(self, x, *args, **kwargs):
        if self.sliding_window is None:
            ea._stack_probe["flat_calls"] += 1
            ea._stack_probe["flat_rows"] = max(ea._stack_probe["flat_rows"], int(x.shape[0]))
        return real_decode(self, x, *args, **kwargs)

    def vectors(priors, lens, slots):
        ea._stack_probe["pack_vectors"] += 1
        ea._stack_probe["max_packed"] = max(ea._stack_probe["max_packed"], sum(1 for n in lens if n > 0))
        return real_vectors(priors, lens, slots)

    real_rows = DSparkQwen3Model._local_rows

    def rows(self, ring_slots):
        assert self.k_ring[0].shape[0] == MAX_NUM_SEQS // 2 + 1, "the ring still holds every slot"
        ea._stack_probe["split_ring_steps"] += 1
        return real_rows(self, ring_slots)

    DSparkQwen3Model._local_rows = rows
    ea.ErgoAttention._attention_decode_call = decode_call
    prefill_pack.request_vectors = vectors
    if os.environ.get(KERNEL_KV) == "1":
        _store_the_kernels_kv(ea._stack_probe)
    return True


def _store_the_kernels_kv(probe):
    """In this worker: a verify step of rows stores the K/V the decode kernel computes for them (sliding-window layers).

    The layer runs twice: the first pass gives the kernel's K/V of every row (they depend on the row's input only), the
    second one reads them from the pool, with the torch write switched off."""
    import torch

    from ergo_neuron.model import ErgoAttention

    real_call, real_block, real_decode = (
        ErgoAttention._attention_decode_call, ErgoAttention._write_block_kv, ErgoAttention.forward_decode)
    state = {"seen": None, "skip": False}
    probe["kernel_kv_steps"] = 0

    def call(self, *args, **kwargs):
        out, k_new, v_new = real_call(self, *args, **kwargs)
        if state["seen"] is not None:
            d = k_new.shape[0]
            state["seen"].append((k_new.permute(1, 2, 0).reshape(-1, d).clone(), v_new.reshape(-1, d).clone()))
        return out, k_new, v_new

    def block_kv(self, *args, **kwargs):
        return None if state["skip"] else real_block(self, *args, **kwargs)

    def decode(self, hidden_states, positions, position_embeddings, attn_metadata):
        md = attn_metadata[self.layer_name]
        if self.sliding_window is None or md.get("verify_row_req") is None:
            return real_decode(self, hidden_states, positions, position_embeddings, attn_metadata)
        state["seen"] = seen = []
        real_decode(self, hidden_states, positions, position_embeddings, attn_metadata)
        state["seen"], state["skip"] = None, True
        k, v = (torch.cat(parts, 0) for parts in zip(*seen))
        self._write_kv(k, v, md["slot_mapping"], md["block_size"], verify_rows=True)
        try:
            probe["kernel_kv_steps"] += 1
            return real_decode(self, hidden_states, positions, position_embeddings, attn_metadata)
        finally:
            state["skip"] = False

    ErgoAttention._attention_decode_call = call
    ErgoAttention._write_block_kv = block_kv
    ErgoAttention.forward_decode = decode


def _worker_read_probes(worker):
    import ergo_neuron.attention as ea

    return dict(getattr(ea, "_stack_probe", None) or {})


def _rpc(llm, fn):
    import cloudpickle

    cloudpickle.register_pickle_by_value(__import__(__name__))
    return llm.collective_rpc(fn)


# -- one engine -----------------------------------------------------------------------------------------------------


def _run_engine(name, ckpt, draft_dir, k) -> dict:
    import torch
    from vllm import LLM
    from vllm.config import KVTransferConfig

    import ergo_neuron.attention as ergo_attention
    import ergo_neuron.moe as ergo_moe
    from vllm_neuron.vllm.patches import split_kv_pool_patch as sp

    env = dict(e2e._ENV_OVERRIDES) | STACK_ENV | RUN_ENV.get(name, {})
    if os.environ.get("ERGO_E2E_MOE_REFERENCE") == "1":
        env["VLLM_NEURON_ERGO_MOE_REFERENCE"] = "1"
    os.makedirs(OUT, exist_ok=True)
    neuron_config = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [SEG],
        "num_seqs_buckets": [NUM_SEQS_BUCKET],
        "on_device_sampling_config": {"all_greedy": True},
        "fp8_packed_kv": True,
        "waiting_order": "hit_first",
    }
    kwargs = dict(
        kv_cache_dtype="fp8_e4m3",
        kv_cache_dtype_skip_layers=["sliding_window"],
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "cpu_bytes_to_use": HOST_BYTES,
                "xfer_mode": "sync",
                "batched_copy": True,
                "async_staging_bytes": 8 << 20,  # the CPU stand-in ops copy through it; keep the arena small
                "verify": True,
                "verify_host_hash": True,
            },
        ),
    )
    if k is not None:
        kwargs["speculative_config"] = {"method": "dspark", "model": draft_dir, "num_speculative_tokens": k}
    res = {"_flows": {}, "_errors": {}, "_probes": None}
    calls = []
    real_split = sp.split_kv_cache_configs

    def counted(vllm_config, configs, **kw):
        out = real_split(vllm_config, configs, **kw)
        calls.append([(c.num_blocks, c.sliding_num_blocks) for c in out])
        return out

    t0 = time.time()
    with e2e._env(env):
        old_ref = ergo_moe._REFERENCE
        old_flag = ergo_attention._FP8_PREFILL_BF16
        ergo_attention._FP8_PREFILL_BF16 = True
        if env.get("VLLM_NEURON_ERGO_MOE_REFERENCE") == "1":
            ergo_moe._REFERENCE = True
        sp.split_kv_cache_configs = counted
        # The plugin hook ran at import, before the flag was set: install it now.
        assert sp.apply_split_kv_pool_patch()
        llm = None
        try:
            llm = LLM(
                model=ckpt,
                dtype="bfloat16",
                max_num_seqs=MAX_NUM_SEQS,
                max_model_len=2048,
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
                async_scheduling=False,
                disable_log_stats=False,
                additional_config={"neuron_config": neuron_config},
                **kwargs,
            )
            print(f"[{name}] engine up in {time.time() - t0:.0f}s", flush=True)
            _rpc(llm, _worker_install_probes)
            for flow in ("wave", "host"):
                before, t1, got = dspark_e2e._spec_counters(llm), time.time(), {}
                try:
                    for wave in _waves(flow):
                        got.update(dspark_e2e._generate(llm, wave, with_logits=k is None))
                        for label in (w[0] for w in wave):
                            r = got[label]
                            print(f"[{name}] {flow}/{label} len={r['len']} cached={r['cached']} tokens={r['tokens']}",
                                  flush=True)
                except Exception:
                    res["_errors"][flow] = traceback.format_exc()
                    print(f"[{name}] flow {flow} FAILED:\n{res['_errors'][flow]}", flush=True)
                    break
                res["_flows"][flow] = got
                res.setdefault("_counters", {})[flow] = dspark_e2e._delta(dspark_e2e._spec_counters(llm), before)
                print(f"[{name}] flow {flow}: {time.time() - t1:.0f}s; spec counters {res['_counters'][flow]}",
                      flush=True)
            if not res["_errors"]:
                res["_probes"] = _rpc(llm, _worker_read_probes)
        finally:
            if llm is not None:
                try:
                    llm.llm_engine.engine_core.shutdown()
                except Exception:
                    traceback.print_exc()
            sp.split_kv_cache_configs = real_split
            sp.remove_split_kv_pool_patch()
            ergo_moe._REFERENCE = old_ref
            ergo_attention._FP8_PREFILL_BF16 = old_flag
    res["_split_calls"] = calls
    res["_seconds"] = time.time() - t0
    return res


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_ergo_dspark_stack")
    ckpt = e2e.make_tiny_checkpoint(str(root / "target"))
    out = {"plain": _run_engine("plain", ckpt, None, None)}
    bigram = dspark_e2e._bigram_from(out["plain"])
    print(f"bigram drafter: {len(bigram)} token transitions from the plain run", flush=True)
    for name, (k, flavour) in RUNS.items():
        if k is None or name not in RUN_NAMES:
            continue
        draft = make_tiny_dspark_checkpoint(str(root / f"draft_{name}"), bigram=bigram if flavour == "bigram" else None,
                                            num_key_value_heads=DRAFT_KV_HEADS.get(name))
        out[name] = _run_engine(name, ckpt, draft, k)
    with open(os.path.join(OUT, "dspark_stack_flows.json"), "w") as f:
        json.dump(
            {
                n: {k: v for k, v in r.items() if k != "_flows"}
                | {"_flows": {fl: {lab: {a: b for a, b in x.items() if a != "logits"} for lab, x in d.items()}
                              for fl, d in r["_flows"].items()}}
                for n, r in out.items()
            },
            f,
            indent=1,
        )
    return out


def _flow(runs, name, flow):
    r = runs[name]
    if flow in r["_errors"]:
        pytest.fail(f"{name}/{flow} raised:\n{r['_errors'][flow]}")
    return r["_flows"][flow]


def _spec_runs(runs):
    return [n for n in ("k7", "k7_rows", "k7_group", "k3") if n in runs]


@pytest.mark.parametrize("flow", ["wave", "host"])
def test_greedy_tokens_equal_plain(runs, flow):
    ref = _flow(runs, "plain", flow)
    for name in _spec_runs(runs):
        dspark_e2e._check_tokens(ref, _flow(runs, name, flow), f"{name}/{flow}", TIE_REL)


@pytest.mark.parametrize("flow", ["wave", "host"])
def test_with_the_kernels_kv_the_tokens_equal_plain_exactly(runs, flow):
    if "k7_kv" not in runs:
        pytest.skip("k7_kv not selected")
    for rank, probe in enumerate(runs["k7_kv"]["_probes"] or []):
        assert probe["kernel_kv_steps"] > 0, f"worker {rank}: no verify step stored the kernel's K/V"
    ref, got = _flow(runs, "plain", flow), _flow(runs, "k7_kv", flow)
    assert {lab: r["tokens"] for lab, r in got.items()} == {lab: r["tokens"] for lab, r in ref.items()}


def test_the_evicted_prompt_comes_back_from_the_host_in_every_engine(runs):
    cached = {}
    for name in runs:
        flow = _flow(runs, name, "host")
        cached[name] = {lab: flow[lab]["cached"] for lab in ("A_cold", "A_device_hit", "A_after_eviction", "new_short")}
        print(f"[{name}] cached tokens: {cached[name]}")
        assert flow["A_cold"]["cached"] == 0
        assert flow["A_device_hit"]["cached"] > 0
        assert flow["A_after_eviction"]["cached"] > 0, "no host hit after the eviction"
        assert flow["A_after_eviction"]["cached"] % 64 == 0
        assert flow["new_short"]["cached"] == 0
    assert len({tuple(sorted(c.items())) for c in cached.values()}) == 1, f"the engines cached different prefixes: {cached}"


def test_the_stack_really_ran(runs):
    for name, run in runs.items():
        assert run["_split_calls"] == [[(GLOBAL_BLOCKS, SLIDING_BLOCKS)] * 2], (name, run["_split_calls"])
        for rank, probe in enumerate(run["_probes"] or []):
            print(f"[{name}] worker {rank}: {probe}")
            assert probe["flat_calls"] > 0, f"{name} worker {rank}: global flat decode never ran"
            assert probe["max_packed"] >= 2, f"{name} worker {rank}: no prefill chunk carried two requests"
        assert run["_probes"], f"{name}: no probe answered"


def test_the_row_budget_was_kept_and_shared(runs):
    if "k7_rows" not in runs:
        pytest.skip("k7_rows not selected")
    for rank, probe in enumerate(runs["k7_rows"]["_probes"] or []):
        assert probe["flat_rows"] <= ROW_BUDGET and probe["flat_rows"] > 0, f"worker {rank}: widest step {probe['flat_rows']} rows"
    wave = runs["k7_rows"]["_counters"]["wave"]
    drafts, tokens = wave["vllm:spec_decode_num_drafts"], wave["vllm:spec_decode_num_draft_tokens"]
    assert 0 < tokens < 7 * drafts, f"{tokens} draft tokens in {drafts} drafts: no block was cut to fit the budget"


def test_the_split_ring_ran_on_every_rank(runs):
    if "k7_group" not in runs:
        pytest.skip("k7_group not selected")
    steps = [p["split_ring_steps"] for p in runs["k7_group"]["_probes"]]
    assert len(steps) == e2e.TP and min(steps) > 0, steps


@pytest.mark.parametrize("name", ["k7", "k7_rows", "k7_group", "k7_kv"])
def test_the_drafter_proposed_and_the_target_accepted(runs, name):
    if name not in runs:
        pytest.skip(f"{name} not selected")
    drafts = accepted = 0
    for flow, c in runs[name].get("_counters", {}).items():
        drafts += c.get("vllm:spec_decode_num_drafts", 0)
        accepted += c.get("vllm:spec_decode_num_accepted_tokens", 0)
        print(f"[{name}] {flow}: {c}")
    assert drafts > 0, "no draft step ran"
    assert accepted > 0, "the target accepted no draft: the verify path was not exercised past the first row"

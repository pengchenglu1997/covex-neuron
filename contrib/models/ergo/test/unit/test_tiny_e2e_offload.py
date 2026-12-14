# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end test of the host KV tier (CPU KV offloading with DCP) through the real vLLM engine, in the sync,
batched-sync and async copy modes (ERGO_E2E_OFFLOAD_MODES, default all three).

The tiny random-weight Ergo of ``ergo_tiny_ckpt`` (4 layers, TP 2, DCP 2 on the global layers, sliding window 32,
block 32, so a global block spans 64 tokens) runs with a very small HBM pool and the offloading connector:

  1. prompt A, cold;
  2. prompt A again at once: its prefix is still in HBM (an HBM hit);
  3. several other prompts, which push A's blocks out of the small pool;
  4. prompt A again: the HBM prefix is gone, the blocks come back from the host tier.

The host-tier run must give bitwise the same logits and tokens as the HBM-hit run (same cached length, same tail
chunking, KV bytes that were copied out and back). Against the cold run the logits only have to be close, since
the cold prefill chunks the prompt differently. A control arm (no connector, same pool) must lose the prefix at
step 4: that shows the eviction really happened, so a non-zero cached length at step 4 can only come from the
host tier. ``"verify": true`` makes the connector read every copied block back and compare it byte for byte.

It uses ``ergo_tiny_ckpt.py`` and ``test_tiny_e2e_fp8.py`` (the end-to-end helper) next to it. The MoE layers run
the NKI decode kernel in the simulator (tiny model: hidden 2048, MoE intermediate 1024; set ERGO_E2E_MOE_REFERENCE=1
for the torch reference). Two engine starts, minutes on CPU: marked ``slow``, and opt in with ERGO_E2E_OFFLOAD=1.

    ERGO_E2E_OFFLOAD=1 VLLM_NEURON_CPU_MODE=1 ERGO_E2E_OUT=/some/dir pytest -m slow \
        contrib/models/ergo/test/unit/test_tiny_e2e_offload.py -s
"""

import json
import os

import pytest
import torch

e2e = pytest.importorskip("test_tiny_e2e_fp8", reason="needs the tiny end-to-end helper")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("ERGO_E2E_OFFLOAD") != "1", reason="Set ERGO_E2E_OFFLOAD=1 to run the two-engine comparison."
    ),
]

CHUNK = 128
SEG = 512
POOL_BLOCKS = int(os.environ.get("ERGO_E2E_OFFLOAD_POOL", "40"))
N_FILLERS = int(os.environ.get("ERGO_E2E_OFFLOAD_FILLERS", "6"))
PROMPT_LEN = 484  # three chunks and a tail
HOST_BYTES = 256 << 20


MODES = [m for m in os.environ.get("ERGO_E2E_OFFLOAD_MODES", "sync,batched,async").split(",") if m]


def _flow(ckpt: str, offload: bool, mode: str = "sync") -> dict:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    import ergo_neuron.moe as ergo_moe

    env = dict(e2e._ENV_OVERRIDES)
    if os.environ.get("ERGO_E2E_MOE_REFERENCE") == "1":
        env["VLLM_NEURON_ERGO_MOE_REFERENCE"] = "1"
    neuron_config = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [SEG],
        "num_seqs_buckets": [1, 2, 4],
        "on_device_sampling_config": {"all_greedy": True},
    }
    kwargs = {}
    extra = {"xfer_mode": "async" if mode == "async" else "sync"}
    if mode == "batched":
        extra["batched_copy"] = True
    if mode in ("batched", "async"):
        extra["async_staging_bytes"] = 8 << 20  # the CPU stand-in ops copy through it; keep the arena small
    if offload:
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "cpu_bytes_to_use": HOST_BYTES,
                **extra,
                "verify": True,
                "verify_host_hash": True,
            },
        )
    prompts = {"A": e2e._prompt(PROMPT_LEN, 11)}
    for i in range(N_FILLERS):
        prompts[f"F{i}"] = e2e._prompt(PROMPT_LEN, 100 + i)
    res = {}
    with e2e._env(env):
        old_ref = ergo_moe._REFERENCE
        if env.get("VLLM_NEURON_ERGO_MOE_REFERENCE") == "1":
            ergo_moe._REFERENCE = True
        llm = LLM(
            model=ckpt,
            dtype="bfloat16",
            max_num_seqs=4,
            # Async scheduling holds one more step's blocks, so the 40-block pool fits one request of 1856
            # tokens only (the engine's own estimate); the kernel wants a multiple of the segment size, 512.
            max_model_len=1536 if mode == "async" else 2048,
            max_num_batched_tokens=CHUNK,
            block_size=e2e.BLOCK,
            tensor_parallel_size=e2e.TP,
            decode_context_parallel_size=e2e.DCP,
            # As served: the runner requires interleave == block size next to a KV connector.
            cp_kv_cache_interleave_size=e2e.BLOCK,
            distributed_executor_backend="mp",
            enforce_eager=True,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            skip_tokenizer_init=True,
            num_gpu_blocks_override=POOL_BLOCKS,
            max_logprobs=-1,
            logprobs_mode="raw_logits",
            async_scheduling=(mode == "async"),
            disable_log_stats=False,
            additional_config={"neuron_config": neuron_config},
            **kwargs,
        )
        try:
            def send(label, name):
                out = llm.generate(
                    [{"prompt_token_ids": prompts[name]}],
                    SamplingParams(
                        temperature=0.0, max_tokens=e2e.MAX_TOKENS, ignore_eos=True, logprobs=e2e.VOCAB
                    ),
                )[0]
                c = out.outputs[0]
                print(f"[offload={offload}] {label}: finish={c.finish_reason} n_tokens={len(c.token_ids)} "
                      f"n_logprobs={len(c.logprobs or [])}", flush=True)
                # With async scheduling the runner returns no logprobs (seen: 0 of 6): the async arm compares
                # tokens and cached lengths only, and `verify` compares every copied block byte for byte.
                logits = (
                    torch.stack(
                        [torch.tensor([lp[i].logprob for i in range(e2e.VOCAB)], dtype=torch.float32) for lp in c.logprobs]
                    )
                    if c.logprobs
                    else None
                )
                assert logits is not None or mode == "async", "no logprobs outside the async arm"
                res[label] = {"tokens": list(c.token_ids), "logits": logits, "cached": out.num_cached_tokens}
                print(f"[offload={offload}] {label}: prompt={name} cached={out.num_cached_tokens} tokens={list(c.token_ids)}",
                      flush=True)

            send("cold", "A")
            send("hbm_hit", "A")
            for i in range(N_FILLERS):
                send(f"filler{i}", f"F{i}")
            send("after_eviction", "A")
            res["_metrics"] = {m.name: getattr(m, "value", None) for m in llm.get_metrics() if "offload" in m.name}
            print(f"[offload={offload}] offload metrics: {res['_metrics']}", flush=True)
        finally:
            llm.llm_engine.engine_core.shutdown()
            ergo_moe._REFERENCE = old_ref
    return res


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return e2e.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ergo_offload")))


@pytest.fixture(scope="module")
def control_flow(ckpt):
    return _flow(ckpt, offload=False)


@pytest.fixture(scope="module", params=MODES)
def flows(request, ckpt, control_flow):
    control = control_flow
    host = _flow(ckpt, offload=True, mode=request.param)
    os.makedirs(e2e.OUT, exist_ok=True)
    with open(os.path.join(e2e.OUT, f"offload_flows_{request.param}.json"), "w") as f:
        json.dump(
            {
                k: {lab: {"cached": r["cached"], "tokens": r["tokens"]} for lab, r in v.items() if not lab.startswith("_")}
                for k, v in (("control", control), ("host", host))
            }
            | {"metrics": host["_metrics"]},
            f,
            indent=1,
        )
    return control, host


def test_the_small_pool_really_evicts_the_prefix(flows):
    control, _ = flows
    assert control["cold"]["cached"] == 0
    assert control["hbm_hit"]["cached"] > 0, "the prefix must be an HBM hit right after the cold run"
    assert control["after_eviction"]["cached"] == 0, (
        f"the fillers did not evict the prefix (cached={control['after_eviction']['cached']}); "
        "raise ERGO_E2E_OFFLOAD_FILLERS or lower ERGO_E2E_OFFLOAD_POOL"
    )


def test_host_hit_after_eviction_is_bitwise_the_hbm_hit(flows):
    _, host = flows
    hbm, back = host["hbm_hit"], host["after_eviction"]
    assert back["cached"] > 0, "no host hit after the eviction"
    assert back["cached"] % 64 == 0, f"host hit {back['cached']} is not a multiple of dcp*block = 64"
    assert back["cached"] == hbm["cached"], (back["cached"], hbm["cached"])
    assert back["tokens"] == hbm["tokens"]
    if hbm["logits"] is not None:
        assert torch.equal(back["logits"], hbm["logits"]), (
            f"max abs diff {(back['logits'] - hbm['logits']).abs().max().item()}"
        )


def test_host_run_is_close_to_the_cold_run(flows):
    _, host = flows
    cold, back = host["cold"], host["after_eviction"]
    if cold["logits"] is None:
        assert cold["tokens"] == back["tokens"]
        return
    scale = cold["logits"].abs().max().item()
    rel = (cold["logits"][0] - back["logits"][0]).abs().max().item() / scale
    print(f"cold vs host-hit, step 0: rel_linf={rel:.5f}, same tokens={cold['tokens'] == back['tokens']}")
    assert rel < 0.05
    assert cold["tokens"] == back["tokens"]

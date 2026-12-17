# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end test of the host KV tier together with the split KV pool (VLLM_NEURON_KV_SPLIT_POOL=1) through the
real vLLM engine, in the sync and batched-sync copy modes (ERGO_E2E_SPLIT_OFFLOAD_MODES, default both).

It is ``test_tiny_e2e_offload`` on the served FP8 configuration: the tiny random-weight Ergo (``ergo_tiny_ckpt``)
with FP8 global KV, BF16 sliding KV and the split pool, a small global pool and the offloading connector:

  1. prompt A, cold;
  2. prompt A again at once: its prefix is still in HBM (an HBM hit);
  3. several other prompts, which push A's blocks out of the small global pool;
  4. prompt A again: the HBM prefix is gone, the blocks of both pools come back from the host tier.

The host-tier run must give bitwise the same logits and tokens as the HBM-hit run and the same tokens as the cold run
(the logits of the cold run only have to be close: its prefill is chunked differently). A control arm (split pool, no
connector, same pools) must lose the prefix at step 4, so a non-zero cached length at step 4 can only come from the host
tier. ``"verify": true`` makes the connector read every copied block back and compare it byte for byte. The split pool
must really be on: the test counts the calls of the config split.

Two or three engine starts, minutes on CPU: marked ``slow``, and opt in with ERGO_E2E_SPLIT_OFFLOAD=1.

    ERGO_E2E_SPLIT_OFFLOAD=1 VLLM_NEURON_CPU_MODE=1 ERGO_E2E_OUT=/some/dir pytest -m slow \
        contrib/models/ergo/test/unit/test_tiny_e2e_split_offload.py -s
"""

import json
import os

import pytest
import torch

e2e = pytest.importorskip("test_tiny_e2e_fp8", reason="needs the tiny end-to-end helper")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("ERGO_E2E_SPLIT_OFFLOAD") != "1",
        reason="Set ERGO_E2E_SPLIT_OFFLOAD=1 to run the engine comparison.",
    ),
]

CHUNK = 128
SEG = 512
GLOBAL_BLOCKS = int(os.environ.get("ERGO_E2E_SPLIT_OFFLOAD_GLOBAL", "40"))
SLIDING_BLOCKS = int(os.environ.get("ERGO_E2E_SPLIT_OFFLOAD_SLIDING", "60"))
N_FILLERS = int(os.environ.get("ERGO_E2E_SPLIT_OFFLOAD_FILLERS", "6"))
PROMPT_LEN = 484  # three chunks and a tail
HOST_BYTES = 256 << 20
MAX_MODEL_LEN = 2048  # a 1536 table is 24 DCP blocks wide: the packed FP8 decode kernel refuses that width

MODES = [m for m in os.environ.get("ERGO_E2E_SPLIT_OFFLOAD_MODES", "sync,batched").split(",") if m]


def _flow(ckpt: str, offload: bool, mode: str = "sync") -> dict:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    import ergo_neuron.attention as ergo_attention
    import ergo_neuron.moe as ergo_moe
    from vllm_neuron.vllm.patches import split_kv_pool_patch as sp

    env = dict(e2e._ENV_OVERRIDES)
    # The served FP8 configuration (arm fp8_sep8_p1) on the split pool.
    env["VLLM_NEURON_FP8_KV_CARRIER"] = "separate_fp8"
    env["VLLM_NEURON_ERGO_FP8_PREFILL_BF16"] = "1"
    env["VLLM_NEURON_KV_SPLIT_POOL"] = "1"
    env["VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS"] = str(SLIDING_BLOCKS)
    if os.environ.get("ERGO_E2E_MOE_REFERENCE") == "1":
        env["VLLM_NEURON_ERGO_MOE_REFERENCE"] = "1"
    neuron_config = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [SEG],
        "num_seqs_buckets": [1, 2, 4],
        "on_device_sampling_config": {"all_greedy": True},
        "fp8_packed_kv": True,
    }
    kwargs = dict(kv_cache_dtype="fp8_e4m3", kv_cache_dtype_skip_layers=["sliding_window"])
    if offload:
        extra = {"xfer_mode": "sync"}
        if mode == "batched":
            extra["batched_copy"] = True
            extra["async_staging_bytes"] = 8 << 20  # the CPU stand-in ops copy through it; keep the arena small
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
    calls = []
    real_split = sp.split_kv_cache_configs

    def counted(vllm_config, configs, **kw):
        out = real_split(vllm_config, configs, **kw)
        calls.append([(c.num_blocks, c.sliding_num_blocks) for c in out])
        return out

    with e2e._env(env):
        old_ref = ergo_moe._REFERENCE
        old_flag = ergo_attention._FP8_PREFILL_BF16
        ergo_attention._FP8_PREFILL_BF16 = True
        if env.get("VLLM_NEURON_ERGO_MOE_REFERENCE") == "1":
            ergo_moe._REFERENCE = True
        sp.split_kv_cache_configs = counted
        # The plugin hook ran at import, before the flag was set: install it now.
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
                # No cp_kv_cache_interleave_size: with the sliding skip layers the worker sets it to the block size.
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
            try:

                def send(label, name):
                    out = llm.generate(
                        [{"prompt_token_ids": prompts[name]}],
                        SamplingParams(
                            temperature=0.0, max_tokens=e2e.MAX_TOKENS, ignore_eos=True, logprobs=e2e.VOCAB
                        ),
                    )[0]
                    c = out.outputs[0]
                    logits = torch.stack(
                        [torch.tensor([lp[i].logprob for i in range(e2e.VOCAB)], dtype=torch.float32) for lp in c.logprobs]
                    )
                    res[label] = {"tokens": list(c.token_ids), "logits": logits, "cached": out.num_cached_tokens}
                    print(
                        f"[offload={offload} {mode}] {label}: prompt={name} cached={out.num_cached_tokens} "
                        f"tokens={list(c.token_ids)}",
                        flush=True,
                    )

                send("cold", "A")
                send("hbm_hit", "A")
                for i in range(N_FILLERS):
                    send(f"filler{i}", f"F{i}")
                send("after_eviction", "A")
                res["_metrics"] = {m.name: getattr(m, "value", None) for m in llm.get_metrics() if "offload" in m.name}
                print(f"[offload={offload} {mode}] offload metrics: {res['_metrics']}", flush=True)
            finally:
                llm.llm_engine.engine_core.shutdown()
        finally:
            sp.split_kv_cache_configs = real_split
            sp.remove_split_kv_pool_patch()
            ergo_moe._REFERENCE = old_ref
            ergo_attention._FP8_PREFILL_BF16 = old_flag
    res["_split_calls"] = calls
    return res


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return e2e.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ergo_split_offload")))


@pytest.fixture(scope="module")
def control_flow(ckpt):
    return _flow(ckpt, offload=False)


@pytest.fixture(scope="module", params=MODES)
def flows(request, ckpt, control_flow):
    host = _flow(ckpt, offload=True, mode=request.param)
    os.makedirs(e2e.OUT, exist_ok=True)
    with open(os.path.join(e2e.OUT, f"split_offload_flows_{request.param}.json"), "w") as f:
        json.dump(
            {
                k: {lab: {"cached": r["cached"], "tokens": r["tokens"]} for lab, r in v.items() if not lab.startswith("_")}
                for k, v in (("control", control_flow), ("host", host))
            }
            | {"metrics": host["_metrics"]},
            f,
            indent=1,
        )
    return control_flow, host


def test_both_runs_used_the_split_pool(flows):
    control, host = flows
    for run in (control, host):
        # one config per TP worker
        assert run["_split_calls"] == [[(GLOBAL_BLOCKS, SLIDING_BLOCKS)] * 2], run["_split_calls"]


def test_the_small_pool_really_evicts_the_prefix(flows):
    control, _ = flows
    assert control["cold"]["cached"] == 0
    assert control["hbm_hit"]["cached"] > 0, "the prefix must be an HBM hit right after the cold run"
    assert control["after_eviction"]["cached"] == 0, (
        f"the fillers did not evict the prefix (cached={control['after_eviction']['cached']}); "
        "raise ERGO_E2E_SPLIT_OFFLOAD_FILLERS or lower ERGO_E2E_SPLIT_OFFLOAD_GLOBAL"
    )


def test_host_hit_after_eviction_is_bitwise_the_hbm_hit(flows):
    _, host = flows
    hbm, back = host["hbm_hit"], host["after_eviction"]
    assert back["cached"] > 0, "no host hit after the eviction"
    assert back["cached"] % 64 == 0, f"host hit {back['cached']} is not a multiple of dcp*block = 64"
    assert back["cached"] == hbm["cached"], (back["cached"], hbm["cached"])
    assert back["tokens"] == hbm["tokens"]
    assert torch.equal(back["logits"], hbm["logits"]), (
        f"max abs diff {(back['logits'] - hbm['logits']).abs().max().item()}"
    )


def test_host_run_is_close_to_the_cold_run(flows):
    _, host = flows
    cold, back = host["cold"], host["after_eviction"]
    scale = cold["logits"].abs().max().item()
    rel = (cold["logits"][0] - back["logits"][0]).abs().max().item() / scale
    print(f"cold vs host-hit, step 0: rel_linf={rel:.5f}, same tokens={cold['tokens'] == back['tokens']}")
    assert rel < 0.05
    assert cold["tokens"] == back["tokens"]

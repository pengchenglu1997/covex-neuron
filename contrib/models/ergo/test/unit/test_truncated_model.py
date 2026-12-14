# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_ERGO_NUM_LAYERS=N builds and loads only the first N decoder layers.

Config tests need nothing else. The engine tests run the real vLLM engine on CPU (TP 2, DCP 2)
with a random-weight tiny checkpoint of 4 layers (sliding dense, global MoE, sliding MoE,
global MoE). The exact reference of the truncated model is a checkpoint that really has
only those first layers: ``ergo_tiny_ckpt`` draws every tensor from one seeded generator in
layer order, so the 2-layer checkpoint holds the same bytes as layers 0-1 of the 4-layer one
(embedding, final norm and LM head included).

Heavy (five engine starts): run it under ``flock /root/heavy.lock``.
"""

import contextlib
import os
import random

import pytest
import torch

from ergo_neuron.config import NUM_LAYERS_ENV, ErgoConfig, ErgoHFConfig, layer_limit
from ergo_tiny_ckpt import TINY, make_tiny_checkpoint

FULL = TINY["num_hidden_layers"]
KEPT = 2
VOCAB = TINY["vocab_size"]


@pytest.fixture(autouse=True)
def _flag_unset(monkeypatch):
    monkeypatch.delenv(NUM_LAYERS_ENV, raising=False)


# -- config -------------------------------------------------------------------------------


def _hf(layers=64, every=4):
    return ErgoHFConfig(num_hidden_layers=layers, global_attention_every_n_layers=every)


def test_unset_changes_nothing(monkeypatch):
    base = _hf().to_dict()
    for value in (None, "", "  "):
        if value is None:
            monkeypatch.delenv(NUM_LAYERS_ENV, raising=False)
        else:
            monkeypatch.setenv(NUM_LAYERS_ENV, value)
        assert _hf().to_dict() == base
        assert layer_limit(64) == 64
    assert base["num_hidden_layers"] == 64 and len(base["layer_types"]) == 64
    cfg = ErgoConfig.from_configs(_hf())
    assert cfg.num_hidden_layers == 64 and cfg.layer_types == _hf().layer_types


def test_setting_the_full_depth_changes_nothing(monkeypatch):
    base = _hf().to_dict()
    monkeypatch.setenv(NUM_LAYERS_ENV, "64")
    assert _hf().to_dict() == base


@pytest.mark.parametrize("n", [1, 2, 4, 5, 17, 63])
def test_hf_config_keeps_the_layer_pattern_of_the_prefix(monkeypatch, n):
    full = _hf().layer_types
    monkeypatch.setenv(NUM_LAYERS_ENV, str(n))
    cfg = _hf()
    assert cfg.num_hidden_layers == n
    assert cfg.layer_types == full[:n]
    e = ErgoConfig.from_configs(cfg)
    assert e.num_hidden_layers == n and e.layer_types == full[:n]
    assert [e.is_dense(i) for i in range(n)] == [i == 0 for i in range(n)]


def test_four_layers_cover_both_attention_kinds_and_both_mlp_kinds(monkeypatch):
    monkeypatch.setenv(NUM_LAYERS_ENV, "4")
    e = ErgoConfig.from_configs(_hf())
    assert e.layer_types == ["sliding_attention"] * 3 + ["full_attention"]
    assert e.is_dense(0) and not e.is_dense(1)


def test_layer_types_from_config_json_are_cut_too(monkeypatch):
    # A released config.json may carry layer_types; they must not outlive the cut.
    types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 2
    monkeypatch.setenv(NUM_LAYERS_ENV, "3")
    cfg = ErgoHFConfig(num_hidden_layers=8, layer_types=types)
    assert cfg.layer_types == types[:3]
    e = ErgoConfig(num_hidden_layers=8, layer_types=list(types))
    assert e.num_hidden_layers == 3 and e.layer_types == types[:3]


@pytest.mark.parametrize("bad", ["0", "-1", "65", "four", "2.5"])
def test_bad_values_fail_with_the_variable_name(monkeypatch, bad):
    monkeypatch.setenv(NUM_LAYERS_ENV, bad)
    with pytest.raises(ValueError, match=NUM_LAYERS_ENV):
        _hf()


# -- engine -------------------------------------------------------------------------------

pytest.importorskip("vllm_neuron")
from vllm_neuron import envs  # noqa: E402

engine = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}
BLOCK, SEG, CHUNK, TP, DCP = 32, 512, 128, 2, 2
MAX_TOKENS = 4
ARMS = {
    "bf16": {},
    "fp8": dict(kv_cache_dtype="fp8_e4m3", kv_cache_dtype_skip_layers=["sliding_window"]),
}


def _prompt(n, seed):
    r = random.Random(seed)
    return [r.randrange(3, VOCAB) for _ in range(n)]


# shorter than the window (32), and longer than it but inside one chunk
PROMPTS = {"short": _prompt(20, 1), "past_window": _prompt(100, 2)}


@contextlib.contextmanager
def _environ(values):
    old = {k: os.environ.get(k) for k in values}
    for k, v in values.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _inspect_worker(worker):
    """Runs inside each TP worker (collective_rpc): what the worker built and loaded."""
    from ergo_neuron.model import ErgoForCausalLM

    for mod in worker.model_runner.model.modules():
        if isinstance(mod, ErgoForCausalLM):
            layers = mod.model.layers
            return {
                "n_layers": len(layers),
                "layer_types": list(mod.config.layer_types),
                "dense": [bool(layer.dense) for layer in layers],
                "kv_layers": [layer.name for layer in mod.get_kv_spec().layers],
                "kv_windows": [layer.sliding_window_size for layer in mod.get_kv_spec().layers],
                "meta_params": [n for n, q in mod.named_parameters() if q.is_meta],
            }
    return None


def _run(ckpt, arm, num_layers, tmp_path, tag):
    from vllm import LLM, SamplingParams

    import ergo_neuron  # noqa: F401  (registers the model)

    neuron_config = {
        "num_batched_tokens_buckets": [CHUNK],
        "kv_segment_size_buckets": [SEG],
        "num_seqs_buckets": [1, 2, 4],
        "on_device_sampling_config": {"all_greedy": True},
    }
    kwargs = dict(ARMS[arm])
    if kwargs:
        neuron_config["fp8_packed_kv"] = True
    env = dict(_ENV)
    env["VLLM_NEURON_ERGO_MOE_REFERENCE"] = "1"  # see below: tiny layers are under the NKI kernels' tile limits
    env[NUM_LAYERS_ENV] = None if num_layers is None else str(num_layers)
    if kwargs:
        env["VLLM_NEURON_FP8_KV_CARRIER"] = "separate"
    with _environ(env):
        # The tiny layer sizes are below the MoE decode kernel's tile limits: run the routed
        # experts in plain torch. Read once at import, so set it here, before the workers fork.
        import ergo_neuron.moe as ergo_moe

        old_reference, ergo_moe._REFERENCE = ergo_moe._REFERENCE, True
        llm = LLM(
            model=ckpt, dtype="bfloat16", max_num_seqs=4, max_model_len=2048,
            max_num_batched_tokens=CHUNK, block_size=BLOCK, tensor_parallel_size=TP,
            decode_context_parallel_size=DCP, distributed_executor_backend="mp",
            enforce_eager=True, enable_prefix_caching=True, enable_chunked_prefill=True,
            skip_tokenizer_init=True, num_gpu_blocks_override=256, max_logprobs=-1,
            logprobs_mode="raw_logits", async_scheduling=False,
            additional_config={"neuron_config": neuron_config}, **kwargs,
        )
        try:
            res = {"_workers": llm.collective_rpc(_inspect_worker)}
            for name, p in PROMPTS.items():  # one request at a time
                out = llm.generate(
                    [{"prompt_token_ids": p}],
                    SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=VOCAB),
                )[0].outputs[0]
                res[name] = {
                    "tokens": list(out.token_ids),
                    "logits": torch.stack([
                        torch.tensor([lp[i].logprob for i in range(VOCAB)]) for lp in out.logprobs
                    ]),
                }
        finally:
            llm.llm_engine.engine_core.shutdown()
            ergo_moe._REFERENCE = old_reference
    return res


_RUNS: dict = {}


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    root = tmp_path_factory.mktemp("trunc")
    return {
        "full": make_tiny_checkpoint(str(root / "full4")),
        "ref": make_tiny_checkpoint(str(root / "real2"), num_hidden_layers=KEPT),
        "tmp": root,
    }


def _get(ckpts, which, arm):
    key = (which, arm)
    if key not in _RUNS:
        ckpt, n = {"trunc": (ckpts["full"], KEPT), "ref": (ckpts["ref"], None),
                   "full": (ckpts["full"], None)}[which]
        _RUNS[key] = _run(ckpt, arm, n, ckpts["tmp"], f"{which}_{arm}")
    return _RUNS[key]


def test_helper_prefix_property(ckpts):
    """The reference is valid: the 2-layer checkpoint is layers 0-1 of the 4-layer one, byte for byte."""
    from safetensors import safe_open

    with safe_open(os.path.join(ckpts["full"], "model.safetensors"), "pt") as a, \
            safe_open(os.path.join(ckpts["ref"], "model.safetensors"), "pt") as b:
        assert set(b.keys()) < set(a.keys())
        assert not any(k.startswith(f"layers.{KEPT}.") for k in b.keys())
        for k in b.keys():
            assert torch.equal(a.get_tensor(k), b.get_tensor(k)), k


@engine
@pytest.mark.parametrize("arm", list(ARMS))
def test_truncated_model_has_n_layers_and_loads(ckpts, arm):
    workers = _get(ckpts, "trunc", arm)["_workers"]
    assert len(workers) == TP
    for w in workers:
        assert w["n_layers"] == KEPT
        assert w["layer_types"] == ["sliding_attention", "full_attention"]
        assert w["dense"] == [True, False]  # one dense and one MoE layer
        assert w["kv_layers"] == [f"layers.{i}.self_attn" for i in range(KEPT)]
        assert w["kv_windows"][0] == TINY["sliding_window"] and not w["kv_windows"][1]
        assert w["meta_params"] == []  # every parameter got checkpoint data


@engine
def test_full_model_without_the_flag_has_all_layers(ckpts):
    for w in _get(ckpts, "full", "bf16")["_workers"]:
        assert w["n_layers"] == FULL
        assert w["layer_types"] == ["sliding_attention", "full_attention"] * 2
        assert w["dense"] == [True, False, False, False]
        assert len(w["kv_layers"]) == FULL and w["meta_params"] == []


@engine
@pytest.mark.parametrize("arm", list(ARMS))
def test_truncated_logits_equal_a_checkpoint_with_only_those_layers(ckpts, arm):
    t, ref = _get(ckpts, "trunc", arm), _get(ckpts, "ref", arm)
    for name in PROMPTS:
        assert t[name]["tokens"] == ref[name]["tokens"]
        assert torch.equal(t[name]["logits"], ref[name]["logits"]), name


@engine
def test_the_check_can_fail_truncation_changes_the_logits(ckpts):
    """Control: the full 4-layer model gives different logits, so the equality above is not vacuous."""
    t, full = _get(ckpts, "trunc", "bf16"), _get(ckpts, "full", "bf16")
    for name in PROMPTS:
        assert not torch.equal(t[name]["logits"], full[name]["logits"]), name

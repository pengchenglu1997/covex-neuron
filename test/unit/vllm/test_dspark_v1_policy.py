"""A DSpark draft passes vLLM 0.32's V1-runner check under the Neuron policy (CPU).

vLLM 0.32 lists "dspark speculative decoding" as unsupported by the V1 model runner, and the Neuron policy sends
DSpark to V1, so without the Neuron patch a real VllmConfig fails in __post_init__ and the server cannot start.
"""

import json
import types

import pytest
from vllm.config import (
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)

from vllm_neuron.vllm.model_runner_v2_policy import (
    DSPARK_V1_FEATURE,
    is_neuron_dspark_draft,
    patch_vllm_config_for_neuron,
)

TARGET = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "num_hidden_layers": 4,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1e6,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
}
# Amazon-FMR/Ergo-dspark's config.json, scaled down: same architecture, model_type and dflash_config keys.
DRAFT = {
    "architectures": ["DSparkDraftModel"],
    "model_type": "qwen3",
    "block_size": 8,
    "dflash_config": {
        "markov_rank": 16,
        "mask_token_id": 4,
        "projector_type": "dspark",
        "target_layer_ids": [0, 1, 2],
    },
    "draft_vocab_size": 1024,
    "vocab_size": 1024,
    "hidden_size": 64,
    "head_dim": 16,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000,
    "sliding_window": 32768,
    "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16",
}


@pytest.fixture
def dirs(tmp_path):
    t, d = tmp_path / "target", tmp_path / "draft"
    t.mkdir()
    d.mkdir()
    (t / "config.json").write_text(json.dumps(TARGET))
    (d / "config.json").write_text(json.dumps(DRAFT))
    return str(t), str(d)


def test_real_vllm_config_with_a_dspark_draft_builds_on_the_v1_runner(dirs):
    patch_vllm_config_for_neuron()
    target, draft = dirs
    model = ModelConfig(
        model=target, dtype="bfloat16", max_model_len=2048, skip_tokenizer_init=True
    )
    par = ParallelConfig()
    spec = SpeculativeConfig(
        method="dspark",
        model=draft,
        target_model_config=model,
        target_parallel_config=par,
    )
    assert spec.draft_model_config.architectures == ["Qwen3DSparkModel"]
    # __post_init__ runs the Neuron policy and then upstream's V1 check; it raised before the patch.
    config = VllmConfig(
        model_config=model,
        parallel_config=par,
        speculative_config=spec,
        scheduler_config=SchedulerConfig(
            max_num_seqs=32,
            max_num_batched_tokens=2048,
            max_model_len=2048,
            is_encoder_decoder=False,
        ),
    )
    assert config.use_v2_model_runner is False
    assert DSPARK_V1_FEATURE not in config._get_v1_model_runner_unsupported_features()


def test_only_a_dspark_draft_drops_the_upstream_v1_entry():
    def cfg(method, arch):
        return types.SimpleNamespace(
            speculative_config=types.SimpleNamespace(
                method=method,
                draft_model_config=types.SimpleNamespace(architectures=[arch]),
            )
        )

    assert is_neuron_dspark_draft(cfg("dspark", "Qwen3DSparkModel"))
    assert is_neuron_dspark_draft(cfg("dspark", "DSparkDraftModel"))
    assert not is_neuron_dspark_draft(cfg("dspark", "LlamaForCausalLM"))
    assert not is_neuron_dspark_draft(cfg("dflash", "Qwen3DSparkModel"))
    assert not is_neuron_dspark_draft(types.SimpleNamespace(speculative_config=None))

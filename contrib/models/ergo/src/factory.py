# SPDX-License-Identifier: Apache-2.0
"""vLLM ModelRegistry entry for Amazon Ergo: checks the configuration, builds the model."""

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

logger = logging.getLogger(__name__)

# What this contrib model was validated with (see README.md).
VALIDATED_TP = 64
VALIDATED_DCP = 8
SUPPORTED_KV_CACHE_DTYPES = ("auto", "bfloat16")
# FP8 KV needs the packed (5-D) K layout: Ergo runs with prefix caching and DCP,
# both of which need segmented prefill, and the segmented kernels can only read
# an FP8 K cache in the packed layout. e5m2 is excluded (the packed layout
# reinterprets e4m3fn bit pairs as BF16).
PACKED_FP8_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")
# FP8 KV is for the global layers only: the sliding-window layers keep BF16 KV.
FP8_KV_SKIP_LAYERS_FLAG = "--kv-cache-dtype-skip-layers sliding_window"


def validate(
    hf_config: PretrainedConfig,
    tp: int,
    dcp: int,
    kv_cache_dtype: str,
    lnc: int = 2,
    fp8_packed_kv: bool = False,
    kv_cache_dtype_skip_layers: list[str] | tuple[str, ...] = (),
) -> None:
    """Raise ValueError, with the fix, for settings Ergo cannot run with; warn for untested ones."""
    if lnc != 2:
        raise ValueError(
            f"Ergo's MoE kernels split each expert over the 2 physical cores of a logical "
            f"NeuronCore, got NEURON_LOGICAL_NC_CONFIG={lnc}. Use NEURON_LOGICAL_NC_CONFIG=2 "
            f"(the trn2 default)."
        )
    if hf_config.global_attention_every_n_layers < 2:
        raise ValueError(
            "Ergo needs layer 0 to be a sliding-window layer (the MoE padding mask reads its "
            f"slot mapping), got global_attention_every_n_layers="
            f"{hf_config.global_attention_every_n_layers}."
        )
    experts = hf_config.num_experts
    q_heads = hf_config.num_attention_heads
    kv_heads = hf_config.num_key_value_heads
    if kv_cache_dtype in PACKED_FP8_KV_CACHE_DTYPES and not fp8_packed_kv:
        raise ValueError(
            f"Ergo with --kv-cache-dtype {kv_cache_dtype} needs the packed FP8 K cache "
            f"(prefix caching and DCP need segmented prefill, which cannot read a "
            f"non-packed FP8 cache). Add 'fp8_packed_kv': true to neuron_config, "
            f"or use --kv-cache-dtype auto."
        )
    if (
        kv_cache_dtype in PACKED_FP8_KV_CACHE_DTYPES
        and "sliding_window" not in (kv_cache_dtype_skip_layers or ())
    ):
        raise ValueError(
            f"Ergo keeps the sliding-window layers' KV cache in BF16; FP8 KV is for the "
            f"global layers only. Add {FP8_KV_SKIP_LAYERS_FLAG} to --kv-cache-dtype "
            f"{kv_cache_dtype}, or use --kv-cache-dtype auto."
        )
    if (
        kv_cache_dtype not in SUPPORTED_KV_CACHE_DTYPES
        and kv_cache_dtype not in PACKED_FP8_KV_CACHE_DTYPES
    ):
        raise ValueError(
            f"Ergo (contrib) supports a BF16 or packed FP8 (e4m3) KV cache, got "
            f"--kv-cache-dtype {kv_cache_dtype}. Use --kv-cache-dtype auto."
        )
    if experts % tp or q_heads % tp or tp % kv_heads:
        raise ValueError(
            f"--tensor-parallel-size {tp} must divide the {experts} experts and {q_heads} "
            f"query heads and be a multiple of the {kv_heads} KV heads (one KV head per "
            f"core). On one trn2.48xlarge use --tensor-parallel-size {VALIDATED_TP}."
        )
    if (tp // kv_heads) % dcp:
        raise ValueError(
            f"--decode-context-parallel-size {dcp} must divide the {tp // kv_heads} cores "
            f"that share one KV head at --tensor-parallel-size {tp}. Use "
            f"--decode-context-parallel-size {VALIDATED_DCP}."
        )
    if (tp, dcp) != (VALIDATED_TP, VALIDATED_DCP):
        logger.warning(
            "Ergo (contrib) was validated with --tensor-parallel-size %d "
            "--decode-context-parallel-size %d on one trn2.48xlarge; TP=%d, DCP=%d is untested.",
            VALIDATED_TP, VALIDATED_DCP, tp, dcp,
        )


class ErgoForCausalLM(nn.Module):
    """Factory: validates the configuration, returns the Neuron implementation.

    vLLM inspects the registered class when it builds ModelConfig (in the API
    process, before any Neuron worker exists). Its VllmModelForTextGeneration
    protocol (vLLM 0.29 interfaces_base.py) requires ``__init__`` accepting
    ``vllm_config``, ``embed_input_ids``, ``forward(input_ids, positions, ...)``
    and ``compute_logits``. The Neuron runner never instantiates this factory
    (it calls ``from_configs``), so those methods only exist to satisfy the checks.
    """

    is_text_generation_model = True
    # The DCP (global) layers run a speculative verify block as one-token rows
    # (attention.py, ErgoAttention.forward_decode), so the platform lets DSpark run
    # with DCP for this model.
    supports_dcp_row_verify = True
    # The verify graph applies speculative_config rejection_sample_method
    # "synthetic" (model.py, ErgoForCausalLM.__init__ and forward).
    supports_synthetic_acceptance = True
    # The verify graph also applies probabilistic draft verification ("standard"
    # and "block" rejection over vocab-sharded logits and draft probabilities).
    supports_probabilistic_acceptance = True

    def __init__(
        self,
        hf_config: PretrainedConfig | None = None,
        neuron_config: NeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
        self._model = (
            self.from_configs(hf_config, neuron_config) if hf_config is not None else None
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._model.model.embed_tokens(input_ids)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs):
        return self._model(input_ids, positions, *args, **kwargs)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("vllm-neuron runs the LM head inside forward()")

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config=None,
    ) -> nn.Module:
        from vllm.config import get_current_vllm_config
        from vllm.distributed.parallel_state import get_dcp_group, get_tp_group

        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        from .model import ErgoForCausalLM as Model

        if neuron_config is None:
            neuron_config = text_neuron_config
        cache_config = get_current_vllm_config().cache_config
        validate(
            hf_config,
            tp=get_tp_group().world_size,
            dcp=get_dcp_group().world_size,
            kv_cache_dtype=cache_config.cache_dtype,
            lnc=get_logical_nc_config(),
            fp8_packed_kv=bool(getattr(neuron_config, "fp8_packed_kv", False)),
            kv_cache_dtype_skip_layers=cache_config.kv_cache_dtype_skip_layers,
        )
        return Model.from_configs(hf_config, neuron_config)

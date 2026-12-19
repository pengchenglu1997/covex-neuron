# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo config: the HF config class (registered with AutoConfig) and the
model's own dataclass config.

The released checkpoint (``Amazon-FMR/Ergo``) has ``model_type: "ergo"``, which
the transformers in the Neuron venv does not know, and an MXFP4
``quantization_config`` that vLLM would hand to a quantization method Neuron
does not have. ``ErgoHFConfig`` fixes both: it registers ``ergo`` and moves the
quantization block aside (``ergo_quantization``). The MXFP4 experts are
converted to FP8 by the model's own loader.
"""

import os
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


NUM_LAYERS_ENV = "VLLM_NEURON_ERGO_NUM_LAYERS"
ATTN_ONLY_ENV = "VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY"
EMBED_DTYPE_ENV = "VLLM_NEURON_ERGO_EMBED_DTYPE"
HEAD_ROWS_ENV = "VLLM_NEURON_ERGO_HEAD_ROWS"
ROUTE_LOCAL_ENV = "VLLM_NEURON_ERGO_ROUTE_LOCAL"
DECODE_FLAT_ENV = "VLLM_NEURON_ERGO_DECODE_FLAT"
DECODE_EXACT_ENV = "VLLM_NEURON_ERGO_DECODE_EXACT"
PREFILL_GLOBAL_FLAT_ENV = "VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT"


def _flag(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("", "0", "false", "no"):
        return False
    if raw in ("1", "true", "yes"):
        return True
    raise ValueError(f"{name}={raw!r} must be 1 or 0")


def head_rows() -> bool:
    """``VLLM_NEURON_ERGO_HEAD_ROWS=1``: a prefill chunk gathers only its sampled rows before the
    LM head, not the whole chunk. Off by default. Read when the graph is traced."""
    return _flag(HEAD_ROWS_ENV)


def route_local() -> bool:
    """``VLLM_NEURON_ERGO_ROUTE_LOCAL=1``: prefill MoE layers route each core's own token rows and
    gather the routing, not route every row on every core. Off by default. Read when the graph is traced."""
    return _flag(ROUTE_LOCAL_ENV)


def decode_flat() -> bool:
    """``VLLM_NEURON_ERGO_DECODE_FLAT=1``: plain decode uses one graph per batch size for every
    context length. The global layers read a full-width block table and build the prior mask on
    the chip from each row's own length, and the flash loop stops after the tiles the longest row
    fills. Off by default. Read when the graph is traced; the runner reads the same variable to drop
    the context buckets."""
    return _flag(DECODE_FLAT_ENV)


def decode_exact() -> bool:
    """``VLLM_NEURON_ERGO_DECODE_EXACT=1``: the global layers of a flat decode step run our own attention kernel over
    each row's own pages (work list exact to 512 slots per row), not the library kernel with its loop bound. Needs
    ``VLLM_NEURON_ERGO_DECODE_FLAT=1`` (raises without it). Off by default. Read when the graph is traced."""
    on = _flag(DECODE_EXACT_ENV)
    if on and not decode_flat():
        raise ValueError(f"{DECODE_EXACT_ENV}=1 needs {DECODE_FLAT_ENV}=1")
    return on


def prefill_global_flat() -> bool:
    """``VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1``: prefill of the global-attention layers gathers the
    request's local KV blocks once into a flat buffer and runs plain attention with a per-query
    upper bound (``prefill_flat.py``), not the segmented kernel. Off by default. Read when the
    graph is traced."""
    return _flag(PREFILL_GLOBAL_FLAT_ENV)


def embed_dtype() -> torch.dtype:
    """Storage dtype of the vocabulary embedding table: ``VLLM_NEURON_ERGO_EMBED_DTYPE``
    = ``fp32`` (default, the checkpoint's own dtype) or ``bf16``. The published Ergo precision
    policy (row "Embedding": BF16 or FP32, native FP32) allows both. ``bf16`` halves the table
    (128 -> 64 MiB per TP rank at TP 64); the checkpoint's FP32 values are rounded to BF16 once
    at load. The sum over ranks stays FP32 (the lookup is cast up before the collective), so the
    reduction keeps "BF16 input, FP32 accumulation". Read when the model is built: a compiled
    graph keeps the dtype of its trace. The LM head is BF16 in both modes (policy: must match
    native)."""
    raw = os.environ.get(EMBED_DTYPE_ENV, "").strip().lower()
    if raw in ("", "fp32", "float32"):
        return torch.float32
    if raw in ("bf16", "bfloat16"):
        return torch.bfloat16
    raise ValueError(f"{EMBED_DTYPE_ENV}={raw!r} must be fp32 or bf16")


def last_layer_attn_only() -> bool:
    """True when ``VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY=1``: the last built layer stops
    after its attention block (its MLP is skipped). Together with ``NUM_LAYERS`` this
    puts the model output at any stage boundary, for the layer trace tool. Debug only:
    the output is not that of the full model."""
    raw = os.environ.get(ATTN_ONLY_ENV, "").strip().lower()
    if raw in ("", "0", "false", "no"):
        return False
    if raw in ("1", "true", "yes"):
        return True
    raise ValueError(f"{ATTN_ONLY_ENV}={raw!r} must be 1 or 0")


def layer_limit(total: int) -> int:
    """How many decoder layers to build: ``total``, or the first N when
    ``VLLM_NEURON_ERGO_NUM_LAYERS=N`` is set (a truncated model for quick bring-up).

    The layer pattern is kept: layer i is the same kind (sliding or global, dense or
    MoE) as in the full model, and the final norm and LM head stay. The checkpoint's
    later layers are never read. The output is not that of the full model.
    """
    raw = os.environ.get(NUM_LAYERS_ENV, "").strip()
    if not raw:
        return total
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"{NUM_LAYERS_ENV}={raw!r} is not an integer") from None
    if not 1 <= n <= total:
        raise ValueError(f"{NUM_LAYERS_ENV}={n} must be between 1 and the model's {total} layers")
    return n


class ErgoHFConfig(PretrainedConfig):
    model_type = "ergo"
    attribute_map = {"local_attention_window": "sliding_window"}

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        first_dense_intermediate_size: int = 32768,
        num_dense_blocks: int = 1,
        moe_intermediate_size: int = 4096,
        shared_intermediate_size: int = 8192,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_routed_scaling_factor: float = 8**0.5,
        max_position_embeddings: int = 1048576,
        rms_norm_eps: float = 1e-12,
        rope_theta: float = 1_000_000.0,
        sliding_window: int = 512,
        global_attention_every_n_layers: int = 4,
        global_attention_scale: float | None = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        # vLLM would map quantization_config to a quantization method; keep it
        # out of its sight and let our loader handle the MXFP4 experts.
        self.ergo_quantization = kwargs.pop("quantization_config", None)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.num_dense_blocks = num_dense_blocks
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.global_attention_scale = global_attention_scale
        self.layer_types = [
            "sliding_attention"
            if (i + 1) % global_attention_every_n_layers
            else "full_attention"
            for i in range(num_hidden_layers)
        ]
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        # Truncated bring-up: vLLM sizes everything from this config, so cut it here.
        n = layer_limit(self.num_hidden_layers)
        if n != self.num_hidden_layers:
            self.num_hidden_layers = n
            self.layer_types = list(self.layer_types)[:n]

    def __setattr__(self, key, value):
        # vLLM copies ``quantization_config`` from the raw config.json onto the
        # config object after construction; keep it aside here too.
        if key == "quantization_config":
            key = "ergo_quantization"
        super().__setattr__(key, value)


def register_hf_config() -> None:
    """Make ``AutoConfig`` resolve ``model_type: ergo``. Safe to call twice."""
    from transformers import AutoConfig

    try:
        AutoConfig.register("ergo", ErgoHFConfig)
    except ValueError:
        pass  # already registered (or transformers gained native support)


@dataclass
class ErgoConfig:
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    sliding_window: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: float | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    layer_types: list[str] = field(default_factory=list)
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        n = layer_limit(self.num_hidden_layers)
        if n != self.num_hidden_layers:  # no-op when the HF config was already cut
            self.num_hidden_layers = n
            self.layer_types = list(self.layer_types)[:n]
        if not self.layer_types:
            n = self.global_attention_every_n_layers
            self.layer_types = [
                "sliding_attention" if (i + 1) % n else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.global_attention_scale is not None:
            raise NotImplementedError("global_attention_scale is not supported yet")

    def is_sliding(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "sliding_attention"

    def is_dense(self, layer_idx: int) -> bool:
        return layer_idx < self.num_dense_blocks

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None
    ) -> "ErgoConfig":
        d = hf_config.to_dict()
        if "local_attention_window" in d and "sliding_window" not in d:
            d["sliding_window"] = d["local_attention_window"]
        names = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in d.items() if k in names and k != "torch_dtype"}
        kwargs["neuron_config"] = neuron_config
        return cls(**kwargs)

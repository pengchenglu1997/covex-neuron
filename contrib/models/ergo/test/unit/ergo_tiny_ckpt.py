# SPDX-License-Identifier: Apache-2.0
"""A random-weight tiny Ergo checkpoint in the layout of the released one.

Tensor names, shapes and dtypes follow the loaders in ``src/model.py`` and
``src/moe.py`` (``ErgoForCausalLM._mappings``, ``ErgoMoE.mappings``):

* attention ``wqkv`` rows ``[Q heads | K heads | V heads]`` (each ``head_dim`` rows),
  ``wo`` ``[H, nq * head_dim]``, QK norms ``[head_dim]``;
* layer 0 dense ReLU^2 MLP ``up [I, H]`` / ``down [H, I]``;
* MoE layers: ``gate_kernel [H, E]``, ``router_bias [E]``, MXFP4 ``up_proj`` /
  ``down_proj`` as uint8 ``blocks [E, out, in // 2]`` with ``*_scale`` uint8
  ``[E, out, in // 32]`` (bias 127), per-expert and shared output norms;
* four norms and two residual gates (``*.scale``) in every layer.

Default geometry (see ``TINY``): 4 layers with ``global_attention_every_n_layers=2``,
so layers 0 and 2 are sliding-window layers and layers 1 and 3 are global layers;
layer 0 is dense, layers 1-3 are MoE. One KV head, 4 query heads, head_dim 128:
at TP 2 each rank has 2 query heads and 1 KV head (one KV head per core, as the
decode path needs), and DCP 2 splits the 2 ranks that share that head.
"""

import json
import os

import torch
from safetensors.torch import save_file

ARCHITECTURE = "ErgoForCausalLM"

TINY = {
    "vocab_size": 512,
    "hidden_size": 2048,  # the MoE decode kernel needs H / 512 divisible by 4 (moe_tkg.py, HQ % QB): 512 fails it
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "first_dense_intermediate_size": 1024,
    "num_dense_blocks": 1,
    "moe_intermediate_size": 1024,  # at TP 2 each shard holds 512: the kernel needs NQ = I / n_shards / 512 >= 1
    "shared_intermediate_size": 512,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "sliding_window": 32,
    "global_attention_every_n_layers": 2,
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def tiny_config(**overrides) -> dict:
    cfg = dict(TINY)
    cfg.update(overrides)
    cfg.update(
        {
            "architectures": [ARCHITECTURE],
            "model_type": "ergo",
            "torch_dtype": "bfloat16",
        }
    )
    return cfg


def make_tiny_checkpoint(directory: str, seed: int = 1234, same_experts: bool = False, **overrides) -> str:
    """Write the checkpoint. ``same_experts``: every routed expert of a layer is a copy of its expert 0 (weights,
    scales and output norm), so the layer output does not depend on which experts the router picks. A test that
    compares two runs whose rounding differs uses it: with random experts, a router near-tie that flips changes
    the output of that token completely. The router itself stays random."""
    cfg = tiny_config(**overrides)
    g = torch.Generator().manual_seed(seed)

    def randn(*shape, std):
        return torch.randn(*shape, generator=g) * std

    def bf16(*shape, std=0.05):
        return randn(*shape, std=std).to(torch.bfloat16)

    def norm(*shape):
        return 1.0 + 0.1 * randn(*shape, std=1.0)  # fp32, around 1

    def mx_scales(*shape):
        # UE8M0 exponent, bias 127: 2**-5 .. 2**-3 per 32-block (inside the e4m3 window).
        return torch.randint(122, 125, shape, generator=g, dtype=torch.int64).to(torch.uint8)

    def mx_blocks(*shape):
        return torch.randint(0, 256, shape, generator=g, dtype=torch.int64).to(torch.uint8)

    H, V = cfg["hidden_size"], cfg["vocab_size"]
    nq, nkv, D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    E, I = cfg["num_experts"], cfg["moe_intermediate_size"]
    Is, Id = cfg["shared_intermediate_size"], cfg["first_dense_intermediate_size"]

    t: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": randn(V, H, std=1.0),  # fp32 table
        "norm.weight": norm(H),
        "output.weight": bf16(V, H, std=0.1),
    }
    for i in range(cfg["num_hidden_layers"]):
        c = f"layers.{i}"
        t[f"{c}.attention.wqkv.weight"] = bf16((nq + 2 * nkv) * D, H, std=0.06)
        t[f"{c}.attention.wo.weight"] = bf16(H, nq * D, std=0.06)
        t[f"{c}.attention.q_norm.weight"] = norm(D)
        t[f"{c}.attention.k_norm.weight"] = norm(D)
        t[f"{c}.attention_norm.weight"] = norm(H)
        t[f"{c}.post_attention_norm.weight"] = norm(H)
        t[f"{c}.ffn_norm.weight"] = norm(H)
        t[f"{c}.post_ffn_norm.weight"] = norm(H)
        t[f"{c}.post_attention_residual.scale"] = randn(H, std=0.5)
        t[f"{c}.post_ffn_residual.scale"] = randn(H, std=0.5)
        f = f"{c}.feed_forward"
        if i < cfg["num_dense_blocks"]:
            t[f"{f}.up.weight"] = bf16(Id, H, std=0.05)
            t[f"{f}.down.weight"] = bf16(H, Id, std=0.05)
        else:
            t[f"{f}.gate_kernel"] = bf16(H, E, std=0.2)
            t[f"{f}.router_bias"] = randn(E, std=0.05)
            t[f"{f}.up_proj"] = mx_blocks(E, I, H // 2)
            t[f"{f}.up_proj_scale"] = mx_scales(E, I, H // 32)
            t[f"{f}.down_proj"] = mx_blocks(E, H, I // 2)
            t[f"{f}.down_proj_scale"] = mx_scales(E, H, I // 32)
            t[f"{f}.expert_output_norm.scale"] = norm(E, H)
            if same_experts:
                for name in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"):
                    t[f"{f}.{name}"] = t[f"{f}.{name}"][:1].expand_as(t[f"{f}.{name}"]).clone()
            t[f"{f}.shared_up_proj"] = bf16(H, Is, std=0.05)
            t[f"{f}.shared_down_proj"] = bf16(Is, H, std=0.05)
            t[f"{f}.shared_expert_output_norm.scale"] = norm(H)

    os.makedirs(directory, exist_ok=True)
    save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(directory, "model.safetensors"),
              metadata={"format": "pt"})
    with open(os.path.join(directory, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    return directory

# SPDX-License-Identifier: Apache-2.0
"""A random-weight tiny DSpark drafter checkpoint for the tiny Ergo of ``ergo_tiny_ckpt``.

Layout and config keys follow what the covex loader reads (``DSparkQwen3ForCausalLM.checkpoint_mappings``,
``DSparkConfig.from_configs``) and the shipped ``Amazon-FMR/Ergo-dspark`` config (see ``ERGO_DSPARK_CONFIG`` in
``test/unit/model/test_dspark_drafter.py``): a Qwen3-style decoder (``architectures: DSparkDraftModel``, which vLLM
rewrites to ``Qwen3DSparkModel``), ``block_size`` 8, ``dflash_config`` with ``mask_token_id``, ``markov_rank`` and
``target_layer_ids``, a ``fc`` over the concatenated auxiliary states, ``hidden_norm``, a Markov head and a
confidence head (shipped, not loaded). There is no embedding and no LM head: the drafter borrows the target's.

Sizes. The hidden size equals the target's (2048), because the drafter aliases the target's embedding table and LM
head. Two decoder layers, 4 query heads and 2 KV heads of 128 (one KV head per core at TP 2), intermediate size 512.
``target_layer_ids`` [0, 1, 2] make the target return the stream entering layers 1, 2 and 3 (the shipped
checkpoint reads the ids 1, 16, 31, 46, 61 of a 64-layer target).

Two flavours of Markov head:

* random (default): drafts are noise, so almost nothing is accepted: the all-reject path;
* ``bigram``: the Markov head is a lookup ``next = bigram[prev]`` with a bias far above the random base logits
  (``markov_rank`` = vocab size, ``markov_w1`` the identity). Built from the greedy continuations of the target
  itself, the drafts follow the target wherever its output is a function of its previous token (a loop), so
  several drafts per step are accepted and a rejection happens in the middle of a block as well.
"""

import json
import os

import torch
from safetensors.torch import save_file

from ergo_tiny_ckpt import TINY

ARCHITECTURE = "DSparkDraftModel"

DSPARK_TINY = {
    "vocab_size": TINY["vocab_size"],
    "draft_vocab_size": TINY["vocab_size"],
    "hidden_size": TINY["hidden_size"],  # must equal the target's: embedding and LM head are borrowed
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,  # as many as ranks at TP 2; 1 replicates the head (the served 64 ranks have 8)
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 4096,
    "sliding_window": 256,
    "block_size": 8,
    "markov_rank": 16,
    "tie_word_embeddings": False,
    "dflash_config": {
        "mask_token_id": 4,
        "projector_type": "dspark",
        "target_layer_ids": [0, 1, 2],
        "markov_rank": 16,
    },
}


def tiny_dspark_config(markov_rank: int | None = None, num_key_value_heads: int | None = None) -> dict:
    cfg = json.loads(json.dumps(DSPARK_TINY))
    if num_key_value_heads is not None:
        cfg["num_key_value_heads"] = num_key_value_heads
    if markov_rank is not None:
        cfg["markov_rank"] = markov_rank
        cfg["dflash_config"]["markov_rank"] = markov_rank
    cfg.update({"architectures": [ARCHITECTURE], "model_type": "qwen3", "torch_dtype": "bfloat16"})
    return cfg


def make_tiny_dspark_checkpoint(
    directory: str,
    seed: int = 4321,
    bigram: dict[int, int] | None = None,
    bigram_strength: float = 40.0,
    num_key_value_heads: int | None = None,
) -> str:
    """Write ``config.json`` and ``model.safetensors`` into ``directory``.

    Args:
        directory: Output directory (created).
        seed: Seed of the random weights.
        bigram: Optional ``{prev token: next token}`` map for the Markov head (see the module docstring).
        bigram_strength: Logit bias given to ``bigram[prev]``.
        num_key_value_heads: KV heads of the drafter, when not those of ``DSPARK_TINY``.
    """
    cfg = tiny_dspark_config(markov_rank=TINY["vocab_size"] if bigram else None, num_key_value_heads=num_key_value_heads)
    g = torch.Generator().manual_seed(seed)

    def w(*shape, scale=None):
        return torch.randn(*shape, generator=g) * (scale if scale else shape[-1] ** -0.5)

    H, V, R = cfg["hidden_size"], cfg["vocab_size"], cfg["markov_rank"]
    I, L = cfg["intermediate_size"], cfg["num_hidden_layers"]
    NH, NKV, HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    naux = len(cfg["dflash_config"]["target_layer_ids"])

    t = {
        "fc.weight": w(H, naux * H),
        "hidden_norm.weight": 1 + 0.1 * w(H, scale=1),
        "norm.weight": 1 + 0.1 * w(H, scale=1),
        "markov_head.markov_w1.weight": w(V, R, scale=1.0),
        "markov_head.markov_w2.weight": w(V, R),
        # Shipped in the real checkpoint; the covex drafter does not load it.
        "confidence_head.proj.weight": w(1, H + R),
        "confidence_head.proj.bias": w(1, scale=1),
    }
    if bigram:
        w1 = torch.eye(V)  # row prev selects column prev of w2
        w2 = torch.zeros(V, R)
        for prev, nxt in bigram.items():
            w2[nxt, prev] = bigram_strength
        t["markov_head.markov_w1.weight"], t["markov_head.markov_w2.weight"] = w1, w2
    for i in range(L):
        p = f"layers.{i}"
        t[f"{p}.self_attn.q_proj.weight"] = w(NH * HD, H)
        t[f"{p}.self_attn.k_proj.weight"] = w(NKV * HD, H)
        t[f"{p}.self_attn.v_proj.weight"] = w(NKV * HD, H)
        t[f"{p}.self_attn.o_proj.weight"] = w(H, NH * HD)
        t[f"{p}.self_attn.q_norm.weight"] = 1 + 0.1 * w(HD, scale=1)
        t[f"{p}.self_attn.k_norm.weight"] = 1 + 0.1 * w(HD, scale=1)
        t[f"{p}.mlp.gate_proj.weight"] = w(I, H)
        t[f"{p}.mlp.up_proj.weight"] = w(I, H)
        t[f"{p}.mlp.down_proj.weight"] = w(H, I)
        t[f"{p}.input_layernorm.weight"] = 1 + 0.1 * w(H, scale=1)
        t[f"{p}.post_attention_layernorm.weight"] = 1 + 0.1 * w(H, scale=1)

    os.makedirs(directory, exist_ok=True)
    save_file(
        {k: v.to(torch.bfloat16).contiguous() for k, v in t.items()},
        os.path.join(directory, "model.safetensors"),
        metadata={"format": "pt"},
    )
    with open(os.path.join(directory, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    return directory

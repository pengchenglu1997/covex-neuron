# SPDX-License-Identifier: Apache-2.0
"""FP32 accumulation for the cross-chip TP/EP reductions of the Ergo layers.

Official text (POLICY.md, MODELS.md): chip-to-chip reductions (AllReduce, ReduceScatter,
MoE EP combine) are "Native: BF16 input, FP32 accumulation". The Neuron collectives take no
accumulation-dtype argument (the lowering passes the tensor's own dtype), so the only way to
state FP32 accumulation in the graph is an FP32 tensor: upcast the BF16 partial before the
collective, downcast the sum after it. The wire carries FP32, twice the bytes.

A partial that is BF16 by nature (attention o_proj, dense MLP, shared expert: a BF16 matmul
output) enters with its own values. The routed expert partial comes out of the MoE kernels in
FP32 and enters as it is: ``ErgoDecoderLayer._ffn`` does not round it to BF16 first while this
phase accumulates in FP32, and the sum stays FP32 up to the residual add.

Switch ``VLLM_NEURON_ERGO_FP32_REDUCE``:

* ``all`` (default): prefill reduce-scatters and decode all-reduces in FP32.
* ``prefill``: prefill reduce-scatters in FP32, decode all-reduces as before (BF16).
* ``off``: every reduction in the activation dtype, as the build before this change.

The mode is read once at import, like the other Ergo switches; tests set ``_MODE``.
"""

import os

import torch

_MODE = os.environ.get("VLLM_NEURON_ERGO_FP32_REDUCE", "all")
if _MODE not in ("all", "prefill", "off"):
    raise ValueError(
        f"VLLM_NEURON_ERGO_FP32_REDUCE must be all, prefill or off, got {_MODE!r}"
    )


def fp32_reduce(is_decode: bool) -> bool:
    """Whether this phase's reductions accumulate in FP32 under the current mode."""
    return _MODE == "all" or (_MODE == "prefill" and not is_decode)


def describe(world_size: int, num_layers: int, num_dense: int) -> str:
    """One log line naming the accumulation dtype of every reduction per phase (run-log evidence).

    Per layer: one attention o_proj reduction, plus the dense MLP reduction (dense layers) or
    the routed + shared reduction (MoE layers). The embedding reduction is FP32 in both table
    dtypes (the lookup is cast up before the collective; VLLM_NEURON_ERGO_EMBED_DTYPE=bf16 only
    stores the table in BF16) and the DCP combines are inside library kernels.
    """
    if world_size == 1:
        return "Ergo reductions: TP world 1, no cross-chip reduction"

    def dt(decode):
        return "fp32" if fp32_reduce(decode) else "bf16"

    return (
        f"Ergo cross-chip reductions: VLLM_NEURON_ERGO_FP32_REDUCE={_MODE}; accumulation dtype "
        f"prefill reduce_scatter={dt(False)}, decode all_reduce={dt(True)}; per phase "
        f"{num_layers} attention o_proj + {num_dense} dense-MLP + {num_layers - num_dense} "
        f"MoE routed+shared reductions over TP {world_size}"
    )


def all_reduce(group, x: torch.Tensor, is_decode: bool) -> torch.Tensor:
    """Sum ``x`` over the group; returns the sum in ``x.dtype``.

    Off path: the call the layers made before, in place on ``x``, ``x`` returned.
    FP32 path: all-reduce ``x.float()``, return it cast back to ``x.dtype``.
    """
    if not fp32_reduce(is_decode) or x.dtype == torch.float32:
        group.all_reduce(x)
        return x
    acc = x.float()
    out = group.all_reduce(acc)  # in place or out of place, depending on the communicator
    return (acc if out is None else out).to(x.dtype)


def reduce_scatter(group, x: torch.Tensor, is_decode: bool, dim: int = 0) -> torch.Tensor:
    """Sum ``x`` over the group and scatter ``dim``; returns the shard in ``x.dtype``."""
    if not fp32_reduce(is_decode) or x.dtype == torch.float32:
        return group.reduce_scatter(x, dim=dim)
    return group.reduce_scatter(x.float(), dim=dim).to(x.dtype)


def reduce_scatter_f32(group, x32: torch.Tensor, out_dtype: torch.dtype, dim: int = 0) -> torch.Tensor:
    """Sum an FP32 partial ``x32`` over the group, scatter ``dim``; returns the shard in ``out_dtype``.

    The partial is already FP32 when it enters (the o_proj kernel widens its BF16-rounded tile in its output
    DMA), so there is no ``x.float()`` copy as in ``reduce_scatter``. The downcast after the sum stays.
    """
    assert x32.dtype == torch.float32, x32.dtype
    return group.reduce_scatter(x32, dim=dim).to(out_dtype)

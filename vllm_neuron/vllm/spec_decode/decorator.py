# SPDX-License-Identifier: Apache-2.0
"""``@async_speculative_decoding`` class decorator for target models.

The decorator wraps a model's ``forward()`` to bridge it with
``NeuronModelRunner``'s async spec decode pipeline. Without it, every
target model would re-implement two identical boilerplate steps:

1. **Prologue:** apply on-device ``num_computed_tokens`` correction so
   positions/slot_mapping account for the previous step's rejected drafts.
2. **Epilogue:** extract the last-accepted token from the rejection
   sampler output and return it alongside the standard outputs.

Model author contract:

* Add ``@async_speculative_decoding`` above the class.
* Accept ``positions``, ``attn_metadata`` and ``spec_decode_metadata``
  as named kwargs in ``forward()``; absorb everything else with
  ``**kwargs``.
* Return the original (non-async) shapes from ``forward()`` -- the
  decorator's epilogue appends ``last_accepted_token``.

The runner injects ``prev_sampled_token_ids`` / ``prev_num_draft_tokens``
/ ``req_indices_per_token`` only when async spec correction is needed
(decode steps in async + spec mode). On other paths (prefill, sync,
non-spec) those kwargs default to ``None`` and the decorator's prologue
no-ops. Each path is precompiled by warmup, so ``torch.compile`` finds
a cache hit at runtime.
"""

from __future__ import annotations

import functools

import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_neuron import functional as NF


def _extract_last_accepted_token(
    rejection_sampled_tokens: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Gather the last non-placeholder token per request.

    ``rejection_sampled_tokens`` is ``[bs, max_spec_len+1]`` int32 with
    ``-1`` at rejected positions and the bonus token at column
    ``num_drafts`` per row. The last valid column index per row is
    therefore ``valid_count - 1``.

    Returns a fresh ``[bs]`` int32 tensor with stride ``(1,)``, safe to
    feed as the next decode step's ``input_ids`` directly.
    """
    valid_mask = (rejection_sampled_tokens != -1) & (
        rejection_sampled_tokens < vocab_size
    )
    valid_count = valid_mask.sum(dim=1)
    last_valid_idx = torch.clamp(valid_count - 1, min=0)
    return (
        rejection_sampled_tokens.gather(1, last_valid_idx.unsqueeze(1).long())
        .squeeze(1)
        .to(torch.int32)
    )


def async_speculative_decoding(cls: type) -> type:
    """Bridge ``forward()`` with the async spec decode pipeline.

    See module docstring for the contract. The decorator branches on
    ``prev_sampled_token_ids is None`` to decide whether to call the
    on-device position correction. Each branch is its own
    ``torch.compile`` graph; warmup precompiles both so runtime hits
    a cached graph.
    """
    original_forward = cls.forward

    # Record the owner now. The code below replaces cls.forward, which hides
    # whether this class owned forward or inherited it from a base class.
    cls_owns_forward = cls.__dict__.get("forward") is original_forward

    @functools.wraps(original_forward)
    def forward(
        self,
        *args,
        positions=None,
        attn_metadata=None,
        spec_decode_metadata=None,
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        async_draft_source=None,
        row_draft_src=None,
        use_async_draft_source=None,
        **kwargs,
    ):
        # Optional on-device draft gather for variable-draft verify graphs
        # (VLLM_NEURON_DSPARK_ROWS under async scheduling): gathers each row's
        # anchor/draft token from the previous draft NEFF's [bs, 1+K] future
        # inside the compiled target boundary without a CPU sync or eager op.
        if (
            async_draft_source is not None
            and row_draft_src is not None
            and use_async_draft_source is not None
        ):
            gathered_ids = async_draft_source.reshape(-1)[row_draft_src]
            if "input_ids" in kwargs and kwargs["input_ids"] is not None:
                cur_ids = kwargs["input_ids"]
                new_ids = torch.where(
                    use_async_draft_source, gathered_ids.to(cur_ids.dtype), cur_ids
                )
                kwargs = dict(kwargs)
                kwargs["input_ids"] = new_ids
            elif args:
                cur_ids = args[0]
                new_ids = torch.where(
                    use_async_draft_source, gathered_ids.to(cur_ids.dtype), cur_ids
                )
                args = (new_ids, *args[1:])
            else:
                new_ids = None
            if new_ids is not None and spec_decode_metadata is not None:
                draft_pos = (spec_decode_metadata.target_logits_indices + 1).clamp(
                    max=new_ids.shape[0] - 1
                )
                gathered_drafts = new_ids[draft_pos].to(
                    spec_decode_metadata.draft_token_ids.dtype
                )
                new_draft_ids = torch.where(
                    use_async_draft_source,
                    gathered_drafts,
                    spec_decode_metadata.draft_token_ids,
                )
                # Construct a fresh SpecDecodeMetadata instance instead of mutating
                # the caller's dataclass in place (which would emit an extra
                # side-effect graph output) and avoid type(spec_decode_metadata)(...)
                # (which emits an unserializable local CLASS_MATCH guard under
                # torch._dynamo.config.caching_precompile=True). Pass
                # ``[max_spec_len]`` for ``num_draft_tokens`` so ``__post_init__``
                # preserves ``max_spec_len`` without guarding on every element of
                # the caller's per-step Python list (which varies across rows steps).
                max_spec_len = getattr(spec_decode_metadata, "max_spec_len", None)
                spec_decode_metadata = SpecDecodeMetadata(
                    draft_token_ids=new_draft_ids,
                    num_draft_tokens=(
                        [max_spec_len]
                        if max_spec_len is not None
                        else spec_decode_metadata.num_draft_tokens
                    ),
                    cu_num_draft_tokens=spec_decode_metadata.cu_num_draft_tokens,
                    cu_num_sampled_tokens=spec_decode_metadata.cu_num_sampled_tokens,
                    target_logits_indices=spec_decode_metadata.target_logits_indices,
                    bonus_logits_indices=spec_decode_metadata.bonus_logits_indices,
                    logits_indices=spec_decode_metadata.logits_indices,
                )

        # Prologue: on-device num_computed_tokens correction. Only runs
        # when the runner injected the prev-step kwargs (async decode
        # path). Each branch traces a separate graph by shape; warmup
        # precompiles both.
        if (
            prev_sampled_token_ids is not None
            and prev_num_draft_tokens is not None
            and req_indices_per_token is not None
        ):
            positions, attn_metadata = (
                NF.correct_spec_decode_positions_and_slot_mapping(
                    positions,
                    attn_metadata,
                    prev_sampled_token_ids,
                    prev_num_draft_tokens,
                    req_indices_per_token,
                    self.config.vocab_size,
                )
            )

        result = original_forward(
            self,
            *args,
            positions=positions,
            attn_metadata=attn_metadata,
            spec_decode_metadata=spec_decode_metadata,
            **kwargs,
        )

        # Epilogue: append last-accepted token only on spec-decode steps.
        if spec_decode_metadata is None:
            return result

        rejection_sampled = result[0] if isinstance(result, tuple) else result
        last_accepted = _extract_last_accepted_token(
            rejection_sampled, self.config.vocab_size
        )
        return (
            (*result, last_accepted)
            if isinstance(result, tuple)
            else (result, last_accepted)
        )

    # functools.wraps copies __module__ from the model. A precompile package
    # then restores the graph aliases into that module, not this one. The warm
    # start fails with a NameError. Point __module__ back at this module.
    forward.__module__ = __name__

    cls.forward = forward
    cls._async_spec_decoded = True

    # cls.forward now points at the wrapper, so the guard pickler can't reach the
    # closed-over original_forward by qualname (it saves a sentinel, breaking warm
    # restore). Expose it under its own name; skip the rename for an inherited
    # forward, which a base shares across subclasses.
    cls._original_forward = original_forward
    # Applied only to leaf model classes that own forward; no decorated class
    # subclasses another, so this renames the owner's original exactly once.
    if cls_owns_forward:
        original_forward.__qualname__ = f"{cls.__qualname__}._original_forward"

    return cls

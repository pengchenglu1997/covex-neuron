# SPDX-License-Identifier: Apache-2.0
"""
Bucket generation and validation utilities for Neuron.

This module provides utilities for managing buckets used in Neuron's
compiled model execution :
- num_batched_tokens_buckets: Prefill segment sizes (token counts)
- num_seqs_buckets: Decode batch sizes (request counts)
"""

import logging
from typing import Any

from vllm_neuron import envs

logger = logging.getLogger(__name__)


# =============================================================================
# Supported bucket sizes
# =============================================================================

# KV segment sizes supported by the segmented attention NKI kernel. Capped at
# 8192 by kernel SBUF capacity: a segment's KV tile has to be resident, so the
# ceiling is a hardware limit, not a tuning choice.
SUPPORTED_KV_SEGMENT_SIZES = {512, 1024, 2048, 4096, 8192}
# Note: max_num_batched_tokens (the chunked-prefill Q chunk size) is a
# *separate* axis with no equivalent ceiling. The segment size bounds the KV
# tile the kernel iterates over; max_num_batched_tokens bounds how many query
# tokens one scheduler step submits, and is not SBUF-limited.


# =============================================================================
# Default Bucket Generation
# =============================================================================


def get_default_num_batched_tokens_buckets(
    max_num_batched_tokens: int, step: int | None = None
) -> list[int]:
    """Generate default prefill token buckets.

    When ``step`` is None, buckets are powers of 2 starting from 128. When
    ``step`` is a positive multiple of 128, buckets are a linear progression
    ``step, 2*step, 3*step, ...`` up to ``max_num_batched_tokens``. Finer steps
    cut prefill padding waste at the cost of more compiled NEFFs.

    Args:
        max_num_batched_tokens: Maximum number of batched tokens (must be last bucket).
        step: Optional linear step (a positive multiple of 128). None = powers of 2.

    Returns:
        List of bucket sizes ending with max_num_batched_tokens.
        e.g., [128, 256, 512, 1024, 2048] for max_num_batched_tokens=2048
    """
    if step is None:
        buckets = []
        bucket = 128
        while bucket < max_num_batched_tokens:
            buckets.append(bucket)
            bucket *= 2

        # Always add max_num_batched_tokens as the last bucket
        buckets.append(max_num_batched_tokens)
        return buckets

    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    if step % 128 != 0:
        raise ValueError(
            f"num_batched_tokens_bucket_step={step} must be a multiple of 128 "
            "(the NKI attention kernel tiles Q over 128 partitions)"
        )

    buckets = []
    bucket = step
    while bucket < max_num_batched_tokens:
        buckets.append(bucket)
        bucket += step

    # Always add max_num_batched_tokens as the last bucket
    buckets.append(max_num_batched_tokens)
    return buckets


def get_default_kv_segment_size_buckets(
    max_num_batched_tokens: int,
    max_model_len: int,
) -> list[int] | None:
    """Pick the default kv_segment_size_buckets when the user didn't set them.

    The default mirrors the Q axis: one segment size equal to
    ``max_num_batched_tokens``, intersected with
    ``SUPPORTED_KV_SEGMENT_SIZES``. ``max_num_batched_tokens`` is always the
    largest ``num_batched_tokens`` bucket, and the caller collapses the Q
    buckets onto this same value when it too is defaulted, so every defaulted
    compile target lands on the diagonal ``q_active == kv_segment_size``.

    Decoupling the two axes is deliberately opt-in: set
    ``kv_segment_size_buckets`` explicitly to compile off-diagonal pairs.
    Defaulting to the whole supported set instead multiplies the prefill
    compile matrix by ``len(SUPPORTED_KV_SEGMENT_SIZES)`` for every existing
    caller, because ``_prefill_compile_targets`` takes the cartesian product of
    the two lists. Warmup then traces all of those graphs in one parallel pass
    and dies on the shared-compile lock ("Shared compilation timeout after
    600s") before a single request is served.

    Args:
        max_num_batched_tokens: Q chunk size, i.e. the largest prefill bucket.
        max_model_len: Maximum sequence length the model accepts.

    Returns:
        ``[max_num_batched_tokens]``, or None to leave segmented prefill off
        when there is no diagonal target to compile:

        - ``max_num_batched_tokens >= max_model_len``: prefill is single-shot,
          so there is never prior KV to segment over.
        - ``max_num_batched_tokens`` is not a supported segment size: the only
          available segment sizes would all be off-diagonal, and that is the
          caller's choice to make explicitly rather than ours to infer.

    Example:
        >>> get_default_kv_segment_size_buckets(1024, 16384)
        [1024]
        >>> get_default_kv_segment_size_buckets(10240, 10240) is None
        True
        >>> get_default_kv_segment_size_buckets(3000, 16384) is None
        True
    """
    if max_num_batched_tokens >= max_model_len:
        return None
    if max_num_batched_tokens not in SUPPORTED_KV_SEGMENT_SIZES:
        return None
    return [max_num_batched_tokens]


def segmented_prefill_enabled(
    neuron_config_dict: dict,
    max_num_batched_tokens: int,
    max_model_len: int,
    cache_dtype: str | None,
) -> bool:
    """Return True if the model runner uses segmented prefill for this config.

    This is the decision of ``NeuronModelRunner`` for
    ``kv_segment_size_buckets``: explicit buckets turn segmented prefill on,
    an FP8 KV cache without the packed layout keeps it off, and otherwise the
    default from :func:`get_default_kv_segment_size_buckets` applies. Keep the
    two in step. Request validation uses this function, because it runs in the
    frontend process, before a model runner exists.

    Without segmented prefill, a prefill step attends only to its own tokens.
    So the prompt must prefill in one step.

    Args:
        neuron_config_dict: The ``neuron_config`` dict of ``additional_config``.
        max_num_batched_tokens: The scheduler token budget of one step.
        max_model_len: The maximum model length.
        cache_dtype: ``cache_config.cache_dtype``.

    Returns:
        True when the model runner uses segmented prefill.

    Example:
        >>> segmented_prefill_enabled({}, 8192, 49152, "auto")
        True
        >>> segmented_prefill_enabled({}, 8192, 8192, "auto")
        False
        >>> segmented_prefill_enabled({}, 8192, 49152, "fp8_e4m3")
        False
    """
    if "kv_segment_size_buckets" in neuron_config_dict:
        return True
    kv_is_fp8 = isinstance(cache_dtype, str) and cache_dtype.startswith("fp8")
    if kv_is_fp8 and not neuron_config_dict.get("fp8_packed_kv", False):
        return False
    return (
        get_default_kv_segment_size_buckets(max_num_batched_tokens, max_model_len)
        is not None
    )


def get_default_num_seqs_buckets(
    max_num_seqs: int, step: int | None = None
) -> list[int]:
    """Generate default decode batch size buckets.

    When ``step`` is None, buckets are powers of 2 starting from 1. When
    ``step`` is a positive integer, buckets are a linear progression
    ``step, 2*step, 3*step, ...`` up to ``max_num_seqs``. Finer steps cut
    decode padding waste at the cost of more compiled NEFFs.

    Args:
        max_num_seqs: Maximum number of sequences (must be last bucket).
        step: Optional linear step (a positive integer). None = powers of 2.

    Returns:
        List of bucket sizes ending with max_num_seqs.
        e.g., [1, 2, 4, 8] for max_num_seqs=8
    """
    if step is None:
        buckets = []
        size = 1
        while size < max_num_seqs:
            buckets.append(size)
            size *= 2

        # Always add max_num_seqs as the last bucket
        buckets.append(max_num_seqs)
        return buckets

    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")

    buckets = []
    size = step
    while size < max_num_seqs:
        buckets.append(size)
        size += step

    # Always add max_num_seqs as the last bucket
    buckets.append(max_num_seqs)
    return buckets


def next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 >= n.

    Args:
        n: Input value.

    Returns:
        Smallest power of 2 that is >= n.
        e.g., next_power_of_2(5) = 8, next_power_of_2(8) = 8
    """
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def get_default_num_encoder_input_buckets(
    max_bucket: int, encoder_attention_block_size: int
) -> list[int]:
    """Generate default encoder token buckets (power-of-2 from block_size up to max_bucket).

    Args:
        max_bucket: Maximum bucket size (largest bucket).
        encoder_attention_block_size: Starting bucket size.

    Returns:
        List of power-of-2 bucket sizes ending with max_bucket.
        e.g., [2048, 4096, 8192, 16384, 32768, 65536] for max_bucket=65536
    """
    buckets = []
    bucket = encoder_attention_block_size
    while bucket < max_bucket:
        buckets.append(bucket)
        bucket *= 2
    buckets.append(max_bucket)
    return buckets


# =============================================================================
# DCP Bucket Alignment
# =============================================================================


def align_prefill_buckets_for_dcp(
    buckets: list[int],
    dcp_stride: int,
) -> list[int]:
    """Filter prefill buckets to those divisible by the DCP shard stride.

    DCP prefill reshapes the token dim as ``(S // dcp_stride, dcp, interleave)``
    to select this rank's slice, so ``S % dcp_stride == 0`` is required — a
    violating bucket crashes at warmup/runtime. ``dcp_stride <= 1`` = no-op.

    Args:
        buckets: Resolved prefill bucket list (ascending, non-empty).
        dcp_stride: ``decode_context_parallel_size * block_size``.
            For non-DCP configs pass 1.

    Returns:
        Subset of ``buckets`` where every entry divides evenly by
        ``dcp_stride``, preserving the original order.

    Raises:
        ValueError: If no bucket is divisible by ``dcp_stride`` (config
            incompatible with DCP prefill), or if the last (``max_num_batched_tokens``)
            isn't — dropping it would silently cap prefill. Other misaligned
            buckets are dropped with a warning.
    """
    if dcp_stride <= 1:
        return buckets

    aligned = [b for b in buckets if b % dcp_stride == 0]
    if not aligned:
        raise ValueError(
            f"No prefill buckets are divisible by the DCP shard stride "
            f"(decode_context_parallel_size * block_size = {dcp_stride}). "
            f"Buckets: {buckets}. Either reduce decode_context_parallel_size, "
            f"reduce block_size, or set num_batched_tokens_buckets to values "
            f"that are multiples of {dcp_stride}."
        )

    # The last bucket is max_num_batched_tokens (validate_num_batched_tokens_buckets).
    # Silently dropping it would cap prefill below the scheduler's max; fail loud instead.
    if aligned[-1] != buckets[-1]:
        raise ValueError(
            f"The largest prefill bucket (max_num_batched_tokens = {buckets[-1]}) "
            f"is not divisible by the DCP shard stride "
            f"(decode_context_parallel_size * block_size = {dcp_stride}), so it "
            f"cannot be used with DCP prefill. Set max_num_batched_tokens (or the "
            f"last num_batched_tokens_buckets entry) to a multiple of {dcp_stride}, "
            f"or reduce decode_context_parallel_size / block_size."
        )

    if len(aligned) < len(buckets):
        logger.warning(
            "DCP prefill alignment: dropped %d bucket(s) not divisible by %d. "
            "Remaining: %s (from %s)",
            len(buckets) - len(aligned),
            dcp_stride,
            aligned,
            buckets,
        )

    return aligned


# =============================================================================
# Bucket Validation
# =============================================================================


def validate_num_batched_tokens_buckets(
    buckets: Any,
    max_num_batched_tokens: int,
) -> list[int]:
    """Validate prefill token bucket configuration.

    Validates that:
    1. Bucket list is not empty
    2. All values are positive integers
    3. Values are in strictly ascending order
    4. Last bucket equals max_num_batched_tokens

    Args:
        buckets: List of bucket sizes to validate.
        max_num_batched_tokens: Expected value of the last bucket.

    Returns:
        The validated bucket list.

    Raises:
        ValueError: If validation fails.
    """
    param_name = "num_batched_tokens_buckets"

    if not buckets:
        raise ValueError(f"{param_name} cannot be empty")

    if not isinstance(buckets, list):
        raise ValueError(f"{param_name} must be a list, got {type(buckets).__name__}")

    # Check all values are positive integers
    for i, bucket in enumerate(buckets):
        if not isinstance(bucket, int):
            raise ValueError(f"{param_name}[{i}] must be an integer, got {bucket}")
        if bucket <= 0:
            raise ValueError(f"{param_name}[{i}] must be positive, got {bucket}")

    # Check strictly ascending order
    for i in range(1, len(buckets)):
        if buckets[i] <= buckets[i - 1]:
            raise ValueError(
                f"{param_name} must be in strictly ascending order, got {buckets}"
            )

    # Check last bucket matches max_num_batched_tokens
    if buckets[-1] != max_num_batched_tokens:
        raise ValueError(
            f"Last bucket in {param_name} must equal max_num_batched_tokens "
            f"({max_num_batched_tokens}), got {buckets[-1]}"
        )

    return buckets


def resolve_num_batched_tokens_buckets(
    max_num_batched_tokens: int,
    *,
    configured_buckets: Any = None,
    use_configured_buckets: bool = False,
    auto_buckets: list[int] | None = None,
    dcp_stride: int = 1,
    default_step: int | None = None,
) -> list[int]:
    """Resolve and DCP-align the prefill token buckets in one place.

    Explicit user configuration takes precedence over segmented-prefill
    defaults, which take precedence over the standard power-of-two defaults.
    ``use_configured_buckets`` distinguishes an absent setting from an explicit
    invalid value such as ``None``.

    Args:
        max_num_batched_tokens: Required value of the largest bucket.
        configured_buckets: User-provided bucket list, when configured.
        use_configured_buckets: Whether ``configured_buckets`` was explicitly set.
        auto_buckets: Optional segmented-prefill bucket list.
        dcp_stride: DCP size multiplied by cache block size, or 1 without DCP.

    Returns:
        The selected, validated, and DCP-aligned bucket list.

    Example:
        ``resolve_num_batched_tokens_buckets(2048, dcp_stride=512)`` returns
        ``[512, 1024, 2048]``.
    """
    if use_configured_buckets:
        buckets = validate_num_batched_tokens_buckets(
            configured_buckets, max_num_batched_tokens
        )
    elif auto_buckets is not None:
        buckets = auto_buckets
    else:
        buckets = get_default_num_batched_tokens_buckets(
            max_num_batched_tokens, step=default_step
        )

    tails = parse_tail_buckets(envs.VLLM_NEURON_PREFILL_TAIL_BUCKETS)
    if tails:
        buckets = add_tail_buckets(buckets, tails, dcp_stride)

    return align_prefill_buckets_for_dcp(buckets, dcp_stride)


def parse_tail_buckets(raw: str | None) -> list[int]:
    """Parse ``VLLM_NEURON_PREFILL_TAIL_BUCKETS``: comma separated row counts, e.g. ``"512,1024"``.

    Args:
        raw: The raw value, or None / empty for no tail buckets.

    Returns:
        The sizes, ascending and without repeats.

    Raises:
        ValueError: An entry is not a positive integer.

    Example:
        >>> parse_tail_buckets("1024, 512")
        [512, 1024]
        >>> parse_tail_buckets(None)
        []
    """
    if raw is None or not raw.strip():
        return []
    sizes = set()
    for part in raw.split(","):
        part = part.strip()
        if not part.isdigit() or int(part) <= 0:
            raise ValueError(
                f"VLLM_NEURON_PREFILL_TAIL_BUCKETS={raw!r}: {part!r} is not a "
                "positive integer"
            )
        sizes.add(int(part))
    return sorted(sizes)


def add_tail_buckets(
    buckets: list[int], tails: list[int], dcp_stride: int = 1
) -> list[int]:
    """Add small prefill row buckets beside the configured ones.

    A tail bucket lets the last, short chunk of a prompt run in the smallest
    bucket that holds it. Every tail must be smaller than the largest bucket,
    a multiple of 128 (the attention kernel tiles Q over 128 partitions) and a
    multiple of ``dcp_stride`` (DCP prefill splits the rows by it). An entry that
    breaks one of these raises: a tail asked for must not vanish quietly.

    Args:
        buckets: Resolved prefill buckets, ascending, the last one the largest.
        tails: Tail sizes to add (see :func:`parse_tail_buckets`).
        dcp_stride: DCP size times the block size, or 1 without DCP.

    Returns:
        The ascending union of ``buckets`` and ``tails``.

    Raises:
        ValueError: A tail is not below the largest bucket, or not a multiple of
            128 or of ``dcp_stride``.

    Example:
        >>> add_tail_buckets([2048], [512, 1024], dcp_stride=256)
        [512, 1024, 2048]
        >>> add_tail_buckets([512, 2048], [512, 1024])
        [512, 1024, 2048]
    """
    largest = buckets[-1]
    for tail in tails:
        if tail >= largest:
            raise ValueError(
                f"tail bucket {tail} must be below the largest prefill bucket {largest}"
            )
        if tail % _ATTENTION_KERNEL_PMAX != 0:
            raise ValueError(
                f"tail bucket {tail} must be a multiple of {_ATTENTION_KERNEL_PMAX}"
            )
        if dcp_stride > 1 and tail % dcp_stride != 0:
            raise ValueError(
                f"tail bucket {tail} must be a multiple of the DCP shard stride "
                f"{dcp_stride} (decode_context_parallel_size * block_size)"
            )
    return sorted(set(buckets) | set(tails))


def validate_num_seqs_buckets(
    buckets: Any,
    max_num_seqs: int,
) -> list[int]:
    """Validate decode batch size bucket configuration.

    Validates that:
    1. Bucket list is not empty
    2. All values are positive integers
    3. Values are in strictly ascending order
    4. Last bucket equals max_num_seqs

    Args:
        buckets: List of bucket sizes to validate.
        max_num_seqs: Expected value of the last bucket.

    Returns:
        The validated bucket list.

    Raises:
        ValueError: If validation fails.
    """
    param_name = "num_seqs_buckets"

    if not buckets:
        raise ValueError(f"{param_name} cannot be empty")

    if not isinstance(buckets, list):
        raise ValueError(f"{param_name} must be a list, got {type(buckets).__name__}")

    # Check all values are positive integers
    for i, bucket in enumerate(buckets):
        if not isinstance(bucket, int):
            raise ValueError(f"{param_name}[{i}] must be an integer, got {bucket}")
        if bucket <= 0:
            raise ValueError(f"{param_name}[{i}] must be positive, got {bucket}")

    # Check strictly ascending order
    for i in range(1, len(buckets)):
        if buckets[i] <= buckets[i - 1]:
            raise ValueError(
                f"{param_name} must be in strictly ascending order, got {buckets}"
            )

    # Check last bucket matches max_num_seqs
    if buckets[-1] != max_num_seqs:
        raise ValueError(
            f"Last bucket in {param_name} must equal max_num_seqs "
            f"({max_num_seqs}), got {buckets[-1]}"
        )

    return buckets


def validate_kv_segment_size_buckets(buckets: Any) -> list[int]:
    """Validate kv_segment_size_buckets configuration for segmented prefill.

    Validates:
        1. Bucket list is a non-empty list of integers.
        2. Buckets are in strictly ascending order.
        3. Each value is one of the sizes supported by the segmented attention
           NKI kernel. Currently supported: 512, 1024, 2048, 4096, 8192.

    Args:
        buckets: List of segment size buckets to validate.

    Returns:
        The validated bucket list.

    Raises:
        ValueError: If validation fails.

    Example:
        >>> validate_kv_segment_size_buckets([2048])
        [2048]
        >>> validate_kv_segment_size_buckets([1024, 2048, 4096])
        [1024, 2048, 4096]
    """
    param_name = "kv_segment_size_buckets"

    if not isinstance(buckets, list) or len(buckets) == 0:
        raise ValueError(f"{param_name} must be a non-empty list")

    for i, s in enumerate(buckets):
        if not isinstance(s, int):
            raise ValueError(f"{param_name}[{i}] must be an integer, got {s}")

    for i in range(1, len(buckets)):
        if buckets[i] <= buckets[i - 1]:
            raise ValueError(
                f"{param_name} must be in strictly ascending order, got {buckets}"
            )

    for i, s in enumerate(buckets):
        if s not in SUPPORTED_KV_SEGMENT_SIZES:
            raise ValueError(
                f"{param_name}[{i}] = {s} is not a supported segment size. "
                f"The segmented attention kernel only supports: "
                f"{SUPPORTED_KV_SEGMENT_SIZES}. "
                f"Please use one of these values."
            )

    return buckets


# NKI attention kernel tile constraint: SBUF partition count. The decode
# block-table seq dim must be a multiple of P_MAX // block_size (same constant
# `_compute_swa_num_blocks` rounds to), and the segmented prefill kernel tiles
# Q over the same partition axis, so a Q chunk must be a multiple of it too.
_ATTENTION_KERNEL_PMAX = 128

# Backwards-compatible alias. Kept because the decode-side call sites read as
# "decode context length" and renaming them is churn unrelated to this change.
_DECODE_CONTEXT_LENGTH_PMAX = _ATTENTION_KERNEL_PMAX


def segmented_prefill_supports_q_len(q_len: int) -> bool:
    """Whether a Q chunk of ``q_len`` tokens can use the segmented kernel.

    The segmented attention kernel tiles Q over SBUF partitions, so the query
    sequence length must be a multiple of ``P_MAX = 128``; a shorter chunk
    fails kernel validation with ``[NCC_INKI016] Query seqlen N must be a
    multiple of 128``.

    This only became reachable once the Q axis
    (``num_batched_tokens_buckets``) was decoupled from the KV segment axis
    (``kv_segment_size_buckets``). While the two were one axis, ``q_active``
    *was* ``kv_segment_size``, whose smallest supported value is 512 — so Q
    was a multiple of 128 by construction and the constraint could not be
    violated. Decoupling lets a small explicit Q bucket (e.g. 16) pair with a
    512 segment, which the kernel rejects.

    Default Q buckets start at 128 (``get_default_num_batched_tokens_buckets``)
    and double, so only an explicitly configured sub-128 bucket can fail this.

    Args:
        q_len: Padded number of active query tokens in the step.

    Returns:
        ``True`` if the segmented kernel accepts this Q length.

    Example:
        >>> segmented_prefill_supports_q_len(512)
        True
        >>> segmented_prefill_supports_q_len(16)
        False
    """
    return q_len % _ATTENTION_KERNEL_PMAX == 0


def flat_decode_requested() -> bool:
    """True when ``VLLM_NEURON_ERGO_DECODE_FLAT`` is on (1, true or yes).

    The Ergo decode graph then does not depend on the context length, so the runner drops
    ``decode_context_length_buckets`` and compiles one decode graph per batch size at
    ``max_model_len``. Off by default.

    Example:
        >>> flat_decode_requested()  # doctest: +SKIP
        False
    """
    import os

    return os.environ.get("VLLM_NEURON_ERGO_DECODE_FLAT", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def validate_decode_context_length_buckets(
    buckets: Any,
    max_model_len: int,
) -> list[int]:
    """Validate decode_context_length_buckets configuration.

    Validates that:
        1. Bucket list is a non-empty list of positive ints in strictly
           ascending order.
        2. Every value is strictly less than ``max_model_len``. Equality
           is redundant — the ``max_model_len`` fallback NEFF is always
           compiled separately.
        3. Every value is divisible by ``P_MAX = 128`` (the NKI attention
           kernel tile constraint).

    Args:
        buckets: List of decode context length bucket sizes to validate.
        max_model_len: Model's maximum sequence length.

    Returns:
        The validated bucket list.

    Raises:
        ValueError: If validation fails.

    Example:
        >>> validate_decode_context_length_buckets([2048, 4096], max_model_len=16384)
        [2048, 4096]
    """
    param_name = "decode_context_length_buckets"

    if not isinstance(buckets, list):
        raise ValueError(f"{param_name} must be a list, got {type(buckets).__name__}")
    if len(buckets) == 0:
        raise ValueError(f"{param_name} must be a non-empty list")

    for i, bucket in enumerate(buckets):
        if not isinstance(bucket, int) or isinstance(bucket, bool):
            raise ValueError(f"{param_name}[{i}] must be an integer, got {bucket!r}")
        if bucket <= 0:
            raise ValueError(f"{param_name}[{i}] must be positive, got {bucket}")

    for i in range(1, len(buckets)):
        if buckets[i] <= buckets[i - 1]:
            raise ValueError(
                f"{param_name} must be in strictly ascending order, got {buckets}"
            )

    for i, bucket in enumerate(buckets):
        if bucket >= max_model_len:
            raise ValueError(
                f"{param_name}[{i}]={bucket} must be strictly less than "
                f"max_model_len={max_model_len}; max_model_len is the "
                f"implicit fallback bucket."
            )
        if bucket % _DECODE_CONTEXT_LENGTH_PMAX != 0:
            raise ValueError(
                f"{param_name}[{i}]={bucket} must be divisible by "
                f"{_DECODE_CONTEXT_LENGTH_PMAX} to satisfy the attention "
                f"kernel tile constraint."
            )

    return buckets


def validate_decode_grid_buckets(
    grid: Any,
    num_seqs_buckets: list[int],
    decode_context_length_buckets: list[int] | None,
    max_model_len: int,
) -> list[list[int]]:
    """Validate ``decode_grid_buckets``: the (batch, context) decode graphs to build.

    Without it every batch bucket is paired with every context bucket and
    ``max_model_len``. With it only the named pairs are compiled and loaded; a
    step whose pair is not named runs the same batch bucket's next larger named
    context (see :func:`resolve_decode_ctx`). That fallback must always exist,
    so every batch bucket has to name its ``max_model_len`` pair.

    Args:
        grid: List of ``[batch_bucket, ctx_bucket]`` pairs.
        num_seqs_buckets: The resolved decode batch buckets.
        decode_context_length_buckets: The configured context buckets; the
            grid needs them, since without them decode has no context axis.
        max_model_len: The implicit largest context bucket.

    Returns:
        The pairs, sorted by batch then context.

    Raises:
        ValueError: A pair is malformed or repeated, names a bucket that is not
            configured, or a batch bucket has no ``max_model_len`` pair.

    Example:
        >>> validate_decode_grid_buckets([[1, 4096], [1, 8192], [2, 8192]], [1, 2], [4096], 8192)
        [[1, 4096], [1, 8192], [2, 8192]]
    """
    name = "decode_grid_buckets"
    if decode_context_length_buckets is None:
        raise ValueError(
            f"{name} needs decode_context_length_buckets: without a context axis "
            "there is one graph per batch bucket and nothing to choose."
        )
    if not isinstance(grid, list) or not grid:
        raise ValueError(f"{name} must be a non-empty list of [batch, ctx] pairs")
    ctx_allowed = set(decode_context_length_buckets) | {max_model_len}
    pairs: set[tuple[int, int]] = set()
    for i, pair in enumerate(grid):
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in pair)
        ):
            raise ValueError(f"{name}[{i}] must be a [batch, ctx] pair of integers, got {pair!r}")
        batch, ctx = pair
        if batch not in num_seqs_buckets:
            raise ValueError(
                f"{name}[{i}]: batch {batch} is not in num_seqs_buckets {num_seqs_buckets}"
            )
        if ctx not in ctx_allowed:
            raise ValueError(
                f"{name}[{i}]: ctx {ctx} is not in decode_context_length_buckets "
                f"{decode_context_length_buckets} or max_model_len {max_model_len}"
            )
        if (batch, ctx) in pairs:
            raise ValueError(f"{name}[{i}]: pair {[batch, ctx]} is listed twice")
        pairs.add((batch, ctx))
    for batch in num_seqs_buckets:
        if (batch, max_model_len) not in pairs:
            raise ValueError(
                f"{name} must name [{batch}, {max_model_len}]: it is the graph a "
                f"batch of {batch} falls back to when its context outgrows the smaller ones"
            )
    return [list(p) for p in sorted(pairs)]


def resolve_decode_ctx(grid: list[list[int]] | None, batch_bucket: int, ctx_bucket: int) -> int:
    """The context bucket a decode step of ``batch_bucket`` rows runs.

    ``ctx_bucket`` is what the step needs (the smallest configured bucket that
    holds its longest context). With no grid, or a batch bucket the grid does
    not know, that is the answer. With a grid it is the smallest context named
    for this batch bucket that is at least ``ctx_bucket``: a pair left out of
    the grid runs the larger graph that is loaded, never a new compile.

    Args:
        grid: Validated ``decode_grid_buckets``, or None.
        batch_bucket: The padded decode batch of the step.
        ctx_bucket: The context bucket the step needs.

    Returns:
        The context bucket of a loaded graph.

    Raises:
        ValueError: The grid has no pair of this batch bucket at or above
            ``ctx_bucket`` (it cannot happen after validation, which requires
            the ``max_model_len`` pair of every batch bucket).

    Example:
        >>> resolve_decode_ctx([[1, 4096], [1, 8192], [2, 8192]], 2, 4096)
        8192
        >>> resolve_decode_ctx(None, 2, 4096)
        4096
    """
    if not grid:
        return ctx_bucket
    named = sorted(c for b, c in grid if b == batch_bucket)
    if not named:
        return ctx_bucket
    for c in named:
        if c >= ctx_bucket:
            return c
    raise ValueError(
        f"decode_grid_buckets has no graph of batch {batch_bucket} with context >= {ctx_bucket}"
    )


# =============================================================================
# Bucket Lookup
# =============================================================================


def get_bucket_for_count(count: int, buckets: list[int]) -> int:
    """Find the smallest bucket that can accommodate the given count.

    Args:
        count: The count to find a bucket for.
        buckets: List of bucket sizes in ascending order.

    Returns:
        The smallest bucket size >= count, or the largest bucket if count
        exceeds all buckets.

    Example:
        >>> get_bucket_for_count(100, [128, 256, 512, 1024])
        128
        >>> get_bucket_for_count(128, [128, 256, 512, 1024])
        128
        >>> get_bucket_for_count(129, [128, 256, 512, 1024])
        256
        >>> get_bucket_for_count(2000, [128, 256, 512, 1024])
        1024
    """
    if not buckets:
        raise ValueError("Bucket list cannot be empty")

    if count <= 0:
        logger.warning("Count is %d, returning smallest bucket", count)
        return buckets[0]

    for bucket in buckets:
        if bucket >= count:
            return bucket

    # Count exceeds all buckets, return largest
    logger.warning(
        "Count %d exceeds all buckets %s, returning largest bucket %d",
        count,
        buckets,
        buckets[-1],
    )
    return buckets[-1]


def pick_kv_segment_size(
    cached_seq_len: int,
    kv_segment_size_buckets: list[int],
) -> int:
    """Pick kv_segment_size for a prefill step.

    Picks the segment size that minimizes kernel launches over the prior
    cache, preferring alignment and fewer kernel iterations.

        - If cached_seq_len == 0, return kv_segment_size_buckets[0]
          (no prior to iterate over, launch overhead dominates).
        - Otherwise, score each candidate by
          (num_segments, tail_waste, -kv_segment_size) and pick the
          lexicographically smallest:
            num_segments = ceil(cached_seq_len / kv_segment_size)
            tail_waste = num_segments * kv_segment_size - cached_seq_len
          This yields fewer launches first, then less wasted-tail FLOPs, then
          larger segment sizes as a final tie-break.

    num_batched_tokens is chosen independently by the scheduler's Q padding
    (get_bucket_for_count on num_batched_tokens_buckets). The two dimensions
    are orthogonal: num_segments, tail_waste, and launch overhead all depend
    only on cached_seq_len and kv_segment_size, not on the active Q size.

    Args:
        cached_seq_len: Number of prior (already-cached) KV tokens.
        kv_segment_size_buckets: Compiled KV segment sizes (ascending).

    Returns:
        The selected kv_segment_size.

    Example:
        >>> pick_kv_segment_size(0, [1024, 2048])
        1024
        >>> pick_kv_segment_size(4096, [1024, 2048])
        2048
        >>> pick_kv_segment_size(1500, [1024, 2048, 4096])
        2048
    """
    if not kv_segment_size_buckets:
        raise ValueError("kv_segment_size_buckets cannot be empty")

    if cached_seq_len <= 0:
        return kv_segment_size_buckets[0]

    def _score(kv_segment_size: int) -> tuple[int, int, int]:
        num_segments = (cached_seq_len + kv_segment_size - 1) // kv_segment_size
        tail_waste = num_segments * kv_segment_size - cached_seq_len
        return num_segments, tail_waste, -kv_segment_size

    return min(kv_segment_size_buckets, key=_score)


def get_decode_padded_batch_size(
    num_reqs: int,
    max_query_len: int,
    num_seqs_buckets: list[int],
    decode_token_threshold: int = 1,
) -> int:
    """Calculate padded batch size for decode phase to match compiled buckets.

    Applies during decode. For non-spec decode, `max_query_len == 1`. For
    spec decode, `max_query_len` can be up to `1 + num_speculative_tokens`;
    pass that value via `decode_token_threshold`. Returns `num_reqs`
    unchanged for prefill (query len exceeds the decode cap) or when no
    buckets are configured.

    Args:
        num_reqs: Actual number of requests in the batch.
        max_query_len: Maximum query length (<=decode_token_threshold
            for decode, >decode_token_threshold for prefill).
        num_seqs_buckets: Compiled decode batch size buckets.
        decode_token_threshold: Largest query length still considered
            decode (1 + num_speculative_tokens when spec decode is on,
            else 1).

    Returns:
        Padded batch size matching the next compiled bucket.

    Example:
        >>> get_decode_padded_batch_size(3, max_query_len=1, num_seqs_buckets=[1, 2, 4, 8])
        4
        >>> get_decode_padded_batch_size(3, max_query_len=256, num_seqs_buckets=[1, 2, 4, 8])
        3
        >>> get_decode_padded_batch_size(1, max_query_len=4, num_seqs_buckets=[2],
        ...     decode_token_threshold=4)
        2
    """
    if (
        max_query_len < 1
        or max_query_len > decode_token_threshold
        or not num_seqs_buckets
    ):
        return num_reqs

    return get_bucket_for_count(num_reqs, num_seqs_buckets)


# =============================================================================
# Other Utils
# =============================================================================


def get_max_num_batched_tokens(
    configured_value: int,
    max_model_len: int,
) -> int:
    """Clamp max_num_batched_tokens to not exceed max_model_len.

    Args:
        configured_value: The configured max_num_batched_tokens from scheduler config.
        max_model_len: The maximum model sequence length.

    Returns:
        min(configured_value, max_model_len).
    """
    return min(configured_value, max_model_len)

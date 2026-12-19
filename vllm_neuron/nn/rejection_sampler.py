# SPDX-License-Identifier: Apache-2.0
import torch
from torch.distributed import ProcessGroup
from torch.distributed._functional_collectives import all_gather_tensor
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_neuron.functional.argmax import argmax as distributed_argmax
from vllm_neuron.functional.cumsum import cumsum

PLACEHOLDER_TOKEN_ID = -1
# Maximum number of speculative draft tokens allowed per request in a single
# step. This value is chosen to be large enough to handle typical use cases.
MAX_SPEC_LEN = 128
_SAMPLING_EPS = 1e-5
_PROB_EPS = 1e-30
_SUPPORTED_DRAFT_METHODS = ("greedy", "probabilistic")
_SUPPORTED_REJECTION_METHODS = ("standard", "block", "synthetic")


def unconditional_to_conditional_rates(rates: list[float]) -> list[float]:
    """Per-position unconditional acceptance rates -> conditional rates c_i = p_i / p_{i-1}.

    Mirrors ``vllm.v1.spec_decode.utils.unconditional_to_conditional_rates``.

    Example:
        >>> unconditional_to_conditional_rates([1.0, 0.58, 0.0])
        [1.0, 0.58, 0.0]
    """
    prev = [1.0, *rates[:-1]]
    return [p / q if q > 0.0 else 0.0 for p, q in zip(rates, prev)]


def fit_synthetic_rates(rates: list[float], spec_len: int) -> list[float]:
    """Cut a per-position rate list to ``spec_len`` positions.

    vLLM resolves ``synthetic_acceptance_length`` into one rate per
    ``num_speculative_tokens`` at config time. The Neuron platform can lower that
    number afterwards (DSpark fits it to the verify-row limit), so the list can be
    longer than the step. Dropped positions must have rate 0: dropping a nonzero
    rate would change the acceptance length the user asked for.

    Raises:
        ValueError: the list is shorter than ``spec_len``, or a dropped rate is
            above 0.

    Example:
        >>> fit_synthetic_rates([1.0, 1.0, 1.0, 0.07, 0.0, 0.0, 0.0, 0.0], 7)
        [1.0, 1.0, 1.0, 0.07, 0.0, 0.0, 0.0]
    """
    if len(rates) < spec_len:
        raise ValueError(
            f"synthetic acceptance has {len(rates)} per-position rates but the "
            f"step drafts {spec_len} tokens"
        )
    if any(r > 0.0 for r in rates[spec_len:]):
        raise ValueError(
            f"synthetic acceptance rates {list(rates)} accept positions beyond "
            f"the {spec_len} drafts this server verifies per step, so the "
            "requested acceptance length cannot be reached; lower "
            "synthetic_acceptance_length or max-num-seqs"
        )
    return list(rates[:spec_len])


def resolve_synthetic_conditional_rates() -> list[float] | None:
    """Per-position conditional acceptance rates for the current vLLM config.

    Reads ``speculative_config`` from the ambient vLLM config, so synthetic
    rejection sampling needs no plumbing through ``NeuronConfig``. vLLM has
    already validated and populated the unconditional rates by model-init time
    (``SpeculativeConfig._resolve_synthetic_acceptance_rates``).

    Returns ``None`` when synthetic sampling is not requested (standard greedy
    rejection), and raises if it is requested without usable rates.

    Example:
        >>> # under a vLLM config with rejection_sample_method="synthetic"
        >>> resolve_synthetic_conditional_rates()
        [1.0, 0.58, 0.0]
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None:
        return None
    if getattr(spec_config, "rejection_sample_method", "standard") != "synthetic":
        return None
    rates = getattr(spec_config, "synthetic_acceptance_rates", None)
    if not rates:
        raise ValueError(
            "rejection_sample_method='synthetic' requires "
            "synthetic_acceptance_rates (or synthetic_acceptance_length, which "
            f"vLLM resolves into them); got {rates!r}."
        )
    return unconditional_to_conditional_rates(list(rates))


@torch.no_grad()
def rejection_sampler(
    spec_decode_metadata: SpecDecodeMetadata,
    target_token_ids: torch.Tensor,  # [num_target_tokens] - sampled token IDs for all positions including bonus
    synthetic_conditional_rates: list[float] | None = None,
) -> torch.Tensor:
    """
    Perform greedy rejection sampling by comparing draft and target token IDs.

    On-device rejection sampler for speculative decoding. Performs deterministic
    rejection sampling by comparing draft tokens with target tokens. Accepts tokens
    sequentially until the first mismatch.

    The sampling step is performed externally by the Sampler module.
    This function only handles the rejection logic.

    When ``synthetic_conditional_rates`` is provided, accept/reject is drawn
    synthetically instead of by draft/target agreement, pinning the acceptance
    length to a calibrated target for throughput benchmarking. The accepted-draft
    count has the distribution of upstream vLLM's
    ``rejection_sample_method="synthetic"``. Output text is then not valid.

    Args:
        spec_decode_metadata: Object containing:
            - draft_token_ids: Flattened draft tokens [num_draft_tokens]
            - num_draft_tokens: Actual number of draft tokens per request (list of ints)
            - max_spec_len: Maximum number of speculative draft tokens per request
            - cu_num_draft_tokens: Cumulative number of draft tokens [batch_size]
        target_token_ids: Sampled token IDs from all positions [num_target_tokens]
            where num_target_tokens = sum(num_draft_tokens) + batch_size
            Positions are interleaved: [drafts_0, bonus_0, drafts_1, bonus_1, ...]
        synthetic_conditional_rates: Optional per-position *conditional* rates
            ``c_i = P(accept i | accept i-1)``, at least ``max_spec_len`` of them
            (extra ones must be 0); enables synthetic mode. ``None`` (default)
            => standard greedy.

    Returns:
        ``[batch_size, max_spec_len+1]`` int32 with ``-1`` for rejected
        positions. The last accepted token per request (used by the
        async-spec-decode pipeline) is extracted by the
        ``@async_speculative_decoding`` decorator's epilogue, not here,
        to keep this kernel free of pipeline-specific concerns.

    Example:
        >>> # spec_decode_metadata contains draft_token_ids, cu_num_draft_tokens, etc.
        >>> # target_token_ids: [num_target_tokens] sampled tokens including bonus positions
        >>> result = rejection_sampler(spec_decode_metadata, target_token_ids)
        >>> # result[0] might be [5, 10, 15, 99] if all drafts accepted + bonus
        >>> # or [5, 11, -1, -1] if second position rejected
    """

    assert spec_decode_metadata.max_spec_len <= MAX_SPEC_LEN

    device = target_token_ids.device
    max_spec_len = spec_decode_metadata.max_spec_len
    draft_ids = spec_decode_metadata.draft_token_ids
    cu = spec_decode_metadata.cu_num_draft_tokens
    batch_size = cu.shape[0]

    # Extract bonus tokens from interleaved structure: [drafts_0, bonus_0, drafts_1, bonus_1, ...]
    batch_idx = torch.arange(batch_size, device=device)
    bonus_tokens = target_token_ids[cu + batch_idx]  # [batch_size]

    # Setup 2D indexing: [batch_size, max_spec_len]
    pos = torch.arange(max_spec_len, device=device).unsqueeze(0)  # [1, max_spec_len]
    num_drafts = torch.diff(
        cu, prepend=torch.zeros(1, device=device, dtype=cu.dtype)
    )  # [batch_size]
    valid = pos < num_drafts.unsqueeze(1)  # [batch_size, max_spec_len]

    # Convert flattened draft tokens to 2D
    cu_start = torch.cat(
        [torch.zeros(1, device=device, dtype=cu.dtype), cu[:-1]]
    )  # [batch_size]
    draft_idx = (cu_start.unsqueeze(1) + pos).clamp(max=draft_ids.shape[0] - 1)
    drafts_2d = torch.where(valid, draft_ids[draft_idx], PLACEHOLDER_TOKEN_ID)

    # Convert flattened target tokens to 2D
    target_idx = (cu_start.unsqueeze(1) + batch_idx.unsqueeze(1) + pos).clamp(
        max=target_token_ids.shape[0] - 1
    )
    targets_2d = torch.where(valid, target_token_ids[target_idx], PLACEHOLDER_TOKEN_ID)

    # Per-position acceptance mask. Both modes mask invalid positions to False so
    # the sequential early-termination below treats padding as a rejection.
    if synthetic_conditional_rates is not None:
        # Synthetic, as vLLM's rejection_sample_method="synthetic": position i is
        # accepted with unconditional probability p_i = c_0 * ... * c_i, the first
        # reject ends the row, all accepted adds the bonus token. vLLM draws one
        # coin per draft position and accepts iff coin < c_i, which gives
        # P(n >= i + 1) = p_i for the accepted-draft count n. Here one coin per
        # request decides the same: n >= i + 1 iff u < p_i (p is non-increasing,
        # so the accepted positions are a prefix). Same distribution of n for any
        # rates; a [batch, spec_len] draw degenerates in the full graph. Rates via
        # per-scalar torch.full + cat, not torch.tensor(list): the full-graph
        # tracer rejects a lifted list constant but traces scalar-fill factory
        # ops cleanly.
        uncond, running = [], 1.0
        for r in synthetic_conditional_rates:
            running *= r
            uncond.append(running)
        uncond = fit_synthetic_rates(uncond, max_spec_len)
        uniform_probs = torch.rand((batch_size, 1), dtype=torch.float32, device=device)
        rates_row = torch.cat(
            [torch.full((1,), r, dtype=torch.float32, device=device) for r in uncond]
        ).unsqueeze(0)  # [1, max_spec_len]
        matches = (uniform_probs < rates_row) & valid
    else:
        # Standard greedy mode: accept[pos] iff draft matches the target argmax.
        matches = (drafts_2d == targets_2d) & valid

    # Accept until the first non-accepting position: argmax on the inverted mask
    # finds it (sentinel column => all-accepting rows resolve to max_spec_len),
    # then pos-masking enforces early termination. Same for both modes; only
    # `matches` differs.
    mismatches = ~matches  # [batch_size, max_spec_len]
    mismatches_with_sentinel = torch.cat(
        [mismatches, torch.ones(cu.shape[0], 1, device=device, dtype=torch.bool)], dim=1
    )  # [batch_size, max_spec_len + 1]
    first_mismatch_pos = mismatches_with_sentinel.float().argmax(dim=1)  # [batch_size]
    pos_indices = torch.arange(max_spec_len, device=device).unsqueeze(
        0
    )  # [1, max_spec_len]
    # Emit draft on accepted positions, target at the reject boundary, -1 beyond
    # (matches upstream). Greedy: draft == target on accepts, so equivalent to
    # emitting target; synthetic: yields the pretended-accepted draft tokens.
    strictly_accepted = (pos_indices < first_mismatch_pos.unsqueeze(1)) & valid
    boundary = (pos_indices == first_mismatch_pos.unsqueeze(1)) & valid
    output = torch.where(
        strictly_accepted,
        drafts_2d,
        torch.where(boundary, targets_2d, PLACEHOLDER_TOKEN_ID),
    )

    # Add bonus token if all drafts accepted
    # Positions past a request's own draft count are not drafts (a request can hold fewer than max_spec_len drafts on
    # a row-budget step, VLLM_NEURON_DSPARK_ROWS): they must not count as rejections.
    all_accepted = (matches | ~valid).all(dim=1)
    result = torch.cat(
        [
            output,
            torch.full(
                (batch_size, 1), PLACEHOLDER_TOKEN_ID, device=device, dtype=torch.int32
            ),
        ],
        dim=1,
    )
    result[batch_idx, num_drafts.long()] = torch.where(
        all_accepted, bonus_tokens, PLACEHOLDER_TOKEN_ID
    )

    return result


def resolve_spec_sampling_mode() -> tuple[str, str, float | None]:
    """Read ``(draft_sample_method, rejection_sample_method, draft_temperature_scale)``
    from the ambient vLLM speculative config.

    Defaults to ``("greedy", "standard", None)`` when no speculative config is active.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None:
        return "greedy", "standard", None
    draft_method = getattr(spec_config, "draft_sample_method", None) or "greedy"
    rejection_method = (
        getattr(spec_config, "rejection_sample_method", None) or "standard"
    )
    draft_temp_scale = getattr(spec_config, "draft_temperature_scale", None)
    if draft_method not in _SUPPORTED_DRAFT_METHODS:
        raise ValueError(
            f"Unsupported draft_sample_method={draft_method!r}; "
            f"expected one of {_SUPPORTED_DRAFT_METHODS}."
        )
    if rejection_method not in _SUPPORTED_REJECTION_METHODS:
        raise ValueError(
            f"Unsupported rejection_sample_method={rejection_method!r}; "
            f"expected one of {_SUPPORTED_REJECTION_METHODS}."
        )
    return draft_method, rejection_method, draft_temp_scale


def _tp_degree(process_group: ProcessGroup | None) -> int:
    if process_group is None:
        return 1
    return torch.distributed.get_world_size(group=process_group)


def _rank_scalar(
    tp_rank: torch.Tensor | int | None,
    process_group: ProcessGroup | None,
    ref: torch.Tensor,
) -> torch.Tensor:
    if isinstance(tp_rank, torch.Tensor):
        return tp_rank.to(dtype=torch.int64).reshape(1)
    if isinstance(tp_rank, int):
        return ref.new_full((1,), tp_rank, dtype=torch.int64)
    if process_group is not None:
        return ref.new_full(
            (1,), torch.distributed.get_rank(group=process_group), dtype=torch.int64
        )
    return ref.new_zeros((1,), dtype=torch.int64)


def _to_1d(
    val: int | float | torch.Tensor,
    size: int,
    ref: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(dtype=dtype)
        if t.numel() == 1:
            return t.reshape(1).expand(size).contiguous()
        return t.reshape(size)
    return ref.new_full((size,), val, dtype=dtype)


def _apply_logit_mask(
    logits: torch.Tensor,
    logit_mask: torch.Tensor | None,
    process_group: ProcessGroup | None,
    tp_rank: torch.Tensor | int | None,
) -> torch.Tensor:
    if logit_mask is None:
        return logits
    if process_group is not None and logit_mask.shape[-1] != logits.shape[-1]:
        shard_size = logits.shape[-1]
        if logit_mask.shape[-1] % shard_size != 0:
            raise ValueError(
                f"Full logit_mask width {logit_mask.shape[-1]} must be divisible by "
                f"local shard width {shard_size}."
            )
        rank_t = _rank_scalar(tp_rank, process_group, logit_mask)
        shard_indices = (
            torch.arange(shard_size, device=logit_mask.device, dtype=torch.int64)
            + rank_t * shard_size
        )
        logit_mask = torch.index_select(logit_mask, dim=-1, index=shard_indices)
    return logits.masked_fill(~logit_mask, float("-inf"))


def _distributed_argmax_ids(
    logits: torch.Tensor,
    process_group: ProcessGroup | None = None,
) -> torch.Tensor:
    if process_group is not None and _tp_degree(process_group) > 1:
        return distributed_argmax(
            tensor=logits,
            dim=-1,
            gather_dim=-1,
            keepdim=False,
            process_group=process_group,
        ).to(torch.int32)
    return torch.argmax(logits, dim=-1).to(torch.int32)


def vocab_sharded_softmax(
    logits: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
    process_group: ProcessGroup | None = None,
    top_k: int | torch.Tensor | None = None,
    top_p: float | torch.Tensor | None = None,
    tp_rank: torch.Tensor | int | None = None,
    max_top_k: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact normalized ``(probs_local [N, V_local], shard_probs [N, TP])``
    across vocab-sharded TP ranks without gathering full-vocab logits and without
    truncating ``top_p`` or ``top_k`` to ``max_top_k``.
    """
    del max_top_k
    num_rows, local_vocab = logits.shape
    tp_deg = _tp_degree(process_group)
    temp = _to_1d(temperature, num_rows, logits, torch.float32)
    is_greedy = temp < _SAMPLING_EPS
    temp_safe = torch.where(is_greedy, torch.ones_like(temp), temp)
    scaled = logits.to(torch.float32) / temp_safe.unsqueeze(-1)

    if tp_deg == 1:
        if top_k is not None:
            tk = _to_1d(top_k, num_rows, scaled, torch.int32).unsqueeze(1)
            sorted_vals, sorted_idx = torch.sort(
                scaled, dim=-1, descending=True, stable=True
            )
            col_idx = torch.arange(
                local_vocab, device=logits.device, dtype=torch.int32
            ).unsqueeze(0)
            keep_k = (tk <= 0) | (col_idx < tk)
            keep_k[:, 0] = True
            masked_vals = torch.where(
                keep_k, sorted_vals, torch.full_like(sorted_vals, float("-inf"))
            )
            scaled = torch.empty_like(scaled).scatter(1, sorted_idx, masked_vals)

        local_max = torch.max(scaled, dim=-1, keepdim=True)[0]
        safe_local_max = torch.where(
            local_max > -1e30, local_max, torch.zeros_like(local_max)
        )
        exp_local = torch.where(
            scaled > -1e30,
            torch.exp(scaled - safe_local_max),
            torch.zeros_like(scaled),
        )
        raw_probs = exp_local / exp_local.sum(dim=-1, keepdim=True).clamp_min(_PROB_EPS)
        if top_p is None:
            return raw_probs, raw_probs.sum(dim=-1, keepdim=True)
        tp = _to_1d(top_p, num_rows, raw_probs, torch.float32).unsqueeze(1)
        sorted_probs, sorted_idx = torch.sort(
            raw_probs, dim=-1, descending=True, stable=True
        )
        cdf = cumsum(sorted_probs, dim=-1)
        prefix = cdf - sorted_probs
        keep_p = (tp >= 1.0) | (prefix < tp)
        keep_p[:, 0] = True
        kept = torch.where(keep_p, sorted_probs, torch.zeros_like(sorted_probs))
        kept = kept / kept.sum(dim=-1, keepdim=True).clamp_min(_PROB_EPS)
        probs = torch.zeros_like(raw_probs).scatter(1, sorted_idx, kept)
        return probs, probs.sum(dim=-1, keepdim=True)

    if top_k is None and top_p is None:
        # Unconstrained fast path (e.g. probabilistic drafting): single [N, 2] collective.
        local_max = torch.max(scaled, dim=-1, keepdim=True)[0]
        safe_local_max = torch.where(
            local_max > -1e30, local_max, torch.zeros_like(local_max)
        )
        exp_local = torch.where(
            scaled > -1e30,
            torch.exp(scaled - safe_local_max),
            torch.zeros_like(scaled),
        )
        local_sumexp = exp_local.sum(dim=-1, keepdim=True)
        local_stats = torch.cat([local_max, local_sumexp], dim=1)
        gathered_stats = all_gather_tensor(local_stats, 1, group=process_group).view(
            num_rows, tp_deg, 2
        )
        maxes = gathered_stats[:, :, 0]
        sumexps = gathered_stats[:, :, 1]
        global_max = torch.max(maxes, dim=1, keepdim=True)[0]
        safe_global_max = torch.where(
            global_max > -1e30, global_max, torch.zeros_like(global_max)
        )
        safe_maxes = torch.where(maxes > -1e30, maxes, torch.zeros_like(maxes))
        shard_unnorm = sumexps * torch.exp(safe_maxes - safe_global_max)
        global_z = shard_unnorm.sum(dim=1, keepdim=True).clamp_min(_PROB_EPS)
        raw_probs_local = (
            torch.where(
                scaled > -1e30,
                torch.exp(scaled - safe_global_max),
                torch.zeros_like(scaled),
            )
            / global_z
        )
        return raw_probs_local, shard_unnorm / global_z

    # Exact distributed top-k + top-p via 8-round 16-way bracket refinement + rank-prefix
    # tie breaking across vocab shards (handles any nucleus size 1..V without gathering V).
    rank_t = _rank_scalar(tp_rank, process_group, logits)
    rank_ids = torch.arange(tp_deg, device=logits.device, dtype=torch.int64).unsqueeze(0)
    before_my_rank = (rank_ids < rank_t).to(torch.float32)

    valid_tok = scaled > -1e30
    local_max = torch.max(scaled, dim=-1, keepdim=True)[0]
    local_min_valid = torch.where(
        valid_tok, scaled, torch.full_like(scaled, 1e30)
    ).min(dim=-1, keepdim=True)[0]
    local_valid_cnt = valid_tok.to(torch.float32).sum(dim=-1, keepdim=True)
    init_g = all_gather_tensor(
        torch.cat([local_max, local_min_valid, local_valid_cnt], dim=1),
        1,
        group=process_group,
    ).view(num_rows, tp_deg, 3)
    global_max = torch.max(init_g[:, :, 0], dim=1, keepdim=True)[0]
    safe_global_max = torch.where(
        global_max > -1e30, global_max, torch.zeros_like(global_max)
    )
    global_min = torch.min(init_g[:, :, 1], dim=1, keepdim=True)[0]
    total_valid = init_g[:, :, 2].sum(dim=1, keepdim=True)
    shifted = torch.where(
        valid_tok,
        scaled - safe_global_max,
        torch.full_like(scaled, float("-inf")),
    )
    min_shifted = torch.where(
        global_min < 1e29,
        global_min - safe_global_max,
        torch.zeros_like(safe_global_max),
    )
    steps = (
        torch.arange(1, 16, device=logits.device, dtype=torch.float32).unsqueeze(0)
        / 16.0
    )

    if top_k is not None:
        tk = _to_1d(top_k, num_rows, scaled, torch.int32).unsqueeze(1)
        tk_f = tk.to(torch.float32)
        active_k = (tk > 0) & (tk_f < total_valid)
        eff_k = torch.where(active_k, tk_f, torch.ones_like(tk_f))
        lo = min_shifted - 1e-4
        hi = torch.full_like(min_shifted, 1e-4)
        for _ in range(8):
            grid = lo + (hi - lo) * steps
            l_cnt = (
                valid_tok.unsqueeze(-1) & (shifted.unsqueeze(-1) >= grid.unsqueeze(1))
            ).to(torch.float32).sum(dim=1)
            g_cnt = (
                all_gather_tensor(l_cnt, 1, group=process_group)
                .view(num_rows, tp_deg, 15)
                .sum(dim=1)
            )
            n_true = (g_cnt >= eff_k).to(torch.int64).sum(dim=1, keepdim=True)
            bounds = torch.cat([lo, grid, hi], dim=1)
            lo = bounds.gather(1, n_true)
            hi = bounds.gather(1, n_true + 1)
        strict_k = valid_tok & (shifted >= hi)
        tie_k = valid_tok & (shifted >= lo) & ~strict_k
        kt_stats = torch.cat(
            [
                strict_k.to(torch.float32).sum(dim=1, keepdim=True),
                tie_k.to(torch.float32).sum(dim=1, keepdim=True),
            ],
            dim=1,
        )
        kt_g = all_gather_tensor(kt_stats, 1, group=process_group).view(
            num_rows, tp_deg, 2
        )
        g_strict_cnt = kt_g[:, :, 0].sum(dim=1, keepdim=True)
        need_ties = (eff_k - g_strict_cnt).clamp_min(0.0)
        rank_tie_off = (kt_g[:, :, 1] * before_my_rank).sum(dim=1, keepdim=True)
        local_tie_ord = cumsum(tie_k.to(torch.float32), dim=-1) - 1.0
        keep_tie_k = tie_k & ((rank_tie_off + local_tie_ord) < (need_ties - 0.5))
        valid_tok = torch.where(active_k, strict_k | keep_tie_k, valid_tok)
        shifted = torch.where(
            valid_tok, shifted, torch.full_like(shifted, float("-inf"))
        )

    exp_local = torch.where(valid_tok, torch.exp(shifted), torch.zeros_like(shifted))
    l_sum = exp_local.sum(dim=-1, keepdim=True)
    g_sums = all_gather_tensor(l_sum, 1, group=process_group)
    g_z = g_sums.sum(dim=1, keepdim=True).clamp_min(_PROB_EPS)
    raw_probs_local = exp_local / g_z
    raw_shard_probs = g_sums / g_z

    if top_p is None:
        return raw_probs_local, raw_shard_probs

    tp = _to_1d(top_p, num_rows, raw_probs_local, torch.float32).unsqueeze(1)
    active_p = tp < 1.0
    g_prob_sum = raw_shard_probs.sum(dim=1, keepdim=True)
    eff_p = torch.where(
        active_p,
        torch.minimum(tp * g_prob_sum, (g_prob_sum - 1e-7).clamp_min(0.0)),
        g_prob_sum,
    )
    lo = torch.full((num_rows, 1), -88.0, dtype=torch.float32, device=logits.device)
    hi = torch.full((num_rows, 1), 1e-4, dtype=torch.float32, device=logits.device)
    for _ in range(8):
        grid = lo + (hi - lo) * steps
        l_mass = (
            raw_probs_local.unsqueeze(-1)
            * (
                valid_tok.unsqueeze(-1) & (shifted.unsqueeze(-1) >= grid.unsqueeze(1))
            ).to(torch.float32)
        ).sum(dim=1)
        g_mass = (
            all_gather_tensor(l_mass, 1, group=process_group)
            .view(num_rows, tp_deg, 15)
            .sum(dim=1)
        )
        n_true = (g_mass >= eff_p).to(torch.int64).sum(dim=1, keepdim=True)
        bounds = torch.cat([lo, grid, hi], dim=1)
        lo = bounds.gather(1, n_true)
        hi = bounds.gather(1, n_true + 1)

    strict_p = valid_tok & (shifted >= hi)
    tie_p = valid_tok & (shifted >= lo) & ~strict_p
    strict_probs = torch.where(
        strict_p, raw_probs_local, torch.zeros_like(raw_probs_local)
    )
    tie_probs = torch.where(tie_p, raw_probs_local, torch.zeros_like(raw_probs_local))
    pt_stats = torch.cat(
        [
            strict_probs.sum(dim=1, keepdim=True),
            strict_p.to(torch.float32).sum(dim=1, keepdim=True),
            tie_probs.sum(dim=1, keepdim=True),
            tie_p.to(torch.float32).sum(dim=1, keepdim=True),
        ],
        dim=1,
    )
    pt_g = all_gather_tensor(pt_stats, 1, group=process_group).view(
        num_rows, tp_deg, 4
    )
    g_strict_mass = pt_g[:, :, 0].sum(dim=1, keepdim=True)
    g_strict_cnt = pt_g[:, :, 1].sum(dim=1, keepdim=True)
    rank_tie_mass_off = (pt_g[:, :, 2] * before_my_rank).sum(dim=1, keepdim=True)
    rank_tie_cnt_off = (pt_g[:, :, 3] * before_my_rank).sum(dim=1, keepdim=True)
    local_tie_cdf = cumsum(tie_probs, dim=-1)
    local_tie_prefix = local_tie_cdf - tie_probs
    local_tie_ord = cumsum(tie_p.to(torch.float32), dim=-1) - 1.0
    is_first_tok = (g_strict_cnt < 0.5) & ((rank_tie_cnt_off + local_tie_ord) < 0.5)
    keep_tie_p = tie_p & (
        ((g_strict_mass + rank_tie_mass_off + local_tie_prefix) < eff_p)
        | is_first_tok
    )
    keep_p = torch.where(active_p, strict_p | keep_tie_p, valid_tok)
    filtered_local = torch.where(
        keep_p, raw_probs_local, torch.zeros_like(raw_probs_local)
    )
    f_sums = all_gather_tensor(
        filtered_local.sum(dim=-1, keepdim=True), 1, group=process_group
    )
    f_total = f_sums.sum(dim=1, keepdim=True).clamp_min(_PROB_EPS)
    return filtered_local / f_total, f_sums / f_total


def sample_vocab_sharded_probs(
    probs_local: torch.Tensor,
    shard_probs: torch.Tensor | None = None,
    process_group: ProcessGroup | None = None,
    draw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-level inverse-CDF multinomial sample from vocab-sharded probabilities.

    Draws one synchronized scalar uniform ``u`` per row across TP ranks (avoiding
    correlated per-shard Gumbel noise when all TP ranks share the vLLM RNG seed),
    selects the winning shard from ``shard_probs``, and selects the local column
    inside that shard using the rescaled residual ``(u - prev_mass) / win_mass``.
    """
    num_rows, local_vocab = probs_local.shape
    tp_deg = _tp_degree(process_group)
    if draw is None:
        u = torch.rand(num_rows, dtype=torch.float32, device=probs_local.device)
    else:
        u = draw.to(dtype=torch.float32).reshape(num_rows)
    u = u.clamp(min=0.0, max=1.0 - 1e-7)

    if tp_deg == 1:
        total = probs_local.sum(dim=-1, keepdim=True).clamp_min(_PROB_EPS)
        cdf = cumsum(probs_local / total, dim=-1)
        cdf = cdf / cdf[:, -1:].clamp_min(_PROB_EPS)
        cdf[:, -1:] = 1.0
        return (
            (u.unsqueeze(-1) >= cdf)
            .sum(dim=-1)
            .clamp(min=0, max=local_vocab - 1)
            .to(torch.int32)
        )

    if shard_probs is None:
        local_m = probs_local.sum(dim=-1, keepdim=True)
        all_m = all_gather_tensor(local_m, 1, group=process_group)
        shard_probs = all_m / all_m.sum(dim=1, keepdim=True).clamp_min(_PROB_EPS)

    shard_cdf = cumsum(shard_probs, dim=-1)
    shard_cdf = shard_cdf / shard_cdf[:, -1:].clamp_min(_PROB_EPS)
    shard_cdf[:, -1:] = 1.0
    win_rank = (
        (u.unsqueeze(-1) >= shard_cdf)
        .sum(dim=-1)
        .clamp(min=0, max=tp_deg - 1)
        .to(torch.int64)
    )
    prev_cdf = torch.cat([shard_cdf.new_zeros((num_rows, 1)), shard_cdf[:, :-1]], dim=1)
    prev_mass = torch.gather(prev_cdf, 1, win_rank.unsqueeze(1)).squeeze(1)
    win_mass = (
        torch.gather(shard_probs, 1, win_rank.unsqueeze(1))
        .squeeze(1)
        .clamp_min(_PROB_EPS)
    )
    inner_u = ((u - prev_mass) / win_mass).clamp(min=0.0, max=1.0 - 1e-7)

    local_total = probs_local.sum(dim=-1, keepdim=True).clamp_min(_PROB_EPS)
    local_cdf = cumsum(probs_local / local_total, dim=-1)
    local_cdf = local_cdf / local_cdf[:, -1:].clamp_min(_PROB_EPS)
    local_cdf[:, -1:] = 1.0
    local_idx = (
        (inner_u.unsqueeze(-1) >= local_cdf)
        .sum(dim=-1)
        .clamp(min=0, max=local_vocab - 1)
        .to(torch.int32)
    )
    all_local_idx = all_gather_tensor(
        local_idx.unsqueeze(1), 1, group=process_group
    )
    chosen_local = torch.gather(all_local_idx, 1, win_rank.unsqueeze(1)).squeeze(1)
    return (win_rank.to(torch.int32) * local_vocab + chosen_local).to(torch.int32)


def _one_hot_vocab_shard(
    token_ids: torch.Tensor,
    local_vocab: int,
    process_group: ProcessGroup | None,
    tp_rank: torch.Tensor | int | None,
) -> torch.Tensor:
    """Build ``[..., V_local]`` float32 one-hot vectors on the owning shard of ``token_ids``."""
    orig_shape = token_ids.shape
    flat_ids = token_ids.reshape(-1)
    safe_ids = flat_ids.clamp(min=0).to(torch.int64)
    rank_t = _rank_scalar(tp_rank, process_group, flat_ids)
    in_shard = (flat_ids >= 0) & ((safe_ids // local_vocab) == rank_t)
    local_col = (safe_ids % local_vocab).clamp(min=0, max=local_vocab - 1)
    out = torch.zeros(
        (flat_ids.shape[0], local_vocab), dtype=torch.float32, device=token_ids.device
    )
    src = torch.where(
        in_shard,
        torch.ones_like(flat_ids, dtype=torch.float32),
        torch.zeros_like(flat_ids, dtype=torch.float32),
    ).unsqueeze(1)
    out.scatter_(1, local_col.unsqueeze(1), src)
    return out.view(*orig_shape, local_vocab)


def draft_sample_step(
    logits: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
    process_group: ProcessGroup | None = None,
    tp_rank: torch.Tensor | int | None = None,
    draw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one draft step ``(sampled_ids [B], q_local [B, V_local])`` from vocab-sharded logits."""
    num_rows, local_vocab = logits.shape
    temp = _to_1d(temperature, num_rows, logits, torch.float32)
    is_greedy = temp < _SAMPLING_EPS
    q_soft, shard_probs = vocab_sharded_softmax(
        logits, temperature=temp, process_group=process_group
    )
    random_tok = sample_vocab_sharded_probs(
        q_soft, shard_probs=shard_probs, process_group=process_group, draw=draw
    )
    greedy_tok = _distributed_argmax_ids(logits, process_group=process_group)
    sampled_tok = torch.where(is_greedy, greedy_tok, random_tok)
    one_hot = _one_hot_vocab_shard(
        greedy_tok, local_vocab, process_group=process_group, tp_rank=tp_rank
    )
    q_local = torch.where(is_greedy.unsqueeze(1), one_hot, q_soft)
    return sampled_tok, q_local


def _gather_token_probs(
    p_local: torch.Tensor,
    q_local: torch.Tensor,
    token_ids: torch.Tensor,
    process_group: ProcessGroup | None = None,
    tp_rank: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Look up ``(p(token_ids), q(token_ids))`` across vocab-sharded TP ranks."""
    orig_shape = token_ids.shape
    local_vocab = p_local.shape[-1]
    flat_p = p_local.reshape(-1, local_vocab)
    flat_q = q_local.reshape(-1, local_vocab)
    flat_ids = token_ids.reshape(-1)
    safe_ids = flat_ids.clamp(min=0).to(torch.int64)
    rank_t = _rank_scalar(tp_rank, process_group, flat_ids)
    in_shard = (flat_ids >= 0) & ((safe_ids // local_vocab) == rank_t)
    local_col = (safe_ids % local_vocab).clamp(min=0, max=local_vocab - 1).unsqueeze(1)
    zeros = torch.zeros_like(flat_ids, dtype=torch.float32)
    my_p = torch.where(in_shard, flat_p.gather(1, local_col).squeeze(1), zeros)
    my_q = torch.where(in_shard, flat_q.gather(1, local_col).squeeze(1), zeros)
    tp_deg = _tp_degree(process_group)
    if tp_deg == 1:
        return my_p.view(orig_shape), my_q.view(orig_shape)
    packed = torch.stack([my_p, my_q], dim=1)
    gathered = all_gather_tensor(packed, 1, group=process_group).view(
        flat_ids.shape[0], tp_deg, 2
    )
    summed = gathered.sum(dim=1)
    return summed[:, 0].view(orig_shape), summed[:, 1].view(orig_shape)


def _sample_residual_vocab_sharded(
    unnorm_local: torch.Tensor,
    fallback_probs_local: torch.Tensor,
    process_group: ProcessGroup | None = None,
    draw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize residual ``unnorm_local [B, V_local]`` across TP ranks (falling back to
    ``fallback_probs_local`` when residual mass is zero) and sample one token per row."""
    num_rows = unnorm_local.shape[0]
    tp_deg = _tp_degree(process_group)
    local_mass = unnorm_local.sum(dim=-1, keepdim=True)
    if tp_deg == 1:
        has_mass = local_mass > _PROB_EPS
        norm_local = torch.where(
            has_mass,
            unnorm_local / local_mass.clamp_min(_PROB_EPS),
            fallback_probs_local,
        )
        return sample_vocab_sharded_probs(norm_local, draw=draw)

    fb_mass = fallback_probs_local.sum(dim=-1, keepdim=True)
    packed_m = torch.cat([local_mass, fb_mass], dim=1)
    gathered_m = all_gather_tensor(packed_m, 1, group=process_group).view(
        num_rows, tp_deg, 2
    )
    res_shards = gathered_m[:, :, 0]
    fb_shards = gathered_m[:, :, 1]
    res_total = res_shards.sum(dim=1, keepdim=True)
    fb_total = fb_shards.sum(dim=1, keepdim=True).clamp_min(_PROB_EPS)
    has_mass = res_total > _PROB_EPS
    probs_local = torch.where(
        has_mass,
        unnorm_local / res_total.clamp_min(_PROB_EPS),
        fallback_probs_local / fb_total,
    )
    shard_probs = torch.where(
        has_mass,
        res_shards / res_total.clamp_min(_PROB_EPS),
        fb_shards / fb_total,
    )
    return sample_vocab_sharded_probs(
        probs_local,
        shard_probs=shard_probs,
        process_group=process_group,
        draw=draw,
    )


@torch.no_grad()
def probabilistic_rejection_sampler(
    spec_decode_metadata: SpecDecodeMetadata,
    logits: torch.Tensor,
    sampling_params: torch.Tensor | None = None,
    draft_probs: torch.Tensor | None = None,
    rejection_method: str = "standard",
    process_group: ProcessGroup | None = None,
    tp_rank: torch.Tensor | int | None = None,
    logit_mask: torch.Tensor | None = None,
    max_top_k: int = 256,
    accept_coins: torch.Tensor | None = None,
    resample_coins: torch.Tensor | None = None,
    bonus_coins: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lossless vocab-sharded speculative rejection sampler supporting both
    ``"standard"`` (Leviathan et al., 2023) and ``"block"`` (Sun et al., 2024)
    verification on ``[N_total, V_local]`` target logits.

    Args:
        spec_decode_metadata: SpecDecodeMetadata with ``draft_token_ids``,
            ``cu_num_draft_tokens``, ``max_spec_len``, and optional
            ``target_logits_indices`` / ``bonus_logits_indices``.
        logits: ``[N_total, V_local]`` target model logits at ``sampling_positions``.
        sampling_params: Optional ``[N_total, 3]`` tensor ``[top_k, top_p, temperature]``.
            Defaults to ``[0, 1.0, 1.0]`` when ``None``.
        draft_probs: Optional ``[batch_size, max_spec_len, V_local]`` draft probabilities
            from probabilistic drafting. ``None`` treats drafts as one-hot (greedy drafts).
        rejection_method: ``"standard"`` or ``"block"``.
        process_group: Optional TP process group when ``logits`` and ``draft_probs`` are
            sharded along ``dim=-1`` (vocabulary).
        tp_rank: Optional scalar tensor or int rank in ``process_group``.
        logit_mask: Optional structured-output boolean mask.
        max_top_k: Candidate buffer width for distributed top-k/top-p filtering.

    Returns:
        ``[batch_size, max_spec_len + 1]`` int32 tensor with ``-1`` for rejected columns.
    """
    if rejection_method not in ("standard", "block"):
        raise ValueError(
            f"probabilistic_rejection_sampler expects rejection_method in "
            f"('standard', 'block'), got {rejection_method!r}."
        )
    assert spec_decode_metadata.max_spec_len <= MAX_SPEC_LEN

    device = logits.device
    max_spec_len = spec_decode_metadata.max_spec_len
    draft_ids = spec_decode_metadata.draft_token_ids
    cu = spec_decode_metadata.cu_num_draft_tokens
    batch_size = cu.shape[0]
    local_vocab = logits.shape[-1]

    logits = _apply_logit_mask(logits, logit_mask, process_group, tp_rank)

    batch_idx = torch.arange(batch_size, device=device)
    pos = torch.arange(max_spec_len, device=device).unsqueeze(0)
    num_drafts = torch.diff(
        cu, prepend=torch.zeros(1, device=device, dtype=cu.dtype)
    )
    valid = pos < num_drafts.unsqueeze(1)

    cu_start = torch.cat(
        [torch.zeros(1, device=device, dtype=cu.dtype), cu[:-1]]
    )
    max_draft_idx = max(draft_ids.shape[0] - 1, 0)
    draft_flat_idx = (cu_start.unsqueeze(1) + pos).clamp(min=0, max=max_draft_idx)
    if draft_ids.numel() > 0:
        drafts_2d = torch.where(
            valid,
            draft_ids[draft_flat_idx].to(torch.int32),
            torch.full_like(draft_flat_idx, PLACEHOLDER_TOKEN_ID, dtype=torch.int32),
        )
    else:
        drafts_2d = torch.full(
            (batch_size, max_spec_len),
            PLACEHOLDER_TOKEN_ID,
            dtype=torch.int32,
            device=device,
        )

    bonus_indices = getattr(spec_decode_metadata, "bonus_logits_indices", None)
    if bonus_indices is None:
        bonus_indices = cu + batch_idx
    bonus_indices = bonus_indices.to(device=device, dtype=torch.long).clamp(
        min=0, max=logits.shape[0] - 1
    )

    target_indices_flat = getattr(spec_decode_metadata, "target_logits_indices", None)
    if target_indices_flat is not None and target_indices_flat.numel() > 0:
        t_flat = target_indices_flat.to(device=device, dtype=torch.long)
        t_idx = draft_flat_idx.clamp(min=0, max=t_flat.shape[0] - 1)
        target_pos_2d = t_flat[t_idx]
    else:
        target_pos_2d = cu_start.unsqueeze(1) + batch_idx.unsqueeze(1) + pos
    target_pos_2d = target_pos_2d.to(dtype=torch.long).clamp(
        min=0, max=logits.shape[0] - 1
    )

    all_pos = torch.cat([target_pos_2d.reshape(-1), bonus_indices], dim=0)
    sel_logits = logits.index_select(0, all_pos)
    num_verify = batch_size * max_spec_len

    if sampling_params is None:
        top_k_arg: torch.Tensor | None = None
        top_p_arg: torch.Tensor | None = None
        temp_arg: float | torch.Tensor = 1.0
        is_greedy_req = torch.zeros(batch_size, dtype=torch.bool, device=device)
    else:
        sel_params = sampling_params.index_select(0, all_pos)
        top_k_arg = sel_params[:, 0].to(torch.int32)
        top_p_arg = sel_params[:, 1]
        temp_arg = sel_params[:, 2]
        is_greedy_req = sel_params[num_verify:, 2] < _SAMPLING_EPS

    sel_p_local, sel_shard_probs = vocab_sharded_softmax(
        sel_logits,
        temperature=temp_arg,
        process_group=process_group,
        top_k=top_k_arg,
        top_p=top_p_arg,
        tp_rank=tp_rank,
        max_top_k=max_top_k,
    )
    p_target_local = sel_p_local[:num_verify].view(
        batch_size, max_spec_len, local_vocab
    )
    p_bonus_local = sel_p_local[num_verify:]
    bonus_shard_probs = sel_shard_probs[num_verify:]

    sel_argmax = _distributed_argmax_ids(sel_logits, process_group=process_group)
    target_argmax_2d = sel_argmax[:num_verify].view(batch_size, max_spec_len)
    bonus_greedy = sel_argmax[num_verify:]
    bonus_random = sample_vocab_sharded_probs(
        p_bonus_local,
        shard_probs=bonus_shard_probs,
        process_group=process_group,
        draw=bonus_coins,
    )
    bonus_tokens = torch.where(is_greedy_req, bonus_greedy, bonus_random)

    if draft_probs is not None:
        q_local_3d = draft_probs[:, :max_spec_len, :].to(torch.float32)
    else:
        q_local_3d = _one_hot_vocab_shard(
            drafts_2d, local_vocab, process_group=process_group, tp_rank=tp_rank
        )

    p_draft, q_draft = _gather_token_probs(
        p_target_local,
        q_local_3d,
        drafts_2d,
        process_group=process_group,
        tp_rank=tp_rank,
    )

    if accept_coins is None:
        u = torch.rand(
            (batch_size, max_spec_len), dtype=torch.float32, device=device
        ).clamp_min(1e-12)
    else:
        u = accept_coins.to(dtype=torch.float32).view(batch_size, max_spec_len)

    if rejection_method == "standard":
        step_ok = (
            valid
            & (drafts_2d >= 0)
            & (q_draft > 0.0)
            & (p_draft > 0.0)
            & ((p_draft / q_draft.clamp_min(_PROB_EPS)) >= u)
        )
        still = torch.ones(batch_size, dtype=torch.bool, device=device)
        acc_len_prob = torch.zeros(batch_size, dtype=torch.int32, device=device)
        for i in range(max_spec_len):
            still = still & step_ok[:, i]
            acc_len_prob = acc_len_prob + still.to(torch.int32)

        tau = acc_len_prob.clamp(min=0, max=max(max_spec_len - 1, 0)).long()
        tau_idx = tau.view(batch_size, 1, 1).expand(batch_size, 1, local_vocab)
        p_tau_local = p_target_local.gather(1, tau_idx).squeeze(1)
        q_tau_local = q_local_3d.gather(1, tau_idx).squeeze(1)
        res_unnorm = torch.clamp(p_tau_local - q_tau_local, min=0.0)
    else:
        # Block verification (Sun et al., 2024; matches vLLM 0.32 rejection_sampler_utils).
        step_valid = valid & (drafts_2d >= 0)
        pos_ratio = step_valid & (p_draft > 0.0) & (q_draft > 0.0)
        log_ratio = torch.where(
            pos_ratio,
            torch.log(p_draft.clamp_min(_PROB_EPS))
            - torch.log(q_draft.clamp_min(_PROB_EPS)),
            torch.full_like(p_draft, -1e30),
        )
        running_log_p = torch.zeros(batch_size, dtype=torch.float32, device=device)
        cum_p_cols = []
        for i in range(max_spec_len):
            running_log_p = torch.clamp(running_log_p + log_ratio[:, i], max=0.0)
            cum_p_cols.append(torch.exp(running_log_p))
        cum_p = torch.stack(cum_p_cols, dim=1)  # [batch_size, max_spec_len]

        if max_spec_len > 1:
            local_res_next = torch.clamp(
                cum_p[:, :-1].unsqueeze(-1) * p_target_local[:, 1:, :]
                - q_local_3d[:, 1:, :],
                min=0.0,
            ).sum(dim=-1)
            tp_deg = _tp_degree(process_group)
            if tp_deg > 1:
                global_res_next = (
                    all_gather_tensor(local_res_next, 1, group=process_group)
                    .view(batch_size, tp_deg, max_spec_len - 1)
                    .sum(dim=1)
                )
            else:
                global_res_next = local_res_next
        else:
            global_res_next = cum_p.new_zeros((batch_size, 0))

        still_valid = torch.ones(batch_size, dtype=torch.bool, device=device)
        acc_len_prob = torch.zeros(batch_size, dtype=torch.int32, device=device)
        for i in range(max_spec_len):
            still_valid = still_valid & step_valid[:, i]
            if i + 1 < max_spec_len:
                has_next = (i + 1 < num_drafts) & (drafts_2d[:, i + 1] >= 0)
                res_m = global_res_next[:, i]
                denom = res_m + 1.0 - cum_p[:, i]
                h_next = torch.where(
                    denom > 0.0,
                    res_m / denom.clamp_min(_PROB_EPS),
                    torch.ones_like(denom),
                )
                h_i = torch.where(has_next, h_next, cum_p[:, i])
            else:
                h_i = cum_p[:, i]
            acc_len_prob = torch.where(
                still_valid & (u[:, i] <= h_i),
                torch.full_like(acc_len_prob, i + 1),
                acc_len_prob,
            )

        tau = acc_len_prob.clamp(min=0, max=max(max_spec_len - 1, 0)).long()
        tau_idx = tau.view(batch_size, 1, 1).expand(batch_size, 1, local_vocab)
        p_tau_local = p_target_local.gather(1, tau_idx).squeeze(1)
        q_tau_local = q_local_3d.gather(1, tau_idx).squeeze(1)
        p_prev_table = torch.cat(
            [
                torch.ones((batch_size, 1), dtype=torch.float32, device=device),
                cum_p[:, :-1],
            ],
            dim=1,
        )
        p_tau_prev = p_prev_table.gather(1, tau.unsqueeze(1))
        res_unnorm = torch.clamp(p_tau_prev * p_tau_local - q_tau_local, min=0.0)

    recovered_random = _sample_residual_vocab_sharded(
        res_unnorm,
        fallback_probs_local=p_tau_local,
        process_group=process_group,
        draw=resample_coins,
    )

    greedy_matches = (drafts_2d == target_argmax_2d) & valid
    still_g = torch.ones(batch_size, dtype=torch.bool, device=device)
    acc_len_greedy = torch.zeros(batch_size, dtype=torch.int32, device=device)
    for i in range(max_spec_len):
        still_g = still_g & greedy_matches[:, i]
        acc_len_greedy = acc_len_greedy + still_g.to(torch.int32)
    tau_g = acc_len_greedy.clamp(min=0, max=max(max_spec_len - 1, 0)).long()
    recovered_greedy = target_argmax_2d.gather(1, tau_g.unsqueeze(1)).squeeze(1)

    acc_len = torch.where(is_greedy_req, acc_len_greedy, acc_len_prob)
    recovered_tok = torch.where(is_greedy_req, recovered_greedy, recovered_random)
    boundary_tok = torch.where(
        acc_len >= num_drafts.to(torch.int32), bonus_tokens, recovered_tok
    )

    cols = torch.arange(max_spec_len + 1, dtype=torch.int32, device=device).unsqueeze(0)
    drafts_padded = torch.cat(
        [
            drafts_2d,
            torch.full(
                (batch_size, 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device
            ),
        ],
        dim=1,
    )
    accepted_mask = cols < acc_len.unsqueeze(1)
    boundary_mask = cols == acc_len.unsqueeze(1)
    return torch.where(
        accepted_mask,
        drafts_padded,
        torch.where(
            boundary_mask,
            boundary_tok.unsqueeze(1),
            torch.full_like(drafts_padded, PLACEHOLDER_TOKEN_ID),
        ),
    )

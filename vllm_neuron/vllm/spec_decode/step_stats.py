# SPDX-License-Identifier: Apache-2.0
"""Per-step speculation diagnostics: how many decode rows were not speculated, and
the histogram of accept lengths.

Off by default (``VLLM_NEURON_SPEC_STATS_EVERY=0``). When set to N > 0 the runner
records every spec-decode step and logs a one-line summary every N steps. Reading
the accept lengths needs the rejection sampler's output on the host, so a run with
this on adds one device-to-host copy per step: use it for diagnosis, not for a
timed hour.

Terms:
    decode row: a request that has finished its prompt and is scheduled this step.
    speculated row: a decode row that was scheduled with at least one draft token.
    accept length: drafts accepted for a speculated row, 0..K (the bonus token is
        not counted), so a row emits ``accept length + 1`` tokens.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

logger = logging.getLogger(__name__)


class SpecStepStats:
    """Counters for one run of the speculative decoder."""

    def __init__(self, num_speculative_tokens: int) -> None:
        self.k = num_speculative_tokens
        self.steps = 0
        self.decode_rows = 0
        self.unspeculated_rows = 0
        self.accept_hist = [0] * (num_speculative_tokens + 1)

    def record_step(
        self,
        draft_lens: Sequence[int],
        emitted: Sequence[Sequence[int]] | None = None,
    ) -> None:
        """Record one step.

        Args:
            draft_lens: drafts scheduled for each decode row of the step (0 = the
                row was not speculated).
            emitted: for each decode row, the tokens it emitted (rejected slots
                already removed); None when only the row counts are wanted.
        """
        accepted = []
        if emitted is not None:
            if len(emitted) != len(draft_lens):
                raise ValueError(
                    f"{len(emitted)} emitted rows for {len(draft_lens)} decode rows"
                )
            for n, tokens in zip(draft_lens, emitted):
                if n > 0:
                    if n > self.k or not 0 <= len(tokens) - 1 <= n:
                        raise ValueError(
                            f"row with {n} drafts emitted {len(tokens)} tokens (K={self.k})"
                        )
                    accepted.append(len(tokens) - 1)
        self.steps += 1
        self.decode_rows += len(draft_lens)
        self.unspeculated_rows += sum(1 for n in draft_lens if n == 0)
        for a in accepted:
            self.accept_hist[a] += 1

    @property
    def unspeculated_pct(self) -> float:
        """Percent of decode rows that carried no draft; 0.0 before any row."""
        if self.decode_rows == 0:
            return 0.0
        return 100.0 * self.unspeculated_rows / self.decode_rows

    @property
    def mean_accept_length(self) -> float | None:
        """Mean drafts accepted per speculated row, None before any."""
        n = sum(self.accept_hist)
        if n == 0:
            return None
        return sum(i * c for i, c in enumerate(self.accept_hist)) / n

    def summary(self) -> str:
        mean = self.mean_accept_length
        return (
            f"spec stats: steps={self.steps} decode_rows={self.decode_rows} "
            f"not_speculated={self.unspeculated_rows} ({self.unspeculated_pct:.1f}%) "
            f"accept_hist(0..{self.k})={self.accept_hist} "
            f"mean_accept={'n/a' if mean is None else f'{mean:.3f}'}"
        )

    def log_every(self, every: int) -> None:
        """Log the summary when the step count is a multiple of ``every``."""
        if every > 0 and self.steps % every == 0:
            logger.info(self.summary())

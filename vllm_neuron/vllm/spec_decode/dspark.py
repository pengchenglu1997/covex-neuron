# SPDX-License-Identifier: Apache-2.0
"""DSpark speculative draft proposer (V1 runner).

DSpark runs as a variant of DFlash (see dflash.py): the same target auxiliary
states, the same position and rejection bookkeeping, greedy acceptance through
the on-device rejection sampler. What differs lives in the drafter
(``vllm_neuron/model/qwen3/dspark_model.py``): a causal ``[anchor, mask...]``
block, the sequential Markov head, and draft KV in a per-request ring. This
proposer owns the ring slots: one per tracked request, assigned on its first
proposal and returned when the request finishes.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import torch

from vllm_neuron import envs
from vllm_neuron.model.qwen3.dspark_model import (
    dspark_ring_window,
    dspark_window_record,
)
from vllm_neuron.vllm.spec_decode import step_timing
from vllm_neuron.vllm.spec_decode.dflash import (
    DFlashProposer,
    dflash_checkpoint_block_size,
)

logger = logging.getLogger(__name__)

# The distributed argmax of the rejection sampler handles at most this many
# verify rows per step (see validate_dflash_config).
MAX_VERIFY_ROWS = 256


def spec_context_gate(max_position: int, max_context: int) -> bool:
    """Whether a batch whose longest sequence is at ``max_position`` skips speculation
    (VLLM_NEURON_SPEC_MAX_CONTEXT; 0 or less = never).

    Example:
        >>> spec_context_gate(70000, 65536), spec_context_gate(1000, 65536), spec_context_gate(70000, 0)
        (True, False, False)
    """
    if max_context < 0:
        raise ValueError(
            f"VLLM_NEURON_SPEC_MAX_CONTEXT must be 0 (off) or a positive length, got {max_context}"
        )
    return max_context > 0 and max_position >= max_context


def dspark_num_speculative_tokens(
    requested: int | None,
    block_size: int,
    max_num_seqs: int,
    k_table: tuple[tuple[int, int], ...] | None = None,
) -> int:
    """Return the drafts per step: ``requested`` (default ``block_size``), lowered
    so that ``max_num_seqs * (K + 1) <= 256``, and, with a ``k_table``, to the table's K for
    ``max_num_seqs`` (never raised).

    The draft block is causal, so the first ``K`` queries of a block are exact for
    any ``K <= block_size`` and a smaller ``K`` needs no other change.

    Raises:
        ValueError: ``requested`` exceeds ``block_size``, or no ``K >= 1`` fits.

    Example:
        >>> dspark_num_speculative_tokens(None, 8, 32)
        7
        >>> dspark_num_speculative_tokens(None, 8, 28)
        8
        >>> dspark_num_speculative_tokens(3, 8, 32)
        3
        >>> dspark_num_speculative_tokens(None, 8, 24, DEFAULT_K_TABLE)
        3
        >>> dspark_num_speculative_tokens(2, 8, 4, DEFAULT_K_TABLE)
        2
    """
    k = block_size if requested is None else requested
    if k > block_size:
        raise ValueError(
            f"DSpark num_speculative_tokens={k} exceeds the checkpoint block_size "
            f"{block_size}"
        )
    cap = MAX_VERIFY_ROWS // max_num_seqs - 1
    if cap < 1:
        raise ValueError(
            f"DSpark verifies max_num_seqs * (K + 1) tokens per step, at most "
            f"{MAX_VERIFY_ROWS}; max_num_seqs={max_num_seqs} leaves no room for K >= 1"
        )
    k = min(k, cap)
    if k_table:
        k = min(k, k_from_table(k_table, max_num_seqs))
    return k


# Verify steps of at most this many rows (requests x (K + 1)) run the busy-expert decode kernel on one 32-token
# chunk, or two (up to 64 rows); a step of more rows costs more chunks. The small request buckets below keep a step
# with few requests inside this size.
SMALL_VERIFY_ROWS = 64

# Drafts per step by the most requests a server runs at once: up to 8 requests K = 7 (at most 64 verify rows), up
# to 32 requests K = 3 (at most 128 rows, 4 decode-kernel chunks). More requests would pad a K = 7 step to the
# prefill MoE kernel (over 128 rows), so they get K = 1.
DEFAULT_K_TABLE = ((8, 7), (32, 3), (64, 1))


def verify_row_buckets(
    buckets: list[int], k: int, max_num_seqs: int, max_rows: int = SMALL_VERIFY_ROWS
) -> list[int]:
    """Add the request buckets whose verify step has at most ``max_rows`` rows to a ``num_seqs_buckets`` list.

    A verify step runs ``bucket x (K + 1)`` rows, whatever the number of live requests, so a list such as
    ``[24]`` pads one request to 24 x 8 = 192 rows. The added buckets are the powers of two below
    ``max_num_seqs`` with ``bucket x (K + 1) <= max_rows`` (K = 7: 1, 2, 4, 8 = 8, 16, 32, 64 rows); the
    given buckets are kept, so the list stays ascending and ends at ``max_num_seqs``.

    Example:
        >>> verify_row_buckets([24], 7, 24)
        [1, 2, 4, 8, 24]
        >>> verify_row_buckets([1, 2, 4, 8, 16, 32], 7, 32)
        [1, 2, 4, 8, 16, 32]
        >>> verify_row_buckets([32], 3, 32)
        [1, 2, 4, 8, 16, 32]
    """
    out = set(buckets)
    n = 1
    while n < max_num_seqs and n * (k + 1) <= max_rows:
        out.add(n)
        n *= 2
    return sorted(out)


def parse_k_table(text: str) -> tuple[tuple[int, int], ...]:
    """Parse ``"8:7,32:3"`` (the most running requests : drafts per step, ascending) into pairs.

    ``"default"`` is :data:`DEFAULT_K_TABLE`.

    Raises:
        ValueError: A pair is malformed, a number is not positive, or the limits do not ascend.

    Example:
        >>> parse_k_table("8:7, 32:3")
        ((8, 7), (32, 3))
        >>> parse_k_table("default") == DEFAULT_K_TABLE
        True
    """
    text = text.strip()
    if text == "default":
        return DEFAULT_K_TABLE
    pairs = []
    for item in text.split(","):
        left, sep, right = item.strip().partition(":")
        if not sep or not left.strip().isdigit() or not right.strip().isdigit():
            raise ValueError(
                f"VLLM_NEURON_DSPARK_K_TABLE must be 'default' or pairs 'max_running:K' such as '8:7,32:3', got {text!r}"
            )
        limit, k = int(left), int(right)
        if limit < 1 or k < 1:
            raise ValueError(f"VLLM_NEURON_DSPARK_K_TABLE entries must be positive, got {item.strip()!r}")
        if pairs and limit <= pairs[-1][0]:
            raise ValueError(f"VLLM_NEURON_DSPARK_K_TABLE limits must ascend, got {text!r}")
        pairs.append((limit, k))
    return tuple(pairs)


def k_from_table(table: tuple[tuple[int, int], ...], running: int) -> int:
    """Drafts per step for a server that runs up to ``running`` requests: the first entry whose limit holds
    ``running``; past the last limit, the last entry's K.

    Example:
        >>> [k_from_table(DEFAULT_K_TABLE, n) for n in (1, 8, 9, 24, 32, 33, 64, 100)]
        [7, 7, 3, 3, 3, 1, 1, 1]
    """
    for limit, k in table:
        if running <= limit:
            return k
    return table[-1][1]


class DSparkProposer(DFlashProposer):
    """DFlash proposer for a DSpark drafter, with ring-slot bookkeeping."""

    method_name = "dspark"

    def __init__(
        self,
        vllm_config,
        device: torch.device,
        on_device_sampling: bool = True,
    ) -> None:
        super().__init__(vllm_config, device, on_device_sampling)
        hf = self.draft_model_config.hf_config
        self.window = dspark_ring_window(hf, envs.VLLM_NEURON_DSPARK_WINDOW)
        self.num_slots = vllm_config.scheduler_config.max_num_seqs
        self.scratch_slot = self.num_slots
        self._slot_of: dict[str, int] = {}
        self._free_slots = list(range(self.num_slots))
        self._batch_req_ids: list[str] | None = None
        self._batch_temperatures: torch.Tensor | None = None
        self.draft_sample_method = (
            getattr(self.speculative_config, "draft_sample_method", None) or "greedy"
        )
        self.rejection_sample_method = (
            getattr(self.speculative_config, "rejection_sample_method", None)
            or "standard"
        )
        self.draft_temperature_scale = getattr(
            self.speculative_config, "draft_temperature_scale", None
        )
        logger.info(
            "DSpark: K=%d drafts per step, window %d, %d ring slots",
            self.num_speculative_tokens,
            self.window,
            self.num_slots,
        )

    def _validate_config(self) -> None:
        hf = self.draft_model_config.hf_config
        k = dspark_num_speculative_tokens(
            self.num_speculative_tokens,
            dflash_checkpoint_block_size(hf),
            # a row budget bounds the verify rows, not max_num_seqs * (K + 1)
            1 if envs.VLLM_NEURON_DSPARK_ROWS else self.vllm_config.scheduler_config.max_num_seqs,
        )
        if k != self.num_speculative_tokens:
            raise ValueError(
                f"DSpark num_speculative_tokens={self.num_speculative_tokens} needs "
                f"more than {MAX_VERIFY_ROWS} verify rows; the platform should have "
                f"lowered it to {k}"
            )

    def compile_and_load_draft_model(
        self,
        start_layer_idx: int,
        target_hidden_size: int | None = None,
        compile_options: dict | None = None,
        target_model: torch.nn.Module | None = None,
    ) -> torch.nn.Module:
        hf = self.draft_model_config.hf_config
        hf.dspark_window = self.window
        hf.dspark_ring_slots = self.num_slots
        hf.dspark_draft_sample_method = self.draft_sample_method
        hf.dspark_draft_temperature_scale = self.draft_temperature_scale
        compiled = super().compile_and_load_draft_model(
            start_layer_idx, target_hidden_size, compile_options, target_model
        )
        # super() leaves the uncompiled model in self.model.
        ring_device = (
            torch.device("meta") if envs.VLLM_NEURON_CPU_COMPILE else self.device
        )
        backbone = self.model.model
        backbone.allocate_ring(ring_device)
        if self.rejection_sample_method != "synthetic":
            self.model.allocate_draft_probs_ring(ring_device)
        fused = backbone._fused_kv_weight
        logger.info(
            "DSpark: ring %d bytes per core (%.1f MiB: %d layers x %d slots + scratch x %d rows, window %d), "
            "fused context K/V weight %d bytes; both counted in the KV budget as drafter buffers",
            backbone.ring_bytes(),
            backbone.ring_bytes() / 2**20,
            len(backbone.layers),
            self.num_slots,
            backbone.ring_len,
            self.window,
            fused.nbytes if fused is not None else 0,
        )
        record = dspark_window_record(
            hf,
            envs.VLLM_NEURON_DSPARK_WINDOW,
            self.window,
            self.num_slots,
            backbone,
        )
        # The line the promotion gate's "effective draft window, draft KV dtype" evidence is taken from.
        logger.info("DSPARK_WINDOW_RECORD %s", json.dumps(record, sort_keys=True))
        if not record["meets_shipped_window"]:
            logger.warning(
                "DSpark: draft window %d is below the checkpoint's shipped window %s; "
                "this run does not meet the 32,768-window line of the promotion gate",
                self.window,
                record["shipped_window"],
            )
        return compiled

    def validate_same_kv_cache_group(self, kv_cache_config) -> None:
        """The drafter keeps no layers in vLLM's KV cache; nothing to check."""
        del kv_cache_config

    # -- ring slots ----------------------------------------------------------

    def _slot_for(self, req_id: str) -> int:
        slot = self._slot_of.get(req_id)
        if slot is None:
            if not self._free_slots:
                raise RuntimeError(
                    f"DSpark has no free ring slot for request {req_id}: "
                    f"{self.num_slots} slots (max_num_seqs) are all in use"
                )
            slot = self._free_slots.pop(0)
            # Clear the previous owner's rows: a prefix-cache hit leaves the new
            # request's first positions unwritten.
            base = getattr(self.model, "_orig_mod", self.model)
            with step_timing.span("ring_clear"):
                base.model.free_slot(slot)
            self._slot_of[req_id] = slot
        return slot

    def release_requests(self, req_ids) -> None:
        """Return the ring slots of finished requests."""
        for req_id in req_ids:
            slot = self._slot_of.pop(req_id, None)
            if slot is not None:
                self._free_slots.append(slot)

    def _metric_bucket_name(self, block_len: int) -> str:
        del block_len  # DSpark drafts K <= block_size tokens; the label names the method and the real K
        return f"dspark_k{self.num_speculative_tokens}"

    def release_for_step(self, scheduler_output) -> None:
        """Return the slots of finished and of preempted requests. A preempted request leaves the batch without
        finishing and recomputes when resumed (its new slot is cleared then); keeping its slot would let more
        requests than slots hold one under async scheduling."""
        done = set(scheduler_output.finished_req_ids) | set(
            getattr(scheduler_output, "preempted_req_ids", None) or ()
        )
        # Slot order, not set order: a set of strings iterates differently in each worker process, and with the
        # split ring every rank must hold the same request in the same slot.
        self.release_requests([r for r in self._slot_of if r in done])

    def ring_slots(
        self, req_ids: list[str] | None, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Ring slot of each batch row; rows past ``req_ids`` (padding) get scratch."""
        req_ids = list(req_ids or [])[:batch_size]
        slots = [self._slot_for(r) for r in req_ids]
        slots += [self.scratch_slot] * (batch_size - len(slots))
        return torch.tensor(slots, dtype=torch.int32, device=device)

    def _extra_model_inputs(self, batch_size: int, device: torch.device) -> dict:
        req_ids, self._batch_req_ids = self._batch_req_ids, None
        temps, self._batch_temperatures = self._batch_temperatures, None
        extra: dict[str, Any] = {
            "ring_slots": self.ring_slots(req_ids, batch_size, device)
        }
        if self.draft_sample_method == "probabilistic":
            if temps is None:
                t = torch.ones(batch_size, dtype=torch.float32, device=device)
            else:
                t = temps.to(dtype=torch.float32, device=device).reshape(-1)
                if t.shape[0] < batch_size:
                    pad = torch.ones(
                        batch_size - t.shape[0], dtype=torch.float32, device=device
                    )
                    t = torch.cat([t, pad], dim=0)
                elif t.shape[0] > batch_size:
                    t = t[:batch_size]
            extra["draft_temperatures"] = t
        return extra

    def draft_probs_for_batch(
        self,
        req_ids: list[str] | None,
        batch_size: int,
        max_spec_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Gather ``[batch_size, max_spec_len, V_local]`` cached draft probabilities
        for the current verify batch (without allocating ring slots for new requests)."""
        if (
            self.draft_sample_method != "probabilistic"
            or self.rejection_sample_method == "synthetic"
        ):
            return None
        base = getattr(self.model, "_orig_mod", self.model)
        ring = getattr(base, "draft_probs_ring", None)
        if ring is None:
            return None
        if ring.is_meta:
            return torch.zeros(
                (batch_size, max_spec_len, ring.shape[-1]),
                dtype=torch.float32,
                device=device,
            )
        ids = list(req_ids or [])[:batch_size]
        slots = [self._slot_of.get(r, self.scratch_slot) for r in ids]
        slots += [self.scratch_slot] * (batch_size - len(slots))
        slot_t = torch.tensor(slots, dtype=torch.long, device=ring.device)
        return ring.index_select(0, slot_t)[:, :max_spec_len, :].to(device)

    def propose(
        self,
        *args: Any,
        req_ids: list[str] | None = None,
        draft_temperatures: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        """As :meth:`DFlashProposer.propose`; ``req_ids`` names the batch rows in
        order (None for warmup: every row then uses the scratch slot)."""
        self._batch_req_ids = req_ids
        self._batch_temperatures = draft_temperatures
        return super().propose(*args, **kwargs)

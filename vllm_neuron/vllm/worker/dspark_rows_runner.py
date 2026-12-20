# SPDX-License-Identifier: Apache-2.0
"""Runner side of ``VLLM_NEURON_DSPARK_ROWS`` (see ``vllm_neuron/vllm/spec_decode/dspark_rows.py``).

A verify step on a row graph holds the live requests' rows (each request's last token and its drafts, request
after request), one row for each padding slot of the request bucket, and padding rows up to the graph's row count.
Everything here turns one scheduled step into those tensors. The runner calls these methods from a few places and
keeps its own code for the rest.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_neuron import envs
from vllm_neuron.vllm.spec_decode import dspark_rows

logger = logging.getLogger(__name__)

# Row-to-request tensors a runner keeps (one per row layout and group) before it starts the store again.
_ROW_REQ_CACHE_LIMIT = 256


class RowsVariant(NamedTuple):
    """One graph of a request bucket on the row budget.

    ``target_rows``: rows of the target's verify graph (None: no target graph, the drafter's plain step only);
    ``draft_tokens``: ``num_tokens`` of the drafter's graph; ``spec_rows``: whether that graph is a verify step.
    """

    target_rows: int | None
    draft_tokens: int
    spec_rows: bool


class DSparkRowsRunnerMixin:
    """Methods of the model runner for verify steps on a fixed row budget."""

    # The layout of the step being prepared (None on every other step); read by the attention metadata builder.
    _rows_step: dspark_rows.RowLayout | None = None

    def _rows_graphs_cfg(self) -> tuple[int, ...]:
        """The listed verify row counts, or () when the switch is off (or the method is not DSpark)."""
        cached = getattr(self, "_rows_graphs_cache", None)
        if cached is None:
            spec = self.speculative_config
            on = spec is not None and getattr(spec, "method", None) == "dspark"
            cached = dspark_rows.parse_rows(envs.VLLM_NEURON_DSPARK_ROWS) if on else ()
            self._rows_graphs_cache = cached
        return cached

    def _rows_k(self) -> int:
        return self.speculative_config.num_speculative_tokens

    def _rows_plan_step(
        self,
        actual_num_tokens: np.ndarray,
        padded_num_reqs: int,
        has_spec_tokens: bool,
        padded_or_packed: bool,
    ) -> dspark_rows.RowLayout | None:
        """The row layout of this step, or None when it is not a verify step of the row graphs.

        ``actual_num_tokens`` holds the tokens each request is scheduled (its last token plus its drafts).

        Raises:
            RuntimeError: The step needs more rows than the largest listed graph. The scheduler plans the drafts of
                a step to fit, so this is a mismatch between its request buckets and the runner's.
        """
        self._rows_step = None
        graphs = self._rows_graphs_cfg()
        if not graphs or not has_spec_tokens or padded_or_packed:
            return None
        drafts = np.maximum(np.asarray(actual_num_tokens, dtype=np.int64) - 1, 0)
        if int(drafts.max()) > self._rows_k():
            return None
        graph = dspark_rows.graph_rows_for(padded_num_reqs + int(drafts.sum()), graphs)
        if graph is None:
            raise RuntimeError(
                f"A verify step of {padded_num_reqs} request slots and {int(drafts.sum())} drafts needs more rows "
                f"than the largest of {dspark_rows.ENV}={graphs}"
            )
        self._rows_step = dspark_rows.build_layout(drafts.tolist(), padded_num_reqs, graph)
        return self._rows_step

    def _rows_pad_slot_mapping(self, layout: dspark_rows.RowLayout, null_block_id: int) -> int:
        """Send the rows after the live ones to the null block; returns the rows of the graph."""
        for block_table in self.input_batch.block_table.block_tables:
            block_table.slot_mapping.np[layout.live_rows : layout.graph_rows] = null_block_id
        return layout.graph_rows

    def _rows_spec_metadata(
        self, layout: dspark_rows.RowLayout, input_ids: torch.Tensor
    ) -> SpecDecodeMetadata:
        """The rejection sampler's inputs for the layout: fixed shapes per graph, drafts read from the step's input ids."""
        total = int(layout.num_draft.sum())
        draft_ids = torch.zeros(layout.target.shape[0], dtype=input_ids.dtype)
        if total:
            target = torch.from_numpy(layout.target[:total])
            draft_ids[:total] = input_ids[target + 1]
        md = SpecDecodeMetadata(
            draft_token_ids=draft_ids,
            num_draft_tokens=layout.num_draft.tolist(),
            cu_num_draft_tokens=torch.from_numpy(layout.cu_draft.astype(np.int64)),
            cu_num_sampled_tokens=torch.from_numpy(layout.cu_sampled.astype(np.int64)),
            target_logits_indices=torch.from_numpy(layout.target.astype(np.int64)),
            bonus_logits_indices=torch.from_numpy(layout.bonus.astype(np.int64)),
            logits_indices=torch.arange(layout.graph_rows, dtype=torch.int64),
        )
        # The graph is built for K drafts a request, whatever this step holds.
        md.max_spec_len = self._rows_k()
        md.rows_layout = layout
        return md

    def _rows_pad_inputs(
        self,
        layout: dspark_rows.RowLayout,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor | None,
    ):
        """Pad the token tensors with zero rows up to the graph's row count."""
        pad = layout.graph_rows - input_ids.shape[0]
        if pad > 0:
            input_ids = torch.cat([input_ids, torch.zeros(pad, dtype=input_ids.dtype)])
            positions = torch.cat([positions, torch.zeros(pad, dtype=positions.dtype)])
            if rotary_position_ids is not None:
                rotary_position_ids = torch.cat(
                    [rotary_position_ids, torch.zeros(3, pad, dtype=rotary_position_ids.dtype)], dim=1
                )
        return input_ids, positions, rotary_position_ids

    def _rows_row_req_tensor(self, layout: dspark_rows.RowLayout, device) -> torch.Tensor:
        """One new tensor for each KV cache group: the compiled graph refuses a tensor that appears twice."""
        return torch.from_numpy(layout.row_req.astype(np.int64)).to(device)

    def _rows_row_req_for(
        self, total_tokens: int, device, group_id: int | None = None
    ) -> torch.Tensor | None:
        """The row-to-slot tensor for the metadata of a step of ``total_tokens`` rows, or None.

        Only the step that was just planned has one: another builder of metadata (the jump-forward step, a warm-up)
        must not pick up the layout of an earlier step, so the row count has to match the graph's.

        With ``VLLM_NEURON_SPEC_PREP_CACHE`` and a ``group_id``, a layout that came before (same rows for the same
        group) gets the tensor built then, as a verify step repeats its layout for as long as the drafts per request
        do. The group is part of the key, because the compiled graph refuses one tensor that appears in two groups.
        The tensor is a pure function of the key, so reuse gives the bits a rebuild would. The store holds at most
        ``_ROW_REQ_CACHE_LIMIT`` tensors, then starts again.
        """
        layout = self._rows_step
        if layout is None or layout.graph_rows != total_tokens:
            return None
        if group_id is None or not envs.VLLM_NEURON_SPEC_PREP_CACHE:
            return self._rows_row_req_tensor(layout, device)
        store = getattr(self, "_row_req_cache", None)
        if store is None:
            store = self._row_req_cache = {}
        key = (group_id, str(device), layout.graph_rows, layout.row_req.tobytes())
        tensor = store.get(key)
        if tensor is None:
            if len(store) >= _ROW_REQ_CACHE_LIMIT:
                store.clear()
            tensor = store[key] = self._rows_row_req_tensor(layout, device)
        return tensor

    def _rows_valid_mask_tensor(self, layout: dspark_rows.RowLayout, device) -> torch.Tensor:
        """Boolean mask ``[graph_rows]``: True for live rows ``[0 : live_rows]``, False for padding rows."""
        mask = np.zeros(layout.graph_rows, dtype=np.bool_)
        mask[: layout.live_rows] = True
        return torch.from_numpy(mask).to(device)

    def _rows_valid_mask_for(
        self, total_tokens: int, device, group_id: int | None = None
    ) -> torch.Tensor | None:
        """Per-group boolean live-row mask for async slot_mapping correction (one tensor per KV group)."""
        layout = self._rows_step
        if layout is None or layout.graph_rows != total_tokens:
            return None
        if group_id is None or not envs.VLLM_NEURON_SPEC_PREP_CACHE:
            return self._rows_valid_mask_tensor(layout, device)
        store = getattr(self, "_row_valid_mask_cache", None)
        if store is None:
            store = self._row_valid_mask_cache = {}
        key = (group_id, str(device), layout.graph_rows, layout.live_rows)
        tensor = store.get(key)
        if tensor is None:
            if len(store) >= _ROW_REQ_CACHE_LIMIT:
                store.clear()
            tensor = store[key] = self._rows_valid_mask_tensor(layout, device)
        return tensor

    def _rows_draft_src_tensor(self, layout: dspark_rows.RowLayout, device) -> torch.Tensor:
        """Flat gather index ``[graph_rows]`` int64 into ``[padded_reqs, 1 + K]`` async draft future."""
        return torch.from_numpy(layout.draft_source_indices(self._rows_k())).to(device)

    def _rows_replicate_params(
        self, per_seq_params: torch.Tensor, spec_decode_metadata: SpecDecodeMetadata
    ) -> torch.Tensor | None:
        """Sampling parameters of every row (a row takes its request's), or None when the step is not a row step."""
        layout = getattr(spec_decode_metadata, "rows_layout", None)
        if layout is None:
            return None
        idx = torch.from_numpy(layout.row_req.astype(np.int64)).to(per_seq_params.device)
        return per_seq_params.index_select(0, idx)

    def _rows_graph_pairs(self, buckets, max_num_seqs: int) -> list[tuple[int, int]]:
        """Every (request bucket, graph rows) a verify step can reach: what the warm-up compiles."""
        return dspark_rows.reachable_graphs(self._rows_k(), self._rows_graphs_cfg(), buckets, max_num_seqs)

    def _rows_graphs_for_bucket(self, batch_size: int) -> list[int]:
        """The verify graphs (row counts) a request bucket can reach; [] for a bucket that never holds a draft."""
        buckets = list(self.neuron_config.num_seqs_buckets or [batch_size])
        pairs = self._rows_graph_pairs(buckets, max(buckets))
        return [rows for bucket, rows in pairs if bucket == batch_size]

    def _rows_variants(self, batch_size: int) -> list[RowsVariant]:
        """The graphs a request bucket runs beside the plain decode graph, in warm-up order.

        THE list of the row-budget server: the warm-up (``_rows_run_variants``) and the parallel graph extraction in the
        worker (``_build_decode_trace_jobs``, ``_build_drafter_trace_jobs``, ``_extract_decode_drafter_graphs``) both
        read it, so they cannot name different graphs. One entry for each verify graph of the bucket (the target at
        ``rows`` rows and the drafter on the same rows), then the drafter's plain-step graph where the bucket never
        holds a draft (see ``_rows_plain_only``); the target's plain graph is the no-spec graph every spec server has.
        """
        out = [RowsVariant(rows, rows, True) for rows in self._rows_graphs_for_bucket(batch_size)]
        if self._rows_plain_only(batch_size):
            out.append(RowsVariant(None, batch_size, False))
        return out

    def _rows_draft_metadata(
        self, variant: RowsVariant, batch_size: int, ctx_bucket: int | None, device=None
    ) -> dict:
        """The attention metadata the drafter's graph of ``variant`` is built with."""
        layout = (
            dspark_rows.build_layout([0] * batch_size, batch_size, variant.draft_tokens) if variant.spec_rows else None
        )
        return self._build_warmup_attention_metadata(
            num_tokens=variant.draft_tokens,
            num_reqs=batch_size,
            ctx_bucket=ctx_bucket,
            device=device,
            rows_layout=layout,
        )

    def _rows_run_variants(
        self,
        batch_size: int,
        context_len: int,
        ctx_bucket: int | None,
        device,
        run_target,
        run_draft,
    ) -> None:
        """Run ``run_target(kwargs)`` and ``run_draft(num_tokens, attn_metadata, spec_rows)`` for every entry of
        ``_rows_variants``: each verify graph of the bucket, and the drafter's plain-step graph where the bucket
        never holds a draft."""
        for variant in self._rows_variants(batch_size):
            if variant.target_rows is not None:
                kwargs = self._build_decode_synthetic_inputs(
                    batch_size,
                    context_len,
                    spec_decode_enabled=True,
                    ctx_bucket=ctx_bucket,
                    device=device,
                    compiled_graph_input=True,
                    rows_graph=variant.target_rows,
                )
                run_target(kwargs)
            run_draft(
                variant.draft_tokens,
                self._rows_draft_metadata(variant, batch_size, ctx_bucket, device),
                variant.spec_rows,
            )

    def _rows_plain_only(self, bucket: int) -> bool:
        """Whether a request bucket never holds a draft (the largest graph has no free row): its steps are plain."""
        graphs = self._rows_graphs_cfg()
        return bool(graphs) and bucket >= graphs[-1]

    def _rows_warmup_target(self, kwargs: dict) -> None:
        """Compile one verify graph by running it once (as the plain warm-up does)."""
        if self.lora_enabled:
            kwargs["adapter_ids"] = (
                torch.arange(kwargs["input_ids"].shape[0], dtype=torch.int64, device=self.device) % 2
            )
        model_output = self.model(**kwargs)
        if self.use_async_scheduling:
            self._materialize_warmup_output(model_output)

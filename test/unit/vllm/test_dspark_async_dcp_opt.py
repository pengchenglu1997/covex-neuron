# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Line A + Line B DSpark/DCP/Async optimizations:

- A1: VLLM_NEURON_DSPARK_ROWS mixed 0-draft batches are not stripped by kv_both consumer check
- A2: DSparkQwen3Model._gather_ring_pos bit-exactness vs index_select
- A4: DSpark early partial-prefill chunks beyond ring_len skip draft_pre
- B1: spec_decode_correction DCP=8 bit-exactness vs compute_slot_mapping_cpu, SWA on-demand table,
      and verify_row_valid_mask padding protection
- B2: @async_speculative_decoding on-device dspark_rows draft gather + dspark_rows async config
- B3: DCP=8 + DSpark + async_scheduling + xfer_mode=async platform/offload config validation
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_neuron.functional.spec_decode_correction import (
    correct_spec_decode_positions_and_slot_mapping,
)
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
from vllm_neuron.vllm.worker.neuron_slot_mapping import compute_slot_mapping_cpu


# ---------------------------------------------------------------------------
# A1: _local_step_forces_nonspec with VLLM_NEURON_DSPARK_ROWS
# ---------------------------------------------------------------------------


def test_a1_dspark_rows_mixed_zero_draft_not_stripped():
    runner = object.__new__(NeuronModelRunner)
    runner.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=7)
    runner.input_batch = SimpleNamespace(num_reqs=4, req_ids=["r0", "r1", "r2", "r3"])
    sched_out = SimpleNamespace(scheduled_spec_decode_tokens={"r0": [10], "r1": [11]})

    # Without VLLM_NEURON_DSPARK_ROWS, a mixed 0-draft batch forces non-spec.
    runner._rows_graphs_cache = ()
    assert runner._local_step_forces_nonspec(sched_out) is True

    # With VLLM_NEURON_DSPARK_ROWS active, mixed 0-draft batches are native verify steps.
    runner._rows_graphs_cache = (32, 64)
    assert runner._local_step_forces_nonspec(sched_out) is False

    # Empty spec_tokens still forces non-spec (plain decode).
    empty_sched = SimpleNamespace(scheduled_spec_decode_tokens={})
    assert runner._local_step_forces_nonspec(empty_sched) is True


# ---------------------------------------------------------------------------
# A2: DSparkQwen3Model._gather_ring_pos bit-exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_rows", [2, 4, 8, 12])
@pytest.mark.parametrize("B", [1, 4, 8, 14, 24])
def test_a2_gather_ring_pos_bit_exact(n_rows: int, B: int):
    from vllm_neuron.model.qwen3.dspark_model import DSparkQwen3Model

    m = object.__new__(DSparkQwen3Model)
    g = torch.Generator().manual_seed(42 + n_rows * 100 + B)
    ring_pos = torch.randint(-1, 500000, (n_rows, 256), dtype=torch.int32, generator=g)
    m.ring_pos = ring_pos
    slots = torch.randint(0, n_rows, (B,), dtype=torch.int64, generator=g)

    got = m._gather_ring_pos(slots)
    want = ring_pos.index_select(0, slots)
    assert got.dtype == torch.int32
    assert torch.equal(got, want)


# ---------------------------------------------------------------------------
# A4: _dspark_early_partial_prefill
# ---------------------------------------------------------------------------


def test_a4_dspark_early_partial_prefill():
    from vllm_neuron.vllm.spec_decode.dspark import DSparkProposer

    drafter = object.__new__(DSparkProposer)
    drafter.window = 32768
    drafter.model = SimpleNamespace(model=SimpleNamespace(ring_len=32768))

    runner = object.__new__(NeuronModelRunner)
    runner.drafter = drafter
    runner._group_spec_enabled = False
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["req0"],
        req_id_to_index={"req0": 0},
        num_computed_tokens_cpu=np.array([0], dtype=np.int32),
    )
    runner.requests = {
        "req0": SimpleNamespace(num_prompt_tokens=100000, num_tokens=100000)
    }

    # Early chunk [0..2048): 2048 <= 100000 - 32768 = 67232 -> skip!
    assert runner._dspark_early_partial_prefill(
        SimpleNamespace(num_scheduled_tokens={"req0": 2048})
    ) is True

    # Boundary chunk ending exactly at 67232 -> skip!
    runner.input_batch.num_computed_tokens_cpu[0] = 65184
    assert runner._dspark_early_partial_prefill(
        SimpleNamespace(num_scheduled_tokens={"req0": 2048})
    ) is True

    # Chunk entering the final 32768-token ring window (ends at 67233 > 67232) -> must NOT skip!
    runner.input_batch.num_computed_tokens_cpu[0] = 65185
    assert runner._dspark_early_partial_prefill(
        SimpleNamespace(num_scheduled_tokens={"req0": 2048})
    ) is False

    # Final chunk (ends at 100000) -> must NOT skip!
    runner.input_batch.num_computed_tokens_cpu[0] = 97952
    assert runner._dspark_early_partial_prefill(
        SimpleNamespace(num_scheduled_tokens={"req0": 2048})
    ) is False


# ---------------------------------------------------------------------------
# B1: spec_decode_correction DCP=8 + SWA on-demand + verify_row_valid_mask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_tensor_rank", [False, True])
def test_b1_spec_correction_dcp8_matches_cpu_bit_exact(use_tensor_rank: bool):
    """Multi-rank bit-exact check across all 8 DCP ranks with variable per-req drafts & padding rows."""
    bs = 4
    k = 7
    block_size = 32
    dcp = 8
    vocab = 100000

    # Previous step had variable drafts [7, 3, 0, 2]; accepted [4, 1, 0, 2] -> rejected [3, 2, 0, 0]
    prev_drafts = torch.tensor([7, 3, 0, 2], dtype=torch.int32)
    prev_sampled = torch.full((bs, k + 1), -1, dtype=torch.int32)
    prev_sampled[0, :5] = torch.tensor([10, 11, 12, 13, 14])  # valid=5 -> rej=3
    prev_sampled[1, :2] = torch.tensor([20, 21])              # valid=2 -> rej=2
    prev_sampled[2, :1] = torch.tensor([30])                  # valid=1 (0 drafts!) -> rej=0
    prev_sampled[3, :3] = torch.tensor([40, 41, 42])          # valid=3 -> rej=0
    expected_rej = np.array([3, 2, 0, 0], dtype=np.int64)

    # Current step is a dspark_rows layout on graph_rows=16 with live drafts [3, 2, 0, 1] -> live_rows=10, 6 pad rows
    # Notice trailing padding rows map to live req 3!
    layout = dspark_rows.build_layout([3, 2, 0, 1], padded_reqs=bs, graph_rows=16)
    assert layout.live_rows == 10
    assert (layout.row_req[10:] == 3).all()

    opt_starts = np.array([258, 513, 64, 1025], dtype=np.int64)  # cross DCP block boundaries!
    opt_positions = np.zeros(layout.graph_rows, dtype=np.int32)
    pos_cursor = 0
    for i in range(bs):
        cnt = int(layout.num_draft[i]) + 1
        opt_positions[pos_cursor : pos_cursor + cnt] = opt_starts[i] + np.arange(cnt)
        pos_cursor += cnt
    # Trailing padding rows have position 0 (same as _rows_pad_inputs)
    assert (opt_positions[10:] == 0).all()

    true_positions = np.maximum(opt_positions - expected_rej[layout.row_req], 0)

    # Global block table [bs, 16] with distinct non-zero block IDs (block 0 is NULL_BLOCK_ID)
    block_table_np = np.arange(1, bs * 16 + 1, dtype=np.int32).reshape(bs, 16)
    valid_mask = torch.zeros(layout.graph_rows, dtype=torch.bool)
    valid_mask[: layout.live_rows] = True

    for rank in range(dcp):
        cp_rank_val = torch.tensor([rank], dtype=torch.int32) if use_tensor_rank else rank
        attn_meta = {
            "layers.3.self_attn": {
                "block_table_tensor": torch.from_numpy(block_table_np.copy()),
                "full_block_table_tensor": torch.full_like(torch.from_numpy(block_table_np), -1),
                "swa_kv_pos_offset": torch.zeros(bs, dtype=torch.int32),
                "block_size": block_size,
                "cp_world_size": dcp,
                "cp_rank": cp_rank_val,
                "verify_row_valid_mask": valid_mask,
            }
        }
        corr_pos, new_meta = correct_spec_decode_positions_and_slot_mapping(
            torch.from_numpy(opt_positions),
            attn_meta,
            prev_sampled,
            prev_drafts,
            torch.from_numpy(layout.row_req.astype(np.int64)),
            vocab_size=vocab,
        )
        assert corr_pos.numpy().tolist() == true_positions.tolist()

        # Reference CPU slot mapping on true positions, with trailing pad rows zeroed to NULL_BLOCK_ID.
        ref_slots = np.zeros(layout.graph_rows, dtype=np.int64)
        compute_slot_mapping_cpu(
            block_table_np,
            ref_slots,
            true_positions,
            layout.row_req.astype(np.int64),
            block_size=block_size,
            cp_world_size=dcp,
            cp_rank=rank,
            cp_kv_cache_interleave_size=block_size,
        )
        ref_slots[layout.live_rows :] = 0
        got_slots = new_meta["layers.3.self_attn"]["slot_mapping"].numpy()
        assert got_slots.tolist() == ref_slots.tolist(), f"Mismatch on DCP rank {rank}"
        # Every trailing padding row MUST stay 0 (never overwrite req 3's KV!)
        assert (got_slots[layout.live_rows :] == 0).all()


def test_b1_spec_correction_swa_on_demand_uses_trimmed_table():
    """With VLLM_NEURON_SWA_TABLE_ON_DEMAND=1, full_block_table_tensor is all -1; correction must
    use trimmed block_table_tensor + swa_kv_pos_offset."""
    bs = 2
    block_size = 32
    num_swa_blocks = 24  # 768 tokens
    # Req 0 at pos 2000 (swa_offset=1280), req 1 at pos 500 (swa_offset=0)
    swa_offset = torch.tensor([1280, 0], dtype=torch.int32)
    trimmed = torch.arange(10, 10 + bs * num_swa_blocks, dtype=torch.int32).reshape(bs, num_swa_blocks)
    unread_full = torch.full((bs, 128), -1, dtype=torch.int32)

    # Both requests had 7 drafts, 0 accepted -> num_rejected = 7
    prev_drafts = torch.tensor([7, 7], dtype=torch.int32)
    prev_sampled = torch.full((bs, 8), -1, dtype=torch.int32)
    prev_sampled[:, 0] = 5  # valid_count = 1 -> rej = 7

    positions = torch.tensor([2000, 2001, 500, 501], dtype=torch.int32)
    req_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    attn_meta = {
        "layers.0.self_attn": {
            "block_table_tensor": trimmed,
            "full_block_table_tensor": unread_full,
            "swa_kv_pos_offset": swa_offset,
            "block_size": block_size,
        }
    }
    corr_pos, new_meta = correct_spec_decode_positions_and_slot_mapping(
        positions, attn_meta, prev_sampled, prev_drafts, req_idx, vocab_size=100000
    )
    assert corr_pos.tolist() == [1993, 1994, 493, 494]
    got = new_meta["layers.0.self_attn"]["slot_mapping"].tolist()
    # Req 0: rel_pos = 1993 - 1280 = 713 -> block 22 (id = trimmed[0, 22] = 32), offset = 1993 % 32 = 9
    # Req 1: rel_pos = 493 -> block 15 (id = trimmed[1, 15] = 49), offset = 493 % 32 = 13
    assert got == [
        int(trimmed[0, (1993 - 1280) // 32]) * 32 + (1993 % 32),
        int(trimmed[0, (1994 - 1280) // 32]) * 32 + (1994 % 32),
        int(trimmed[1, 493 // 32]) * 32 + (493 % 32),
        int(trimmed[1, 494 // 32]) * 32 + (494 % 32),
    ]


# ---------------------------------------------------------------------------
# B2: @async_speculative_decoding on-device dspark_rows draft gather
# ---------------------------------------------------------------------------


def test_b2_decorator_rows_async_draft_gather():
    @async_speculative_decoding
    class _DummyModel:
        config = SimpleNamespace(vocab_size=1000)

        def __init__(self):
            self.seen_input_ids = None
            self.seen_draft_ids = None

        def forward(self, input_ids, positions=None, attn_metadata=None, spec_decode_metadata=None, **kw):
            self.seen_input_ids = input_ids.clone()
            self.seen_draft_ids = spec_decode_metadata.draft_token_ids.clone()
            # Return [bs, K+1] dummy rejection output
            bs = spec_decode_metadata.bonus_logits_indices.shape[0]
            return torch.full((bs, 4), 1, dtype=torch.int32)

    m = _DummyModel()
    k = 3
    layout = dspark_rows.build_layout([2, 0, 1], padded_reqs=4, graph_rows=12)
    # Previous draft NEFF output: [bs=4, 1+K=4], row i = [100+i, 200+i, 300+i, 400+i]
    draft_src = torch.tensor(
        [
            [100, 200, 300, 400],
            [101, 201, 301, 401],
            [102, 202, 302, 402],
            [103, 203, 303, 403],
        ],
        dtype=torch.int32,
    )
    row_draft_src = torch.from_numpy(layout.draft_source_indices(k))
    cpu_ids = torch.full((12,), 999, dtype=torch.int32)
    cpu_drafts = torch.full((8,), 888, dtype=torch.int32)
    spec_md = SpecDecodeMetadata(
        draft_token_ids=cpu_drafts.clone(),
        num_draft_tokens=layout.num_draft.tolist(),
        cu_num_draft_tokens=torch.from_numpy(layout.cu_draft.astype(np.int64)),
        cu_num_sampled_tokens=torch.from_numpy(layout.cu_sampled.astype(np.int64)),
        target_logits_indices=torch.from_numpy(layout.target.astype(np.int64)),
        bonus_logits_indices=torch.from_numpy(layout.bonus.astype(np.int64)),
        logits_indices=torch.arange(12, dtype=torch.int64),
    )

    # Steady-state async: use_async_draft_source=True gathers from draft_src!
    m.forward(
        cpu_ids,
        positions=torch.arange(12, dtype=torch.int32),
        attn_metadata={},
        spec_decode_metadata=spec_md,
        async_draft_source=draft_src,
        row_draft_src=row_draft_src,
        use_async_draft_source=torch.tensor(True),
    )
    # Expected rows: req0 [100,200,300], req1 [101], req2 [102,202], pad req3 [103], trailing pads [100]*5
    assert m.seen_input_ids[:7].tolist() == [100, 200, 300, 101, 102, 202, 103]
    # Draft tokens at target_logits_indices + 1: req0 drafts [200, 300], req2 draft [202]
    assert m.seen_draft_ids[:3].tolist() == [200, 300, 202]

    # Sync fallback: use_async_draft_source=False keeps CPU input_ids and CPU draft_token_ids!
    spec_md_fb = SpecDecodeMetadata(
        draft_token_ids=cpu_drafts.clone(),
        num_draft_tokens=layout.num_draft.tolist(),
        cu_num_draft_tokens=torch.from_numpy(layout.cu_draft.astype(np.int64)),
        cu_num_sampled_tokens=torch.from_numpy(layout.cu_sampled.astype(np.int64)),
        target_logits_indices=torch.from_numpy(layout.target.astype(np.int64)),
        bonus_logits_indices=torch.from_numpy(layout.bonus.astype(np.int64)),
        logits_indices=torch.arange(12, dtype=torch.int64),
    )
    m.forward(
        cpu_ids,
        positions=torch.arange(12, dtype=torch.int32),
        attn_metadata={},
        spec_decode_metadata=spec_md_fb,
        async_draft_source=draft_src,
        row_draft_src=row_draft_src,
        use_async_draft_source=torch.tensor(False),
    )
    assert torch.equal(m.seen_input_ids, cpu_ids)
    assert torch.equal(m.seen_draft_ids, cpu_drafts)


# ---------------------------------------------------------------------------
# B2d + B3: dspark_rows + DCP + async_scheduling + xfer_mode=async validation
# ---------------------------------------------------------------------------


def test_b2_b3_async_dcp_dspark_offload_validation(monkeypatch):
    from vllm_neuron import envs
    from vllm_neuron.vllm.platform import NeuronPlatform

    # 1. dspark_rows.validate_config allows async_scheduling=True
    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_ROWS", "32,64")
    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_K_TABLE", "")
    vcfg = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark", rejection_sample_method="standard"),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        parallel_config=SimpleNamespace(data_parallel_size=1, decode_context_parallel_size=8),
        model_config=SimpleNamespace(architectures=["ErgoForCausalLM"]),
    )
    assert dspark_rows.validate_config(vcfg) is True

    # 2. _dcp_spec_sync_scheduling preserves async_scheduling=True for DSpark on DCP-row-verify model
    monkeypatch.setattr(NeuronPlatform, "_dcp_spec_allowed", classmethod(lambda cls, cfg: True))
    NeuronPlatform._dcp_spec_sync_scheduling(vcfg)
    assert vcfg.scheduler_config.async_scheduling is True

    # Non-DSpark spec under DCP still disables async_scheduling
    vcfg_eagle = SimpleNamespace(
        speculative_config=SimpleNamespace(method="eagle3"),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        parallel_config=SimpleNamespace(decode_context_parallel_size=8),
    )
    monkeypatch.setattr(NeuronPlatform, "_dcp_spec_allowed", classmethod(lambda cls, cfg: False))
    NeuronPlatform._dcp_spec_sync_scheduling(vcfg_eagle)
    assert vcfg_eagle.scheduler_config.async_scheduling is False

    # 3. _validate_dcp_offloading_config accepts xfer_mode=async with DSpark + async_scheduling=True
    kv_cfg = SimpleNamespace(
        kv_connector_extra_config={"xfer_mode": "async", "cpu_bytes_to_use": 1 << 30}
    )
    NeuronPlatform._validate_dcp_offloading_config(vcfg, kv_cfg)

    # Still rejects xfer_mode=async when async_scheduling=False
    vcfg_sync = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark"),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=8),
    )
    with pytest.raises(ValueError, match="needs async scheduling"):
        NeuronPlatform._validate_dcp_offloading_config(vcfg_sync, kv_cfg)

    # Still rejects xfer_mode=async for non-DSpark speculative decoding
    vcfg_eagle_async = SimpleNamespace(
        speculative_config=SimpleNamespace(method="eagle3"),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        parallel_config=SimpleNamespace(decode_context_parallel_size=8),
    )
    with pytest.raises(ValueError, match="only supports DSpark"):
        NeuronPlatform._validate_dcp_offloading_config(vcfg_eagle_async, kv_cfg)


def test_prefill_transition_draft_cache_materializes_cpu():
    """Prefill draft outputs cached on CPU release draft NEFF inputs without breaking mixed retrieval."""
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    r = NeuronModelRunner.__new__(NeuronModelRunner)
    r.use_async_scheduling = True
    r.is_eagle3_spec = False
    r.is_dflash_spec = True
    r.device = torch.device("cpu")
    r.requests = {"r1": object(), "r2": object()}
    r._async_spec_transition_full_draft_cache = {}

    # Prefill step provides materialized CPU copy; uint32 bits are reinterpreted as int32.
    r._draft_token_ids = torch.tensor([[99, 99, 99, 99]], dtype=torch.int32)
    r._prefill_draft_tokens_cpu = torch.tensor([[10, 11, 12, 13]], dtype=torch.uint32)
    r._cache_async_spec_transition_drafts(["r1"])
    assert r._prefill_draft_tokens_cpu is None
    assert r._async_spec_transition_full_draft_cache["r1"].device.type == "cpu"
    assert r._async_spec_transition_full_draft_cache["r1"].dtype == torch.int32
    assert r._async_spec_transition_full_draft_cache["r1"].tolist() == [10, 11, 12, 13]

    # Decode step leaves _prefill_draft_tokens_cpu=None and caches _draft_token_ids directly.
    r._draft_token_ids = torch.tensor([[20, 21, 22, 23]], dtype=torch.int32)
    r._cache_async_spec_transition_drafts(["r2"])
    assert r._async_spec_transition_full_draft_cache["r2"].tolist() == [20, 21, 22, 23]

    full_flat, drafts_flat = r._get_cached_transition_draft_pieces(["r1", "r2"], [3, 2])
    assert full_flat.tolist() == [10, 11, 12, 13, 20, 21, 22]
    assert drafts_flat.tolist() == [11, 12, 13, 21, 22]

    full_flat0, drafts_flat0 = r._get_cached_transition_draft_pieces(["r1"], [0])
    assert full_flat0.tolist() == [10]
    assert drafts_flat0.numel() == 0

    assert not NeuronModelRunner._is_decode_shaped(
        {"l0": {"max_query_len": 1024, "decode_token_threshold": 8}}
    )
    assert NeuronModelRunner._is_decode_shaped(
        {"l0": {"max_query_len": 8, "decode_token_threshold": 8}}
    )


def test_valid_sampled_token_count_uses_prev_num_draft_tokens_list():
    """Variable-draft row steps must return 1 + prev_d_i so _update_states is a true no-op."""
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    r = NeuronModelRunner.__new__(NeuronModelRunner)
    r.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    r.max_num_reqs = 24
    r.async_execution_buffer = {}

    # Without previous step draft counts (first step), fall back to 1 + K.
    assert r._get_valid_sampled_token_count() == [8] * 24

    # Variable drafts (e.g. b24 on rows=64: 16x2 + 8x1, or mixed with 0).
    prev_drafts = [2] * 16 + [1] * 6 + [0, 0]
    r.async_execution_buffer["prev_num_draft_tokens_list"] = prev_drafts
    counts = r._get_valid_sampled_token_count()
    assert len(counts) == 24
    for prev_d, valid_cnt in zip(prev_drafts, counts):
        num_accepted = valid_cnt - 1
        num_rejected = prev_d - num_accepted
        assert num_rejected == 0

    # Shorter previous batch pads tail slots up to max_num_reqs with 1 + K.
    r.async_execution_buffer["prev_num_draft_tokens_list"] = [3, 2, 1, 0]
    counts_short = r._get_valid_sampled_token_count()
    assert counts_short[:4] == [4, 3, 2, 1]
    assert counts_short[4:] == [8] * 20
    assert len(counts_short) == 24

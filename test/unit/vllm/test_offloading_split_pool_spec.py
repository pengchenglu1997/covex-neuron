# SPDX-License-Identifier: Apache-2.0
"""DSpark verifying drafts on the split KV pool with the CPU KV offloading connector (``VLLM_NEURON_DSPARK_STACK=1``).

``test_offloading_dcp_spec`` runs vLLM's scheduler with the connector and the real host manager, feeds it drafts and a
fixed acceptance pattern, and checks what the store path takes. Here the same rig runs on the split pool: an FP8
global pool and a BF16 sliding pool, each with its own block ids. A verify step allocates blocks for the K + 1 rows in
both pools; the scheduler then rolls ``num_computed_tokens`` back by the rejected drafts, and that is the only
rollback there is (the rejected rows' K/V sit in slots above the confirmed length and are overwritten by the next
tokens). The tests check, over both pools:

* a speculative run stores exactly the chunks a plain run of the same tokens stores, in every group of both pools, and
  none of them holds a rejected draft token or ends above the confirmed length;
* a sliding sequence holds no more block ids than its window and the verify rows need, so rejected rows do not make
  it grow, and both pools are whole again when the request has finished;
* a prompt that comes back from the host tier after an HBM eviction hits on the same aligned boundary as without
  drafts, and the speculative decode that follows runs to its end.

A test that guards something has a control that plants the fault and must fail (here the one of
``test_offloading_dcp_spec``: the runner keeps the rejected drafts as output tokens).

    VLLM_NEURON_CPU_MODE=1 pytest test/unit/vllm/test_offloading_split_pool_spec.py
"""

from __future__ import annotations

import pytest
from offloading_dcp_utils import Geometry, SchedulerRig, no_device_sync  # noqa: F401
from offloading_split_utils import make_split_config, split_patch  # noqa: F401
from test_offloading_dcp_spec import ALIGN, DRAFT_TOKEN, SAMPLED_TOKEN, SpecRig, prompt

# Block ids in all and the sliding pool's: a 520-token prompt takes 17 global ids and 3 sliding groups of 2-token
# blocks, which the sliding window (64 tokens) then releases.
TOTAL, SLIDING = 4096, 2600
K = 7
ACCEPT = (0, 7, 2, 0, 4)


@pytest.fixture
def geometry():
    return Geometry(fp8=True)


@pytest.fixture
def config(geometry):
    return make_split_config(geometry, TOTAL, SLIDING)


@pytest.fixture
def spec_rig(split_patch, geometry, config):  # noqa: F811
    def make(**kwargs):
        return SpecRig(geometry, kv_cache_config=config, cpu_bytes_to_use=8 << 20, k=K, **kwargs)

    return make


@pytest.fixture
def plain_rig(split_patch, geometry, config):  # noqa: F811
    return lambda: SchedulerRig(geometry, kv_cache_config=config, cpu_bytes_to_use=8 << 20)


def pools(rig):
    """Free block ids of the global pool and of the sliding pool."""
    return rig.scheduler.kv_cache_manager.coordinator.get_num_free_blocks_by_pool()


def test_the_rig_runs_on_two_pools(spec_rig):
    rig = spec_rig()
    coordinator = rig.scheduler.kv_cache_manager.coordinator
    assert coordinator.sliding_pool is not coordinator.block_pool
    g, s = pools(rig)
    assert s > g  # the sliding pool is the large one here: 2,600 of 4,096 ids


@pytest.mark.parametrize("length", [100, 289, 520])
def test_speculative_run_stores_what_a_plain_run_stores_in_both_pools(spec_rig, plain_rig, length):
    tokens = prompt(length, length)
    rig = spec_rig()
    request = rig.serve(tokens, max_tokens=120)
    assert rig.spec_steps > 10 and rig.rejected > 10  # drafts were really rolled back
    stored = rig.stored_by_group(request)
    assert stored[0] and all(stored[g] for g in (1, 2, 3)), f"a pool stored nothing: {stored}"
    plain = plain_rig()
    plain_request = plain.serve(tokens, max_tokens=120)
    assert stored == plain.stored_by_group(plain_request)


@pytest.mark.parametrize("length", [100, 289, 520])
def test_no_stored_chunk_holds_rolled_back_kv(spec_rig, length):
    rig = spec_rig(accepted=ACCEPT)
    rig.serve(prompt(length + 1, length), max_tokens=150)
    assert rig.store_log
    assert rig.build_violations == []
    assert rig.rollback_violations == []


def test_no_stored_chunk_holds_a_rejected_draft_token(spec_rig):
    rig = spec_rig(accepted=ACCEPT)
    request = rig.serve(prompt(21, 300), max_tokens=150)
    assert rig.rejected > 10 and rig.stored_tokens
    assert all(DRAFT_TOKEN not in tokens for *_, tokens in rig.stored_tokens)
    assert DRAFT_TOKEN not in request.all_token_ids


def test_planted_commit_of_rejected_drafts_is_caught_on_the_split_pool(spec_rig):
    """Planted fault (run once, seen to fail the check above): the runner keeps the rejected drafts as output tokens,
    so full blocks that hold them get a key and are stored."""
    rig = spec_rig(accepted=ACCEPT, commit_rejected=True)
    rig.serve(prompt(21, 300), max_tokens=150)
    assert rig.rejected > 10
    assert any(DRAFT_TOKEN in tokens for *_, tokens in rig.stored_tokens)


def sliding_ids_held(rig, request):
    """Block ids a request holds in each sliding group (the null block excluded)."""
    coordinator = rig.scheduler.kv_cache_manager.coordinator
    held = []
    for group in rig.kv_cache_config.sliding_group_ids:
        blocks = coordinator.single_type_managers[group].req_to_blocks.get(request.request_id, [])
        held.append(sum(1 for b in blocks if not b.is_null))
    return held


def most_sliding_ids(rig, tokens, max_tokens):
    request = rig.new_request(tokens, max_tokens=max_tokens)
    most = 0
    while rig.busy():
        rig.step()
        most = max(most, *sliding_ids_held(rig, request))
    return most


def test_rejected_rows_do_not_grow_the_sliding_pool_and_both_pools_end_whole(spec_rig, plain_rig, geometry):
    """A sliding sequence holds at most what a plain run of it holds, plus the blocks of the verify rows."""
    tokens = prompt(5, 300)
    rig = spec_rig(accepted=ACCEPT)
    before = pools(rig)
    most = most_sliding_ids(rig, tokens, 150)
    assert rig.rejected > 10
    extra = -(-(K + 1) // geometry.sliding_block) + 1
    plain_most = most_sliding_ids(plain_rig(), tokens, 150)
    print(f"most sliding ids held by one group: {most}, plain {plain_most}, allowed extra {extra}")
    assert 0 < most <= plain_most + extra, (most, plain_most, extra)
    assert pools(rig) == before, f"ids leaked: {before} -> {pools(rig)}"


def test_replay_after_eviction_hits_up_to_the_aligned_boundary_in_both_pools(spec_rig, plain_rig):
    tokens = prompt(5, 300)
    rig = spec_rig()
    rig.serve(tokens, max_tokens=60)
    rig.evict_hbm()
    spec_before = rig.spec_steps
    replay = rig.serve(tokens, max_tokens=90)
    (lookup,) = rig.lookups_of(replay)
    assert lookup[1:3] == (0, (300 - 1) // ALIGN * ALIGN)
    assert lookup[3]
    assert replay.num_output_tokens == 90
    assert rig.spec_steps > spec_before  # the decode after the host hit drafted
    assert rig.rollback_violations == [] and rig.build_violations == []
    assert rig.load_jobs, "no load job: the prefix was not served from the host tier"
    plain = plain_rig()
    plain.serve(tokens, max_tokens=60)
    plain.evict_hbm()
    plain_replay = plain.serve(tokens, max_tokens=90)
    assert plain.lookups_of(plain_replay)[0][1:] == lookup[1:]
    assert SAMPLED_TOKEN in replay.all_token_ids

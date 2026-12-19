# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side CPU KV offloading with DCP: what is stored, and where a host hit ends.

Every test runs vLLM's ``Scheduler`` with ``NeuronOffloadingConnector`` and the real
host manager (``SchedulerRig``). The fake layout has Ergo's ratios: a global group
whose logical block spans 32 tokens (4 per rank x DCP 8; 256 on Ergo) and three
sliding groups of 4-token blocks (2 in the FP8 layout) with a 64-token window.

    pytest test/unit/vllm/test_offloading_dcp_scheduler.py
"""

import pytest
from offloading_dcp_utils import (  # noqa: F401  (no_device_sync is an autouse fixture)
    Geometry,
    SchedulerRig,
    no_device_sync,
)

ALIGN = 32  # tokens of one logical block of the global group = DCP x block per rank
LAYOUTS = [pytest.param(False, id="bf16"), pytest.param(True, id="fp8-carrier")]


@pytest.fixture(params=LAYOUTS)
def geometry(request):
    return Geometry(fp8=request.param)


def prompt(seed: int, length: int) -> list[int]:
    base = 1000 * (seed + 1)
    return list(range(base, base + length))


def test_group_spans_match_the_layout(geometry):
    rig = SchedulerRig(geometry)
    configs = rig.offloading.config.kv_group_configs
    sliding = geometry.sliding_block
    assert [c.tokens_per_chunk for c in configs] == [ALIGN, sliding, sliding, sliding]
    assert [c.sliding_window_size_in_chunks for c in configs] == [
        None,
        geometry.window_chunks,
        geometry.window_chunks,
        geometry.window_chunks,
    ]
    assert rig.scheduler_block_size == ALIGN
    assert rig.hash_block_size == sliding
    assert rig.connector.hit_alignment == ALIGN


def test_store_masks_do_not_scale_unsharded_sliding_groups_by_dcp(geometry):
    """A sliding group that DCP does not shard stores its window at ``aligned / block``, not ``aligned / (block x dcp)``."""
    rig = SchedulerRig(geometry)
    assert rig.offloading.config.dcp_world_size == 1
    sliding = geometry.sliding_block
    request = rig.serve(prompt(0, 288))
    stored = rig.stored_by_group(request)
    # The last aligned boundary the request can reuse is aligned(287) = 256 tokens.
    boundary = 256 // sliding
    window = geometry.window_chunks
    assert stored[0] == list(range(9))
    for group in (1, 2, 3):
        assert set(range(boundary - window, boundary)) <= set(stored[group])
        # No chunk before that window, and none past the final tail at 288 tokens.
        assert min(stored[group]) == boundary - window
        assert max(stored[group]) < 288 // sliding


def test_upstream_scaling_of_the_mask_loses_every_sliding_window(geometry):
    """With the DCP size left at 8, the tail lands at block 8 - 1 and no host hit survives (upstream behaviour)."""
    rig = SchedulerRig(geometry)
    # The value upstream hands to every group's mask is the engine's DCP size.
    assert rig.vllm_config.parallel_config.decode_context_parallel_size == 8
    config = rig.offloading.config
    rig.offloading.config = config._replace(dcp_world_size=8)
    request = rig.serve(prompt(0, 288))
    stored = rig.stored_by_group(request)
    window = geometry.window_chunks
    boundary = 256 // geometry.sliding_block
    # Two blocks around block aligned / (block x dcp) instead of the window.
    assert len(stored[1]) < window
    assert max(stored[1]) < boundary - window
    rig.evict_hbm()
    replay = rig.serve(prompt(0, 288))
    assert rig.lookups_of(replay) == [(replay.request_id, 0, 0, False)]


@pytest.mark.parametrize(
    "length", [1, 31, 32, 33, 64, 65, 95, 96, 100, 128, 255, 256, 257, 288, 289, 300, 321, 400]
)
def test_replayed_prompt_hits_up_to_the_last_aligned_boundary(geometry, length):
    """The host hit ends on a multiple of 32 tokens, at most ``num_tokens - 1``, and loads every window."""
    rig = SchedulerRig(geometry, cpu_bytes_to_use=8 << 20)
    tokens = prompt(length, length)
    rig.serve(tokens)
    rig.evict_hbm()
    loads_before = len(rig.load_jobs)
    replay = rig.serve(tokens)
    expected = (length - 1) // ALIGN * ALIGN
    assert rig.lookups_of(replay) == [(replay.request_id, 0, expected, expected > 0)]
    if expected == 0:
        assert len(rig.load_jobs) == loads_before
        return
    (job,) = rig.load_jobs[loads_before:]
    sliding = geometry.sliding_block
    window = min(geometry.window_chunks, expected // sliding)
    assert list(job.dst_spec.group_sizes) == [expected // ALIGN, window, window, window]
    assert list(job.dst_spec.block_indices) == [
        0,
        *([expected // sliding - window] * 3),
    ]


def test_hit_is_aligned_with_one_global_group():
    """No sliding group: upstream hits up to ``num_tokens``; the hit still ends on an aligned boundary."""
    geometry = Geometry(sliding_groups=0)
    rig = SchedulerRig(geometry)
    for length, expected in [(64, 32), (96, 64), (100, 96), (31, 0)]:
        tokens = prompt(length, length)
        rig.serve(tokens)
        rig.evict_hbm()
        replay = rig.serve(tokens)
        (lookup,) = rig.lookups_of(replay)
        assert lookup[2] == expected, length


def test_unaligned_upstream_hit_is_looked_up_again_not_cut(geometry):
    """A hit that ends off the boundary makes the lookup run again with the bound moved down."""
    rig = SchedulerRig(geometry)
    rig.serve(prompt(1, 100))  # stores the window that ends at 96
    rig.evict_hbm()
    scheduler = rig.offloading
    original = scheduler.get_num_new_matched_tokens
    calls = []

    def lookup(request, num_computed_tokens, max_num_new_tokens=None):
        calls.append(max_num_new_tokens)
        result = original(
            request, num_computed_tokens, max_num_new_tokens=max_num_new_tokens
        )
        # The first answer ends 4 tokens past an aligned boundary.
        return (100, True) if len(calls) == 1 else result

    scheduler.get_num_new_matched_tokens = lookup
    longer = prompt(1, 100) + list(range(7, 7 + 60))
    replay = rig.serve(longer)
    # Bound 159 // 32 * 32 = 128 (+1: a sliding group makes upstream drop one token),
    # then the aligned boundary under the unaligned answer, 96.
    assert calls == [128 + 1, 96 + 1]
    assert rig.lookups_of(replay) == [(replay.request_id, 0, 96, True)]


def test_a_hit_that_never_settles_computes_the_tokens(geometry):
    rig = SchedulerRig(geometry)
    rig.serve(prompt(2, 300))
    rig.evict_hbm()
    scheduler = rig.offloading
    original = scheduler.get_num_new_matched_tokens
    calls = []

    def lookup(request, num_computed_tokens, max_num_new_tokens=None):
        calls.append(max_num_new_tokens)
        result = original(
            request, num_computed_tokens, max_num_new_tokens=max_num_new_tokens
        )
        return (ALIGN + 4, True) if max_num_new_tokens else result

    scheduler.get_num_new_matched_tokens = lookup
    request = rig.serve(prompt(2, 300))
    assert [row[2] for row in rig.lookups_of(request)] == [0]
    assert len(calls) == 9  # eight lookups, then one with no room to reset the state
    assert calls[-1] == 0


def test_deferred_lookup_is_passed_through(geometry):
    rig = SchedulerRig(geometry)
    scheduler = rig.offloading
    scheduler.get_num_new_matched_tokens = lambda *args, **kwargs: (None, False)
    request = rig.new_request(prompt(3, 100))
    rig.connector.get_num_new_matched_tokens(request, 0)
    assert rig.lookups == [(request.request_id, 0, None, False)]
    assert rig.connector.lookup_deferred(request.request_id)


def test_host_hit_continues_an_hbm_hit(geometry):
    """After an HBM hit, the host supplies the tokens up to the last aligned boundary."""
    rig = SchedulerRig(geometry)
    full = prompt(4, 320)
    rig.serve(full)
    rig.evict_hbm()
    rig.serve(full[:64])  # leaves its blocks in the HBM prefix cache
    replay = rig.serve(full)
    (lookup,) = rig.lookups_of(replay)
    _, num_computed, hit, load_async = lookup
    assert 0 < num_computed < 64 + 1
    assert num_computed % ALIGN == 0
    assert hit > 0
    assert (num_computed + hit) % ALIGN == 0
    assert num_computed + hit == (320 - 1) // ALIGN * ALIGN
    assert load_async


def test_group_order_does_not_change_the_hit(geometry):
    """Sliding groups before the global group give the same hit."""
    specs = geometry.specs()
    reordered = [specs[1], specs[0], specs[2], specs[3]]
    rig = SchedulerRig(geometry, specs=reordered)
    tokens = prompt(5, 300)
    rig.serve(tokens)
    rig.evict_hbm()
    replay = rig.serve(tokens)
    (lookup,) = rig.lookups_of(replay)
    assert lookup[1:3] == (0, (300 - 1) // ALIGN * ALIGN)


@pytest.mark.parametrize("length", [1, 3, 4, 5, 12, 13, 64, 65, 100, 101, 128, 300])
def test_without_dcp_the_hit_ends_on_the_last_block_boundary(length):
    """DCP off: the alignment is one block and the hit ends on the last block boundary."""
    geometry = Geometry(dcp=1)
    rig = SchedulerRig(geometry, world_size=1, cpu_bytes_to_use=8 << 20)
    assert rig.connector.hit_alignment == geometry.block
    tokens = prompt(length, length)
    rig.serve(tokens)
    rig.evict_hbm()
    replay = rig.serve(tokens)
    expected = (length - 1) // geometry.block * geometry.block
    assert rig.lookups_of(replay) == [(replay.request_id, 0, expected, expected > 0)]



# ---------------------------------------------------------------- peek_host_hit


def _state(rig, request):
    status = rig.offloading._req_status[request.request_id]
    return (
        status.num_locally_computed_tokens,
        status.partial_tail_boundary,
        [list(state.block_ids) for state in status.group_states],
        set(status.transfer_jobs),
    )


@pytest.mark.parametrize("length", [31, 33, 100, 256, 257, 300, 400])
def test_peek_gives_the_hit_the_real_lookup_gives(geometry, length):
    """Same aligned hit as ``get_num_new_matched_tokens``, asked before the request is admitted."""
    rig = SchedulerRig(geometry, cpu_bytes_to_use=8 << 20)
    tokens = prompt(length, length)
    rig.serve(tokens)
    rig.evict_hbm()
    request = rig.new_request(tokens)
    peeked = rig.connector.peek_host_hit(request, 0)
    assert peeked == (length - 1) // ALIGN * ALIGN
    rig.run()
    (lookup,) = rig.lookups_of(request)
    assert lookup[2] == peeked


def test_peek_leaves_no_trace(geometry):
    """No lookup event, no change to the request's offload state, no failed-load flag consumed."""
    rig = SchedulerRig(geometry, cpu_bytes_to_use=8 << 20)
    tokens = prompt(3, 300)
    rig.serve(tokens)
    rig.evict_hbm()
    request = rig.new_request(tokens)
    before = _state(rig, request)
    stats_before = repr(rig.offloading.get_stats())
    for _ in range(3):
        assert rig.connector.peek_host_hit(request, 0) > 0
    assert _state(rig, request) == before
    assert rig.lookups_of(request) == []
    assert repr(rig.offloading.get_stats()) == stats_before
    assert request.request_id not in rig.connector._deferred_lookups()
    rig.connector._failed_load_requests().add(request.request_id)
    assert rig.connector.peek_host_hit(request, 0) == 0
    assert request.request_id in rig.connector._failed_load_requests()
    rig.connector._failed_load_requests().discard(request.request_id)
    # The real lookup is unchanged by the peeks.
    rig.run()
    (lookup,) = rig.lookups_of(request)
    assert lookup[2] == (300 - 1) // ALIGN * ALIGN


def test_peek_is_zero_on_a_miss_and_past_the_hbm_hit(geometry):
    rig = SchedulerRig(geometry, cpu_bytes_to_use=8 << 20)
    tokens = prompt(4, 300)
    rig.serve(tokens)
    rig.evict_hbm()
    other = rig.new_request(prompt(5, 300))
    assert rig.connector.peek_host_hit(other, 0) == 0
    request = rig.new_request(tokens)
    # With 64 tokens already computed in HBM, the host hit is what lies past them.
    assert rig.connector.peek_host_hit(request, 64) == (300 - 1) // ALIGN * ALIGN - 64
    # No room for a chunk past the computed tokens.
    assert rig.connector.peek_host_hit(request, 288) == 0


def test_peek_skips_requests_with_transfers_and_prefix_cache_opt_out(geometry):
    rig = SchedulerRig(geometry, cpu_bytes_to_use=8 << 20)
    tokens = prompt(6, 300)
    rig.serve(tokens)
    rig.evict_hbm()
    request = rig.new_request(tokens)
    assert rig.connector.peek_host_hit(request, 0) > 0
    rig.offloading._req_status[request.request_id].transfer_jobs.add(99)
    assert rig.connector.peek_host_hit(request, 0) == 0
    rig.offloading._req_status[request.request_id].transfer_jobs.clear()
    request.skip_reading_prefix_cache = True
    assert rig.connector.peek_host_hit(request, 0) == 0
    unknown = type("R", (), {"request_id": "nope", "skip_reading_prefix_cache": False})()
    assert rig.connector.peek_host_hit(unknown, 0) == 0


# ---------------------------------------------------------------- host version and touch


def _abort(rig, request):
    from vllm.v1.request import RequestStatus

    rig.scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)


def _fill_host(rig, seeds):
    """Serve prompts of 128 tokens, one per seed; returns the host chunks one takes."""
    manager = rig.manager
    start = manager._get_num_free_chunks()
    rig.serve(prompt(seeds[0], 128))
    cost = start - manager._get_num_free_chunks()
    for seed in seeds[1:]:
        rig.serve(prompt(seed, 128))
    return cost


def _host_scene(geometry, touch):
    """A is stored first, then B, then enough others to leave less than one prompt of
    room. A is touched (or not) while it is waiting to be served again; then one more
    prompt is stored and the host tier evicts its oldest chunks. Returns the host
    hits of A and B afterwards."""
    rig = SchedulerRig(geometry, cpu_bytes_to_use=1 << 20)
    manager = rig.manager
    cost = _fill_host(rig, [0, 1])
    seed = 2
    while manager._get_num_free_chunks() >= cost:
        rig.serve(prompt(seed, 128))
        seed += 1
    a2 = rig.new_request(prompt(0, 128))
    rig.evict_hbm()
    if touch:
        assert rig.connector.touch_host_hit(a2, 0) > 0
    _abort(rig, a2)
    rig.serve(prompt(seed, 128))  # stores one prompt more: evicts the oldest chunks
    rig.evict_hbm()
    return [
        rig.connector.peek_host_hit(rig.new_request(prompt(p, 128)), 0) for p in (0, 1)
    ]


def test_without_a_touch_the_oldest_host_chunks_go(geometry):
    hit_a, hit_b = _host_scene(geometry, touch=False)
    assert hit_a < 96 <= hit_b  # A, the oldest, lost chunks


def test_touched_host_hit_survives_the_eviction(geometry):
    hit_a, hit_b = _host_scene(geometry, touch=True)
    assert hit_a == 96 > hit_b  # B is now the oldest and lost chunks


def test_touch_changes_no_lookup_state(geometry):
    rig = SchedulerRig(geometry, cpu_bytes_to_use=8 << 20)
    tokens = prompt(3, 300)
    rig.serve(tokens)
    rig.evict_hbm()
    request = rig.new_request(tokens)
    before = _state(rig, request)
    stats_before = repr(rig.offloading.get_stats())
    assert rig.connector.touch_host_hit(request, 0) == (300 - 1) // ALIGN * ALIGN
    assert _state(rig, request) == before
    assert rig.lookups_of(request) == []
    assert repr(rig.offloading.get_stats()) == stats_before
    request.skip_reading_prefix_cache = True
    assert rig.connector.touch_host_hit(request, 0) == 0


def test_host_cache_version_moves_with_stores_and_not_with_peeks(geometry):
    rig = SchedulerRig(geometry, cpu_bytes_to_use=8 << 20)
    connector = rig.connector
    v0 = connector.host_cache_version
    assert connector.host_cache_version == v0
    tokens = prompt(7, 200)
    rig.serve(tokens)
    v1 = connector.host_cache_version
    assert v1 > v0
    rig.evict_hbm()
    request = rig.new_request(tokens)
    connector.peek_host_hit(request, 0)
    connector.touch_host_hit(request, 0)
    assert connector.host_cache_version == v1

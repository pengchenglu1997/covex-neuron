# SPDX-License-Identifier: Apache-2.0
"""Split KV block pool (VLLM_NEURON_KV_SPLIT_POOL=1): FP8 global layers and BF16 sliding layers
in separate block pools, byte ranges and buffers.

These tests run on CPU against the real vLLM 0.32 ``get_kv_cache_configs``, ``KVCacheManager``,
``BlockPool`` and the Neuron runner's ``initialize_kv_cache``. What they cannot show (the device
compiler on the new shapes, HBM at 0.82, the FP8 write-back under torch_xla) is listed in
contrib/models/ergo/README.md.

    VLLM_NEURON_CPU_MODE=1 pytest test/unit/vllm/test_split_kv_pool.py
"""

import copy
import importlib.util
import inspect
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1 import kv_cache_interface as kci
from vllm.v1.core import kv_cache_coordinator as kcc
from vllm.v1.core import kv_cache_manager as kcm
from vllm.v1.core import kv_cache_utils as kcu
from vllm.v1.request import Request

from vllm_neuron import envs as vllm_neuron_envs
from vllm_neuron.vllm.patches import split_kv_pool_patch as sp
from vllm_neuron.vllm.worker import neuron_model_runner as nmr


def _load(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location("_split_helper_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dcp_mod = _load("test_dcp_sliding_window")
skip_mod = _load("test_kv_cache_dtype_skip_layers")

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
PAGE = 8192
BID = 16 * PAGE  # bytes of one block id over the 16 layers of a group
DCP = 8
N_STOCK = 22092  # block ids of the 0.82 budget (the stock layout)
S_DEFAULT = 4600


# ------------------------------------------------------------------ helpers
def stock_config(n_ids=N_STOCK, max_model_len=524288):
    """vLLM's own config for ``n_ids`` block ids (the split-pool wrapper, when installed, is bypassed)."""
    fn = kcu.get_kv_cache_configs
    fn = getattr(fn, "__wrapped__", fn)
    engine = dcp_mod.engine_config()
    engine.model_config.max_model_len = engine.model_config.original_max_model_len = (
        max_model_len
    )
    (config,) = fn(engine, [dcp_mod.ergo_mixed_specs()], [n_ids * BID + 1000])
    return config


def split_config(sliding=S_DEFAULT, n_ids=N_STOCK):
    return sp.split_kv_cache_config(stock_config(n_ids), sliding)


def make_manager(config, enable_caching=True):
    return kcm.KVCacheManager(
        config,
        max_model_len=524288,
        scheduler_block_size=32 * DCP,
        hash_block_size=16,
        max_in_flight_tokens=4096,
        enable_caching=enable_caching,
        dcp_world_size=DCP,
    )


@pytest.fixture
def split_patch(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_POOL", "1")
    assert sp.apply_split_kv_pool_patch()
    yield
    sp.remove_split_kv_pool_patch()


@pytest.fixture(autouse=True)
def flag_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_KV_SPLIT_POOL", raising=False)
    monkeypatch.delenv("VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS", raising=False)
    monkeypatch.delenv("VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS", raising=False)


def new_request(i, n_prompt, tokens=None):
    from vllm.utils.hashing import sha256

    kcu.init_none_hash(sha256)
    hasher = kcu.get_request_block_hasher(16, sha256)
    if tokens is None:
        rnd = random.Random(i)
        tokens = [rnd.randrange(1, 200000) for _ in range(n_prompt)]
    return Request(
        request_id=f"r{i}",
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
        block_hasher=hasher,
    )


def prefill(kv, request, chunk=2048):
    """Admit ``request`` the way the scheduler does: prefix lookup, chunked prefill. None if refused."""
    blocks, n_hit = kv.get_computed_blocks(request)[:2]
    done = 0
    first = True
    while done + (n_hit if first else 0) < request.num_prompt_tokens:
        base = n_hit if first else 0
        n = min(chunk, request.num_prompt_tokens - done - base)
        out = kv.allocate_slots(
            request,
            n,
            n_hit if first else 0,
            blocks if first else None,
            full_sequence_must_fit=first,
        )
        if out is None:
            return None
        first = False
        done += base + n
        request.num_computed_tokens = done
    return request


def decode(kv, request, steps=4):
    for _ in range(steps):
        request.append_output_token_ids(7)
        if kv.allocate_slots(request, 1, 0, None) is None:
            return False
        request.num_computed_tokens += 1
    return True


def fill(kv, n_prompt, max_req=80):
    running = []
    for i in range(max_req):
        r = new_request(i, n_prompt)
        if prefill(kv, r) is None or not decode(kv, r):
            kv.free(r)
            return running, r
        running.append(r)
    return running, None


# ------------------------------------------------------------------ the config split
def test_split_config_layout_and_bytes():
    stock = stock_config()
    cfg = sp.split_kv_cache_config(stock, S_DEFAULT)
    g, s = N_STOCK - S_DEFAULT, S_DEFAULT
    assert (cfg.num_blocks, cfg.sliding_num_blocks) == (g, s) == (17492, 4600)
    assert cfg.sliding_group_ids == (0, 1, 2) and len(cfg.kv_cache_groups) == 4
    by_group = {}
    for tensor, n in zip(cfg.kv_cache_tensors, cfg.tensor_num_blocks):
        gid = next(
            i
            for i, grp in enumerate(cfg.kv_cache_groups)
            if tensor.layers[0] in grp.layer_names
        )
        by_group[gid] = (tensor, n)
    gt, gn = by_group[3]
    assert (
        gn == g
        and gt.layer_stride == g * PAGE
        and gt.size == 16 * g * PAGE
        and gt.offset == 0
    )
    for gid in (0, 1, 2):
        st, sn = by_group[gid]
        assert sn == s and st.layer_stride == s * PAGE and st.size == 16 * s * PAGE
        assert st.offset == 16 * g * PAGE  # after the global byte range
        assert st.block_stride == PAGE
    # one buffer per layer position and pool, disjoint byte ranges, the stock total bytes
    ranges = set()
    for ti, tensor in enumerate(cfg.kv_cache_tensors):
        for li in range(len(tensor.layers)):
            key = nmr._kv_buffer_identity(tensor, ti, li)
            ranges.add((key[1], tensor.layer_stride))
    assert len(ranges) == 32
    spans = sorted(ranges)
    for (o0, n0), (o1, _) in zip(spans, spans[1:]):
        assert o0 + n0 <= o1
    # the bytes of the stock layout (one tensor spans the 16 layers of one buffer set), no more
    assert (
        sum(n for _, n in ranges)
        == 16 * (g + s) * PAGE
        == stock.kv_cache_tensors[0].size
    )
    assert 16 * N_STOCK * PAGE == stock.kv_cache_tensors[0].size


def test_split_config_is_a_picklable_dataclass_subclass():
    cfg = split_config()
    for clone in (pickle.loads(pickle.dumps(cfg)), copy.deepcopy(cfg)):
        assert type(clone) is sp.SplitKVCacheConfig and sp.is_split_config(clone)
        assert clone == cfg
        assert (
            clone.num_blocks,
            clone.sliding_num_blocks,
            clone.sliding_group_ids,
        ) == (17492, 4600, (0, 1, 2))
        assert clone.tensor_num_blocks == cfg.tensor_num_blocks
        assert [t.layer_stride for t in clone.kv_cache_tensors] == [
            t.layer_stride for t in cfg.kv_cache_tensors
        ]
    # the engine core deep-copies the config for the scheduler
    scheduler_cfg = kcu.generate_scheduler_kv_cache_config([cfg])
    assert (
        type(scheduler_cfg) is sp.SplitKVCacheConfig
        and scheduler_cfg.sliding_num_blocks == 4600
    )
    assert not sp.is_split_config(stock_config())


@pytest.mark.parametrize("sliding", [0, 1, N_STOCK - 1, N_STOCK, N_STOCK + 5])
def test_split_config_refuses_pools_without_blocks(sliding):
    with pytest.raises(ValueError, match="at least 2 block ids"):
        sp.split_kv_cache_config(stock_config(), sliding)


def test_split_config_refuses_other_layouts():
    uniform = kci.FullAttentionSpec(
        block_size=32, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    cfg = kci.KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[kci.KVCacheGroupSpec(["a"], uniform)],
    )
    with pytest.raises(ValueError, match="both global and sliding"):
        sp.split_kv_cache_config(cfg, 10)
    bf16_global = stock_config()
    for group in bf16_global.kv_cache_groups:
        if not sp.is_sliding_spec(group.kv_cache_spec):
            group.kv_cache_spec = kci.FullAttentionSpec(
                block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
            )
    with pytest.raises(ValueError, match="FP8 global groups"):
        sp.split_kv_cache_config(bf16_global, 100)
    with pytest.raises(ValueError, match="already split"):
        sp.split_kv_cache_config(split_config(), 100)


def test_sliding_rule_matches_the_real_manager(patched):
    specs = [
        g.kv_cache_spec
        for g in stock_config().kv_cache_groups
        if sp.is_sliding_spec(g.kv_cache_spec)
    ]
    assert sp.sliding_ids_per_decode_seq(specs) == 102
    assert sp.sliding_ids_per_prefill(specs, 4096) == 867
    assert sp.sliding_blocks_rule(specs, 4096, 32, 1) == 4131
    assert sp.sliding_blocks_rule(specs, 4096, 32, 2) == 4131 + 867
    # the manager's own numbers: ids a decoding 125K-token request holds, and the ids that admit it
    kv = make_manager(split_config())
    running, _ = fill(kv, 125_000, max_req=1)
    # 3 sliding groups x 34 ids (32 for the window, 2 more) after the prefill and four decode steps
    assert [len(set(b)) for b in kv.get_block_ids(running[0].request_id)] == [
        34,
        34,
        34,
        489,
    ]
    fresh = new_request(99, 125_000)
    coordinator = kv.coordinator
    coordinator.get_num_blocks_to_allocate(
        fresh.request_id,
        125_000,
        kv.empty_kv_cache_blocks.blocks,
        0,
        0,
        0,
        125_000,
        apply_admission_cap=True,
        prefill_end=125_000,
    )
    assert coordinator.last_pool_need[1] == 867


# ------------------------------------------------------------------ admission numbers (real KVCacheManager)
@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_POOL", "1")
    assert sp.apply_split_kv_pool_patch()
    yield
    sp.remove_split_kv_pool_patch()


@pytest.mark.parametrize("sliding, want", [(4131, 33), (4600, 35), (5000, 34)])
def test_admission_numbers_125k(patched, sliding, want):
    kv = make_manager(split_config(sliding))
    assert type(kv.coordinator).__name__ == "TwoPoolHybridCoordinator"
    running, refused = fill(kv, 125_000)
    assert len(running) == want and refused is not None
    g_free, s_free = kv.coordinator.get_num_free_blocks_by_pool()
    # a 125K request holds 489 global ids and 34 per sliding group
    assert [len(set(b)) for b in kv.get_block_ids(running[0].request_id)] == [
        34,
        34,
        34,
        489,
    ]
    assert g_free == kv.block_pool.num_gpu_blocks - 1 - 489 * len(running)
    # the stock one-pool layout at its measured size (MEM 0.76, separate_fp8: 10,295 ids) admits fewer
    stock_running, _ = fill(make_manager(stock_config(10295)), 125_000)
    assert len(stock_running) == 16 < want


def test_global_tokens_and_concurrency(patched):
    cfg = split_config()
    assert cfg.num_blocks * 32 * DCP == 17492 * 256 == 4_477_952
    vllm_config = dcp_mod.engine_config()
    required = {
        gid: -(-g.kv_cache_spec.max_memory_usage_bytes(vllm_config) // PAGE)
        for gid, g in enumerate(cfg.kv_cache_groups)
    }
    assert required[3] == 2048
    conc = kcu.get_max_concurrency_for_kv_cache_config(vllm_config, cfg)
    assert conc == pytest.approx(
        min(17492 / 2048, 4600 / sum(required[i] for i in (0, 1, 2)))
    )
    # a stock config keeps vLLM's own number: all groups charged to the one pool
    stock = stock_config()
    assert kcu.get_max_concurrency_for_kv_cache_config(
        vllm_config, stock
    ) == pytest.approx(22092 / sum(required.values()))
    assert kcu.get_kv_cache_capacity(vllm_config, cfg)[0] == int(conc * 524288)


def test_pool_exhaustion_refuses_in_the_sliding_pool_and_preemption_recovers(patched):
    # S small: the sliding pool runs out first while the global pool is nearly empty.
    kv = make_manager(split_config(sliding=1300))
    running, refused = fill(kv, 125_000)
    g_free, s_free = kv.coordinator.get_num_free_blocks_by_pool()
    assert refused is not None and len(running) == 5
    assert g_free > 18_000 and s_free < 867  # global has room, sliding is the shortfall
    # the refusal is allocate_slots returning None (the sentinel count), not an exception
    probe = new_request(500, 125_000)
    assert prefill(kv, probe) is None
    need_global, need_sliding = kv.coordinator.last_pool_need
    assert need_sliding == 867 > s_free and need_global <= g_free
    kv.free(probe)
    # preempt (free) the two oldest running requests, as the scheduler does: the request fits
    kv.free(running[0])
    kv.free(running[1])
    retry = new_request(501, 125_000)
    assert prefill(kv, retry) is not None
    # everything freed: both pools are whole again
    for r in running[2:] + [retry]:
        kv.free(r)
    assert kv.coordinator.get_num_free_blocks_by_pool() == (
        kv.block_pool.num_gpu_blocks - 1,
        1299,
    )


def test_pool_exhaustion_in_the_global_pool(patched):
    kv = make_manager(split_config(sliding=20_000))  # G = 2,092: four requests of 489
    running, refused = fill(kv, 125_000)
    g_free, s_free = kv.coordinator.get_num_free_blocks_by_pool()
    assert len(running) == 4 and refused is not None
    assert g_free < 489 and s_free > 19_000
    kv.free(running.pop(0))
    again = new_request(600, 125_000)
    assert prefill(kv, again) is not None


# ------------------------------------------------------------------ prefix cache
def test_prefix_cache_hit_across_both_pools(patched):
    kv = make_manager(split_config())
    tokens = [random.Random(7).randrange(1, 200000) for _ in range(20_000)]
    a = prefill(kv, new_request(1, 0, tokens=list(tokens)))
    assert a is not None
    kv.free(a)
    b = new_request(2, 0, tokens=list(tokens))
    blocks, n_hit = kv.get_computed_blocks(b)[:2]
    assert n_hit > 0 and n_hit % 256 == 0
    sliding_pool, main_pool = kv.coordinator.sliding_pool, kv.block_pool
    for gid, group_blocks in enumerate(blocks.blocks):
        real = [blk for blk in group_blocks if not blk.is_null]
        assert real, gid
        want = sliding_pool if gid in (0, 1, 2) else main_pool
        assert all(blk.pool is want for blk in real), gid
    assert kv.allocate_slots(b, b.num_prompt_tokens - n_hit, n_hit, blocks) is not None
    # the hit blocks are really shared, not copied
    ids_a = {blk.block_id for blk in blocks.blocks[3]}
    assert ids_a <= {blk.block_id for blk in kv.coordinator.get_blocks(b.request_id)[3]}
    kv.free(b)
    # the prefix cache of both pools resets
    assert kv.reset_prefix_cache()
    c = new_request(3, 0, tokens=list(tokens))
    assert kv.get_computed_blocks(c)[1] == 0


def test_no_prefix_cache_coordinator(patched):
    kv = make_manager(split_config(), enable_caching=False)
    assert type(kv.coordinator).__name__ == "TwoPoolNoPrefixCoordinator"
    running, refused = fill(kv, 125_000, max_req=3)
    assert len(running) == 3
    for r in running:
        kv.free(r)
    assert kv.coordinator.get_num_free_blocks_by_pool() == (17491, 4599)


# ------------------------------------------------------------------ install and flag off
def test_flag_off_installs_nothing_and_changes_nothing(monkeypatch):
    before = (
        kcu.get_kv_cache_configs,
        kcu.get_max_concurrency_for_kv_cache_config,
        kcm.get_kv_cache_coordinator,
    )
    assert not sp.split_pool_enabled()
    assert sp.apply_split_kv_pool_patch() is False
    from vllm_neuron.vllm import patches

    assert "apply_split_kv_pool_patch()" in inspect.getsource(patches.apply_patches)
    after = (
        kcu.get_kv_cache_configs,
        kcu.get_max_concurrency_for_kv_cache_config,
        kcm.get_kv_cache_coordinator,
    )
    assert before == after
    cfg = stock_config()
    kv = make_manager(cfg)
    assert type(kv.coordinator) is kcc.HybridKVCacheCoordinator
    assert not hasattr(kv.coordinator, "sliding_pool")
    assert not sp.is_split_config(cfg)
    assert sp.tensor_num_blocks(cfg, 0) == cfg.num_blocks


def test_flag_off_after_install_returns_the_stock_config(patched, monkeypatch):
    vllm_config = vllm_config_for_split()
    on = kcu.get_kv_cache_configs(
        vllm_config, [dcp_mod.ergo_mixed_specs()], [N_STOCK * BID + 1000]
    )
    assert sp.is_split_config(on[0]) and on[0].num_blocks == N_STOCK - S_DEFAULT
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_POOL", "0")
    off = kcu.get_kv_cache_configs(
        vllm_config, [dcp_mod.ergo_mixed_specs()], [N_STOCK * BID + 1000]
    )
    assert not sp.is_split_config(off[0]) and off[0].num_blocks == N_STOCK
    # the same objects the unpatched function returns
    original = kcu.get_kv_cache_configs.__wrapped__
    assert (
        original(vllm_config, [dcp_mod.ergo_mixed_specs()], [N_STOCK * BID + 1000])[0]
        == off[0]
    )


def test_compile_cache_key_only_changes_when_the_flag_is_on(monkeypatch):
    from vllm_neuron.vllm import inductor_cache

    cfg = SimpleNamespace(cache_config=SimpleNamespace(gpu_memory_utilization=0.82))
    off = inductor_cache._kv_cache_sizing(cfg)
    assert set(off) == {
        "gpu_memory_utilization",
        "num_gpu_blocks_override",
        "kv_cache_memory_bytes",
        "kv_cap_fraction",
        "kv_headroom_gib",
    }
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_POOL", "1")
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS", "4000")
    on = inductor_cache._kv_cache_sizing(cfg)
    assert on == {**off, "kv_split_sliding_blocks": 4000}


def vllm_config_for_split(**overrides):
    cfg = dcp_mod.engine_config()
    cfg.cache_config.cache_dtype = "fp8_e4m3"
    cfg.cache_config.kv_cache_dtype_skip_layers = ["sliding_window"]
    cfg.scheduler_config.max_num_seqs = 32
    cfg.kv_transfer_config = None
    cfg.speculative_config = None
    cfg.use_v2_model_runner = False
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_capacity_log_line(patched, monkeypatch):
    lines = []
    monkeypatch.setattr(sp.logger, "info", lambda msg, *a, **k: lines.append(msg % a))
    warnings = []
    monkeypatch.setattr(
        sp.logger, "warning", lambda msg, *a, **k: warnings.append(msg % a)
    )
    out = sp.split_kv_cache_configs(vllm_config_for_split(), [stock_config()])
    assert sp.is_split_config(out[0])
    (line,) = [l for l in lines if l.startswith("KV split pool")]
    for want in (
        "global G=17492",
        "sliding S=4600",
        "Global tokens=4477952",
        "Sliding ids=4600",
        "102 per decoding sequence",
        "867 per prefill",
        "= 4131",
    ):
        assert want in line, (want, line)
    assert not warnings
    # S below the rule warns; more concurrent prefills raise the rule
    sp.split_kv_cache_configs(
        vllm_config_for_split(), [stock_config()], sliding_blocks=4000
    )
    assert warnings and "below the rule (4131)" in warnings[-1]
    warnings.clear()
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS", "2")
    sp.split_kv_cache_configs(vllm_config_for_split(), [stock_config()])
    assert warnings and "below the rule (4998)" in warnings[-1]


def test_pool_must_hold_one_max_length_sequence():
    vllm_config = vllm_config_for_split()
    with pytest.raises(ValueError, match="global pool .* cannot hold one sequence"):
        sp.split_kv_cache_configs(
            vllm_config, [stock_config()], sliding_blocks=N_STOCK - 100
        )
    with pytest.raises(ValueError, match="sliding pool .* cannot hold one sequence"):
        sp.split_kv_cache_configs(vllm_config, [stock_config()], sliding_blocks=20)


# ------------------------------------------------------------------ refusals
def other_connector():
    """A KV transfer config of a connector the split pool does not cover (NIXL)."""
    return SimpleNamespace(kv_connector="NixlConnector", kv_connector_extra_config={})


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"kv_transfer_config": other_connector()}, "CPU offloading connector"),
        ({"use_v2_model_runner": True}, "Model Runner V1"),
        ({"speculative_config": object()}, "speculative"),
    ],
)
def test_platform_refuses_unsupported_configs(overrides, match):
    with pytest.raises(ValueError, match=match):
        sp.validate_split_pool_config(vllm_config_for_split(**overrides))


@pytest.mark.parametrize(
    "dtype, skip", [("auto", ["sliding_window"]), ("fp8_e4m3", []), ("fp8_e4m3", None)]
)
def test_platform_refuses_without_fp8_global_bf16_sliding(dtype, skip):
    cfg = vllm_config_for_split()
    cfg.cache_config.cache_dtype = dtype
    cfg.cache_config.kv_cache_dtype_skip_layers = skip
    with pytest.raises(ValueError, match="kv-cache-dtype-skip-layers sliding_window"):
        sp.validate_split_pool_config(cfg)


def test_platform_hook(monkeypatch):
    from vllm_neuron.vllm.platform import NeuronPlatform

    NeuronPlatform._validate_split_kv_pool(
        vllm_config_for_split(kv_transfer_config=other_connector())
    )  # flag off: no-op
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_POOL", "1")
    with pytest.raises(ValueError, match="CPU offloading connector"):
        NeuronPlatform._validate_split_kv_pool(
            vllm_config_for_split(kv_transfer_config=other_connector())
        )
    NeuronPlatform._validate_split_kv_pool(vllm_config_for_split())


def test_bad_sliding_blocks_env(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS", "many")
    with pytest.raises(ValueError, match="not an integer"):
        sp.requested_sliding_blocks()
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS", "1")
    with pytest.raises(ValueError, match="at least 2"):
        sp.requested_sliding_blocks()
    # 0 is invalid, in the one parser that vllm_neuron.envs also uses
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS", "0")
    with pytest.raises(ValueError, match="at least 2"):
        sp.requested_sliding_blocks()
    with pytest.raises(ValueError, match="at least 2"):
        _ = vllm_neuron_envs.VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS", "4000")
    assert (
        vllm_neuron_envs.VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS
        == sp.requested_sliding_blocks()
        == 4000
    )
    monkeypatch.delenv("VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS")
    assert sp.requested_sliding_blocks() == 4600
    assert vllm_neuron_envs.VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS == 4600


def test_v2_runner_refuses_the_split_config():
    from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2

    cfg = split_config()
    with pytest.raises(RuntimeError, match="only on Neuron Model Runner V1"):
        NeuronModelRunnerV2.initialize_kv_cache(SimpleNamespace(), cfg)


# ------------------------------------------------------------------ the runner binding
SMALL_IDS, SMALL_S = 1200, 900


def small_split_config():
    return sp.split_kv_cache_config(
        stock_config(SMALL_IDS, max_model_len=4096), SMALL_S
    )


def init_split_runner(monkeypatch, config=None):
    runner = skip_mod.init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(
        config if config is not None else small_split_config()
    )
    return runner, caches


def test_runner_binds_each_dtype_on_its_own_buffers(monkeypatch):
    runner, caches = init_split_runner(monkeypatch)
    cfg = runner.kv_cache_config
    g, s = SMALL_IDS - SMALL_S, SMALL_S
    assert len(caches) == 64
    storages = {}
    for name, tensors in caches.items():
        for t in tensors:
            storages.setdefault(t.untyped_storage().data_ptr(), set()).add(t.dtype)
    # every storage object holds one dtype: no two graph inputs share bytes with different dtypes
    assert all(len(d) == 1 for d in storages.values())
    for typed in runner._kv_cache_full_tensors.values():
        assert storages[typed.untyped_storage().data_ptr()] == {typed.dtype}
    fp8_ptrs = {p for p, d in storages.items() if d == {FP8}}
    bf16_ptrs = {p for p, d in storages.items() if d == {BF16}}
    assert (len(fp8_ptrs), len(bf16_ptrs)) == (16, 16)
    # byte ranges of the 32 buffers never overlap
    spans = {}
    for tensors in caches.values():
        for t in tensors:
            st = t.untyped_storage()
            spans[st.data_ptr()] = st.nbytes()
    ordered = sorted(spans.items())
    for (p0, n0), (p1, _) in zip(ordered, ordered[1:]):
        assert p0 + n0 <= p1
    assert sorted(spans.values()) == sorted([s * PAGE] * 16 + [g * PAGE] * 16)
    # shapes: global FP8 packed K at G blocks, sliding BF16 at S blocks
    gk, gv = caches["layers.3.self_attn"]
    sk, sv = caches["layers.0.self_attn"]
    assert (gk.shape, gk.dtype) == ((g, 1, 16, 128, 2), FP8) and (
        gv.shape,
        gv.dtype,
    ) == ((g, 1, 32, 128), FP8)
    assert (sk.shape, sk.dtype) == ((s, 1, 16, 128), BF16) and sv.shape == (
        s,
        1,
        16,
        128,
    )
    # no carrier: no uint8 views, nothing for the model to bitcast
    assert not getattr(runner.model, "_kv_cache_views", {})
    assert all(t.dtype in (FP8, BF16) for tensors in caches.values() for t in tensors)
    # the three sliding groups of one layer position share one BF16 buffer, the FP8 layers have their own
    assert (
        caches["layers.0.self_attn"][0]
        is caches["layers.1.self_attn"][0]
        is caches["layers.2.self_attn"][0]
    )
    assert caches["layers.4.self_attn"][0] is not caches["layers.0.self_attn"][0]
    assert cfg.num_blocks == g


def test_fp8_buffers_are_allocated_as_uint8(monkeypatch):
    """An FP8-only buffer is allocated as uint8 and viewed as FP8; a BF16 one stays int8."""
    real_zeros = torch.zeros
    allocated = []

    def recording_zeros(*args, **kwargs):
        if kwargs.get("dtype") in (torch.uint8, torch.int8):
            allocated.append((args[0], kwargs["dtype"]))
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", recording_zeros)
    init_split_runner(monkeypatch)
    g, s = SMALL_IDS - SMALL_S, SMALL_S
    by_size = {}
    for span, dtype in allocated:
        by_size.setdefault(span, []).append(dtype)
    assert by_size[g * PAGE] == [torch.uint8] * 16
    assert by_size[s * PAGE] == [torch.int8] * 16


def test_sliding_managers_use_the_null_block_of_their_pool(patched):
    kv = make_manager(split_config())
    coordinator = kv.coordinator
    running, _ = fill(kv, 125_000, max_req=1)
    sliding_ids = set(coordinator.kv_cache_config.sliding_group_ids)
    assert (
        sliding_ids
        and coordinator.sliding_pool.null_block is not coordinator.block_pool.null_block
    )
    for gid, manager in enumerate(coordinator.single_type_managers):
        pool = (
            coordinator.sliding_pool if gid in sliding_ids else coordinator.block_pool
        )
        assert manager.block_pool is pool
        assert manager._null_block is pool.null_block
        # a decoding 125K-token request has skipped blocks in every sliding group, each the pool's null block
        blocks = manager.req_to_blocks[running[0].request_id]
        nulls = [b for b in blocks if b.is_null]
        if gid in sliding_ids:
            assert nulls and all(b is pool.null_block for b in nulls)


def test_runner_writes_stay_in_their_pool(monkeypatch):
    _, caches = init_split_runner(monkeypatch)
    gk, _ = caches["layers.3.self_attn"]
    sk, _ = caches["layers.0.self_attn"]
    sk[5].fill_(1.0)
    gk.view(torch.uint8)[7].fill_(0x38)
    # In the shared layout id 7 of the FP8 view and id 7 of the BF16 view are the same bytes;
    # here they are different buffers.
    assert sk[7].eq(0).all() and gk.view(torch.uint8)[5].eq(0).all()
    assert sk[5].eq(1.0).all() and gk.view(torch.uint8)[7].eq(0x38).all()


def test_runner_refuses_a_connector_with_the_split_config(monkeypatch):
    monkeypatch.setattr(nmr, "has_kv_transfer_group", lambda: True)
    runner = skip_mod.init_runner(monkeypatch)
    runner.vllm_config.kv_transfer_config = other_connector()
    with pytest.raises(RuntimeError, match="CPU offloading connector"):
        runner.initialize_kv_cache(small_split_config())


def test_runner_accepts_the_covered_connector_with_the_split_config(monkeypatch):
    """The CPU offloading connector is covered: the split binding goes through (no connector is started here)."""
    monkeypatch.setattr(nmr, "has_kv_transfer_group", lambda: True)
    runner = skip_mod.init_runner(monkeypatch)
    runner.vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=sp.SPLIT_POOL_CONNECTOR, kv_connector_extra_config={}
    )
    runner.vllm_config.parallel_config.decode_context_parallel_size = DCP
    registered = []
    monkeypatch.setattr(
        nmr,
        "get_kv_transfer_group",
        lambda: SimpleNamespace(register_kv_caches=registered.append),
    )
    caches = runner.initialize_kv_cache(small_split_config())
    assert caches["layers.3.self_attn"][0].shape[0] == SMALL_IDS - SMALL_S
    assert len(registered) == 1 and set(registered[0]) >= set(caches)


def test_runner_stock_config_keeps_the_old_binding(monkeypatch):
    """Flag off: the stock config binds exactly as before (carrier and all)."""
    runner = skip_mod.init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(stock_config(SMALL_IDS, 4096))
    assert runner.model._kv_cache_views  # FP8 layers on the uint8 carrier
    gk, _ = caches["layers.3.self_attn"]
    sk, _ = caches["layers.0.self_attn"]
    assert gk.dtype == torch.uint8 and gk.shape[0] == SMALL_IDS == sk.shape[0]
    assert gk.untyped_storage().data_ptr() == sk.untyped_storage().data_ptr()


# ------------------------------------------------------------------ the compiled graph
def test_aot_accepts_16_fp8_and_16_bf16_mutable_inputs(monkeypatch):
    _, caches = init_split_runner(monkeypatch)
    distinct, seen = [], set()
    for tensors in caches.values():
        for t in tensors:
            if (
                id(t) not in seen
            ):  # the 3 sliding layers of a position share their tensors
                seen.add(id(t))
                distinct.append(t)
    fp8 = [t for t in distinct if t.dtype == FP8]
    bf16 = [t for t in distinct if t.dtype == BF16]
    assert (len(fp8), len(bf16)) == (
        32,
        32,
    )  # K and V of 16 FP8 layers; K and V of 16 BF16 buffers
    idx = torch.tensor([3, 11])

    def step(idx, *tensors):
        for c in tensors:
            if c.dtype == FP8:
                c.index_put_((idx,), torch.full((2,) + tuple(c.shape[1:]), 0.5).to(FP8))
            else:
                c.index_put_(
                    (idx,), torch.full((2,) + tuple(c.shape[1:]), 2.0, dtype=BF16)
                )
        return idx.sum()

    torch._dynamo.reset()
    torch.compile(step, backend="aot_eager", fullgraph=True)(idx, *distinct)
    for c in distinct:
        want = 0.5 if c.dtype == FP8 else 2.0
        assert (
            c[3].float().eq(want).all()
            and c[11].float().eq(want).all()
            and not c[4].float().any()
        )


def test_control_shared_bytes_with_two_dtypes_is_refused_by_aot():
    from torch._functorch.aot_autograd import aot_function

    raw = torch.zeros(2 * 64 * PAGE, dtype=torch.int8)
    fp8 = raw.view(FP8).view(2, 128, 1, 32, 128)[0]
    bf16 = raw.view(BF16).view(2, 128, 1, 16, 128)[0]

    def step(a, b):
        a[1, :, 0, :] = 1
        b[2, :, 0, :] = 1
        return a.float().sum()

    f = aot_function(
        step,
        fw_compiler=lambda gm, ex: gm.forward,
        bw_compiler=lambda gm, ex: gm.forward,
    )
    with pytest.raises(Exception, match="views with different dtypes"):
        f(fp8, bf16)


def test_ergo_attention_writes_through_a_two_dtype_tiny_model(monkeypatch):
    """The model's own write path (packed FP8 global, BF16 sliding) on the buffers the runner
    binds, 16 global and 16 sliding layer positions in one dynamo fullgraph."""
    import torch.nn as nn
    from ergo_neuron.model import ErgoAttention

    _, caches = init_split_runner(monkeypatch)

    def attention(name, packed):
        k, v = caches[name]
        a = ErgoAttention.__new__(ErgoAttention)
        nn.Module.__init__(a)
        a._kv_view = None
        a.k_cache, a.v_cache = k, v
        a.fp8_packed = packed
        a.num_kv_heads_per_rank = 1
        a.head_dim = 128
        a.k_scale = torch.ones(1, 1, dtype=BF16)
        a.v_scale = torch.ones(1, 1, dtype=BF16)
        return a

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.globals = nn.ModuleList(
                attention(f"layers.{4 * i + 3}.self_attn", True) for i in range(16)
            )
            self.sliding = nn.ModuleList(
                attention(f"layers.{4 * i}.self_attn", False) for i in range(16)
            )

        def forward(self, slot_g, slot_s, kn, vn):
            for a in self.globals:
                a._write_kv(kn, vn, slot_g, 32)
            for a in self.sliding:
                a._write_kv(kn, vn, slot_s, 16)
            return slot_g.sum()

    model = Tiny()
    kn = torch.full((2, 1, 128), 0.5, dtype=BF16)
    vn = torch.full((2, 1, 128), 0.25, dtype=BF16)
    slot_g = torch.tensor([5 * 32 + 0, 5 * 32 + 1])  # block 5, positions 0, 1
    slot_s = torch.tensor([7 * 16 + 0, 7 * 16 + 1])
    torch._dynamo.reset()
    torch.compile(model, backend="aot_eager", fullgraph=True)(slot_g, slot_s, kn, vn)
    for a in model.globals:
        assert (
            a.v_cache[5, 0, 0].float().eq(0.25).all() and not a.v_cache[7].float().any()
        )
    for a in model.sliding:
        assert (
            a.v_cache[7, 0, 0].float().eq(0.25).all() and not a.v_cache[5].float().any()
        )
        assert a.k_cache[7, 0, 1].float().eq(0.5).all()


# ------------------------------------------------------------------ scheduler accounting
def scheduler_stub(kv):
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    stub = SimpleNamespace(kv_cache_manager=kv, waiting_order="fcfs")
    stub._free_kv_blocks = lambda: NeuronScheduler._free_kv_blocks(stub)
    stub._note_prefill_refusal = lambda *a: NeuronScheduler._note_prefill_refusal(
        stub, *a
    )
    stub._prefill_waits_for_kv_blocks = lambda: (
        NeuronScheduler._prefill_waits_for_kv_blocks(stub)
    )
    stub._refused_prefill = None
    stub._refused_prefill_need = None
    stub._prefill_refusal_warned = False
    stub._failed_kv_allocation = None
    stub.running = [object()]
    return stub


NEED_SLIDING_125K = 867


def test_scheduler_counts_both_pools(patched):
    kv = make_manager(split_config(sliding=1300))
    stub = scheduler_stub(kv)
    assert stub._free_kv_blocks() == (kv.block_pool.get_num_free_blocks(), 1299)
    # fill the sliding pool, then record a refused prefill: its need names the sliding shortfall
    running, refused = fill(kv, 125_000)
    free = stub._free_kv_blocks()
    assert len(free) == 2
    r = new_request(900, 125_000)
    assert prefill(kv, r) is None
    stub._failed_kv_allocation = (r, None)
    output = SimpleNamespace(total_num_scheduled_tokens=0)
    stub._note_prefill_refusal(running, output)
    need = stub._refused_prefill_need
    assert need[1] > free[1] and need[0] <= free[0] + 1
    # the split branch: the sliding need is the coordinator's own count, not free + 1
    assert need[1] == NEED_SLIDING_125K
    r.status = __import__(
        "vllm.v1.request", fromlist=["RequestStatus"]
    ).RequestStatus.WAITING
    stub._refused_prefill = r
    assert stub._prefill_waits_for_kv_blocks()
    # a running request finishes and frees its sliding ids: the prefill stops waiting
    for done in running:
        kv.free(done)
    assert not stub._prefill_waits_for_kv_blocks()


def test_scheduler_logs_free_sliding_ids_once_a_minute(patched, monkeypatch):
    from vllm_neuron.vllm.core import scheduler as sched_mod
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    kv = make_manager(split_config(1300))
    clock = [100.0]
    stub = SimpleNamespace(kv_cache_manager=kv, _clock=lambda: clock[0])
    lines = []
    monkeypatch.setattr(
        sched_mod.logger, "info", lambda msg, *a, **k: lines.append(msg % a)
    )
    for now in (100.0, 110.0, 159.0, 161.0):
        clock[0] = now
        NeuronScheduler._log_split_pool_free(stub)
    assert len(lines) == 2
    assert "sliding 1299 of 1299" in lines[0]


def test_scheduler_without_the_split_has_one_pool():
    kv = make_manager(stock_config())
    assert scheduler_stub(kv)._free_kv_blocks() == (
        kv.block_pool.get_num_free_blocks(),
    )


# ------------------------------------------------- DCP interleave next to a connector
def test_connector_interleave_check_accepts_the_default_only_with_the_split_pool():
    """The runner is built before the worker defaults the interleave; the split pool cannot set it explicitly."""
    check = nmr.check_dcp_interleave_with_connector
    check(32, 32, False)  # explicit and equal: always fine
    check(32, 32, True)
    check(1, 32, True)  # the upstream default, split pool: the worker sets it to the block size later
    with pytest.raises(AssertionError, match="requires --cp-kv-cache-interleave-size=32"):
        check(1, 32, False)  # flag off: the strict check, as before
    with pytest.raises(AssertionError, match="requires --cp-kv-cache-interleave-size=32"):
        check(16, 32, True)  # another explicit value is still refused

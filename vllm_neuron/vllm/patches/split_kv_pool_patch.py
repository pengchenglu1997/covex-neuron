# SPDX-License-Identifier: Apache-2.0
"""Split KV block pool: FP8 global layers and BF16 sliding layers in separate pools.

Off by default. ``VLLM_NEURON_KV_SPLIT_POOL=1`` turns it on, and with it off nothing here
is installed, so the stock path is untouched.

Why
---
vLLM's hybrid KV cache manager has one pool of block ids, and every group (the global
group and the sliding groups) draws from it. One block id then names one page in every
layer, and the buffer of a layer position holds the pages of all groups. With FP8 global
layers and BF16 sliding layers (``--kv-cache-dtype-skip-layers sliding_window``) the two
dtypes sit in the same bytes. A compiled graph may not take two mutated inputs of
different dtypes over one storage object, so the runner binds the FP8 layers on a
carrier (a second buffer). The carrier costs bytes that vLLM's budget does not count, so
the memory fraction had to be lowered and the global capacity fell.

What
----
The global groups and the sliding groups get their own block pools, their own byte
ranges, and their own buffers. No byte is shared between dtypes, so no carrier is needed
and the runner binds the FP8 buffers directly.

* ``split_kv_cache_config`` runs on the result of ``get_kv_cache_configs``. The stock
  config has N block ids (the memory budget divided by the bytes of one id over all
  layers). The split has S sliding ids and G = N - S global ids. Global tensors get
  ``layer_stride = G * page`` and sliding tensors ``layer_stride = S * page``, at
  disjoint byte offsets. The total bytes are the stock bytes.
* ``TwoPoolHybridCoordinator`` gives the managers of the sliding groups a second
  ``BlockPool`` of S ids. vLLM compares the block count of an allocation with the free
  blocks of ``KVCacheManager.block_pool`` (the global pool) only. A sliding shortfall is
  turned into an impossible count (the global pool size plus one: the same sentinel
  vLLM's Mamba manager returns), so ``allocate_slots`` returns None and the scheduler
  preempts, exactly as for a global shortfall.
* ``evict_blocks`` and ``take_events`` of ``KVCacheManager`` act on the global pool only.
  Both exist for KV connectors (a failed load evicts the blocks it asked for; events go
  to external indexes). The split refuses every connector, so ``evict_blocks`` has no
  caller, and the block ids of two pools would be ambiguous in an event. The sliding pool
  therefore emits no events. Prefix caching works in both pools; ``reset_prefix_cache``
  resets both.
* The scheduler capacity numbers (maximum concurrency, ``_free_kv_blocks``) are
  pool-aware.

Sizing S
--------
S is static (``VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS``, default 4,600). A sliding group
keeps about ``window / block + 2`` ids per running sequence, and a prefill chunk in
flight needs ``(max_in_flight_tokens + window) / block + 1`` ids per sliding group.
For Ergo (3 sliding groups, window 512, block 16, 4,096 in flight tokens):

    S >= max_num_seqs * 102 + 867 * concurrent_prefills
       = 32 * 102 + 867 = 4,131 for 32 sequences and one prefill in flight.

The default 4,600 adds a margin of 469 ids. For one more prefill that runs at the same
time, add 867 ids. The start-up log prints the rule and warns when S is below it.
``VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS`` tells the check how many prefills to count.

Refused
-------
Any KV connector (CPU offloading, NIXL), Model Runner V2, speculative decoding, and any
model without exactly one dtype per pool (FP8 global, BF16 sliding).
"""

from __future__ import annotations

import dataclasses
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

ENV_SPLIT_POOL = "VLLM_NEURON_KV_SPLIT_POOL"
ENV_SLIDING_BLOCKS = "VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS"
ENV_CONCURRENT_PREFILLS = "VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS"
DEFAULT_SLIDING_BLOCKS = 4600

_TRUE = {"1", "true", "yes", "on"}
_PATCH_MARK = "_vllm_neuron_split_kv_pool"


def split_pool_enabled() -> bool:
    """True when ``VLLM_NEURON_KV_SPLIT_POOL`` asks for the split pool."""
    return os.environ.get(ENV_SPLIT_POOL, "0").strip().lower() in _TRUE


def requested_sliding_blocks() -> int:
    """S from ``VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS`` (default 4,600)."""
    raw = os.environ.get(ENV_SLIDING_BLOCKS)
    if raw is None or not raw.strip():
        return DEFAULT_SLIDING_BLOCKS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{ENV_SLIDING_BLOCKS}={raw!r} is not an integer") from exc
    if value < 2:
        raise ValueError(f"{ENV_SLIDING_BLOCKS}={value} must be at least 2")
    return value


def _concurrent_prefills() -> int:
    raw = os.environ.get(ENV_CONCURRENT_PREFILLS)
    if raw is None or not raw.strip():
        return 1
    value = int(raw)
    if value < 0:
        raise ValueError(f"{ENV_CONCURRENT_PREFILLS}={value} must not be negative")
    return value


# ------------------------------------------------------------------------------ config


def _spec_of(group) -> Any:
    """The per-layer spec of a group (a uniform-type group wraps one spec per layer)."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = next(iter(spec.kv_cache_specs.values()))
    return spec


def is_sliding_spec(spec) -> bool:
    from vllm.v1.kv_cache_interface import SlidingWindowSpec

    return isinstance(spec, SlidingWindowSpec)


def _make_config_class():
    from vllm.v1.kv_cache_interface import KVCacheConfig

    @dataclass
    class SplitKVCacheConfig(KVCacheConfig):
        """A ``KVCacheConfig`` whose sliding groups have their own block pool.

        ``num_blocks`` is G, the block count of the global pool, so everything that
        reads it (the scheduler's main pool, ``vllm_config.cache_config.num_gpu_blocks``)
        sees the global pool.
        """

        sliding_num_blocks: int = 0
        """S, the block count of the sliding pool."""
        sliding_group_ids: tuple[int, ...] = ()
        """Indexes into ``kv_cache_groups`` of the groups that use the sliding pool."""
        tensor_num_blocks: tuple[int, ...] = ()
        """Block count of each entry of ``kv_cache_tensors`` (G or S)."""

        def pool_num_blocks(self, group_id: int) -> int:
            return (
                self.sliding_num_blocks
                if group_id in self.sliding_group_ids
                else self.num_blocks
            )

    SplitKVCacheConfig.__module__ = __name__
    SplitKVCacheConfig.__qualname__ = "SplitKVCacheConfig"
    return SplitKVCacheConfig


# The class is built once, at import, and published as a module attribute so that pickle
# (the config goes to every worker) finds it by name.
SplitKVCacheConfig = _make_config_class()


def is_split_config(config) -> bool:
    return isinstance(config, SplitKVCacheConfig)


def tensor_num_blocks(config, tensor_index: int) -> int:
    """Block count of one KV tensor: its pool's size under a split, else ``num_blocks``."""
    if is_split_config(config):
        return config.tensor_num_blocks[tensor_index]
    return config.num_blocks


def validate_split_pool_config(vllm_config: "VllmConfig") -> None:
    """Refuse a configuration the split pool does not support, with the cause.

    Called by the platform at start-up and again when the KV config is split.
    """
    flag = f"{ENV_SPLIT_POOL}=1"
    cache_config = vllm_config.cache_config
    skip = getattr(cache_config, "kv_cache_dtype_skip_layers", None)
    if not (str(cache_config.cache_dtype).startswith("fp8") and skip):
        raise ValueError(
            f"{flag} splits an FP8 global pool from a BF16 sliding pool: it needs "
            "--kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window. "
            f"Got --kv-cache-dtype {cache_config.cache_dtype} with skip layers {skip}."
        )
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        raise ValueError(
            f"{flag} does not support a KV connector (CPU offloading, NIXL): block ids of "
            "the two pools overlap, and a connector addresses one id space. Unset "
            "--kv-transfer-config / --kv-offloading-size, or unset the flag."
        )
    from vllm import envs as vllm_envs

    if getattr(vllm_config, "use_v2_model_runner", False) or getattr(
        vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", False
    ):
        raise ValueError(
            f"{flag} is implemented only on Neuron Model Runner V1. Unset "
            "VLLM_USE_V2_MODEL_RUNNER, or unset the flag."
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            f"{flag} is not supported with speculative decoding. Drop the speculative "
            "config, or unset the flag."
        )
    requested_sliding_blocks()
    _concurrent_prefills()


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def sliding_ids_per_decode_seq(sliding_specs: Sequence[Any]) -> int:
    """Block ids a decoding sequence holds in the sliding pool (all sliding groups).

    One group keeps ``window / block`` ids for the window and two more for the block that
    fills and the one that has not been released yet.
    """
    return sum(_cdiv(s.sliding_window, s.block_size) + 2 for s in sliding_specs)


def sliding_ids_per_prefill(
    sliding_specs: Sequence[Any], max_in_flight_tokens: int
) -> int:
    """Block ids a prefill chunk needs before it is admitted (all sliding groups)."""
    return sum(
        _cdiv(max_in_flight_tokens + s.sliding_window, s.block_size) + 1
        for s in sliding_specs
    )


def sliding_blocks_rule(
    sliding_specs: Sequence[Any],
    max_in_flight_tokens: int,
    max_num_seqs: int,
    concurrent_prefills: int,
) -> int:
    """The smallest S the rule accepts: ``max_num_seqs * 102 + 867 * prefills`` for Ergo."""
    return max_num_seqs * sliding_ids_per_decode_seq(
        sliding_specs
    ) + concurrent_prefills * sliding_ids_per_prefill(
        sliding_specs, max_in_flight_tokens
    )


def split_kv_cache_config(stock, sliding_blocks: int):
    """Split a stock hybrid ``KVCacheConfig`` into a global pool and a sliding pool.

    Args:
        stock: The config of ``get_kv_cache_configs``: N block ids shared by all groups.
        sliding_blocks: S, the block ids of the sliding pool.

    Returns:
        A ``SplitKVCacheConfig`` with ``num_blocks = G = N - S``. The tensors of global
        groups have ``layer_stride = G * page`` and start at byte 0. The tensors of
        sliding groups have ``layer_stride = S * page`` and start after the global
        range, so no two pools share a byte. Groups of one pool still share the bytes of
        that pool (one block id is owned by one group at a time).

    Raises:
        ValueError: If the groups are not FP8-global plus BF16-sliding, or G or S is
            too small.
    """
    if is_split_config(stock):
        raise ValueError("The KV cache config is already split.")
    groups = list(stock.kv_cache_groups)
    specs = [_spec_of(g) for g in groups]
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    for spec in specs:
        if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
            raise ValueError(
                f"{ENV_SPLIT_POOL}=1 supports full-attention and sliding-window groups "
                f"only, got {type(spec).__name__}."
            )
    sliding_ids = tuple(i for i, s in enumerate(specs) if is_sliding_spec(s))
    global_ids = tuple(i for i in range(len(groups)) if i not in sliding_ids)
    if not sliding_ids or not global_ids:
        raise ValueError(
            f"{ENV_SPLIT_POOL}=1 needs both global and sliding-window groups, got "
            f"{len(global_ids)} global and {len(sliding_ids)} sliding."
        )
    g_item = {specs[i].dtype.itemsize for i in global_ids}
    s_item = {specs[i].dtype.itemsize for i in sliding_ids}
    if g_item != {1} or s_item != {2}:
        raise ValueError(
            f"{ENV_SPLIT_POOL}=1 needs FP8 global groups (1 byte) and BF16 sliding "
            f"groups (2 bytes), got itemsizes {sorted(g_item)} and {sorted(s_item)}."
        )
    pages = {s.page_size_bytes for s in specs}
    if len(pages) != 1:
        raise ValueError(f"The split pool needs one page size, got {sorted(pages)}.")
    page = pages.pop()

    total = stock.num_blocks
    s_blocks = int(sliding_blocks)
    g_blocks = total - s_blocks
    if s_blocks < 2 or g_blocks < 2:
        raise ValueError(
            f"The split pool needs at least 2 block ids per pool (one is the null block): "
            f"{total} ids in all, sliding S={s_blocks} (set {ENV_SLIDING_BLOCKS}) leaves "
            f"global G={g_blocks}."
        )

    # tensor -> group, by layer names
    layer_group: dict[str, int] = {}
    for gid, group in enumerate(groups):
        for name in group.layer_names:
            layer_group[name] = gid
    new_tensors = []
    per_tensor_blocks = []
    group_of_tensor = []
    for tensor in stock.kv_cache_tensors:
        names = list(
            getattr(tensor, "layers", None) or getattr(tensor, "shared_by", [])
        )
        owners = {layer_group[n] for n in names}
        if len(owners) != 1:
            raise ValueError(
                f"A KV tensor spans layers of groups {sorted(owners)}; the split pool "
                "needs one group per tensor."
            )
        if getattr(tensor, "layer_stride", None) is None:
            raise ValueError(
                "The split pool needs layer-outermost KV tensors (layer_stride)."
            )
        group_of_tensor.append(owners.pop())

    # byte ranges: global pool first, sliding pool after it
    def span_of(gid: int) -> int:
        return (g_blocks if gid in global_ids else s_blocks) * page

    global_span = max(
        (
            len(t.layers) * span_of(gid)
            for t, gid in zip(stock.kv_cache_tensors, group_of_tensor)
            if gid in global_ids
        ),
        default=0,
    )
    for tensor, gid in zip(stock.kv_cache_tensors, group_of_tensor):
        n = g_blocks if gid in global_ids else s_blocks
        offset = 0 if gid in global_ids else global_span
        new_tensors.append(
            dataclasses.replace(
                tensor,
                size=len(tensor.layers) * n * page,
                layer_stride=n * page,
                block_stride=page,
                offset=offset,
            )
        )
        per_tensor_blocks.append(n)

    fields = {
        f.name: getattr(stock, f.name) for f in dataclasses.fields(stock) if f.init
    }
    fields["num_blocks"] = g_blocks
    fields["kv_cache_tensors"] = new_tensors
    return SplitKVCacheConfig(
        **fields,
        sliding_num_blocks=s_blocks,
        sliding_group_ids=sliding_ids,
        tensor_num_blocks=tuple(per_tensor_blocks),
    )


def split_max_concurrency(vllm_config: "VllmConfig", config) -> float:
    """Sequences of ``max_model_len`` tokens that both pools hold (the smaller bound)."""
    required = {"global": 0, "sliding": 0}
    for gid, group in enumerate(config.kv_cache_groups):
        spec = group.kv_cache_spec
        pool = "sliding" if gid in config.sliding_group_ids else "global"
        required[pool] += _cdiv(
            spec.max_memory_usage_bytes(vllm_config), spec.page_size_bytes
        )
    limits = []
    if required["global"]:
        limits.append(config.num_blocks / required["global"])
    if required["sliding"]:
        limits.append(config.sliding_num_blocks / required["sliding"])
    return min(limits)


def _check_pools_fit(vllm_config: "VllmConfig", config) -> None:
    """One sequence of ``max_model_len`` tokens must fit each pool, or the engine could
    never serve it."""
    required = {"global": 0, "sliding": 0}
    for gid, group in enumerate(config.kv_cache_groups):
        spec = group.kv_cache_spec
        pool = "sliding" if gid in config.sliding_group_ids else "global"
        required[pool] += _cdiv(
            spec.max_memory_usage_bytes(vllm_config), spec.page_size_bytes
        )
    if config.num_blocks - 1 < required["global"]:
        raise ValueError(
            f"The global pool (G={config.num_blocks} ids, one is the null block) cannot hold "
            f"one sequence of max_model_len={vllm_config.model_config.max_model_len} "
            f"({required['global']} ids). Raise the memory fraction, lower "
            f"{ENV_SLIDING_BLOCKS} or lower --max-model-len."
        )
    if config.sliding_num_blocks - 1 < required["sliding"]:
        raise ValueError(
            f"The sliding pool (S={config.sliding_num_blocks} ids, one is the null block) "
            f"cannot hold one sequence ({required['sliding']} ids). Raise "
            f"{ENV_SLIDING_BLOCKS}."
        )


def _log_capacity(vllm_config: "VllmConfig", stock, config) -> None:
    """The start-up capacity line: G, S, global tokens, sliding ids, rule."""
    specs = [_spec_of(g) for g in config.kv_cache_groups]
    global_specs = [
        specs[i] for i in range(len(specs)) if i not in config.sliding_group_ids
    ]
    sliding_specs = [specs[i] for i in config.sliding_group_ids]
    dcp = max(1, vllm_config.parallel_config.decode_context_parallel_size)
    tokens_per_id = global_specs[0].block_size * dcp
    g_blocks, s_blocks = config.num_blocks, config.sliding_num_blocks
    page = specs[0].page_size_bytes
    n_layers_global = max(
        len(t.layers)
        for t, n in zip(config.kv_cache_tensors, config.tensor_num_blocks)
        if n == g_blocks
    )
    n_layers_sliding = max(
        len(t.layers)
        for t, n in zip(config.kv_cache_tensors, config.tensor_num_blocks)
        if n == s_blocks
    )
    gib = 1 << 30
    max_seqs = vllm_config.scheduler_config.max_num_seqs
    in_flight = vllm_config.max_in_flight_tokens
    prefills = _concurrent_prefills()
    rule = sliding_blocks_rule(sliding_specs, in_flight, max_seqs, prefills)
    logger.info(
        "KV split pool: %d block ids of the stock layout -> global G=%d (FP8, %d layers x "
        "%d B pages, %d tokens per id) + sliding S=%d (BF16, %d layers, %d sliding groups). "
        "Global tokens=%d (G x %d x DCP %d), max concurrency at max_model_len=%.2fx. "
        "Sliding ids=%d: %d per decoding sequence, %d per prefill chunk in flight; rule "
        "S >= max_num_seqs(%d) x %d + %d prefill(s) x %d = %d. Bytes per rank: global "
        "%.3f GiB + sliding %.3f GiB = %.3f GiB (stock budget %.3f GiB).",
        stock.num_blocks,
        g_blocks,
        n_layers_global,
        page,
        tokens_per_id,
        s_blocks,
        n_layers_sliding,
        len(sliding_specs),
        g_blocks * tokens_per_id,
        global_specs[0].block_size,
        dcp,
        split_max_concurrency(vllm_config, config),
        s_blocks,
        sliding_ids_per_decode_seq(sliding_specs),
        sliding_ids_per_prefill(sliding_specs, in_flight),
        max_seqs,
        sliding_ids_per_decode_seq(sliding_specs),
        prefills,
        sliding_ids_per_prefill(sliding_specs, in_flight),
        rule,
        n_layers_global * g_blocks * page / gib,
        n_layers_sliding * s_blocks * page / gib,
        (n_layers_global * g_blocks + n_layers_sliding * s_blocks) * page / gib,
        sum(t.size for t in stock.kv_cache_tensors[:1]) / gib,
    )
    if s_blocks < rule:
        logger.warning(
            "KV split pool: S=%d is below the rule (%d): %d sequences with %d prefill(s) "
            "in flight can fill the sliding pool, and a new prefill then waits or a "
            "sequence is preempted. Raise %s.",
            s_blocks,
            rule,
            max_seqs,
            prefills,
            ENV_SLIDING_BLOCKS,
        )


def split_kv_cache_configs(
    vllm_config: "VllmConfig", configs: list, *, sliding_blocks: int | None = None
) -> list:
    """Split every worker config of ``get_kv_cache_configs``; log the capacity once."""
    validate_split_pool_config(vllm_config)
    s_blocks = requested_sliding_blocks() if sliding_blocks is None else sliding_blocks
    out = [split_kv_cache_config(c, s_blocks) for c in configs]
    if out:
        _check_pools_fit(vllm_config, out[0])
        _log_capacity(vllm_config, configs[0], out[0])
    return out


# ------------------------------------------------------------------------ coordinator


def _make_coordinator_classes():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import (
        HybridKVCacheCoordinator,
        KVCacheCoordinatorNoPrefixCache,
    )

    class _TwoPoolMixin:
        """Gives the managers of the sliding groups a second block pool."""

        def _install_sliding_pool(self) -> None:
            config = self.kv_cache_config
            main = self.block_pool
            self.sliding_pool = BlockPool(
                num_gpu_blocks=config.sliding_num_blocks,
                enable_caching=main.enable_caching,
                hash_block_size=main.hash_block_size,
                # Events carry block ids; the ids of the two pools overlap. The global
                # pool alone reports.
                enable_kv_cache_events=False,
                metrics_collector=None,
            )
            self.sliding_managers = []
            for gid, manager in enumerate(self.single_type_managers):
                if gid in config.sliding_group_ids:
                    manager.block_pool = self.sliding_pool
                    manager._null_block = self.sliding_pool.null_block
                    self.sliding_managers.append(manager)
            self._pool_need: dict[int, int] = {}
            self.last_pool_need = (0, 0)
            self._wrap_managers()

        def _wrap_managers(self) -> None:
            for manager in self.single_type_managers:
                inner = manager.get_num_blocks_to_allocate

                def counted(*args, _inner=inner, _mgr=manager, **kwargs):
                    n = _inner(*args, **kwargs)
                    key = id(_mgr.block_pool)
                    self._pool_need[key] = self._pool_need.get(key, 0) + n
                    return n

                manager.get_num_blocks_to_allocate = counted

        def get_num_blocks_to_allocate(self, *args, **kwargs) -> int:
            self._pool_need = {}
            super().get_num_blocks_to_allocate(*args, **kwargs)
            main_need = self._pool_need.get(id(self.block_pool), 0)
            sliding_need = self._pool_need.get(id(self.sliding_pool), 0)
            self.last_pool_need = (main_need, sliding_need)
            # Only the free ids of the sliding pool are checked, on purpose: the watermark
            # and reserved_blocks of an allocation apply to the global pool
            # (KVCacheManager), and S is sized by the sizing rule.
            if sliding_need > self.sliding_pool.get_num_free_blocks():
                # KVCacheManager checks the global pool only. An impossible count makes
                # allocate_slots return None, as a global shortfall does.
                return self.block_pool.num_gpu_blocks + 1
            return main_need

        def get_num_free_blocks_by_pool(self) -> tuple[int, int]:
            return (
                self.block_pool.get_num_free_blocks(),
                self.sliding_pool.get_num_free_blocks(),
            )

    class TwoPoolHybridCoordinator(_TwoPoolMixin, HybridKVCacheCoordinator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._install_sliding_pool()

    class TwoPoolNoPrefixCoordinator(_TwoPoolMixin, KVCacheCoordinatorNoPrefixCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._install_sliding_pool()

    return TwoPoolHybridCoordinator, TwoPoolNoPrefixCoordinator


def get_two_pool_coordinator_classes():
    global _COORDINATORS
    if _COORDINATORS is None:
        _COORDINATORS = _make_coordinator_classes()
    return _COORDINATORS


_COORDINATORS = None
_ORIGINALS: dict[str, Any] = {}


# --------------------------------------------------------------------------- install


def apply_split_kv_pool_patch() -> bool:
    """Install the split pool hooks. Does nothing unless ``VLLM_NEURON_KV_SPLIT_POOL=1``.

    Returns:
        True if the hooks are installed (now or before), False when the flag is off.
    """
    if not split_pool_enabled():
        return False
    import vllm.v1.core.kv_cache_manager as kv_manager_module
    import vllm.v1.core.kv_cache_utils as kv_utils

    if getattr(kv_utils.get_kv_cache_configs, _PATCH_MARK, False):
        return True

    original_configs = kv_utils.get_kv_cache_configs

    def get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory):
        configs = original_configs(vllm_config, kv_cache_specs, available_memory)
        if not split_pool_enabled():
            return configs
        return split_kv_cache_configs(vllm_config, configs)

    setattr(get_kv_cache_configs, _PATCH_MARK, True)
    get_kv_cache_configs.__wrapped__ = original_configs
    kv_utils.get_kv_cache_configs = get_kv_cache_configs
    # ``from ... import get_kv_cache_configs`` binds the name in the importing module.
    for module_name in ("vllm.v1.engine.core",):
        module = sys.modules.get(module_name)
        if (
            module is not None
            and getattr(module, "get_kv_cache_configs", None) is original_configs
        ):
            module.get_kv_cache_configs = get_kv_cache_configs

    original_concurrency = kv_utils.get_max_concurrency_for_kv_cache_config
    _ORIGINALS["concurrency"] = original_concurrency
    _ORIGINALS["coordinator"] = kv_manager_module.get_kv_cache_coordinator

    def get_max_concurrency_for_kv_cache_config(vllm_config, kv_cache_config):
        if is_split_config(kv_cache_config):
            return split_max_concurrency(vllm_config, kv_cache_config)
        return original_concurrency(vllm_config, kv_cache_config)

    kv_utils.get_max_concurrency_for_kv_cache_config = (
        get_max_concurrency_for_kv_cache_config
    )

    original_coordinator = kv_manager_module.get_kv_cache_coordinator

    def get_kv_cache_coordinator(kv_cache_config, *args, **kwargs):
        if not is_split_config(kv_cache_config):
            return original_coordinator(kv_cache_config, *args, **kwargs)
        hybrid, no_prefix = get_two_pool_coordinator_classes()
        enable_caching = kwargs.get("enable_caching")
        if enable_caching is None:
            raise TypeError(
                "The split pool coordinator needs enable_caching as a keyword."
            )
        if not enable_caching:
            # The stock factory does not pass these two to the no-prefix coordinator.
            kwargs.pop("enable_caching")
            kwargs.pop("allow_partial_hash_hits", None)
            return no_prefix(kv_cache_config, *args, **kwargs)
        return hybrid(kv_cache_config, *args, **kwargs)

    kv_manager_module.get_kv_cache_coordinator = get_kv_cache_coordinator
    logger.info("Split KV pool patch applied (%s=1)", ENV_SPLIT_POOL)
    return True


def remove_split_kv_pool_patch() -> None:
    """Undo ``apply_split_kv_pool_patch`` (tests)."""
    import vllm.v1.core.kv_cache_manager as kv_manager_module
    import vllm.v1.core.kv_cache_utils as kv_utils

    current = kv_utils.get_kv_cache_configs
    if not getattr(current, _PATCH_MARK, False):
        return
    original = current.__wrapped__
    kv_utils.get_kv_cache_configs = original
    module = sys.modules.get("vllm.v1.engine.core")
    if module is not None and getattr(module, "get_kv_cache_configs", None) is current:
        module.get_kv_cache_configs = original
    kv_utils.get_max_concurrency_for_kv_cache_config = _ORIGINALS["concurrency"]
    kv_manager_module.get_kv_cache_coordinator = _ORIGINALS["coordinator"]

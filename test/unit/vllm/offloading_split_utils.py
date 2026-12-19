# SPDX-License-Identifier: Apache-2.0
"""A split KV pool (FP8 global pool, BF16 sliding pool) for the offloading tests.

``make_split_config`` splits the fake Ergo layout of ``offloading_dcp_utils`` the way the server does
(``split_kv_cache_config``): the global group (group 0) has ``G`` block ids and its own buffers, the three
sliding groups (1, 2, 3) have ``S`` block ids and share their own buffers. Both pools number their blocks from 0.
``make_split_device_caches`` binds the buffers as the runner does: an FP8 view of raw bytes for the global layers,
a BF16 view for the sliding layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from offloading_dcp_utils import (  # noqa: F401
    DeviceCaches,
    Geometry,
    make_kv_cache_config,
    no_device_sync,
)

from vllm_neuron.vllm.patches import split_kv_pool_patch as sp


@dataclass
class SplitDeviceCaches(DeviceCaches):
    """``buffers`` are the global pool's, ``sliding_buffers`` the sliding pool's."""

    sliding_buffers: list[torch.Tensor] | None = None
    sliding_groups: tuple[int, ...] = ()

    def group_slab(self, group: int, layer: int, kv: int) -> torch.Tensor:
        buffers = self.sliding_buffers if group in self.sliding_groups else self.buffers
        return buffers[layer][kv]

    def all_buffers(self) -> list[torch.Tensor]:
        return [*self.buffers, *self.sliding_buffers]


def make_split_config(geometry: Geometry, total: int = 160, sliding: int = 64):
    """The split config of ``total`` block ids: ``total - sliding`` global ids and ``sliding`` sliding ids."""
    assert geometry.fp8, "the split pool is an FP8 global pool and a BF16 sliding pool"
    return sp.split_kv_cache_config(make_kv_cache_config(geometry, total), sliding)


def make_split_device_caches(
    geometry: Geometry, config, fill: int | None = None
) -> SplitDeviceCaches:
    """One rank's device KV of a split config. ``fill`` seeds random bytes (it must differ per buffer)."""
    slab = geometry.slab_page_bytes
    pools = {}
    for name, blocks in (("global", config.num_blocks), ("sliding", config.sliding_num_blocks)):
        buffers = []
        for layer in range(geometry.layers):
            buffer = torch.zeros((2, blocks, slab), dtype=torch.uint8)
            if fill is not None:
                seed = fill * 1000 + layer + (0 if name == "global" else 500)
                generator = torch.Generator().manual_seed(seed)
                buffer.copy_(torch.randint(0, 256, buffer.shape, generator=generator, dtype=torch.uint8))
            buffers.append(buffer)
        pools[name] = buffers
    caches = {}
    for group in range(geometry.num_groups):
        for layer in range(geometry.layers):
            if group in config.sliding_group_ids:
                view = pools["sliding"][layer].view(torch.bfloat16)
                caches[geometry.layer_name(group, layer)] = view.view(
                    2, config.sliding_num_blocks, 1, geometry.sliding_block, geometry.head
                )
            else:
                view = pools["global"][layer].view(torch.float8_e4m3fn)
                caches[geometry.layer_name(group, layer)] = view.view(
                    2, config.num_blocks, 1, geometry.block, geometry.head
                )
    return SplitDeviceCaches(
        buffers=pools["global"],
        caches=caches,
        sliding_buffers=pools["sliding"],
        sliding_groups=tuple(config.sliding_group_ids),
    )


@pytest.fixture
def split_patch(monkeypatch):
    """The split pool hooks of the scheduler (two block pools), as with VLLM_NEURON_KV_SPLIT_POOL=1."""
    monkeypatch.setenv("VLLM_NEURON_KV_SPLIT_POOL", "1")
    assert sp.apply_split_kv_pool_patch()
    yield
    sp.remove_split_kv_pool_patch()

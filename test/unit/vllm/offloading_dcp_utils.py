# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for the CPU KV offloading + DCP tests (``test_offloading_dcp_*.py``).

The fake geometry keeps the ratios of Ergo on one trn2.48xlarge: DCP 8, four KV cache
groups of ``layers`` layers each (one DCP-sharded global-attention group and three
replicated sliding-window groups), one KV head per rank, a window of 16 sliding
blocks. Block and head sizes are small so a device is a few hundred bytes. The step
loop of ``SchedulerRig`` follows the shape of ``RequestRunner._run`` in vLLM's
``tests/v1/kv_connector/unit/offloading_connector/utils.py`` (Apache-2.0), with the
real ``CPUOffloadingManager`` in place of upstream's mock manager.

Two layouts:

* ``bf16``: every group is BF16 with block ``block`` per rank. Under DCP the global
  group spans ``block * dcp`` tokens per logical block, a sliding group ``block``.
* ``fp8``: the global group is FP8 with block ``block`` and is bound as a BF16
  carrier of the same bytes; sliding groups are BF16 with block ``block // 2``. All
  pages have the same size, so every group shares the buffers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
from vllm.v1 import kv_cache_interface as kci  # noqa: E402
from vllm.v1.core import kv_cache_utils as kcu  # noqa: E402


@dataclass(frozen=True)
class Geometry:
    """The fake Ergo layout. ``fp8`` selects the FP8-global plus BF16-sliding layout."""

    fp8: bool = False
    dcp: int = 8
    block: int = 4  # tokens per block per rank of the global group
    head: int = 8
    window: int = 64  # sliding window in tokens
    layers: int = 4  # layers per group = buffers
    sliding_groups: int = 3

    @property
    def global_block(self) -> int:
        """Tokens one logical block of the global group spans (``block * dcp``)."""
        return self.block * self.dcp

    @property
    def sliding_block(self) -> int:
        return self.block // 2 if self.fp8 else self.block

    @property
    def num_groups(self) -> int:
        return 1 + self.sliding_groups

    @property
    def page_bytes(self) -> int:
        """K plus V bytes of one block of one layer; equal for every group."""
        return 2 * self.block * self.head * (1 if self.fp8 else 2)

    @property
    def slab_page_bytes(self) -> int:
        return self.page_bytes // 2

    @property
    def window_chunks(self) -> int:
        return self.window // self.sliding_block

    @property
    def chunk_bytes(self) -> int:
        """Bytes of one host chunk per rank: one block of one group in every buffer."""
        return self.page_bytes * self.layers

    @property
    def num_regions(self) -> int:
        """K and V region of every buffer."""
        return 2 * self.layers

    def layer_name(self, group: int, layer: int) -> str:
        return f"layers.{group}.{layer}"

    def specs(self) -> list[kci.KVCacheSpec]:
        full = kci.FullAttentionSpec(
            block_size=self.block,
            num_kv_heads=1,
            head_size=self.head,
            dtype=torch.float8_e4m3fn if self.fp8 else torch.bfloat16,
        )
        sliding = kci.SlidingWindowSpec(
            block_size=self.sliding_block,
            num_kv_heads=1,
            head_size=self.head,
            dtype=torch.bfloat16,
            sliding_window=self.window,
            # As NeuronModelRunner.get_kv_cache_spec builds it.
            dcp_sharded=False,
        )
        return [full] + [sliding] * self.sliding_groups

    def groups(self, specs: list[kci.KVCacheSpec] | None = None):
        specs = specs or self.specs()
        return [
            kci.KVCacheGroupSpec(
                [self.layer_name(g, j) for j in range(self.layers)], spec
            )
            for g, spec in enumerate(specs)
        ]


def make_kv_cache_config(
    geometry: Geometry, num_blocks: int, specs: list[kci.KVCacheSpec] | None = None
) -> kci.KVCacheConfig:
    """The KV cache config vLLM builds for the groups (``get_kv_cache_config_from_groups``)."""
    from vllm.config import CacheConfig

    cache_config = CacheConfig(block_size=geometry.block)
    cache_config.kv_cache_layout = "LBHNC"
    cache_config.num_gpu_blocks_override = num_blocks
    config = SimpleNamespace(
        cache_config=cache_config,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    groups = geometry.groups(specs)
    # available_memory is ignored once the override is set.
    return kcu.get_kv_cache_config_from_groups(config, groups, available_memory=1 << 20)


@dataclass
class DeviceCaches:
    """One rank's fake device KV: ``layers`` raw buffers and each layer's view of one."""

    buffers: list[torch.Tensor]  # uint8, shape (2, num_blocks, slab_page)
    caches: dict[str, torch.Tensor]

    def slab(self, layer: int, kv: int) -> torch.Tensor:
        return self.buffers[layer][kv]

    def group_slab(self, group: int, layer: int, kv: int) -> torch.Tensor:
        """The K or V slab of buffer ``layer`` that KV cache group ``group`` reads and writes."""
        return self.buffers[layer][kv]

    def all_buffers(self) -> list[torch.Tensor]:
        return self.buffers


def make_device_caches(
    geometry: Geometry,
    kv_cache_config: kci.KVCacheConfig,
    fill: int | None = None,
) -> DeviceCaches:
    """Allocate the buffers and bind every layer as the runner does.

    Group ``g`` layer ``j`` is a view of buffer ``j``. A BF16 layer is
    ``(2, num_blocks, 1, block, head)``; an FP8 global layer is bound as a BF16
    carrier ``(2, num_blocks, 1, block // 2, head)`` of the same bytes, which is the
    very view the sliding BF16 layers of its buffer take. ``fill`` seeds a pattern
    that depends on the seed, the buffer, the K/V slab and the block, byte by byte.
    """
    num_blocks = kv_cache_config.num_blocks
    slab = geometry.slab_page_bytes
    buffers = []
    for layer in range(geometry.layers):
        buffer = torch.zeros((2, num_blocks, slab), dtype=torch.uint8)
        if fill is not None:
            generator = torch.Generator().manual_seed(fill * 1000 + layer)
            buffer.copy_(
                torch.randint(0, 256, buffer.shape, generator=generator, dtype=torch.uint8)
            )
        buffers.append(buffer)
    caches = {}
    for group in range(geometry.num_groups):
        block = geometry.sliding_block if group else geometry.block
        if geometry.fp8 and group == 0:
            block //= 2  # carrier: two FP8 bytes per BF16 element
        for layer in range(geometry.layers):
            caches[geometry.layer_name(group, layer)] = buffers[layer].view(
                torch.bfloat16
            ).view(2, num_blocks, 1, block, geometry.head)
    return DeviceCaches(buffers, caches)


# ── vLLM configuration ──────────────────────────────────────────────────────

_MODEL_CONFIG = None


def _model_config():
    """One ``ModelConfig`` for every test: its construction retries a network lookup."""
    global _MODEL_CONFIG
    if _MODEL_CONFIG is None:
        from vllm.config import ModelConfig

        _MODEL_CONFIG = ModelConfig(model="Qwen/Qwen3-0.6B", dtype="bfloat16", seed=0)
    return _MODEL_CONFIG


def make_vllm_config(
    geometry: Geometry,
    *,
    world_size: int = 8,
    extra: dict | None = None,
    cpu_bytes_to_use: int = 4 << 20,
    max_model_len: int = 4096,
    max_num_batched_tokens: int = 2048,
    backend: str | None = None,
):
    """A real ``VllmConfig`` of a small model, set to DCP and the offloading connector.

    The Neuron platform resolves it as for a server (connector redirect, spec name).
    DCP and the world size are set afterwards: what the platform validation refuses
    for DCP (``_validate_dcp_config``) is tested on its own in
    ``test_offloading_dcp_platform.py``.
    """
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        DeviceConfig,
        KVTransferConfig,
        SchedulerConfig,
        VllmConfig,
    )

    model_config = _model_config()
    scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        disable_hybrid_kv_cache_manager=False,
    )
    cache_config = CacheConfig(
        block_size=geometry.block,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_config.kv_cache_layout = "LBHNC"
    extra_config = {
        "cpu_bytes_to_use": cpu_bytes_to_use,
        "xfer_mode": "sync",
        "staging_buffer_bytes": 1 << 10,
        "host_memory_safety_fraction": 0,
        "offload_prompt_only": False,
    }
    extra_config.update(extra or {})
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
        kv_load_failure_policy="recompute",
    )
    # DCP is set below, after the platform check; the split pool's check needs it (and the FP8
    # dtypes), so a split-pool test builds the config with the flag off and turns it on after.
    split_flag = os.environ.pop("VLLM_NEURON_KV_SPLIT_POOL", None)
    try:
        vllm_config = VllmConfig(
            scheduler_config=scheduler_config,
            model_config=model_config,
            cache_config=cache_config,
            kv_transfer_config=kv_transfer_config,
            device_config=DeviceConfig("cpu"),
            attention_config=AttentionConfig(backend=None),
        )
    finally:
        if split_flag is not None:
            os.environ["VLLM_NEURON_KV_SPLIT_POOL"] = split_flag
    parallel_config = vllm_config.parallel_config
    parallel_config.decode_context_parallel_size = geometry.dcp
    parallel_config.tensor_parallel_size = world_size
    parallel_config.world_size = world_size
    if backend is not None:
        # The platform picks "uni" on a CPU host; the async mode checks for mp.
        parallel_config.distributed_executor_backend = backend
    return vllm_config


# -- Ranks: one connector worker per DCP rank ---------------------------------------


def token_bytes(token: int, layer: int, kv: int, size: int) -> torch.Tensor:
    """The bytes one token puts in the K (``kv`` 0) or V (1) slab of buffer ``layer``.

    A pure function of the token position, so every DCP rank that holds the token
    writes the same bytes. Bytes 0x7f, 0xff, 0x7c and 0xfc (the FP8 e4m3 NaN and the
    BF16 infinities and NaN bytes) appear in every token.
    """
    index = torch.arange(size, dtype=torch.int64)
    data = (token * 131 + layer * 17 + kv * 7 + index * 3) % 251
    special = torch.tensor([0x7F, 0xFF, 0x7C, 0xFC], dtype=torch.int64)
    data[(token + index) % 7 == 0] = special[token % 4]
    return data.to(torch.uint8)


@dataclass
class Rank:
    """One DCP rank: its connector, its transfer worker and its fake device KV."""

    index: int
    geometry: Geometry
    device: DeviceCaches
    connector: object
    worker: object  # NeuronCPUOffloadingWorker

    def write_block(self, block_id: int, first_token: int, tokens: int) -> None:
        """Put the KV of ``tokens`` consecutive tokens into block ``block_id`` of every buffer."""
        per_token = self.geometry.slab_page_bytes // tokens
        for layer in range(self.geometry.layers):
            for kv in range(2):
                page = torch.cat(
                    [
                        token_bytes(first_token + k, layer, kv, per_token)
                        for k in range(tokens)
                    ]
                )
                self.device.buffers[layer][kv][block_id] = page

    def write_global_block(self, block_id: int, logical_block: int) -> None:
        """This rank's stripe of logical block ``logical_block`` of the global group.

        The rank holds ``block`` tokens at ``global_block * logical_block + block * rank``.
        """
        g = self.geometry
        first = g.global_block * logical_block + g.block * self.index
        self.write_block(block_id, first, g.block)

    def write_sliding_block(self, block_id: int, first_token: int) -> None:
        """A block of a sliding group: every rank writes the same tokens."""
        self.write_block(block_id, first_token, self.geometry.sliding_block)

    def page(self, block_id: int) -> torch.Tensor:
        """Block ``block_id`` over every buffer and slab, as one byte string."""
        return torch.cat(
            [
                self.device.buffers[layer][kv][block_id]
                for layer in range(self.geometry.layers)
                for kv in range(2)
            ]
        )

    def clear_block(self, block_id: int) -> None:
        for layer in range(self.geometry.layers):
            for kv in range(2):
                self.device.buffers[layer][kv][block_id] = 0

    def host_page(self, host_id: int) -> torch.Tensor:
        """Host chunk ``host_id`` over every region, in region order."""
        return torch.cat(
            [tensor[host_id].to(torch.uint8) for tensor in self.worker._host_tensors]
        )


def make_ranks(
    geometry: Geometry,
    kv_cache_config: kci.KVCacheConfig,
    *,
    count: int | None = None,
    extra: dict | None = None,
    fill: bool = True,
    backend: str | None = None,
) -> list[Rank]:
    """Register ``count`` (default ``dcp``) workers, each with its own device buffers."""
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

    from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
        NeuronOffloadingConnector,
    )

    vllm_config = make_vllm_config(geometry, extra=extra, backend=backend)
    ranks = []
    for index in range(geometry.dcp if count is None else count):  # one rank each
        connector = NeuronOffloadingConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )
        device = make_device_caches(
            geometry, kv_cache_config, fill=index + 1 if fill else None
        )
        connector.register_kv_caches(device.caches)
        ranks.append(
            Rank(index, geometry, device, connector, connector.connector_worker.worker)
        )
    return ranks


@pytest.fixture(autouse=True)
def no_device_sync(monkeypatch):
    """A load ends with a Neuron device synchronize; there is no device on a CPU host."""
    from vllm_neuron.vllm.kv_connector import neuron_offloading_connector

    monkeypatch.setattr(neuron_offloading_connector, "_NEURON_SYNCHRONIZE", None)


# -- Scheduler rig: vLLM's scheduler with the real connector and host manager ---------

EOS_TOKEN_ID = 50256


class SchedulerRig:
    """vLLM's ``Scheduler`` with ``NeuronOffloadingConnector`` and its real host manager.

    No worker runs: every transfer job the scheduler issues is reported complete by
    all ``world_size`` ranks in the same step, as when each rank copies at once (sync
    mode). So the host tier holds what the store path chose to store, and a lookup
    sees what a worker would have copied. ``lookups`` records every call of the
    connector's ``get_num_new_matched_tokens``: (request id, num_computed_tokens,
    hit, load_async).
    """

    def __init__(
        self,
        geometry: Geometry,
        *,
        num_blocks: int = 2048,
        world_size: int = 8,
        extra: dict | None = None,
        cpu_bytes_to_use: int = 4 << 20,
        max_num_batched_tokens: int = 4096,
        specs: list[kci.KVCacheSpec] | None = None,
        kv_cache_config: kci.KVCacheConfig | None = None,
    ):
        from vllm.config import set_current_vllm_config
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import (
            get_request_block_hasher,
            init_none_hash,
            resolve_kv_cache_block_sizes,
        )
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.structured_output import StructuredOutputManager

        self.geometry = geometry
        self.world_size = world_size
        self.vllm_config = make_vllm_config(
            geometry,
            world_size=world_size,
            extra=extra,
            cpu_bytes_to_use=cpu_bytes_to_use,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        # A split pool config is passed in; its num_blocks is the global pool's.
        self.kv_cache_config = kv_cache_config or make_kv_cache_config(
            geometry, num_blocks, specs=specs
        )
        self.vllm_config.cache_config.num_gpu_blocks = self.kv_cache_config.num_blocks
        # As EngineCore does before it builds the scheduler: the smallest block size of
        # the groups, not the runner's (global) block size.
        self.vllm_config.cache_config.block_size = min(
            group.kv_cache_spec.block_size for group in self.kv_cache_config.kv_cache_groups
        )
        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            self.kv_cache_config, self.vllm_config
        )
        self.scheduler_block_size = scheduler_block_size
        self.hash_block_size = hash_block_size
        with set_current_vllm_config(self.vllm_config):
            self.scheduler = Scheduler(
                vllm_config=self.vllm_config,
                kv_cache_config=self.kv_cache_config,
                structured_output_manager=StructuredOutputManager(self.vllm_config),
                block_size=scheduler_block_size,
                hash_block_size=hash_block_size,
                log_stats=False,
            )
        self.connector = self.scheduler.connector
        self.offloading = self.connector.connector_scheduler
        self.manager = self.offloading.manager
        init_none_hash(sha256)
        self._hasher = get_request_block_hasher(hash_block_size, sha256)
        self._next_request = 0
        self.lookups: list[tuple[str, int, int | None, bool]] = []
        self.stored_jobs: list = []
        self.load_jobs: list = []
        # (request id, group index, chunk index) of every chunk a store job took.
        self.stored_chunks: set[tuple[str, int, int]] = set()
        original = self.connector.get_num_new_matched_tokens

        def recording(request, num_computed_tokens):
            result = original(request, num_computed_tokens)
            self.lookups.append(
                (request.request_id, num_computed_tokens, result[0], result[1])
            )
            return result

        self.connector.get_num_new_matched_tokens = recording

    # requests

    def new_request(self, token_ids: list[int], max_tokens: int = 2):
        from vllm import SamplingParams
        from vllm.v1.request import Request

        sampling_params = SamplingParams(max_tokens=max_tokens)
        sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
        request = Request(
            request_id=str(self._next_request),
            prompt_token_ids=list(token_ids),
            sampling_params=sampling_params,
            pooling_params=None,
            block_hasher=self._hasher,
        )
        self._next_request += 1
        self.scheduler.add_request(request)
        return request

    # stepping

    def step(self) -> None:
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingConnectorMetadata,
        )
        from vllm.v1.core.sched.output import SchedulerOutput  # noqa: F401
        from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

        from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
            NeuronOffloadingWorkerMetadata,
        )

        scheduler_output = self.scheduler.schedule()
        meta = scheduler_output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        self.stored_jobs.extend(meta.store_jobs.values())
        self.load_jobs.extend(meta.load_jobs.values())
        for job_id, job in meta.store_jobs.items():
            keys = self.offloading._jobs[job_id].keys
            req_status = self.offloading._req_status[job.req_id]
            for group_index, group_state in enumerate(req_status.group_states):
                for chunk_index, key in enumerate(group_state.offload_keys):
                    if key in keys:
                        self.stored_chunks.add((job.req_id, group_index, chunk_index))
        completed = {
            job_id: self.world_size for job_id in (*meta.load_jobs, *meta.store_jobs)
        }
        finished_recving = {job.req_id for job in meta.load_jobs.values()}
        req_ids = list(scheduler_output.num_scheduled_tokens)
        requests = self.scheduler.requests
        sampled = []
        for req_id in req_ids:
            request = requests[req_id]
            done_prefill = request.num_computed_tokens >= request.num_tokens
            sampled.append([7] if done_prefill else [])
        output = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=KVConnectorOutput(
                finished_sending=None,
                finished_recving=finished_recving or None,
                invalid_block_ids=set(),
                kv_connector_worker_meta=NeuronOffloadingWorkerMetadata(
                    completed_jobs=completed
                ),
            ),
        )
        self.scheduler.update_from_output(scheduler_output, output)

    def busy(self) -> bool:
        return bool(
            self.scheduler.requests
            or self.offloading._jobs
            or self.scheduler.finished_req_ids
        )

    def run(self, max_steps: int = 500) -> None:
        """Step until every request has finished and every transfer job is retired."""
        for _ in range(max_steps):
            if not self.busy():
                return
            self.step()
        raise AssertionError("the scheduler did not drain")

    def serve(self, token_ids: list[int], max_tokens: int = 2):
        """Run one request to its end; returns it."""
        request = self.new_request(token_ids, max_tokens)
        self.run()
        return request

    def evict_hbm(self) -> None:
        """Forget the HBM prefix cache; the host tier keeps its chunks."""
        assert self.scheduler.kv_cache_manager.reset_prefix_cache()

    def stored_by_group(self, request) -> dict[int, list[int]]:
        """Chunk indices a request's store jobs took, per KV cache group."""
        groups: dict[int, list[int]] = {g: [] for g in range(self.geometry.num_groups)}
        for req_id, group, chunk in sorted(self.stored_chunks):
            if req_id == request.request_id:
                groups[group].append(chunk)
        return groups

    def lookups_of(self, request) -> list[tuple[str, int, int | None, bool]]:
        return [row for row in self.lookups if row[0] == request.request_id]

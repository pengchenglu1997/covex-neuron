# SPDX-License-Identifier: Apache-2.0
"""A scheduler with real connector workers on every DCP rank, and a KV oracle in place of the model.

``SchedulerRig`` (``offloading_dcp_utils``) runs vLLM's real ``Scheduler`` with the real connector
scheduler, but completes every copy job at once on all ranks. ``Cluster`` runs the same scheduler over
``world_size`` real ``NeuronOffloadingConnector`` workers, each with its own fake device KV, and steps them the
way the model runner does:

    handle_preemptions (flush, deferred stores) -> bind metadata -> forward -> start_load_kv ->
    wait_for_save -> get_transfer_results / worker metadata -> aggregate over ranks -> update_from_output

The "model" is a byte oracle. A token at position ``p`` with id ``t`` writes bytes that are a function of
``(t, p, layer, K or V)`` into the block that holds it, on the rank that owns it (a global group stripes a
logical block over the DCP ranks, a sliding group is replicated). Before a step writes its tokens, every block
that holds context the step reads (positions below the request's computed count) must hold exactly the oracle
bytes. A load that lands late, a store that read a block after it was reused, or a block released while a copy
still writes it, shows up as a wrong byte in a later step's context check.

Copies run in real transfer threads against the CPU stand-in ops of ``cpu_transfer_ops``, which a test slows
(``CONTROL.dma_delay_s``), holds (``CONTROL.hold``) or holds per rank (``CONTROL.can_progress``).
"""

from __future__ import annotations

import time
from collections import deque

import torch
from offloading_dcp_utils import (
    Geometry,
    SchedulerRig,
    make_device_caches,
    token_bytes,
)


def token_key(token_id: int, position: int) -> int:
    return (int(token_id) * 1000003 + int(position)) % (1 << 31)


class ClusterRank:
    def __init__(self, index, connector, device, gate):
        self.index = index
        self.connector = connector
        self.device = device
        self.gate = gate
        self.worker = connector.connector_worker.worker
        self.readbacks: deque[int] = deque()


class OracleError(AssertionError):
    pass


class Cluster:
    """The scheduler plus ``world_size`` workers. ``mode`` is ``sync``, ``batched`` (sync with
    ``batched_copy``) or ``async``."""

    def __init__(
        self,
        geometry: Geometry,
        *,
        mode: str = "async",
        num_blocks: int = 64,
        readback_lag: int = 0,
        extra: dict | None = None,
        max_num_batched_tokens: int = 4096,
        kv_cache_config=None,
        device_factory=make_device_caches,
    ):
        from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
        from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

        from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as module

        self.geometry = geometry
        self.mode = mode
        self.world_size = geometry.dcp
        base = {"xfer_mode": "async" if mode == "async" else "sync"}
        if mode == "async":
            base.update(
                async_staging_bytes=64 << 10,
                async_flush_timeout_s=10.0,
                async_load_timeout_s=20.0,
                async_store_timeout_s=20.0,
            )
        if mode == "batched":
            base.update(batched_copy=True, async_staging_bytes=64 << 10)
        base.update(extra or {})
        self.rig = SchedulerRig(
            geometry,
            num_blocks=num_blocks,
            world_size=self.world_size,
            extra=base,
            max_num_batched_tokens=max_num_batched_tokens,
            kv_cache_config=kv_cache_config,
        )
        config = self.rig.vllm_config
        config.parallel_config.distributed_executor_backend = "mp"
        config.scheduler_config.async_scheduling = True
        self.readback_lag = readback_lag
        self.null_block = self.rig.scheduler.kv_cache_manager.block_pool.null_block.block_id
        self._module = module
        self._original_gate = module.READBACK_GATE
        self.ranks: list[ClusterRank] = []
        for index in range(self.world_size):
            gate = module._ReadbackGate()
            module.READBACK_GATE = gate
            connector = module.NeuronOffloadingConnector(
                config, KVConnectorRole.WORKER, self.rig.kv_cache_config
            )
            device = device_factory(geometry, self.rig.kv_cache_config)
            connector.register_kv_caches(device.caches)
            connector.set_async_output_drain(lambda: None)
            self.ranks.append(ClusterRank(index, connector, device, gate))
        module.READBACK_GATE = self._original_gate
        self._storage_rank = {
            buffer.untyped_storage().data_ptr(): rank.index
            for rank in self.ranks
            for buffer in rank.device.all_buffers()
        }
        self.aggregator = KVOutputAggregator(self.world_size)
        self.steps = 0
        self.executed: list[tuple[str, int, int]] = []  # (request id, n0, n_after) per forward
        # Test hooks.
        self.after_schedule = None  # (cluster, scheduler_output)
        self.lie_about_loads = False  # control: report loads finished as soon as scheduled
        self.finish_on_rank0_only = False  # control: one rank's report completes a transfer

    # -- oracle ---------------------------------------------------------------------------------

    def _per_token(self, group: int) -> tuple[int, int]:
        g = self.geometry
        tokens = g.block if group == 0 else g.sliding_block
        return tokens, g.slab_page_bytes // tokens

    def _token_bytes(self, token_id, position, layer, kv, group) -> torch.Tensor:
        _, per_token = self._per_token(group)
        return token_bytes(token_key(token_id, position), layer, kv, per_token)

    def _owner_slot(self, group: int, position: int) -> tuple[int, int, int | None]:
        """(logical block, slot in the block, owning rank or None for every rank) of a token."""
        g = self.geometry
        if group == 0:
            logical, within = divmod(position, g.global_block)
            return logical, within % g.block, within // g.block
        logical, slot = divmod(position, g.sliding_block)
        return logical, slot, None

    def expected_block(self, rank: int, group: int, logical: int, tokens, layer: int, kv: int) -> torch.Tensor:
        g = self.geometry
        count, _ = self._per_token(group)
        parts = []
        for slot in range(count):
            if group == 0:
                position = g.global_block * logical + g.block * rank + slot
            else:
                position = g.sliding_block * logical + slot
            parts.append(self._token_bytes(tokens[position], position, layer, kv, group))
        return torch.cat(parts)

    def check_context(self, rank: ClusterRank, req_id: str, block_ids, tokens, n0: int) -> None:
        g = self.geometry
        for group, ids in enumerate(block_ids):
            span = g.global_block if group == 0 else g.sliding_block
            for logical, block in enumerate(ids):
                if (logical + 1) * span > n0 or block == self.null_block:
                    continue  # not computed yet, or outside the window
                for layer in range(g.layers):
                    for kv in range(2):
                        want = self.expected_block(rank.index, group, logical, tokens, layer, kv)
                        have = rank.device.group_slab(group, layer, kv)[block]
                        if not torch.equal(have, want):
                            raise OracleError(
                                f"request {req_id} reads context block {block} (group {group}, logical "
                                f"{logical}, layer {layer}, {'KV'[kv]}) on rank {rank.index} before it holds "
                                f"its bytes (n0={n0}, step {self.steps})"
                            )

    def write_tokens(self, rank: ClusterRank, block_ids, tokens, n0: int, n_after: int) -> None:
        g = self.geometry
        for position in range(n0, n_after):
            for group, ids in enumerate(block_ids):
                logical, slot, owner = self._owner_slot(group, position)
                if owner is not None and owner != rank.index:
                    continue
                if logical >= len(ids) or ids[logical] == self.null_block:
                    continue
                _, per_token = self._per_token(group)
                for layer in range(g.layers):
                    for kv in range(2):
                        rank.device.group_slab(group, layer, kv)[ids[logical]][
                            slot * per_token : (slot + 1) * per_token
                        ] = self._token_bytes(tokens[position], position, layer, kv, group)

    # -- stepping -------------------------------------------------------------------------------

    def _readbacks(self, rank: ClusterRank, everything: bool) -> None:
        keep = 0 if everything else self.readback_lag
        while len(rank.readbacks) > keep:
            rank.gate.note_readback(rank.readbacks.popleft())

    def step(self) -> bool:
        """One engine step on every rank; returns whether any request had tokens scheduled."""
        from vllm.v1.core.sched.output import SchedulerOutput  # noqa: F401
        from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

        rig = self.rig
        scheduler = rig.scheduler
        scheduler_output = scheduler.schedule()
        self.steps += 1
        meta = scheduler_output.kv_connector_metadata
        rig.stored_jobs.extend(meta.store_jobs.values())
        rig.load_jobs.extend(meta.load_jobs.values())
        for job_id, job in meta.store_jobs.items():
            keys = rig.offloading._jobs[job_id].keys
            req_status = rig.offloading._req_status[job.req_id]
            for group_index, group_state in enumerate(req_status.group_states):
                for chunk_index, key in enumerate(group_state.offload_keys):
                    if key in keys:
                        rig.stored_chunks.add((job.req_id, group_index, chunk_index))
        if self.after_schedule is not None:
            self.after_schedule(self, scheduler_output)
        scheduled = scheduler_output.num_scheduled_tokens
        kvm = scheduler.kv_cache_manager
        requests = scheduler.requests
        plan = []
        for req_id, count in scheduled.items():
            request = requests[req_id]
            n_after = request.num_computed_tokens
            plan.append((req_id, n_after - count, n_after, kvm.get_block_ids(req_id), request))
        outputs = []
        for rank in self.ranks:
            connector = rank.connector
            self._readbacks(rank, everything=not scheduled)
            connector.handle_preemptions(meta)
            connector.bind_connector_metadata(meta)
            if scheduled:
                rank.gate.note_graph_submit()
            for req_id, n0, n_after, block_ids, request in plan:
                tokens = request.all_token_ids
                self.check_context(rank, req_id, block_ids, tokens, n0)
                self.write_tokens(rank, block_ids, tokens, n0, n_after)
                if rank.index == 0:
                    self.executed.append((req_id, n0, n_after))
            if scheduled:
                rank.readbacks.append(rank.gate.note_created())
            connector.start_load_kv(None)
            connector.wait_for_save()
            results = connector.get_transfer_results(scheduler_output.finished_req_ids)
            finished_recving = set(results.finished_recving)
            if self.lie_about_loads:
                finished_recving |= {job.req_id for job in meta.load_jobs.values()}
            kv_output = KVConnectorOutput(
                finished_sending=None,
                finished_recving=finished_recving or None,
                invalid_block_ids=connector.get_block_ids_with_load_errors(),
                kv_connector_worker_meta=connector.build_connector_worker_meta(),
            )
            failed = getattr(results, "failed_recving", None)
            if failed:
                kv_output.failed_recving = set(failed)
            connector.clear_connector_metadata()
            outputs.append(self._runner_output(plan, kv_output))
        if self.finish_on_rank0_only:
            # Control: rank 0's report stands for every rank (a scheduler that counted one worker).
            for output in outputs[1:]:
                output.kv_connector_output = KVConnectorOutput()
            self.aggregator._expected_finished_count = 1
        aggregated = self.aggregator.aggregate(outputs)
        if self.finish_on_rank0_only and aggregated is not None:
            worker_meta = aggregated.kv_connector_output.kv_connector_worker_meta
            if worker_meta is not None:
                worker_meta.completed_jobs = {
                    job: count * self.world_size for job, count in worker_meta.completed_jobs.items()
                }
        scheduler.update_from_output(scheduler_output, aggregated)
        return bool(scheduled)

    def _runner_output(self, plan, kv_output):
        from vllm.v1.outputs import ModelRunnerOutput

        req_ids = [item[0] for item in plan]
        sampled = []
        for _, _, n_after, _, request in plan:
            sampled.append([7] if n_after >= request.num_tokens else [])
        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=kv_output,
        )

    def rank_of(self, transfer) -> int:
        """The rank whose device KV a stand-in transfer moves."""
        return self._storage_rank[transfer.dmas[0].device.untyped_storage().data_ptr()]

    def busy(self) -> bool:
        return self.rig.busy()

    def step_until(self, condition, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise AssertionError("condition not reached")
            if not self.step():
                time.sleep(0.002)

    def run(self, timeout: float = 60.0) -> None:
        """Step until every request has finished and every copy job is retired."""
        deadline = time.monotonic() + timeout
        while self.busy():
            if time.monotonic() > deadline:
                raise AssertionError(
                    f"the cluster did not drain in {timeout} s: requests={list(self.rig.scheduler.requests)} "
                    f"jobs={list(self.rig.offloading._jobs)}"
                )
            if not self.step():
                time.sleep(0.002)  # nothing to run: copies are in flight

    def serve(self, token_ids, max_tokens: int = 2):
        request = self.rig.new_request(token_ids, max_tokens)
        self.run()
        return request

    def new_request(self, token_ids, max_tokens: int = 2):
        return self.rig.new_request(token_ids, max_tokens)

    def evict_hbm(self) -> None:
        self.rig.evict_hbm()

    def close(self) -> None:
        for rank in self.ranks:
            rank.worker.shutdown()
        self._module.READBACK_GATE = self._original_gate

    def host_hit(self, request) -> int:
        """Tokens of ``request`` that a host load supplied (the largest hit the lookups reported)."""
        hits = [row[2] or 0 for row in self.rig.lookups_of(request)]
        return max(hits, default=0)

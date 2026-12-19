# SPDX-License-Identifier: Apache-2.0
"""CPU KV offloading with DCP while the target verifies speculative drafts.

DSpark drafts K tokens per step and the target verifies them as K + 1 rows that write
KV at the next K + 1 positions. The rows of rejected drafts leave KV above the
confirmed length, and the scheduler rolls ``num_computed_tokens`` back by the number
rejected. The drafter's own KV is a per-slot ring outside the paged cache, so the
connector never sees it (design doc, "Offloading with speculative decoding").

These tests run vLLM's ``Scheduler`` with the connector and the real host manager
(``SchedulerRig``), feed it drafts and a fixed acceptance pattern, and check:

* every chunk a store job takes ends at or below the confirmed length at the time the
  job is built, and at or below ``num_computed_tokens`` after the step's rollback, so
  no stored chunk holds KV that a rollback gave up;
* a speculative run stores exactly the chunks a plain run of the same tokens stores;
* a replay after an HBM eviction hits up to the aligned boundary, as without drafts;
* the final tail of a finished request is not stored past ``num_tokens - 1``.

    pytest test/unit/vllm/test_offloading_dcp_spec.py
"""

import pytest
from offloading_dcp_utils import (  # noqa: F401  (no_device_sync is an autouse fixture)
    Geometry,
    SchedulerRig,
    no_device_sync,
)

ALIGN = 32  # tokens of one logical block of the global group (DCP 8 x block 4)
DRAFT_TOKEN = 11
SAMPLED_TOKEN = 7
LAYOUTS = [pytest.param(False, id="bf16"), pytest.param(True, id="fp8-carrier")]


@pytest.fixture(params=LAYOUTS)
def geometry(request):
    return Geometry(fp8=request.param)


def prompt(seed: int, length: int) -> list[int]:
    base = 1000 * (seed + 1)
    return list(range(base, base + length))


class SpecRig(SchedulerRig):
    """``SchedulerRig`` whose decoding requests carry ``k`` drafts each step.

    ``accepted`` is a cycle: the drafts the target accepts at each speculative step
    (0 to k). Each step samples ``1 + accepted`` tokens, so the scheduler rolls
    ``num_computed_tokens`` back by the rest, as for DSpark.
    """

    def __init__(
        self, *args, k: int = 7, accepted=(0, 3, 7, 1, 5), commit_rejected=False, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.k = k
        # Planted fault only: the runner commits the rejected drafts as output tokens.
        self.commit_rejected = commit_rejected
        # (request id, group, chunk index, the token ids the chunk covers) of each store job.
        self.stored_tokens: list[tuple[str, int, int, list[int]]] = []
        self._seen: dict[str, list[int]] = {}
        self._accepted = list(accepted)
        self._step_no = 0
        # (request id, group, chunk index, chunk end, step number) of each store job.
        self.store_log: list[tuple[str, int, int, int, int]] = []
        # Violations seen by ``step``: chunk end above the confirmed length at build.
        self.build_violations: list[tuple] = []
        # Violations seen after each step's rollback.
        self.rollback_violations: list[tuple] = []
        self.spec_steps = 0
        self.rejected = 0

    def _arm_drafts(self) -> None:
        for request in self.scheduler.running:
            decoding = (
                request.num_output_tokens > 0
                and request.num_computed_tokens == request.num_tokens - 1
            )
            if decoding and not request.spec_token_ids:
                request.spec_token_ids = [DRAFT_TOKEN] * self.k

    def step(self) -> None:
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingConnectorMetadata,
        )
        from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

        from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
            NeuronOffloadingWorkerMetadata,
        )

        self._arm_drafts()
        scheduler_output = self.scheduler.schedule()
        meta = scheduler_output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        self.stored_jobs.extend(meta.store_jobs.values())
        self.load_jobs.extend(meta.load_jobs.values())
        step_chunks = []
        for job_id, job in meta.store_jobs.items():
            keys = self.offloading._jobs[job_id].keys
            req_status = self.offloading._req_status[job.req_id]
            for group_index, group_state in enumerate(req_status.group_states):
                per_chunk = self.offloading.config.kv_group_configs[
                    group_index
                ].tokens_per_chunk
                for chunk_index, key in enumerate(group_state.offload_keys):
                    if key in keys:
                        self.stored_chunks.add((job.req_id, group_index, chunk_index))
                        end = (chunk_index + 1) * per_chunk
                        step_chunks.append((job.req_id, group_index, chunk_index, end))
                        self.store_log.append(
                            (job.req_id, group_index, chunk_index, end, self._step_no)
                        )
                        request = self.scheduler.requests.get(job.req_id)
                        # A finished request is gone from the scheduler: use the tokens seen when it ended.
                        tokens = (
                            list(request.all_token_ids)
                            if request is not None
                            else self._seen[job.req_id]
                        )
                        self.stored_tokens.append(
                            (job.req_id, group_index, chunk_index, tokens[end - per_chunk : end])
                        )
                        if request is not None and end > request.num_tokens:
                            self.build_violations.append(
                                (job.req_id, group_index, chunk_index, end)
                            )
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
            drafts = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            if drafts:
                accepted = min(
                    self._accepted[self.spec_steps % len(self._accepted)], len(drafts)
                )
                self.spec_steps += 1
                self.rejected += len(drafts) - accepted
                tokens = [SAMPLED_TOKEN] * (1 + accepted)
                if self.commit_rejected:
                    tokens += [DRAFT_TOKEN] * (len(drafts) - accepted)
                sampled.append(tokens)
            else:
                sampled.append([SAMPLED_TOKEN] if done_prefill else [])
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
        for req_id, tokens in zip(req_ids, sampled):
            self._seen[req_id] = list(requests[req_id].all_token_ids) + [
                t for t in tokens if t != -1
            ]
        self.scheduler.update_from_output(scheduler_output, output)
        for req_id, group_index, chunk_index, end in step_chunks:
            request = requests.get(req_id)
            # A finished request is gone; its tail is checked on its own below.
            if request is not None and end > request.num_computed_tokens:
                self.rollback_violations.append(
                    (req_id, group_index, chunk_index, end, request.num_computed_tokens)
                )
        self._step_no += 1


def plain_chunks(geometry, tokens, max_tokens):
    rig = SchedulerRig(geometry, cpu_bytes_to_use=8 << 20)
    request = rig.serve(tokens, max_tokens=max_tokens)
    return rig.stored_by_group(request)


@pytest.mark.parametrize("length", [100, 289, 300, 520])
def test_speculative_run_stores_what_a_plain_run_stores(geometry, length):
    tokens = prompt(length, length)
    rig = SpecRig(geometry, cpu_bytes_to_use=8 << 20)
    request = rig.serve(tokens, max_tokens=120)
    assert rig.spec_steps > 10 and rig.rejected > 10  # drafts were really rolled back
    assert rig.stored_by_group(request) == plain_chunks(geometry, tokens, 120)


@pytest.mark.parametrize("length", [100, 289, 520])
def test_no_stored_chunk_holds_rolled_back_kv(geometry, length):
    rig = SpecRig(geometry, cpu_bytes_to_use=8 << 20, accepted=(0, 7, 2, 0, 4))
    rig.serve(prompt(length + 1, length), max_tokens=150)
    assert rig.store_log
    assert rig.build_violations == []
    assert rig.rollback_violations == []


@pytest.mark.parametrize("accepted", [(0,), (7,), (1, 2, 3)])
def test_final_tail_of_a_finished_request_stays_below_the_last_token(geometry, accepted):
    tokens = prompt(9, 290)
    rig = SpecRig(geometry, cpu_bytes_to_use=8 << 20, accepted=accepted)
    request = rig.serve(tokens, max_tokens=70)
    total = request.num_tokens
    per_chunk = {
        i: c.tokens_per_chunk
        for i, c in enumerate(rig.offloading.config.kv_group_configs)
    }
    for req_id, group, chunk, end, _ in rig.store_log:
        assert end <= total - 1 or end <= request.num_prompt_tokens, (group, chunk, end)
    assert per_chunk  # layout is the one under test


def test_replay_after_eviction_hits_up_to_the_aligned_boundary(geometry):
    tokens = prompt(5, 300)
    rig = SpecRig(geometry, cpu_bytes_to_use=8 << 20)
    rig.serve(tokens, max_tokens=60)
    rig.evict_hbm()
    replay = rig.serve(tokens, max_tokens=60)
    (lookup,) = rig.lookups_of(replay)
    assert lookup[1:3] == (0, (300 - 1) // ALIGN * ALIGN)
    assert lookup[3]
    assert rig.rollback_violations == [] and rig.build_violations == []


def test_hit_followed_by_speculative_decode_runs_to_the_end(geometry):
    """A request that starts from a host hit, then drafts: loads and verify rows share the step loop."""
    tokens = prompt(6, 300)
    rig = SpecRig(geometry, cpu_bytes_to_use=8 << 20)
    rig.serve(tokens, max_tokens=40)
    rig.evict_hbm()
    spec_before = rig.spec_steps
    replay = rig.serve(tokens, max_tokens=90)
    assert replay.num_output_tokens == 90
    assert rig.spec_steps > spec_before
    assert rig.rollback_violations == [] and rig.build_violations == []
    # Continuing from the replay's own output is a hit past the prompt.
    rig.evict_hbm()
    longer = tokens + [SAMPLED_TOKEN] * 90
    extended = rig.serve(longer, max_tokens=4)
    (lookup,) = rig.lookups_of(extended)
    assert lookup[2] % ALIGN == 0 and lookup[2] >= (300 - 1) // ALIGN * ALIGN


def test_no_stored_chunk_holds_a_rejected_draft_token(geometry):
    """Drafts are the token DRAFT_TOKEN and every accepted position becomes SAMPLED_TOKEN, so a stored chunk that
    covers a DRAFT_TOKEN holds KV of a rejected draft."""
    rig = SpecRig(geometry, cpu_bytes_to_use=8 << 20, accepted=(0, 7, 2, 0, 4))
    request = rig.serve(prompt(21, 300), max_tokens=150)
    assert rig.rejected > 10 and rig.stored_tokens
    assert all(DRAFT_TOKEN not in tokens for *_, tokens in rig.stored_tokens)
    assert DRAFT_TOKEN not in request.all_token_ids


def test_planted_commit_of_rejected_drafts_is_caught(geometry):
    """Planted fault (run once, seen to fail the check above): the runner keeps the rejected drafts as output
    tokens, so full blocks that hold them get a key and are stored. The check of the test above must see it."""
    rig = SpecRig(
        geometry, cpu_bytes_to_use=8 << 20, accepted=(0, 7, 2, 0, 4), commit_rejected=True
    )
    rig.serve(prompt(21, 300), max_tokens=150)
    assert rig.rejected > 10
    assert any(DRAFT_TOKEN in tokens for *_, tokens in rig.stored_tokens)

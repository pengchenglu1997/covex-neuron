# SPDX-License-Identifier: Apache-2.0
"""One tensor-parallel rank of the DSpark drafter, for ``test_dspark_drafter.py``.

Run as a script, one process per rank, over a gloo group:
``python dspark_tp_worker.py RANK WORLD WORKDIR ODS``. Rank ``r`` loads its shard of
the checkpoint in ``WORKDIR``, borrows its shard of the target's embedding and LM head,
drives the drafter through a prefill and three verify steps, and checks every draft
against the single-process reference. It writes ``WORKDIR/rank{r}.txt``: ``ok`` and the
drafts, or the mismatch.
"""

import pathlib
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import test_dspark_drafter as t  # noqa: E402

from vllm_neuron import nn as neuron_nn  # noqa: E402
from vllm_neuron.model.neuron_config import (  # noqa: E402
    NeuronConfig,
    OnDeviceSamplingConfig,
)
from vllm_neuron.model.qwen3 import dflash_model, dspark_model  # noqa: E402
from vllm_neuron.model.qwen3 import model as qwen3_model  # noqa: E402
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint  # noqa: E402


class _TPGroup:
    """The parts of vLLM's GroupCoordinator the drafter uses, over gloo."""

    def __init__(self, rank, world):
        self.rank_in_group, self.world_size = rank, world
        self.device_group = dist.group.WORLD
        self.rank_in_group_tensor = torch.tensor([rank], dtype=torch.int32)

    def all_reduce(self, x):
        dist.all_reduce(x, group=self.device_group)
        return x


def main(rank, world, workdir, ods):
    window, k, seed = 8, 3, 21
    # The full-size reference target, built before the group exists (unsharded).
    ck, full_target = t._checkpoint(seed), t._target(seed)
    dist.init_process_group(
        "gloo", init_method=f"file://{workdir}/rendezvous", rank=rank, world_size=world
    )
    group = _TPGroup(rank, world)
    for mod in (qwen3_model, dflash_model, dspark_model):
        mod.get_tp_group = lambda: group
    nc = NeuronConfig(
        on_device_sampling_config=OnDeviceSamplingConfig(all_greedy=True)
        if ods
        else None
    )
    m = dspark_model.DSparkQwen3ForCausalLM.from_configs(
        t._hf_config(window, 3), start_layer_idx=0, neuron_config=nc
    )
    result = SafetensorsCheckpoint(workdir).load_sharded(
        rank, world, m, m.checkpoint_mappings(), torch.device("cpu"), strict=False
    )
    m.assign_checkpoint(result, torch.device("cpu"))

    # The target's embedding and LM head, sharded over the vocabulary like Ergo's.
    vs = t.V // world
    lm_head = neuron_nn.ColumnParallelLinear(
        t.H,
        t.V,
        bias=False,
        dtype=torch.float32,
        gather_output=not ods,
        tp_group=group.device_group,
    )
    with torch.no_grad():
        lm_head.weight.copy_(full_target.lm_head.weight[rank * vs : (rank + 1) * vs])
    embed = torch.nn.Parameter(
        full_target.model.embed_tokens.weight[rank * vs : (rank + 1) * vs].clone()
    )
    shard_target = type(full_target)(
        model=type(full_target)(embed_tokens=type(full_target)(weight=embed)),
        lm_head=lm_head,
    )
    m.alias_target_head(shard_target)
    m.model.allocate_ring(torch.device("cpu"))
    m.num_speculative_tokens = k
    m._return_logits = True  # _step reads (out, drafts, logits)

    reqs = [t._Req(slot=2, prompt_len=20, seed=1), t._Req(slot=0, prompt_len=5, seed=2)]
    accepts = [[2, 0], [3, 1], [0, 3]]
    seen, problems = [], []
    for step in range(len(accepts) + 1):
        _, drafts, _ = t._step(m, reqs, verify=step > 0)
        for b, r in enumerate(reqs):
            _, want = t.reference(
                ck, full_target, r.history, r.anchor, r.anchor_pos, window, k
            )
            got = drafts[b].tolist()
            seen.append(got)
            if got != want:
                problems.append(f"step {step} request {b}: got {got}, want {want}")
        if step < len(accepts):
            for b, (r, a) in enumerate(zip(reqs, accepts[step])):
                r.verify(drafts[b].tolist(), a)
    status = "ok" if not problems else "MISMATCH " + "; ".join(problems)
    pathlib.Path(workdir, f"rank{rank}.txt").write_text(f"{status}\n{seen}\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4] == "1")

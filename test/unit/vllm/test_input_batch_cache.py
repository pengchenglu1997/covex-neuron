# SPDX-License-Identifier: Apache-2.0
"""NeuronInputBatch fills the persistent batch exactly as the stock InputBatch does.

The runner evicts a request that a step does not schedule, and adds it again later, with its
block id lists grown in between or replaced (a resume). The same operations run on a stock
batch and on a caching batch, and every array that the model inputs are built from is
compared after each operation.
"""

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

from vllm_neuron.vllm.worker import neuron_input_batch as nib

BLOCK = 16
MAX_LEN = 4096
GROUPS = 2


def _batch(cls):
    return cls(
        max_num_reqs=8,
        max_model_len=MAX_LEN,
        max_num_batched_tokens=256,
        device=torch.device("cpu"),
        vocab_size=1000,
        block_sizes=[BLOCK] * GROUPS,
        max_num_blocks_per_req=[MAX_LEN // BLOCK] * GROUPS,
        logitsprocs=None,
        logitsprocs_need_output_token_ids=False,
        is_pooling_model=False,
    )


def _state(i, prompt_len, blocks):
    sp = SamplingParams(ignore_eos=True, max_tokens=8)
    sp.update_from_generation_config({}, 0)
    return CachedRequestState(
        req_id=f"r{i}",
        prompt_token_ids=[(i * 97 + j * 13) % 900 + 1 for j in range(prompt_len)],
        mm_features=[],
        sampling_params=sp,
        generator=None,
        block_ids=tuple(
            list(range(10 * i + g + 1, 10 * i + g + 1 + blocks)) for g in range(GROUPS)
        ),
        num_computed_tokens=prompt_len,
        output_token_ids=[5, 6, 7],
        pooling_params=None,
    )


def _snapshot(batch):
    """Everything the model inputs are built from, as plain values."""
    n = batch.num_reqs
    return {
        "req_ids": list(batch.req_ids),
        "num_prompt_tokens": batch.num_prompt_tokens[:n].copy(),
        "num_tokens_no_spec": batch.num_tokens_no_spec[:n].copy(),
        "num_computed": batch.num_computed_tokens_cpu[:n].copy(),
        "token_ids": batch.token_ids_cpu[:n].copy(),
        "is_token_ids": batch.is_token_ids[:n].copy(),
        "blocks": [bt.block_table.np[:n].copy() for bt in batch.block_table.block_tables],
        "blocks_per_row": [bt.num_blocks_per_row[:n].copy() for bt in batch.block_table.block_tables],
    }


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], list) and a[key] and isinstance(a[key][0], np.ndarray):
            for x, y in zip(a[key], b[key], strict=True):
                np.testing.assert_array_equal(x, y, err_msg=key)
        elif isinstance(a[key], np.ndarray):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        else:
            assert a[key] == b[key], key


def _run(script):
    """Apply the same operations to a stock batch and a caching batch; compare after each."""
    stock, fast = _batch(InputBatch), _batch(nib.NeuronInputBatch)
    states = {
        "stock": {},
        "fast": {},
    }
    for step, op in enumerate(script):
        for name, batch in (("stock", stock), ("fast", fast)):
            op(batch, states[name])
        for b in (stock, fast):
            b.condense()
            b.refresh_metadata()
        _assert_same(_snapshot(stock), _snapshot(fast))
    return fast, states["fast"]


def _add(i, prompt_len, blocks):
    def op(batch, states):
        states[i] = _state(i, prompt_len, blocks)
        batch.add_request(states[i])

    return op


def _evict(*ids):
    def op(batch, states):
        for i in ids:
            batch.remove_request(states[i].req_id)

    return op


def _readd(*ids):
    def op(batch, states):
        for i in ids:
            batch.add_request(states[i])

    return op


def _grow(i, extra, outputs=1):
    """A step scheduled the request: new blocks, a new output token, one more computed token."""

    def op(batch, states):
        s = states[i]
        for g, ids in enumerate(s.block_ids):
            ids.extend(range(900 + 10 * i + g, 900 + 10 * i + g + extra))
        s.output_token_ids.extend([9] * outputs)

    return op


def _resume(i, blocks):
    """The runner replaces the block id lists of a request resumed from preemption."""

    def op(batch, states):
        s = states[i]
        s.block_ids = tuple(
            list(range(500 + 10 * i + g, 500 + 10 * i + g + blocks)) for g in range(GROUPS)
        )

    return op


def test_readd_matches_stock_through_interleave_and_resume():
    fast, states = _run(
        [
            _add(0, 300, 20),
            _add(1, 17, 2),
            _add(2, 1024, 64),
            _add(3, 5, 1),
            _evict(0, 2),  # a prefill step: the decodes leave the batch
            _readd(0, 2),  # a decode step: they come back unchanged
            _grow(0, 3),
            _evict(0, 1, 3),
            _grow(1, 1),
            _grow(1, 2, outputs=2),
            _readd(0, 1, 3),  # grown block lists, grown outputs
            _evict(1, 2),
            _resume(1, 7),  # the block lists are new objects
            _readd(1, 2),
            _evict(0, 1, 2, 3),
            _readd(3, 2, 1, 0),  # another order, other rows
        ]
    )
    assert fast.num_reqs == 4


def test_a_new_prompt_for_the_same_request_is_taken():
    """A streaming update replaces the prompt list: the old array must not be reused."""

    def replace_prompt(batch, states):
        s = states[0]
        s.prompt_token_ids = s.prompt_token_ids + [77, 78, 79]
        s.num_computed_tokens = len(s.prompt_token_ids)

    _run([_add(0, 40, 3), _evict(0), replace_prompt, _readd(0)])


def test_a_readd_converts_nothing_and_a_grown_list_converts_only_its_tail():
    batch = _batch(nib.NeuronInputBatch)
    s = _state(0, 2000, 120)
    batch.add_request(s)
    cache = s._neuron_row_cache
    first = cache.converted
    assert first == 2000 + GROUPS * 120

    def evict_and_readd():
        batch.refresh_metadata()
        batch.remove_request(s.req_id)
        batch.condense()
        batch.refresh_metadata()
        batch.add_request(s)

    evict_and_readd()
    assert cache.converted == first  # a re-add copies arrays, converts no list
    for ids in s.block_ids:
        ids.extend([700, 701, 702])
    evict_and_readd()
    assert cache.converted == first + GROUPS * 3  # the new tail only


def test_the_caller_keeps_its_lists():
    batch = _batch(nib.NeuronInputBatch)
    s = _state(0, 64, 4)
    prompt, blocks = s.prompt_token_ids, s.block_ids
    batch.add_request(s)
    assert s.prompt_token_ids is prompt and isinstance(prompt, list)
    assert s.block_ids is blocks and all(type(ids) is list for ids in blocks)


def test_logits_processors_get_the_prompt_list_not_the_cached_array():
    for cls in (InputBatch, nib.NeuronInputBatch):
        batch = _batch(cls)
        s = _state(0, 64, 4)
        prompt = s.prompt_token_ids
        batch.add_request(s)
        index, _, handed, outputs = batch.batch_update_builder.added[-1]
        assert index == 0 and handed is prompt and type(handed) is list, cls
        assert outputs is s.output_token_ids


def test_the_switch_off_builds_the_stock_class():
    assert type(nib.make_input_batch(False, **_kwargs())) is InputBatch
    assert type(nib.make_input_batch(True, **_kwargs())) is nib.NeuronInputBatch


def _kwargs():
    return dict(
        max_num_reqs=2,
        max_model_len=MAX_LEN,
        max_num_batched_tokens=64,
        device=torch.device("cpu"),
        vocab_size=1000,
        block_sizes=[BLOCK],
        max_num_blocks_per_req=[MAX_LEN // BLOCK],
        logitsprocs=None,
        logitsprocs_need_output_token_ids=False,
        is_pooling_model=False,
    )


@pytest.mark.parametrize("value, expected", [(None, False), ("1", True), ("0", False), ("false", False)])
def test_the_environment_variable(monkeypatch, value, expected):
    from vllm_neuron import envs

    if value is None:
        monkeypatch.delenv("VLLM_NEURON_INPUT_BATCH_CACHE", raising=False)
    else:
        monkeypatch.setenv("VLLM_NEURON_INPUT_BATCH_CACHE", value)
    assert envs.VLLM_NEURON_INPUT_BATCH_CACHE is expected

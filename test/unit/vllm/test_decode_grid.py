# SPDX-License-Identifier: Apache-2.0
"""decode_grid_buckets: build only the named (batch, ctx) decode graphs; a step never needs another.

Without the option the worker builds every batch bucket x every context bucket. With it only the named
pairs are built and loaded. A step whose own pair is not named runs the same batch bucket's next larger
named context, so a served step can never ask for a graph that was not warmed (that would compile while
serving, or kill the engine when recompiles are fatal).

    pytest test/unit/vllm/test_decode_grid.py
"""

import dataclasses
import types
from types import SimpleNamespace

import pytest

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.bucket_utils import (
    resolve_decode_ctx,
    validate_decode_grid_buckets,
)
from vllm_neuron.vllm.inductor_cache import _collect_buckets
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

BATCHES = [1, 2, 4, 8, 16, 32]
CTX = [65536, 262144]
MAX_LEN = 524288
# The large batches almost never hold a long context: keep their short-context graphs out.
GRID = [[b, c] for b in BATCHES for c in CTX + [MAX_LEN]]
for dropped in ([16, 65536], [32, 65536], [32, 262144]):
    GRID.remove(dropped)


def _runner(grid, dcp=8):
    runner = SimpleNamespace(
        neuron_config=SimpleNamespace(decode_context_length_buckets=CTX, decode_grid_buckets=grid),
        is_dflash_spec=False,
        _dcp_size=dcp,
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=32)),
        max_model_len=MAX_LEN,
    )
    runner._decode_ctx_bucket_from_max_decode_ctx_len = types.MethodType(
        NeuronModelRunner._decode_ctx_bucket_from_max_decode_ctx_len, runner
    )
    return runner


def _worker(grid):
    neuron_config = SimpleNamespace(
        num_seqs_buckets=BATCHES, decode_context_length_buckets=CTX, decode_grid_buckets=grid
    )
    return SimpleNamespace(model_runner=SimpleNamespace(neuron_config=neuron_config, max_model_len=MAX_LEN))


def _validated():
    return validate_decode_grid_buckets(GRID, BATCHES, CTX, MAX_LEN)


# ---------------------------------------------------------------- the option's own checks


def test_a_valid_grid_is_returned_sorted():
    assert _validated() == sorted(GRID)


@pytest.mark.parametrize(
    "grid, ctx, why",
    [
        ([[1, 65536]], CTX, "must name"),  # the max_model_len pair of batch 1 is missing
        ([[3, MAX_LEN]], CTX, "not in num_seqs_buckets"),
        ([[1, 100000]], CTX, "not in decode_context_length_buckets"),
        ([[1, MAX_LEN], [1, MAX_LEN]], CTX, "twice"),
        ([[1]], CTX, "pair of integers"),
        ([], CTX, "non-empty"),
        ([[1, MAX_LEN]], None, "needs decode_context_length_buckets"),
    ],
)
def test_a_bad_grid_is_refused(grid, ctx, why):
    with pytest.raises(ValueError, match=why):
        validate_decode_grid_buckets(grid, BATCHES, ctx, MAX_LEN)


def test_every_batch_bucket_must_name_its_max_len_graph():
    grid = [g for g in GRID if g != [32, MAX_LEN]]
    with pytest.raises(ValueError, match=r"\[32, 524288\]"):
        validate_decode_grid_buckets(grid, BATCHES, CTX, MAX_LEN)


def test_resolve_takes_the_next_larger_named_context():
    assert resolve_decode_ctx(_validated(), 32, 65536) == MAX_LEN
    assert resolve_decode_ctx(_validated(), 16, 65536) == 262144
    assert resolve_decode_ctx(_validated(), 8, 65536) == 65536
    assert resolve_decode_ctx(None, 32, 65536) == 65536


# ---------------------------------------------------------------- the worker builds exactly the named pairs


def test_the_worker_builds_only_the_named_pairs():
    targets = NeuronWorker._decode_compile_targets(_worker(_validated()))
    assert sorted(targets) == sorted(map(tuple, GRID))
    assert len(targets) == 15


def test_without_the_option_the_worker_builds_the_full_product():
    targets = NeuronWorker._decode_compile_targets(_worker(None))
    assert targets == [(b, c) for b in BATCHES for c in CTX + [MAX_LEN]]
    assert len(targets) == 18


# ---------------------------------------------------------------- no reachable step falls outside the built graphs


@pytest.mark.parametrize("dcp", [1, 8])
@pytest.mark.parametrize("draft", [0, 7])
def test_every_reachable_step_runs_a_built_graph(dcp, draft):
    """Walk the context lengths a step can hold (all batch buckets, edges of every bucket included): the
    graph the runner picks is always one the worker built, and never a smaller context than the step needs."""
    grid = _validated()
    built = set(NeuronWorker._decode_compile_targets(_worker(grid)))
    runner = _runner(grid, dcp=dcp)
    lengths = set(range(0, MAX_LEN, 4093)) | {MAX_LEN - 1}
    for c in CTX + [MAX_LEN]:
        lengths |= {c - 600, c - 256, c - 255, c - 33, c - 1, c}
    for batch in BATCHES:
        for n in sorted(x for x in lengths if 0 < x < MAX_LEN):
            picked = runner._decode_ctx_bucket_from_max_decode_ctx_len(n, draft, batch)
            assert (batch, picked) in built, (batch, n, picked)
            stock = _runner(None, dcp=dcp)._decode_ctx_bucket_from_max_decode_ctx_len(n, draft, batch)
            assert picked >= stock  # the fallback is larger, never smaller


def test_a_pair_left_out_runs_the_larger_graph_of_its_batch():
    grid = _validated()
    runner = _runner(grid, dcp=1)
    assert runner._decode_ctx_bucket_from_max_decode_ctx_len(1000, 0, 32) == MAX_LEN
    assert runner._decode_ctx_bucket_from_max_decode_ctx_len(1000, 0, 16) == 262144
    assert runner._decode_ctx_bucket_from_max_decode_ctx_len(1000, 0, 8) == 65536


def test_without_the_option_the_picker_ignores_the_batch():
    runner = _runner(None, dcp=1)
    got = {runner._decode_ctx_bucket_from_max_decode_ctx_len(1000, 0, b) for b in BATCHES}
    assert got == {65536}
    assert runner._decode_ctx_bucket_from_max_decode_ctx_len(1000, 0) == 65536


# ---------------------------------------------------------------- compile cache


def test_the_grid_enters_the_compile_fingerprint():
    """The field ends in _buckets, so the compile-cache key hashes the resolved pairs."""
    assert "decode_grid_buckets" in {f.name for f in dataclasses.fields(NeuronConfig)}
    off = _collect_buckets(NeuronConfig(decode_context_length_buckets=CTX))
    on = _collect_buckets(NeuronConfig(decode_context_length_buckets=CTX, decode_grid_buckets=_validated()))
    assert off != on
    assert on["decode_grid_buckets"] == sorted(GRID)
    assert off["decode_grid_buckets"] is None

# SPDX-License-Identifier: Apache-2.0
"""Prefill tail buckets (VLLM_NEURON_PREFILL_TAIL_BUCKETS): a short last chunk takes a small bucket.

With host offload most requests come back with a short uncached tail. Without the switch every chunk is
padded to the configured bucket (2,048 rows for Ergo). With it, the scheduler, the runner and the warm-up
all see the same extra buckets, because all three read them through ``resolve_num_batched_tokens_buckets``.

    pytest test/unit/vllm/test_prefill_tail_buckets.py
"""

import dataclasses
from types import SimpleNamespace

import pytest

from vllm_neuron.utils.bucket_utils import (
    add_tail_buckets,
    get_bucket_for_count,
    parse_tail_buckets,
    resolve_num_batched_tokens_buckets,
)
from vllm_neuron.vllm.core.scheduler import NeuronScheduler
from vllm_neuron.vllm.inductor_cache import _collect_buckets
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

ENV = "VLLM_NEURON_PREFILL_TAIL_BUCKETS"
# Ergo: DCP 8 x block 32 = 256, one configured bucket of 2,048.
DCP_STRIDE = 256


def _resolve(**kw):
    return resolve_num_batched_tokens_buckets(
        2048, configured_buckets=[2048], use_configured_buckets=True, dcp_stride=DCP_STRIDE, **kw
    )


def test_unset_leaves_the_configured_buckets_alone(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert _resolve() == [2048]
    monkeypatch.setenv(ENV, "")
    assert _resolve() == [2048]


def test_set_adds_the_tails_below_the_configured_bucket(monkeypatch):
    monkeypatch.setenv(ENV, "1024,512")
    assert _resolve() == [512, 1024, 2048]


def test_the_default_power_of_two_list_is_not_changed_by_tails_it_has(monkeypatch):
    monkeypatch.setenv(ENV, "512")
    got = resolve_num_batched_tokens_buckets(2048, dcp_stride=DCP_STRIDE)
    assert got == [256, 512, 1024, 2048]


@pytest.mark.parametrize(
    "raw, why",
    [
        ("2048", "must be below the largest"),
        ("4096", "must be below the largest"),
        ("384", "multiple of the DCP shard stride"),  # a multiple of 128, not of 256
        ("100", "multiple of 128"),
        ("abc", "not a positive integer"),
        ("0", "not a positive integer"),
    ],
)
def test_a_tail_that_cannot_run_raises(monkeypatch, raw, why):
    monkeypatch.setenv(ENV, raw)
    with pytest.raises(ValueError, match=why):
        _resolve()


def test_without_dcp_a_multiple_of_128_is_enough():
    assert add_tail_buckets([2048], [128, 384], dcp_stride=1) == [128, 384, 2048]
    assert parse_tail_buckets(" 512 , 1024,512") == [512, 1024]


def test_a_short_tail_takes_the_smallest_bucket_that_holds_it(monkeypatch):
    """The scheduler pads with get_bucket_for_count on the resolved list; a full chunk keeps 2,048."""
    monkeypatch.setenv(ENV, "512,1024")
    sched = SimpleNamespace(num_batched_tokens_buckets=_resolve())
    pad = lambda n: NeuronScheduler._calculate_padded_count(sched, n)  # noqa: E731
    assert [pad(n) for n in (1, 300, 512, 513, 700, 1024, 1025, 1500, 2048)] == [
        512, 512, 512, 1024, 1024, 1024, 2048, 2048, 2048,
    ]
    # Without the switch: everything pads to the one bucket.
    monkeypatch.delenv(ENV)
    sched = SimpleNamespace(num_batched_tokens_buckets=_resolve())
    assert {NeuronScheduler._calculate_padded_count(sched, n) for n in (1, 300, 2048)} == {2048}


def test_async_scheduling_pads_the_same_way():
    """Async scheduling and the decode/prefill interleave only reorder steps; the padding rule is shared."""
    from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler

    assert NeuronAsyncScheduler._calculate_padded_count is NeuronScheduler._calculate_padded_count


def test_every_padded_size_has_a_warmed_graph(monkeypatch):
    """Warm-up builds one graph per (rows, segment) pair; each size the scheduler can pad to is in that list."""
    monkeypatch.setenv(ENV, "512,1024")
    buckets = _resolve()
    worker = SimpleNamespace(_prefill_buckets=lambda: (buckets, [2048]))
    targets = NeuronWorker._prefill_compile_targets(worker)
    assert targets == [(512, 2048), (1024, 2048), (2048, 2048)]
    padded = {get_bucket_for_count(n, buckets) for n in range(1, 2049)}
    assert padded == {rows for rows, _ in targets}


def test_the_switch_changes_the_compile_fingerprint(monkeypatch):
    """The compile-cache key hashes the resolved bucket lists, so a server started with tails never
    restores the one-bucket package."""

    @dataclasses.dataclass
    class Cfg:
        num_batched_tokens_buckets: list

    monkeypatch.delenv(ENV, raising=False)
    off = _collect_buckets(Cfg(_resolve()))
    monkeypatch.setenv(ENV, "512,1024")
    on = _collect_buckets(Cfg(_resolve()))
    assert off != on
    assert on["num_batched_tokens_buckets"] == [512, 1024, 2048]

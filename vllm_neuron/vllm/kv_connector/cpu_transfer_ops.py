# SPDX-License-Identifier: Apache-2.0
"""CPU stand-in for libtorch-neuronx-lite's ``async_tensor_transfer_*`` ops.

The async copy mode and the batched sync copy mode of ``NeuronCPUOffloadingWorker``
move blocks with ``torch.ops.neuron.async_tensor_transfer_offload`` and ``..._prefetch``
and observe them with ``..._finish`` and ``..._status``. Those ops exist only where
``libtorch_neuronx_lite`` loads ``libnrt``. In CPU mode (``VLLM_NEURON_CPU_MODE=1``)
this module registers ops with the same schemas that copy with ``Tensor.copy_``, so
the worker's job queue, readback gate, staging, flush and failure handling run on a
CPU host, in unit tests and in the CPU end-to-end test.

What this stand-in models, from the schemas and from what the worker code assumes
of the library (nothing here was observed on a device):

* A transfer is a list of copies. Copy ``i`` takes ``tensor_counts[i]`` tensors from
  each of the flat tensor lists and ``block_counts[i]`` (device block, host block)
  pairs from the flat id lists, and moves those blocks of every tensor of the copy.
* Pairs that are consecutive on both sides, in the order given, are one DMA.
  ``status(transfer)[4]`` is the number of DMAs of the transfer.
* Nothing is copied by a background thread. DMAs advance only inside an op call
  (``submit``, ``finish``, ``status`` and ``ready`` each advance up to ``dma_budget``
  of them), as the library does.
* ``finish(transfer, timeout_ms)`` returns True and forgets the transfer once all its
  DMAs completed, False if the timeout ended first, and raises if a DMA failed.

Tests steer it through ``CONTROL``: ``dma_budget`` (DMAs per call, slows a copy
down), ``hold`` (no DMA progresses while it is set), ``fail_dma`` (the n-th DMA of a
transfer fails, counted from 0 per transfer) and ``unobservable`` (finish raises the
token the worker treats as "completion can no longer be observed"), plus per-transfer
predicates (``can_progress``, ``fail_if``, ``unobservable_if``) and a per-DMA delay
(``dma_delay_s``). ``CONTROL.log`` lists every DMA in the order it ran.

This is not a performance model: a copy here is a memory copy.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field

import torch

# The stand-ins live in their own namespace, so the real ``torch.ops.neuron`` ops
# (registered by libtorch-neuronx-lite once libnrt is installed) never shadow them
# and CPU-mode runs always use the stand-ins.
NAMESPACE = "neuron_cpu_standin"

OPS = (
    "async_tensor_transfer_offload",
    "async_tensor_transfer_prefetch",
    "async_tensor_transfer_finish",
    "async_tensor_transfer_status",
)

_SCHEMAS = {
    "async_tensor_transfer_offload": (
        "async_tensor_transfer_offload(Tensor(a!)[] host_tensors, Tensor[] device_tensors, "
        "int[] tensor_counts, int[] device_block_ids, int[] host_block_ids, "
        "int[] block_counts) -> int"
    ),
    "async_tensor_transfer_prefetch": (
        "async_tensor_transfer_prefetch(Tensor[] host_tensors, Tensor(a!)[] device_tensors, "
        "int[] tensor_counts, int[] device_block_ids, int[] host_block_ids, "
        "int[] block_counts) -> int"
    ),
    "async_tensor_transfer_finish": (
        "async_tensor_transfer_finish(int transfer, int timeout_ms=-1) -> bool"
    ),
    "async_tensor_transfer_status": "async_tensor_transfer_status(int transfer) -> int[]",
    "async_tensor_transfer_ready": "async_tensor_transfer_ready(int transfer) -> bool",
    "async_tensor_transfer_cancel": "async_tensor_transfer_cancel(int transfer) -> ()",
    "async_tensor_transfer_stats": "async_tensor_transfer_stats() -> int[]",
}

UNOBSERVABLE = "TRANSFER_UNOBSERVABLE"


@dataclass
class Control:
    """Test knobs of the stand-in; ``reset`` restores the defaults."""

    dma_budget: int = 1 << 30
    hold: threading.Event = field(default_factory=threading.Event)
    fail_dma: int | None = None
    unobservable: bool = False
    # (transfer id, to_host, tensor index in the copy, device row, host row, rows)
    log: list = field(default_factory=list)
    submits: list = field(default_factory=list)
    # Called before each DMA: ``on_dma(transfer id, to_host, dma index)``.
    on_dma: object = None
    # Seconds each DMA takes (a sleep inside the op call that runs it).
    dma_delay_s: float = 0.0
    # ``can_progress(transfer)`` -> False keeps that transfer's DMAs from running (one rank
    # held back while the others finish).
    can_progress: object = None
    # ``fail_if(transfer)`` -> True fails that transfer at its first DMA; ``unobservable_if`` likewise
    # makes its finish raise the unobservable token.
    fail_if: object = None
    unobservable_if: object = None

    def reset(self) -> None:
        self.fail_if = None
        self.unobservable_if = None
        self.dma_delay_s = 0.0
        self.can_progress = None
        self.dma_budget = 1 << 30
        self.hold.clear()
        self.fail_dma = None
        self.unobservable = False
        self.log.clear()
        self.submits.clear()
        self.on_dma = None


CONTROL = Control()
_LOCK = threading.RLock()
_IDS = itertools.count(1)
_TRANSFERS: dict[int, "_Transfer"] = {}
_registered = False


@dataclass
class _Dma:
    host: torch.Tensor
    device: torch.Tensor
    device_row: int
    host_row: int
    rows: int
    tensor_index: int


@dataclass
class _Transfer:
    transfer_id: int
    to_host: bool
    dmas: list[_Dma]
    done: int = 0
    error: str | None = None
    total_dmas: int = 0


def merge_pairs(device_ids, host_ids) -> list[tuple[int, int, int]]:
    """(device row, host row, rows) of the DMAs for ``device_ids``/``host_ids`` in order."""
    runs: list[tuple[int, int, int]] = []
    for device, host in zip(device_ids, host_ids):
        if runs:
            d0, h0, n = runs[-1]
            if device == d0 + n and host == h0 + n:
                runs[-1] = (d0, h0, n + 1)
                continue
        runs.append((int(device), int(host), 1))
    return runs


def _build(to_host, host_tensors, device_tensors, tensor_counts, device_ids, host_ids, block_counts):
    if len(tensor_counts) != len(block_counts):
        raise ValueError("tensor_counts and block_counts differ in length")
    if len(host_tensors) != len(device_tensors) or sum(tensor_counts) != len(device_tensors):
        raise ValueError("tensor lists do not match tensor_counts")
    if len(device_ids) != len(host_ids) or sum(block_counts) != len(device_ids):
        raise ValueError("block id lists do not match block_counts")
    dmas: list[_Dma] = []
    tensor_at = block_at = 0
    for tensors, blocks in zip(tensor_counts, block_counts):
        dev_part = device_ids[block_at : block_at + blocks]
        host_part = host_ids[block_at : block_at + blocks]
        runs = merge_pairs(dev_part, host_part)
        for index in range(tensors):
            host = host_tensors[tensor_at + index]
            device = device_tensors[tensor_at + index]
            for device_row, host_row, rows in runs:
                if device_row + rows > device.shape[0] or host_row + rows > host.shape[0]:
                    raise ValueError("block id out of range")
                dmas.append(_Dma(host, device, device_row, host_row, rows, index))
        tensor_at += tensors
        block_at += blocks
    return dmas


def _advance(transfer: _Transfer, budget: int) -> None:
    """Run up to ``budget`` DMAs of ``transfer`` (none while ``CONTROL.hold`` is set)."""
    if CONTROL.hold.is_set():
        return
    if CONTROL.can_progress is not None and not CONTROL.can_progress(transfer):
        return
    budget = min(budget, CONTROL.dma_budget)
    while budget > 0 and transfer.done < len(transfer.dmas) and transfer.error is None:
        index = transfer.done
        dma = transfer.dmas[index]
        if CONTROL.dma_delay_s:
            time.sleep(CONTROL.dma_delay_s)
        if CONTROL.on_dma is not None:
            CONTROL.on_dma(transfer.transfer_id, transfer.to_host, index)
        if CONTROL.fail_if is not None and CONTROL.fail_if(transfer):
            transfer.error = "injected transfer failure"
            return
        if CONTROL.fail_dma is not None and index == CONTROL.fail_dma:
            transfer.error = f"injected DMA failure at DMA {index}"
            return
        device_view = dma.device[dma.device_row : dma.device_row + dma.rows]
        host_view = dma.host[dma.host_row : dma.host_row + dma.rows]
        if transfer.to_host:
            host_view.copy_(device_view)
        else:
            device_view.copy_(host_view)
        CONTROL.log.append(
            (
                transfer.transfer_id,
                transfer.to_host,
                dma.tensor_index,
                dma.device_row,
                dma.host_row,
                dma.rows,
            )
        )
        transfer.done += 1
        budget -= 1


def _submit(to_host, host_tensors, device_tensors, tensor_counts, device_ids, host_ids, block_counts):
    dmas = _build(
        to_host, host_tensors, device_tensors, tensor_counts, list(device_ids), list(host_ids), block_counts
    )
    with _LOCK:
        transfer = _Transfer(next(_IDS), to_host, dmas, total_dmas=len(dmas))
        _TRANSFERS[transfer.transfer_id] = transfer
        CONTROL.submits.append((transfer.transfer_id, to_host, len(dmas), time.monotonic()))
        _advance(transfer, 1)
    return transfer.transfer_id


def _offload(host_tensors, device_tensors, tensor_counts, device_ids, host_ids, block_counts):
    return _submit(True, host_tensors, device_tensors, tensor_counts, device_ids, host_ids, block_counts)


def _prefetch(host_tensors, device_tensors, tensor_counts, device_ids, host_ids, block_counts):
    return _submit(False, host_tensors, device_tensors, tensor_counts, device_ids, host_ids, block_counts)


def _get(transfer_id: int) -> _Transfer:
    transfer = _TRANSFERS.get(transfer_id)
    if transfer is None:
        raise RuntimeError(f"unknown transfer {transfer_id}")
    return transfer


def _finish(transfer_id: int, timeout_ms: int = -1) -> bool:
    deadline = None if timeout_ms < 0 else time.monotonic() + timeout_ms / 1e3
    while True:
        with _LOCK:
            transfer = _get(transfer_id)
            if CONTROL.unobservable or (
                CONTROL.unobservable_if is not None and CONTROL.unobservable_if(transfer)
            ):
                del _TRANSFERS[transfer_id]
                raise RuntimeError(f"{UNOBSERVABLE}: completion of transfer {transfer_id} cannot be observed")
            _advance(transfer, 256)
            if transfer.error is not None:
                del _TRANSFERS[transfer_id]
                raise RuntimeError(transfer.error)
            if transfer.done >= len(transfer.dmas):
                del _TRANSFERS[transfer_id]
                return True
        if deadline is not None and time.monotonic() >= deadline:
            return False
        time.sleep(0.0002)


def _status(transfer_id: int) -> list[int]:
    with _LOCK:
        transfer = _get(transfer_id)
        _advance(transfer, 256)
        # Only index 4 (the DMA count) is read by the worker; the others are this
        # stand-in's own: to_host, copies done, error flag, DMAs done, DMAs total.
        return [int(transfer.to_host), 0, int(transfer.error is not None), transfer.done, transfer.total_dmas]


def _ready(transfer_id: int) -> bool:
    with _LOCK:
        transfer = _get(transfer_id)
        _advance(transfer, 256)
        return transfer.done >= len(transfer.dmas) or transfer.error is not None


def _cancel(transfer_id: int) -> None:
    with _LOCK:
        _TRANSFERS.pop(transfer_id, None)


def _stats() -> list[int]:
    with _LOCK:
        return [len(_TRANSFERS)]


def ops():
    """The stand-in op namespace (``torch.ops.neuron_cpu_standin``); call ``register`` first."""
    return getattr(torch.ops, NAMESPACE)


def register() -> bool:
    """Define the stand-in ops in their own namespace; True once they are defined.

    They never touch ``torch.ops.neuron``: real ops there are neither replaced nor
    preferred, the caller picks the namespace.
    """
    global _registered
    with _LOCK:
        if _registered:
            return True
        library = torch.library.Library(NAMESPACE, "FRAGMENT")
        impls = {
            "async_tensor_transfer_offload": _offload,
            "async_tensor_transfer_prefetch": _prefetch,
            "async_tensor_transfer_finish": _finish,
            "async_tensor_transfer_status": _status,
            "async_tensor_transfer_ready": _ready,
            "async_tensor_transfer_cancel": _cancel,
            "async_tensor_transfer_stats": _stats,
        }
        for name, schema in _SCHEMAS.items():
            library.define(schema)
            library.impl(name, impls[name], "CompositeExplicitAutograd")
        globals()["_library"] = library  # keep the registration alive
        _registered = True
        return True

"""The decode graph of an FP8 split pool holds no pool-sized copy or view of the cache (VLLM_NEURON_ERGO_DECODE_EXACT).

Measured on the home compile (4 layers, one global layer, 464,359 pages of 8 KiB per core): the 8-row decode graph carried
3,688 MiB of scratch with the library kernel and 7,316 MiB with our own, against 60 MiB with a BF16 cache. The scratch was
copies of the global layer's pool, 1,814 MiB each (the neff table sums them). What made them, found by compiling variants:

* The K write of a packed cache (``_write_packed_k_bytes_one_pass``) gathered and scattered slots of the 5-D cache
  [blocks, heads, block // 2, D, 2], whose last dimension is 2 bytes wide. The device compiler laid the whole cache out
  again around that scatter (two copies of K). Seeing the cache as [blocks, heads, block // 2, D * 2] did not help (a third
  copy). On a device the write is now a kernel (kernels/kv_write.py) that gets the pool as it is bound
  (``_write_packed_k_kernel``); the torch write stays for the CPU and for carriers.
* The step read the pool in the kernel and wrote it afterwards, both on the bound input. For FP8 that made a copy of V (and
  of K) too. The own-kernel step now writes first and reads what the write left (``_decode_exact_out``): the kernel masks every
  slot at or past a row's fill, and the new token is at the fill, so the result is the same.
* A pool bound as uint8 (an FP8 carrier) is handed to the own kernel as it is and viewed as FP8 inside, after the load: a
  pool-sized ``aten.view.dtype`` in torch is a copy for the device compiler.

These tests trace the decode read and write with the AOT settings of the Neuron backend (the helpers of
test_kv_carrier_graph.py) and fail if one of these comes back: a pool-sized dtype view, a read of the pool that does not
follow the write (own kernel), or a K write of a plain FP8 layer that is not the kernel on a device. The torch fallback of the
read kernel's contract is pinned too. The compile itself (60 MiB of scratch, as BF16) is shown by b4_compile_leg.sh.
"""

import inspect

import pytest
import torch
import torch.nn as nn
from test_kv_carrier_graph import BS, D, FP8, H, NB, VIEW_DTYPE, _attn, _compile

import ergo_neuron.decode_exact as DE
from ergo_neuron.model import ErgoAttention

INDEX_OPS = (
    torch.ops.aten.index.Tensor,
    torch.ops.aten.index_put.default,
    torch.ops.aten.index_put_.default,
    torch.ops.aten._unsafe_index_put.default,
    torch.ops.aten._unsafe_index.Tensor,
)
WRITE_OPS = INDEX_OPS[1:4]


def _u8_carrier(packed):
    """A global layer's K and V bound as uint8 (the runner's carrier of an FP8 cache), K one dim higher when packed."""
    raw = torch.zeros(2 * NB * H * BS * D, dtype=torch.uint8)
    t = raw.view(2, NB, H, BS, D)
    k = t[0].view(NB, H, BS // 2, D, 2) if packed else t[0]
    return raw, _attn(k, t[1], (FP8, packed), packed)


class _Step(nn.Module):
    """What a decode step does to the pool. ``exact``: as the own-kernel step (``_decode_exact_out``): write the new token,
    then read the pool. Not ``exact``: as the library step: read the pool, then write."""

    def __init__(self, attn, exact):
        super().__init__()
        self.a, self.exact = attn, exact

    def _read(self, idx):
        k, v = self.a._squeezed_pools(True) if self.exact else self.a._decode_pools(False)
        # the read stands for the kernel: it needs the pool itself, whatever its dtype
        return k.index_select(0, idx).to(torch.float32).sum() + v.index_select(0, idx).to(torch.float32).sum()

    def forward(self, slot, kn, vn, idx):
        if self.exact:
            self.a._write_kv(kn, vn, slot, BS, prescaled=True, one_row_per_slot=True)
            return self._read(idx)
        out = self._read(idx)
        self.a._write_kv(kn, vn, slot, BS, prescaled=True, one_row_per_slot=True)
        return out


def _nbytes(t):
    return t.numel() * t.element_size()


def _pool_sized_views(nl, half_bytes):
    found = []
    for n in nl.gm.graph.nodes:
        if n.op == "call_function" and n.target == VIEW_DTYPE:
            vals = [n.meta["val"]] + [a.meta["val"] for a in n.args if hasattr(a, "meta")]
            if any(_nbytes(v) >= half_bytes for v in vals):
                found.append(n.name)
    return found


def _ancestors(node):
    seen, stack = set(), [node]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(a for a in n.all_input_nodes)
    return seen


def _trace(packed, exact):
    raw, attn = _u8_carrier(packed)
    comp, nl = _compile(_Step(attn, exact))
    g = torch.Generator().manual_seed(1)
    kv = torch.randn(5, H, D, generator=g).bfloat16()
    comp(torch.tensor([33, 34, 35, 36, 0]), kv, kv * 2, torch.tensor([1, 2]))
    return raw, nl, NB * H * BS * D  # the bytes of one half (K or V) of the pool


@pytest.mark.parametrize("packed", [True, False])
def test_own_kernel_step_has_no_pool_sized_view(packed):
    _, nl, half = _trace(packed, exact=True)
    assert _pool_sized_views(nl, half) == [], "a pool-sized dtype view is back in the decode graph"


@pytest.mark.parametrize("packed", [True, False])
def test_the_check_sees_the_view_of_the_library_read(packed):
    """The library kernel is given the FP8 view it requires: the check must find it, or the test above proves nothing."""
    _, nl, half = _trace(packed, exact=False)
    assert len(_pool_sized_views(nl, half)) == 2  # K and V


def test_the_decode_k_write_of_a_plain_fp8_layer_is_the_kernel_on_a_device(monkeypatch):
    """On a device the packed K write is ``kv_write``: the pool as bound, the byte rows, the slot (-1 for a dead row); no
    gather or scatter of the pool in torch. Off a device, or with the switch off, it stays the torch write."""
    import ergo_neuron.attention as M
    import vllm_neuron.utils.neuron_utils as NU

    g = torch.Generator().manual_seed(3)
    k = torch.zeros(NB, H, BS // 2, D, 2, dtype=FP8)
    v = torch.zeros(NB, H, BS, D, dtype=FP8)
    kn = (torch.randn(3, H, D, generator=g) * 2).bfloat16()
    slot = torch.tensor([2 * BS + 5, 0, 3 * BS + 6])  # the middle row is padding
    calls = []

    def fake_kernel(self, k_flat, slot_mapping, block_size, per_lane=False):
        assert not per_lane  # a plain decode step: one row per request, one call
        calls.append(k_flat.shape)

    monkeypatch.setattr(ErgoAttention, "_write_packed_k_kernel", fake_kernel)
    a = _attn(k, v, None, True)
    a.sliding_window = None
    a.num_kv_heads_per_rank = 1
    monkeypatch.setattr(NU, "can_run_kernel", lambda *args, **kw: False)
    a._write_kv(kn[:, :1], kn[:, :1], slot, BS, prescaled=True, one_row_per_slot=True)
    assert calls == []  # off a device: torch write
    monkeypatch.setattr(NU, "can_run_kernel", lambda *args, **kw: True)
    a._write_kv(kn[:, :1], kn[:, :1], slot, BS, prescaled=True, one_row_per_slot=True)
    assert calls == [(3, D)]
    monkeypatch.setattr(M, "_KV_WRITE_KERNEL", False)
    a._write_kv(kn[:, :1], kn[:, :1], slot, BS, prescaled=True, one_row_per_slot=True)
    assert calls == [(3, D)]  # switch off: torch write again


@pytest.mark.parametrize("packed", [True, False])
def test_own_kernel_step_reads_the_pool_after_its_write(packed):
    """In the graph the read of the pool depends on the write (a scatter), as it does for every layer of a BF16 pool."""
    _, nl, half = _trace(packed, exact=True)
    reads = [n for n in nl.gm.graph.nodes if n.op == "call_function" and n.target == torch.ops.aten.index_select.default]
    assert len(reads) == 2
    for r in reads:
        writers = [a for a in _ancestors(r) if a.op == "call_function" and a.target in WRITE_OPS]
        assert writers, "the kernel's read of the pool does not follow the write"


@pytest.mark.parametrize("packed", [True, False])
def test_library_step_reads_before_it_writes(packed):
    """The library kernel returns the new rows, so its write cannot come first: the pool read is of the bound input."""
    _, nl, half = _trace(packed, exact=False)
    reads = [n for n in nl.gm.graph.nodes if n.op == "call_function" and n.target == torch.ops.aten.index_select.default]
    for r in reads:
        assert not [a for a in _ancestors(r) if a.op == "call_function" and a.target in WRITE_OPS]


@pytest.mark.parametrize("packed", [True, False])
def test_own_kernel_step_is_given_the_bound_buffers(packed):
    raw, attn = _u8_carrier(packed)
    k, v = attn._decode_pools(True)
    assert k.dtype == v.dtype == torch.uint8
    assert k.data_ptr() == attn._k_store.data_ptr() and v.data_ptr() == attn._v_store.data_ptr()
    k8, v8 = attn._decode_pools(False)
    assert k8.dtype == v8.dtype == FP8


def test_a_layer_that_is_not_a_carrier_keeps_its_cache():
    a = _attn(torch.zeros(NB, H, BS, D, dtype=torch.bfloat16), torch.zeros(NB, H, BS, D, dtype=torch.bfloat16), None, False)
    k, v = a._decode_pools(True)
    assert k.dtype == v.dtype == torch.bfloat16


def test_decode_step_reads_its_pools_through_the_helpers():
    """The decode step must take the pools from the helpers: a read of ``self.k_cache`` there brings the view back. The
    library step hands them over with their head dim: at 24 slots and 524,288 tokens, where a step is several calls, the
    squeezed view was compiled as a copy of one half of the global pool (909 MiB of 1,206 in the 32-row graph; 297 without)."""
    for fn, read in ((ErgoAttention.forward_decode, "self._decode_pools(False)"), (ErgoAttention._decode_exact_out, "self._squeezed_pools(True)")):
        src = inspect.getsource(fn)
        assert read in src, fn.__name__
        assert "self.k_cache, self.v_cache" not in src, fn.__name__
    assert "_squeezed_pools(" not in inspect.getsource(ErgoAttention.forward_decode)
    assert "self._decode_pools(exact)" in inspect.getsource(ErgoAttention._squeezed_pools)


@pytest.mark.parametrize("packed", [True, False])
def test_torch_fallback_reads_a_uint8_pool_as_fp8(packed):
    g = torch.Generator().manual_seed(2)
    block, nb, b, t = 32, 9, 3, 4
    kp = (torch.randn(nb, block, D, generator=g) * 2).to(FP8)
    vp = (torch.randn(nb, block, D, generator=g) * 2).to(FP8)
    if packed:
        kin = kp.view(torch.uint8).view(nb, block // 2, 2, D).transpose(2, 3).contiguous().view(FP8)
    else:
        kin = kp
    q = torch.randn(b, 8, D, generator=g).bfloat16()
    table = torch.arange(1, 1 + b * t, dtype=torch.int32).view(b, t) % nb
    filled = torch.tensor([5, 77, 128])
    want = DE.partial_torch(q, kin, vp, table, filled, block, packed)
    got = DE.partial_torch(q, kin.view(torch.uint8), vp.view(torch.uint8), table, filled, block, packed, FP8)
    for a, c in zip(want, got):
        assert torch.equal(a, c)

# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the NKI ring attention kernel of the DSpark drafter (``ring_attention.py``).

Three layers:

* the kernel, run in ``nki.simulate``, against an exact float32 reference of the drafter's read of its ring
  (``qpos - window < stored position <= qpos``, softmax over the visible rows) at the two ring sizes the
  drafter serves, ``R = 4096 + 8`` (window 4096, today's default) and ``R = 32768 + 8`` (the window the
  checkpoint ships), with the ring cases that matter: a request that has not filled the ring, one that wrapped,
  a query block that straddles the wrap point, a slot taken over from a longer request (cleared), a window
  shorter than the ring, several kv heads and query heads per kv head, and tile-count boundaries;
* the drafter's own ``_ring_attention``: the torch path and the kernel path give the same output on the same
  ring;
* the ring's size in device memory per rank.

Tolerance. The reference is float32 on the same BF16 inputs; the kernel rounds the probabilities to BF16 for the
P V matmul (the PSUM accumulation and the softmax statistics are FP32). The error of a request relative to its
largest output value is 0.2 to 0.4 % in every case below (``REL`` is 2 %). A wrong window, slot or tile count moves
the output by 6 % or more: ``test_tolerance_rejects_a_wrong_window`` and
``test_a_short_tile_count_or_a_wrong_tail_mask_is_caught`` show the checks can fail.
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
np = pytest.importorskip("numpy")

import vllm_neuron.functional.attention.ring_attention as ra  # noqa: E402

BF = ml_dtypes.bfloat16
D = 128
SCALE = D**-0.5
REL = 0.02  # max abs error of a request / its largest |reference|; measured at most 0.0038 (BF16 probabilities)
EMPTY = -(1 << 30)


# -- ring builder and reference --------------------------------------------------


def make_ring(B, NKV, G, N, R, hist, slots, window, seed=0, extra_slots=2, stale=None):
    """A ring ``[B + extra_slots, R, NKV, D]`` after each request wrote its history and its query block.

    Request ``b`` sits in ``slots[b]`` with ``hist[b]`` tokens before its anchor; positions
    ``0 .. hist[b] + N - 1`` are written (the last ``R`` of them if more), the block rows ``hist .. hist + N - 1``
    being the queries. ``stale``: slots whose rows hold K/V of an earlier owner (huge values) with an empty
    position, as after ``free_slot``."""
    rng = np.random.default_rng(seed)
    S1 = B + extra_slots
    kr = np.zeros((S1, R, NKV, D), np.float32)
    vr = np.zeros_like(kr)
    rp = np.full((S1, R), EMPTY, np.int32)
    for s in stale or ():
        kr[s] = rng.standard_normal((R, NKV, D)) * 50
        vr[s] = rng.standard_normal((R, NKV, D)) * 50
    qpos = np.zeros((B, N), np.int32)
    for b in range(B):
        s, H = slots[b], hist[b]
        for p in range(max(0, H + N - R), H + N):
            r = p % R
            kr[s, r] = rng.standard_normal((NKV, D))
            vr[s, r] = rng.standard_normal((NKV, D))
            rp[s, r] = p
        qpos[b] = H + np.arange(N)
    q = rng.standard_normal((B, NKV, G * N, D)).astype(BF)
    return q, kr.astype(BF), vr.astype(BF), rp, qpos


def reference(q, kr, vr, rp, qpos, slots, window):
    B, NKV, M, _ = q.shape
    N = qpos.shape[1]
    G = M // N
    out = np.zeros(q.shape, np.float32)
    for b in range(B):
        s = slots[b]
        K, V = kr[s].astype(np.float32), vr[s].astype(np.float32)
        vis = (rp[s][None, :] <= qpos[b][:, None]) & (rp[s][None, :] > qpos[b][:, None] - window)
        for h in range(NKV):
            sc = (q[b, h].astype(np.float32) @ K[:, h].T) * SCALE
            sc = np.where(np.tile(vis, (G, 1)), sc, np.finfo(np.float32).min)
            sc = sc - sc.max(1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(1, keepdims=True)
            out[b, h] = p @ V[:, h]
    return out


def rel_err(out, ref):
    """Worst request: max abs error / max |reference| of that request (the outputs are averages of V, so their
    size depends on how many rows a request sees)."""
    e = np.abs(out - ref).reshape(out.shape[0], -1).max(axis=1)
    s = np.abs(ref).reshape(ref.shape[0], -1).max(axis=1)
    return float((e / s).max())


def run_kernel(q, kr, vr, rp, qpos, slots, window):
    B, N = qpos.shape
    R = kr.shape[1]
    vis = (rp[slots][:, None, :] <= qpos[:, :, None]) & (rp[slots][:, None, :] > qpos[:, :, None] - window)
    mask = ra.build_ring_mask(torch.from_numpy(vis), R).float().numpy().astype(BF)
    row_base = ra.ring_attention_row_base(torch.tensor(slots), R).numpy()
    n_tiles = ra.ring_attention_n_tiles(torch.from_numpy(qpos.max(axis=1)), R).numpy()
    out = nki.simulate(ra.ring_attention_kernel)(q, kr, vr, mask, row_base, n_tiles, scale=SCALE)
    return np.asarray(out, np.float32), n_tiles[:, 0].tolist()


# (id, B, NKV, G, N, R, window, hist, slots, stale slots)
CASES = [
    # R = 4104: serving ring of window 4096, N = K = 7 drafts, one request per kind
    ("r4104-short-mid-wrapped", 3, 1, 1, 7, 4104, 4096, [50, 3000, 9000], [0, 2, 1], ()),
    ("r4104-block-straddles-wrap", 2, 1, 1, 7, 4104, 4096, [4104 - 3, 2 * 4104 - 4], [1, 0], ()),
    ("r4104-tile-boundaries", 4, 1, 1, 8, 4104, 4096, [504, 505, 511, 4096 - 8], [0, 1, 2, 3], ()),
    # R = 32776: the window the checkpoint ships
    ("r32776-short-and-wrapped", 2, 1, 1, 8, 32776, 32768, [100, 40000], [0, 1], ()),
    ("r32776-block-straddles-wrap", 1, 1, 1, 8, 32776, 32768, [32776 - 3], [2], ()),
    # window shorter than the ring: old rows stay stored but must not be read
    ("window-300-of-1032", 2, 1, 1, 7, 1032, 300, [900, 2500], [0, 1], ()),
    # several kv heads, two query heads per kv head
    ("2kv-2q-per-kv", 2, 2, 2, 5, 1032, 1024, [700, 2000], [1, 0], ()),
    # VLLM_NEURON_DSPARK_GROUP_RING at TP 64: all 8 query heads of the kv head, 24 slots over 8 replicas = 3 rows + scratch
    ("split-ring-8q-per-kv", 3, 1, 8, 8, 32776, 32768, [100, 20000, 40000], [0, 2, 1], ()),
    ("split-ring-one-row-unused", 3, 1, 8, 8, 4104, 4096, [700, 0, 9000], [1, 3, 0], ()),
    # a slot taken over from a longer request: its rows hold huge stale K/V with empty positions
    ("slot-reuse-cleared", 2, 1, 1, 7, 1032, 1024, [10, 600], [0, 1], (0, 1)),
    # no history (first block of a request) and the scratch slot of padding rows
    ("no-history-and-scratch", 2, 1, 1, 7, 1032, 1024, [0, 3], [0, 3], ()),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_kernel_matches_reference(case):
    _, B, NKV, G, N, R, window, hist, slots, stale = case
    q, kr, vr, rp, qpos = make_ring(B, NKV, G, N, R, hist, slots, window, seed=1, stale=stale)
    out, tiles = run_kernel(q, kr, vr, rp, qpos, slots, window)
    ref = reference(q, kr, vr, rp, qpos, slots, window)
    assert not np.isnan(out).any()
    err = rel_err(out, ref)
    print(f"{case[0]}: max abs err {np.abs(out - ref).max():.2e}, relative {err:.2e}, tiles visited {tiles} of {-(-R // 512)}")
    assert err < REL


def test_tile_count_is_what_the_last_position_needs():
    # n_tiles = ceil(min(last position + 1, R) / 512)
    last = torch.tensor([0, 510, 511, 512, 1023, 4103, 4104, 99999])
    got = ra.ring_attention_n_tiles(last, 4104)
    assert got[:, 0].tolist() == [1, 1, 1, 2, 2, 9, 9, 9]
    assert (got == got[:, :1]).all() and got.shape == (8, 128)
    assert ra.ring_attention_n_tiles(torch.tensor([32775]), 32776)[0, 0].item() == 65


def test_a_short_tile_count_or_a_wrong_tail_mask_is_caught():
    """Two ways to break the kernel's inputs, each moves the output well past REL: one tile too few for a request
    that needs them all, and the last tile's overlap columns left visible (the rows the tile before covered are then
    counted twice)."""
    B, N, R, window = 2, 8, 4104, 4096
    hist, slots = [9000, 4000], [0, 1]  # both read the whole ring
    q, kr, vr, rp, qpos = make_ring(B, 1, 1, N, R, hist, slots, window, seed=4)
    ref = reference(q, kr, vr, rp, qpos, slots, window)
    vis = (rp[slots][:, None, :] <= qpos[:, :, None]) & (rp[slots][:, None, :] > qpos[:, :, None] - window)
    mask = ra.build_ring_mask(torch.from_numpy(vis), R).float().numpy().astype(BF)
    row_base = ra.ring_attention_row_base(torch.tensor(slots), R).numpy()
    n_tiles = ra.ring_attention_n_tiles(torch.from_numpy(qpos.max(axis=1)), R).numpy()
    assert n_tiles[0, 0] == 9
    good = np.asarray(nki.simulate(ra.ring_attention_kernel)(q, kr, vr, mask, row_base, n_tiles, scale=SCALE), np.float32)
    assert rel_err(good, ref) < REL
    short = n_tiles.copy()
    short[0] -= 1
    out = np.asarray(nki.simulate(ra.ring_attention_kernel)(q, kr, vr, mask, row_base, short, scale=SCALE), np.float32)
    assert rel_err(out[:1], ref[:1]) > 2 * REL  # one tile of nine: 6 % of the output (the kernel's own error is < 1 %)
    assert rel_err(out[1:], ref[1:]) < REL  # the other request is untouched
    # the last tile starts at row 4104 - 512 = 3592; its first 504 columns (rows 3592 .. 4095) were already read
    # by the tiles before it, so they carry -1e30. Unmasked, they are counted twice.
    plain = np.where(vis, 0.0, -1e30).astype(np.float32).astype(BF)
    wrong = np.concatenate([plain[..., :4096], plain[..., 3592:4096], plain[..., 4096:]], axis=-1)[..., : 9 * 512]
    out2 = np.asarray(nki.simulate(ra.ring_attention_kernel)(q, kr, vr, wrong, row_base, n_tiles, scale=SCALE), np.float32)
    assert rel_err(out2, ref) > 5 * REL


def test_tolerance_rejects_a_wrong_window():
    """The check can fail: the same output compared with a reference whose window is 1 row too short, and with
    one that reads the wrong slot, is off by far more than REL."""
    B, N, R, window = 2, 7, 1032, 1024
    hist, slots = [900, 2500], [0, 1]
    q, kr, vr, rp, qpos = make_ring(B, 1, 1, N, R, hist, slots, window, seed=2)
    out, _ = run_kernel(q, kr, vr, rp, qpos, slots, window)
    assert rel_err(out, reference(q, kr, vr, rp, qpos, slots, window)) < REL
    short = reference(q, kr, vr, rp, qpos, slots, window - 300)
    assert rel_err(out, short) > 5 * REL
    swapped = reference(q, kr, vr, rp, qpos, slots[::-1], window)
    assert rel_err(out, swapped) > 5 * REL


# -- the drafter's own ring read: torch path against kernel path ------------------------------


class _One:
    world_size, rank_in_group, device_group = 1, 0, None
    rank_in_group_tensor = torch.tensor([0], dtype=torch.int32)

    def all_reduce(self, x):
        return x


@pytest.fixture(autouse=True)
def one_rank(monkeypatch):
    from vllm_neuron.model.qwen3 import dflash_model, dspark_model, model as qwen3_model

    for mod in (qwen3_model, dflash_model, dspark_model):
        monkeypatch.setattr(mod, "get_tp_group", lambda: _One())


def _tiny_backbone(R_window, slots, nh=2, nkv=1, layers=1, device="cpu"):
    """A DSparkQwen3Model with real head dim 128, BF16, random weights, one rank."""
    from vllm_neuron.model.qwen3 import dspark_model

    hf = {
        "architectures": ["DSparkDraftModel"],
        "vocab_size": 64,
        "hidden_size": 256,
        "intermediate_size": 128,
        "num_hidden_layers": layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": D,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "torch_dtype": torch.bfloat16,
        "block_size": 8,
        "sliding_window": 32768,
        "dflash_config": {"mask_token_id": 3, "target_layer_ids": [0], "markov_rank": 8},
        "dspark_window": R_window,
        "dspark_ring_slots": slots,
    }
    cfg = dspark_model.DSparkConfig.from_configs(hf)
    m = dspark_model.DSparkQwen3Model(cfg)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in m.parameters():
            if p.is_meta:
                continue
        for layer in m.layers:
            a = layer.self_attn
            for name in ("qkv_proj_weight", "o_proj_weight"):
                w = getattr(a, name)
                setattr(a, name, torch.nn.Parameter(
                    (torch.randn(w.shape, generator=g) * w.shape[-1] ** -0.5).to(torch.bfloat16), requires_grad=False))
            for n in ("q_norm", "k_norm"):
                getattr(a, n).weight = torch.nn.Parameter(torch.ones(D, dtype=torch.bfloat16), requires_grad=False)
    m.allocate_ring(torch.device(device))
    return m


def test_drafter_ring_attention_torch_path_equals_kernel_path(monkeypatch):
    from vllm_neuron import envs

    window, slots = 1024, 3
    m = _tiny_backbone(window, slots, nh=2, nkv=1)  # two query heads per kv head
    B, N = 2, 7
    R = m.ring_len
    # fill the ring: request 0 in slot 1 with 300 tokens of history, request 1 in slot 0 with a wrapped 2500
    g = torch.Generator().manual_seed(3)
    for layer in range(len(m.layers)):
        m.k_ring[layer].copy_((torch.randn(m.k_ring[layer].shape, generator=g)).to(torch.bfloat16))
        m.v_ring[layer].copy_((torch.randn(m.v_ring[layer].shape, generator=g)).to(torch.bfloat16))
    m.ring_pos.fill_(EMPTY)
    hist = {1: 300, 0: 2500}
    for slot, H in hist.items():
        for p in range(max(0, H - R), H):
            m.ring_pos[slot, p % R] = p
    ring_slots = torch.tensor([1, 0], dtype=torch.int32)
    positions = torch.tensor([300 + i for i in range(N)] + [2500 + i for i in range(N)], dtype=torch.int32)
    x = torch.randn(B * N, 256, generator=g).to(torch.bfloat16)
    cos, sin = m.rotary_emb(positions, device=x.device, dtype=x.dtype)
    attn = m.layers[0].self_attn

    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_RING_KERNEL", 0, raising=False)
    ref = m._ring_attention(0, attn, x, cos, sin, ring_slots, positions).float()

    def sim_call(q, k_ring, v_ring, mask, row_base, n_tiles, scale):
        out = nki.simulate(ra.ring_attention_kernel)(
            q.float().numpy().astype(BF),
            k_ring.float().numpy().astype(BF),
            v_ring.float().numpy().astype(BF),
            mask.float().numpy().astype(BF),
            row_base.numpy(),
            n_tiles.numpy(),
            scale=scale,
        )
        return torch.from_numpy(np.asarray(out, np.float32)).to(torch.bfloat16)

    from vllm_neuron.model.qwen3 import dspark_model

    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_RING_KERNEL", 1, raising=False)
    monkeypatch.setattr(dspark_model, "ring_attention_call", sim_call)
    monkeypatch.setattr(dspark_model, "can_run_kernel", lambda *a, **k: True)
    got = m._ring_attention(0, attn, x, cos, sin, ring_slots, positions).float()
    err = (got - ref).abs().max().item()
    print(f"drafter _ring_attention kernel vs torch: max abs err {err:.2e}, output scale {ref.abs().max():.2f}")
    assert err < 0.05 * max(1.0, ref.abs().max().item())
    # the kernel path must not be the torch path under another name: a wrong window moves the output
    m.window = window // 2
    other = m._ring_attention(0, attn, x, cos, sin, ring_slots, positions).float()
    assert (other - got).abs().max() > 10 * err


def test_drafter_dispatch_through_the_torch_wrapper_on_cpu(monkeypatch):
    """The production call path (``can_run_kernel`` gate, ``wrap_nki`` launch at grid 1, torch tensors in and
    out), with the NKI simulator on, and nothing replaced. Same ring as the test above."""
    from vllm_neuron import envs

    if ra._wrapped_kernel is None:
        pytest.skip("libtorch_neuronx_lite.nki is not importable")
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    window, slots = 1024, 2
    m = _tiny_backbone(window, slots, nh=2, nkv=1)
    B, N = 2, 7
    R = m.ring_len
    g = torch.Generator().manual_seed(5)
    m.k_ring[0].copy_(torch.randn(m.k_ring[0].shape, generator=g).to(torch.bfloat16))
    m.v_ring[0].copy_(torch.randn(m.v_ring[0].shape, generator=g).to(torch.bfloat16))
    m.ring_pos.fill_(EMPTY)
    for slot, H in {1: 200, 0: 1500}.items():
        for p in range(max(0, H - R), H):
            m.ring_pos[slot, p % R] = p
    ring_slots = torch.tensor([1, 0], dtype=torch.int32)
    positions = torch.tensor([200 + i for i in range(N)] + [1500 + i for i in range(N)], dtype=torch.int32)
    x = torch.randn(B * N, 256, generator=g).to(torch.bfloat16)
    cos, sin = m.rotary_emb(positions, device=x.device, dtype=x.dtype)
    attn = m.layers[0].self_attn
    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_RING_KERNEL", 0, raising=False)
    ref = m._ring_attention(0, attn, x, cos, sin, ring_slots, positions).float()
    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_RING_KERNEL", 1, raising=False)
    assert m._use_ring_kernel()
    got = m._ring_attention(0, attn, x, cos, sin, ring_slots, positions).float()
    err = (got - ref).abs().max().item()
    print(f"through wrap_nki on CPU: max abs err {err:.2e}, output scale {ref.abs().max():.2f}")
    assert err < 0.05 * ref.abs().max().item()


def _materialize(m, seed=11):
    """Give every parameter of a backbone built on meta tensors a value (norm weights 1, others small)."""
    g = torch.Generator().manual_seed(seed)
    for name, p in list(m.named_parameters()):
        mod = m
        *path, leaf = name.split(".")
        for part in path:
            mod = getattr(mod, part)
        if "norm" in leaf or "norm" in path[-1:] + [""]:
            val = torch.ones(p.shape, dtype=p.dtype)
        else:
            val = (torch.randn(p.shape, generator=g) * (p.shape[-1] ** -0.5)).to(p.dtype)
        setattr(mod, leaf, torch.nn.Parameter(val, requires_grad=False))
    m._build_fused_kv_buffers()


def _block_case(monkeypatch, layers, window, N):
    """A backbone with a ring of a short request (slot 1), a wrapped one (slot 0) and a padded row on the scratch
    slot, and the inputs of one block forward. Returns ``(model, ids, positions, ring_slots, ring snapshot)``."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    slots = 3
    m = _tiny_backbone(window, slots, nh=2, nkv=1, layers=layers)
    _materialize(m)
    R = m.ring_len
    g = torch.Generator().manual_seed(6)
    for layer in range(layers):
        m.k_ring[layer].copy_(torch.randn(m.k_ring[layer].shape, generator=g).to(torch.bfloat16))
        m.v_ring[layer].copy_(torch.randn(m.v_ring[layer].shape, generator=g).to(torch.bfloat16))
    m.ring_pos.fill_(EMPTY)
    for slot, H in {1: 150, 0: 3000}.items():
        for p in range(max(0, H - R), H):
            m.ring_pos[slot, p % R] = p
    ring_slots = torch.tensor([1, 0, slots], dtype=torch.int32)  # the last row is padding: scratch slot
    positions = torch.tensor(
        [150 + i for i in range(N)] + [3000 + i for i in range(N)] + [i for i in range(N)], dtype=torch.int32
    )
    ids = torch.randint(0, 64, (3 * N,), generator=g, dtype=torch.int32)
    return m, ids, positions, ring_slots, [t.clone() for t in m.k_ring] + [m.ring_pos.clone()]


def test_kernel_path_traces_under_dynamo_fullgraph(monkeypatch):
    """The drafter graph is traced, not run eagerly: the whole block forward with the kernel call (dict of shared
    mask and tile counts, the wrap_nki launch) goes through ``torch.compile(fullgraph=True)`` without a graph break
    and gives what the eager run gives."""
    from vllm_neuron import envs

    m, ids, positions, ring_slots, ring0 = _block_case(monkeypatch, layers=2, window=1024, N=7)
    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_RING_KERNEL", 1, raising=False)
    eager = m.forward(ids, positions, ring_slots).float()
    for t, t0 in zip(m.k_ring + [m.ring_pos], ring0):
        t.copy_(t0)
    torch._dynamo.reset()
    compiled = torch.compile(m.forward, backend="eager", fullgraph=True)
    got = compiled(ids, positions, ring_slots).float()
    assert torch.equal(got, eager)


def test_backbone_forward_torch_path_equals_kernel_path(monkeypatch):
    """Three layers of the drafter's block forward, as ``forward`` runs them (the layers share the mask and the tile
    counts the first one builds): hidden states of the kernel path against the torch path, on a ring that holds a
    short request, a wrapped one and the scratch slot of a padded row."""
    from vllm_neuron import envs

    window, N = 1024, 7
    m, ids, positions, ring_slots, ring0 = _block_case(monkeypatch, layers=3, window=window, N=N)
    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_RING_KERNEL", 0, raising=False)
    ref = m.forward(ids, positions, ring_slots).float()
    for t, t0 in zip(m.k_ring + [m.ring_pos], ring0):
        t.copy_(t0)
    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_RING_KERNEL", 1, raising=False)
    got = m.forward(ids, positions, ring_slots).float()
    real = slice(0, 2 * N)  # the padded row's output is discarded by the drafter
    err = ((got - ref).abs()[real].max() / ref.abs()[real].max()).item()
    print(f"3-layer block forward, kernel vs torch: relative max err {err:.2e}")
    assert not torch.isnan(got[real]).any()
    assert err < 0.03
    m.window = window // 2
    other = m.forward(ids, positions, ring_slots).float()
    assert ((other - got).abs()[real].max() / ref.abs()[real].max()).item() > 3 * err


def test_kernel_flag_without_a_runnable_kernel_falls_back_to_torch(monkeypatch, caplog):
    """VLLM_NEURON_DSPARK_RING_KERNEL=1 where the kernel cannot run (CPU without the simulator, or a ring under
    512 rows) gives the torch path and one warning, not an error."""
    from vllm_neuron import envs

    monkeypatch.delenv("NKI_SIMULATOR", raising=False)
    monkeypatch.setattr(envs, "VLLM_NEURON_DSPARK_RING_KERNEL", 1, raising=False)
    m = _tiny_backbone(1024, 2, nh=2, nkv=1)
    assert not m._use_ring_kernel()
    assert not m._use_ring_kernel()
    assert sum("cannot serve this setup" in r.message for r in caplog.records) <= 1
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    small = _tiny_backbone(100, 2, nh=2, nkv=1)  # ring of 108 rows
    assert not small._use_ring_kernel()


# -- the ring's memory ---------------------------------------------------------------------------


@pytest.mark.parametrize("window,slots", [(4096, 33), (32768, 33), (32768, 5)])
def test_ring_bytes_per_rank(window, slots):
    """Per rank at TP 64 (one kv head of 128): K, V in BF16 for 5 layers, plus an int32 position per row."""
    m = _tiny_backbone(window, slots - 1, nh=1, nkv=1, layers=5, device="meta")
    got = m.ring_bytes()
    rows = (window + 8) * slots
    want = 2 * 5 * rows * 128 * 2 + rows * 4
    assert got == want
    print(f"window {window}, {slots} slots: ring {got / 2**20:.0f} MiB per rank")


# -- the launch grid at LNC 2 -------------------------------------------------------------------


def test_device_call_launches_with_the_grid_of_the_lnc_degree(monkeypatch):
    """neuronx-cc refuses a grid-1 NKI kernel in a graph compiled at LNC 2 (NCC_EVRF066): the off-device compile
    of the drafter at LNC 2 failed on it. The device path must launch with a grid equal to the LNC degree; the CPU
    path keeps grid 1."""
    grids = []

    class Recorder:
        def __getitem__(self, grid):
            grids.append(grid)
            return lambda *args, **kwargs: None

    monkeypatch.setattr(ra, "_wrapped_kernel", Recorder())
    monkeypatch.setattr(ra, "get_logical_nc_config", lambda: 2, raising=False)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "0")
    ra.ring_attention_call(None, None, None, None, None, None, scale=SCALE)
    monkeypatch.setattr(ra, "get_logical_nc_config", lambda: 1, raising=False)
    ra.ring_attention_call(None, None, None, None, None, None, scale=SCALE)
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    monkeypatch.setattr(ra, "get_logical_nc_config", lambda: 2, raising=False)
    ra.ring_attention_call(None, None, None, None, None, None, scale=SCALE)
    assert grids == [2, 1, 1]

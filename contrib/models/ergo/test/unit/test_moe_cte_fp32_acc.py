# SPDX-License-Identifier: Apache-2.0
"""Prefill routed-expert kernel (``ergo_moe_cte_kernel``): FP32 accumulation against the earlier BF16 accumulation.

The kernel adds the per-block rows of its two LNC cores and the per-expert rows of each token. POLICY.md asks for FP32
accumulation of reductions, so the kernel keeps those partial sums in FP32 and rounds to the hidden dtype once, at the
end (``_ACC_DTYPE``). These tests run the real kernel on the NKI CPU simulator (``nki.simulate``, one core) at the
prefill chunk sizes, with the accumulation dtype set to BF16 (the earlier behaviour) and to FP32, and compare both
with an exact float32 reference computed on the same inputs.

What this shows: the error of the accumulation, in the simulator's arithmetic. What it does not show: SBUF fit and
the LNC-2 core exchange (see ``test_nki_birsim.py`` and the BIRSim cases at the bottom, opt-in), device numerics, timing.

The reference is float32 end to end. The kernel also rounds the up-projection output to BF16 before the down
projection (compute dtype); that error is the same for both accumulation dtypes and sets a floor. ``_reference`` can
round it the same way (``round_h=True``), which isolates the part the accumulation is responsible for.
"""

import math
import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
import nki.language as nl  # noqa: E402

import ergo_neuron.kernels.moe_cte as M  # noqa: E402

BF16 = ml_dtypes.bfloat16
FP8 = ml_dtypes.float8_e4m3fn
FP8_TRN2 = ml_dtypes.float8_e4m3
B = 256  # moe._PREFILL_BLOCK
TOP_K = 8  # the router's top_k; the block count bound uses it


def _case(T, H, I, E, p, seed, pad_frac=0.0):
    """Inputs of one kernel call. ``p`` is the chance a token picks a given local expert (served: 8 / 256, with 4
    local experts per core; a larger ``p`` stresses the sum over several experts). The last ``pad_frac`` of the rows
    are bucket padding and route nowhere.

    Weights are FP8 with per-channel scales and a few large channels, activations carry a per-channel scale spread,
    so the expert outputs have the outlier channels a trained model has. These are not trained weights."""
    rng = np.random.default_rng(seed)
    chan = np.exp(rng.standard_normal(H) * 0.5).astype(np.float32)  # per-channel activation scale spread
    x = (rng.standard_normal((T, H)) * 0.5 * chan).astype(BF16)
    mask = rng.random((T, E)) < p
    if pad_frac:
        mask[int(T * (1 - pad_frac)):] = False
    comb = (rng.uniform(0.2, 2.0, (T, E)).astype(np.float32) * mask).astype(BF16).astype(np.float32)
    up = rng.standard_normal((E, H, I)).astype(np.float32).astype(FP8)
    down = rng.standard_normal((E, I, H)).astype(np.float32)
    down *= np.exp(rng.standard_normal((E, 1, H)) * 0.7)  # a few large output channels
    down = down.astype(FP8)
    up_scale = np.zeros((E, 2, I), np.float32)  # the kernel reads slot 1; Ergo has no gate
    up_scale[:, 1, :] = 2.0 ** -rng.integers(4, 7, (E, I))
    down_scale = (2.0 ** -rng.integers(3, 6, (E, 1, H))).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, (E, H)).astype(np.float32)
    total = T * min(TOP_K, E)
    n_blocks = min(math.ceil((total - (E - 1)) / B) + E - 1, total)
    counts = (comb != 0).sum(0)
    per_expert = -(-counts // B)
    cum = np.cumsum(per_expert)
    tok = -np.ones(n_blocks * B, np.int32)
    start = np.concatenate([[0], cum[:-1]]) * B
    for e in range(E):
        ids = np.nonzero(comb[:, e])[0]
        tok[start[e]: start[e] + len(ids)] = ids
    block_to_expert = (np.arange(n_blocks)[:, None] >= cum[None, :-1]).sum(1).astype(np.int32)
    cond = (tok.reshape(n_blocks, B) != -1).any(1).astype(np.int32)
    return dict(
        x=x, comb=comb, up=up, down=down, up_scale=up_scale, down_scale=down_scale, norm=norm, tok=tok,
        block_to_expert=block_to_expert, cond=np.concatenate([cond, np.zeros(2, np.int32)]),
        real_blocks=int(per_expert.sum()), n_blocks=n_blocks,
        multi=int(((comb != 0).sum(1) > 1).sum()),  # tokens that sum two or more experts
    )


def _reference(c, eps=1e-6, round_h=False):
    """float32 reference on the same inputs. ``round_h`` rounds the up-projection output to BF16 like the kernel."""
    x = c["x"].astype(np.float32)
    out = np.zeros(x.shape, np.float32)
    for e in range(c["comb"].shape[1]):
        ids = np.nonzero(c["comb"][:, e])[0]
        if not len(ids):
            continue
        h = np.maximum((x[ids] @ c["up"][e].astype(np.float32)) * c["up_scale"][e, 1], 0) ** 2
        if round_h:
            h = h.astype(BF16).astype(np.float32)
        y = (h @ c["down"][e].astype(np.float32)) * c["down_scale"][e, 0]
        y = y / np.sqrt((y * y).mean(-1, keepdims=True) + eps) * c["norm"][e]
        out[ids] += y * c["comb"][ids, e: e + 1]
    return out


def _kwargs(c, fp8):
    return dict(
        hidden_states=c["x"], expert_affinities_masked=c["comb"].reshape(-1, 1).astype(BF16),
        up_weight=c["up"].astype(np.float32).astype(fp8), up_scale=c["up_scale"],
        down_weight=c["down"].astype(np.float32).astype(fp8), down_scale=c["down_scale"],
        expert_norm=c["norm"], token_position_to_id=c["tok"], block_to_expert=c["block_to_expert"],
        conditions=c["cond"], block_size=B, num_static_block=0, eps=1e-6,
    )


def _run_sim(c, acc_dtype, monkeypatch):
    monkeypatch.setattr(M, "_ACC_DTYPE", acc_dtype)
    return np.asarray(nki.simulate(M.ergo_moe_cte_kernel)(**_kwargs(c, FP8)), np.float32)


def _errors(out, ref):
    """(relative RMS error, 99.9th percentile |error| / max |ref|, max |error| / max |ref|) over the rows the
    reference touches."""
    live = np.abs(ref).sum(1) > 0
    d = np.abs((out - ref)[live])
    scale = np.abs(ref).max()
    return float(np.sqrt((d * d).mean() / (ref[live] ** 2).mean())), float(np.percentile(d, 99.9) / scale), float(d.max() / scale)


def report(tag, out_bf16, out_fp32, c):
    ref = _reference(c)
    ref_r = _reference(c, round_h=True)
    row = {
        "vs_f32": (_errors(out_bf16, ref), _errors(out_fp32, ref)),
        "vs_f32_roundh": (_errors(out_bf16, ref_r), _errors(out_fp32, ref_r)),
    }
    for k, (b, f) in row.items():
        print(
            f"[fp32acc] {tag} {k}: bf16 rms={b[0]:.3e} p999={b[1]:.3e} max={b[2]:.3e} | "
            f"fp32 rms={f[0]:.3e} p999={f[1]:.3e} max={f[2]:.3e}",
            flush=True,
        )
    return row


def assert_not_worse(row):
    """RMS and the 99.9th percentile must not rise. The single largest error is one element, set by the rounding the
    two variants share (BF16 up-projection output, BF16 result), so it may differ by a few percent either way: it
    is held to 1.25 times."""
    for b, f in row.values():
        assert f[0] <= b[0] and f[1] <= b[1] and f[2] <= 1.25 * b[2], (b, f)


CASES = {
    # tag: (T, H, I, E, p)  -- reduced hidden/intermediate sizes keep the simulator fast; served sizes are below
    "T129_served_p": (129, 1024, 512, 4, 8 / 256),
    "T129_dense_p": (129, 1024, 512, 4, 0.5),
    "T512_served_p": (512, 1024, 512, 4, 8 / 256),
    "T512_dense_p": (512, 1024, 512, 4, 0.5),
    "T2048_served_p": (2048, 1024, 512, 4, 8 / 256),
    "T2048_dense_p": (2048, 1024, 512, 8, 0.5),
}


@pytest.mark.parametrize("tag", list(CASES))
def test_fp32_accumulation_error_not_above_bf16(tag, monkeypatch):
    T, H, I, E, p = CASES[tag]
    c = _case(T, H, I, E, p, seed=T + E)
    out_bf16 = _run_sim(c, nl.bfloat16, monkeypatch)
    out_fp32 = _run_sim(c, nl.float32, monkeypatch)
    for o in (out_bf16, out_fp32):
        assert not np.isnan(o).any()
    row = report(tag, out_bf16, out_fp32, c)
    assert_not_worse(row)


@pytest.mark.parametrize("T", [129, 512])
def test_padding_rows_and_odd_row_counts(T, monkeypatch):
    """Bucket padding routes nowhere: its rows must come back exactly zero (the FP32 buffer is zeroed, then cast), and
    an odd row count must not drop the last row in the cast."""
    c = _case(T, 1024, 512, 4, 0.5, seed=T, pad_frac=0.25)
    out = _run_sim(c, nl.float32, monkeypatch)
    live = int(T * 0.75)
    assert not np.isnan(out).any() and not out[live:].any()
    assert np.abs(out[live - 1]).max() > 0
    assert _errors(out, _reference(c))[0] < 1e-2


def test_error_check_rejects_a_wrong_routing_weight(monkeypatch):
    c = _case(129, 1024, 512, 4, 0.5, seed=1)
    out = _run_sim(c, nl.float32, monkeypatch)
    wrong = dict(c)
    comb = c["comb"].copy()
    comb[comb != 0] *= 1.05
    wrong["comb"] = comb
    good, bad = _errors(out, _reference(c)), _errors(out, _reference(wrong))
    assert bad[0] > 5 * good[0]


# --------------------------------------------------------------------------------------------------
# BIRSim (the compiler path, LNC 2): opt-in, as in test_nki_birsim.py
# --------------------------------------------------------------------------------------------------
birsim = pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")


def _run_birsim(c, acc_dtype, monkeypatch):
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setattr(M, "_ACC_DTYPE", acc_dtype)
    k = StandaloneKernel(func=M.ergo_moe_cte_kernel.func, target="trn2", _enable_simulation=True, lnc=2)
    return np.asarray(k(**_kwargs(c, FP8_TRN2)), np.float32)


@birsim
@pytest.mark.slow
@pytest.mark.parametrize("T", [129, 512, 2048])
def test_birsim_served_dimensions_fp32_fits_and_is_not_worse(T, monkeypatch):
    """H 8192, I 4096, 4 local experts: the compile fails if the FP32 buffers do not fit SBUF."""
    c = _case(T, 8192, 4096, 4, 8 / 256, seed=T, pad_frac=0.25 if T > 129 else 0.0)
    out_fp32 = _run_birsim(c, nl.float32, monkeypatch)
    assert not np.isnan(out_fp32).any()
    out_bf16 = _run_birsim(c, nl.bfloat16, monkeypatch)
    row = report(f"birsim_T{T}_served_dims", out_bf16, out_fp32, c)
    assert_not_worse(row)

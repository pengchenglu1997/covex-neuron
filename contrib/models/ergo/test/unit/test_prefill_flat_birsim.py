# SPDX-License-Identifier: Apache-2.0
"""The flat prefill kernel call through neuronx-cc for trn2 (LNC 2) and run in BIRSim, no device.

Same compile path and opt-in as ``test_nki_birsim.py`` (``ERGO_RUN_BIRSIM=1``; the backend binary needs
``libarchive.so.13``). ``kernels/prefill_flat.prefill_flat_cte`` is compiled at the shape the server builds for one
2,048-row chunk of one gathered head set (the key buffer is a multiple of 512) and compared with the torch
implementation of the same contract. Catches what the numpy simulator cannot: a shape or dtype the instructions do
not take, and a read of SBUF that nothing wrote. Device numerics and timing stay a device question.
"""

import os
import shutil
import subprocess

import pytest

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
np = pytest.importorskip("numpy")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1"),
]


def _backend_missing_libs():
    try:
        import neuronxcc
    except ImportError:
        return "neuronxcc is not installed"
    walrus = os.path.join(os.path.dirname(neuronxcc.__file__), "starfish", "bin", "walrus_driver")
    if not os.path.exists(walrus) or shutil.which("ldd") is None:
        return None
    out = subprocess.run(["ldd", walrus], capture_output=True, text=True).stdout
    missing = [line.split()[0] for line in out.splitlines() if "not found" in line]
    return f"walrus_driver needs {', '.join(missing)}" if missing else None


_missing = _backend_missing_libs() if os.environ.get("ERGO_RUN_BIRSIM") == "1" else None
if _missing:
    pytest.skip(_missing, allow_module_level=True)

import torch  # noqa: E402
from nki.framework.compiled import StandaloneKernel  # noqa: E402

import ergo_neuron.kernels.prefill_flat as K  # noqa: E402

BF16 = ml_dtypes.bfloat16
D, ATOL = 128, 0.1


@pytest.mark.parametrize("rows,length,heads", [(2048, 1024, 2), (2048, 2048, 8)])
def test_flat_kernel_compiles_and_matches_the_torch_contract(rows, length, heads):
    g = torch.Generator().manual_seed(4)
    q = (torch.randn(heads, rows, D, generator=g) * 0.3).to(torch.bfloat16)
    k = torch.randn(1, length, D, generator=g).to(torch.bfloat16)
    v = torch.randn(1, length, D, generator=g).to(torch.bfloat16)
    lo = torch.zeros(heads, rows, 1)
    hi = torch.zeros(heads, rows, 1)
    half = length // 2
    for i in range(rows):  # two requests of half the buffer each, a prefix of its keys per row, some rows empty
        if i < 100:
            continue
        if i < rows // 2:
            hi[:, i, 0] = 1 + (i * 5) % half
        else:
            lo[:, i, 0], hi[:, i, 0] = half, half + 1 + (i * 3) % half

    def np_(t):
        return t.contiguous().view(torch.int16).numpy().view(BF16) if t.dtype == torch.bfloat16 else t.numpy()

    out, neg_max, row_sum = StandaloneKernel(func=K.prefill_flat_cte, target="trn2", _enable_simulation=True)(
        q=np_(q), k=np_(k), v=np_(v), bound_min=lo.numpy(), bound_max=hi.numpy()
    )
    o, m, l = K.from_kernel(
        torch.from_numpy(np.asarray(out, np.float32)), torch.from_numpy(np.asarray(neg_max, np.float32)),
        torch.from_numpy(np.asarray(row_sum, np.float32)), rows,
    )
    ro, rm, rl = K.torch_partial(q, k, v, lo, hi)
    live = (hi > lo).squeeze(-1)
    assert not torch.isnan(o[live]).any()
    assert (o[live[:, :, None].expand_as(o)] - ro[live[:, :, None].expand_as(ro)]).abs().max() < ATOL
    assert torch.allclose(m[live], rm[live], atol=1e-2, rtol=1e-3)
    assert torch.allclose(l[live], rl[live], rtol=2e-2)

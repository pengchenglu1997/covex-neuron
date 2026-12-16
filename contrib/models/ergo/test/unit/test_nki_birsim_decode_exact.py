# SPDX-License-Identifier: Apache-2.0
"""neuronx-cc compile for trn2 (LNC 2) and BIRSim of the exact-length decode attention kernel, on the CPU.

``nki.simulate`` (test_nki_sim_decode_exact.py) runs the kernel's Python on numpy. Here it goes through the real
compiler: SBUF and PSUM allocation, the legality of every DMA, transpose and matmul, the loop on a runtime count, and the
compiler's own instruction simulator. That is the gate before a device run; it is not the device (hardware numerics,
DMA cost of the gathers and time stay device questions).

Opt-in: ``ERGO_RUN_BIRSIM=1`` (the backend binary needs ``libarchive.so.13``, as in test_nki_birsim.py). The cases are the
served shapes: 32-slot pages, a table of 2,048 pages (65,536 local slots = 524,288 tokens at DCP 8), 1, 8 and 32 rows
of very different lengths with an empty and a padded row, BF16 and FP8 pools (plain and packed K). Each is compared with a
dense numpy attention over the row's own keys. Set ``DX_BIRSIM_ROWS`` (comma list) to change the row counts.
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

import ergo_neuron.decode_exact as DE  # noqa: E402
from ergo_neuron.kernels.decode_exact import decode_exact_kernel  # noqa: E402
from test_nki_sim_decode_exact import ATOL_M, ATOL_O, BLOCK, D, H, Case  # noqa: E402

WIDTH = 2048  # table columns of the served graph
ROWS = [int(v) for v in os.environ.get("DX_BIRSIM_ROWS", "1,8,32").split(",")]
LENS = [0, 1, 600, 33, 4096, 129, 2049, -1, 512, 7, 1500, 3000]  # cycled over the rows; -1 is a padded row


def _compiled(case, n_prg=2, as_bytes=False):
    kidx, trips = DE.work_list(
        torch.from_numpy(np.concatenate([case.table, np.zeros((len(case.lens), WIDTH - case.table.shape[1]), np.int32)], 1)),
        torch.tensor(case.lens), case.block, case.packed, n_prg,
    )
    b = len(case.lens)
    lens = np.broadcast_to(np.array(case.lens, np.float32)[None], (H, b)).copy()
    out = StandaloneKernel(func=decode_exact_kernel.func, target="trn2", _enable_simulation=True, lnc=2)(
        qT=np.ascontiguousarray(case.q.transpose(0, 2, 1)),
        K=case.k_in.view(np.uint8) if as_bytes else case.k_in, V=case.vp.view(np.uint8) if as_bytes else case.vp,
        kidx=kidx.numpy(), lens=lens, trips=trips.numpy(), packed=case.packed,
    )
    out = out[0] if isinstance(out, (tuple, list)) else out
    return torch.from_numpy(np.asarray(out, np.float32).copy())


def _check(case, out):
    o, m, l = DE.merge_programs(out)
    for i in range(len(case.lens)):
        ro, rm, rl = case.dense(i)
        assert torch.isfinite(o[i]).all(), i
        np.testing.assert_allclose(m[i].numpy(), rm, atol=ATOL_M, err_msg=f"m of row {i}")
        np.testing.assert_allclose(l[i].numpy(), rl, rtol=2e-2, atol=1e-6, err_msg=f"l of row {i}")
        if case.lens[i]:
            got = (o[i] / l[i].unsqueeze(-1)).numpy()
            assert np.abs(got - ro).max() < ATOL_O, (i, case.lens[i])


@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_packed"])
@pytest.mark.parametrize("rows", ROWS)
def test_kernel_compiles_and_matches_dense_attention(kv, rows):
    lens = [LENS[i % len(LENS)] for i in range(rows)]
    case = Case(lens, kv=kv, seed=rows)
    _check(case, _compiled(case))


def test_a_dropped_item_is_caught_on_the_compiled_path_too():
    case = Case([100, 2600, 1100])
    out = _compiled(case)
    _check(case, out)
    lied = Case([100, 2600, 1100])
    lied.lens = [100, 2000, 1100]  # the kernel runs fewer items than the row fills
    lied_out = _compiled(lied)
    with pytest.raises(AssertionError):
        _check(case, lied_out)


@pytest.mark.parametrize("kv", ["fp8", "fp8_packed"])
def test_pools_bound_as_uint8_compile_and_match_dense_attention(kv):
    """The pools as the graph binds an FP8 cache (uint8): the kernel views the bytes as FP8 after the load."""
    rows = 8
    lens = [LENS[i % len(LENS)] for i in range(rows)]
    case = Case(lens, kv=kv, seed=rows)
    _check(case, _compiled(case, as_bytes=True))

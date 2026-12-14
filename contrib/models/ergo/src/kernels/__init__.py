# SPDX-License-Identifier: Apache-2.0
"""NKI kernels for Ergo's routed experts: block-sparse prefill (moe_cte) and busy-expert decode (moe_tkg)."""


def expert_fp8_dtype(weight):
    """The NKI FP8 dtype the kernels read an expert weight tensor as.

    A float8_e5m2 tensor is read as ``nl.float8_e5m2``. Any other FP8 tensor
    (float8_e4m3fn, or e4m3 bits) is read as Trn2's legacy ``nl.float8_e4m3``:
    its engines take that format, not OCP e4m3fn, and the bits agree below 240.
    """
    import nki.language as nl

    # nl dtypes are plain names ("float8_e5m2"); a traced tensor, a numpy array and a torch tensor
    # all print the name somewhere in str(dtype).
    return nl.float8_e5m2 if "float8_e5m2" in str(weight.dtype) else nl.float8_e4m3

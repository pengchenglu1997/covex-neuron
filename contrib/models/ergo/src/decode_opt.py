# SPDX-License-Identifier: Apache-2.0
"""Compile only the decode graphs at another neuronx-cc optimization level.

Switch ``VLLM_NEURON_DECODE_OPT_LEVEL`` (unset or empty: off). ``1``, ``2`` or ``3`` is the
``-O<n>`` level the plain decode graphs (one per decode batch and context bucket) are compiled
with. Prefill and every other graph keep the base level of the server, so their compile
arguments, their cache keys and their NEFFs stay as they were.

How it reaches the compiler: the runner asks the model's ``compiler_args_for(graph_type,
example_inputs, base)`` once per graph (``base`` is the server's own argument list) and carries
the answer to the compiler, on the parallel-trace job and through a libtorch scope in process.
An answer of ``None`` means "no override": the base arguments apply untouched. This module
answers ``None`` for every graph but ``"decode"``, and for ``"decode"`` too while the switch is
off or names the base level, so the compiler sees byte-identical arguments to a build without
this module.

Caveats:

* The runner asks the model only when the server was started without
  ``--optimization-level``. With that option every graph keeps the level it names and this
  switch has no effect (the model logs a warning at construction).
* Compile cache: give a server with this switch on its own, empty NEFF cache directory
  (``TORCH_NEURONX_NEFF_CACHE_DIR``) and never share it with a server at another level. The
  native backend's own source says its NEFF key covers the graph structure and the input and
  output shapes, not the compiler flags, and that the persistent NEFF cache and the in-process
  executors use that same key. The decode graph of one batch and context bucket has the same key
  at every level, so a NEFF compiled at -O2 may be served for an -O3 request, and an -O3 compile
  may overwrite the -O2 file. Only a key index beside the cache adds the compiler flags, the
  target and the compiler version. How the C++ library derives the persistent key cannot be read
  from the installed packages, so this is not settled either way; the model logs a warning
  whenever the switch is on. Within one process the backend raises if one key is compiled with
  two argument lists. An empty directory means prefill compiles again too. Not yet run on a
  device.
* Read at call time, not at import, so the level can differ between processes of a test.
"""

import os

ENV_VAR = "VLLM_NEURON_DECODE_OPT_LEVEL"
_LEVELS = (1, 2, 3)


def decode_opt_level(environ=None):
    """The decode optimization level the switch names, or ``None`` when it is off.

    Raises:
        ValueError: The value is set but is not 1, 2 or 3 (a typo must not start a long
            compile at the wrong level).
    """
    raw = (os.environ if environ is None else environ).get(ENV_VAR, "")
    raw = raw.strip()
    if not raw:
        return None
    if raw not in tuple(str(n) for n in _LEVELS):
        raise ValueError(f"{ENV_VAR} must be 1, 2 or 3 (or unset), got {raw!r}")
    return int(raw)


def compiler_args_for(graph_type, base, environ=None):
    """The neuronx-cc argument list for ``graph_type``, or ``None`` for "base arguments".

    Args:
        graph_type: The runner's label of the graph, for example ``"decode"``.
        base: The server's compiler arguments (the runner's ``compile_options``).
        environ: Environment mapping for tests; the process environment when ``None``.

    Example:
        >>> compiler_args_for("decode", ["--auto-cast=none", "-O2"], {"VLLM_NEURON_DECODE_OPT_LEVEL": "3"})
        ['--auto-cast=none', '-O3']
        >>> compiler_args_for("prefill", ["-O2"], {"VLLM_NEURON_DECODE_OPT_LEVEL": "3"}) is None
        True
    """
    if graph_type != "decode":
        return None
    level = decode_opt_level(environ)
    if level is None:
        return None
    from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

    base = list(base or [])
    args = with_optimization_level(base, level)
    return None if args == base else args

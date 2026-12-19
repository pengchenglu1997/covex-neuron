# SPDX-License-Identifier: Apache-2.0
"""DSpark together with the rest of the served stack (``VLLM_NEURON_DSPARK_STACK``).

Each of these refuses speculative decoding at start while the switch is off:

* the split KV pool (``VLLM_NEURON_KV_SPLIT_POOL``), which also means ``--kv-cache-dtype-skip-layers``;
* packed prefill (``VLLM_NEURON_PREFILL_PACK``).

With ``VLLM_NEURON_DSPARK_STACK=1`` and the DSpark method they start. Every other speculative method keeps its
refusal: only DSpark keeps no layer in the paged KV cache (its draft KV lives in a ring outside it) and rolls back
rejected drafts through the scheduler's ``num_computed_tokens`` alone.

What the switch does not change: the verify step, the drafter and the scheduler are the same code with it on and off.
What it adds is the start-up path that used to stop (the checks listed above) and one shape: with packed prefill
the drafter's prefill graph takes one request slot per packed request, as the target's prefill graph does.
"""

from __future__ import annotations

import os

ENV = "VLLM_NEURON_DSPARK_STACK"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"", "0", "false", "no", "off"}


def enabled(environ=None) -> bool:
    """Whether ``VLLM_NEURON_DSPARK_STACK`` is on.

    Raises:
        ValueError: The value is neither a true nor a false word.

    Example:
        >>> enabled({"VLLM_NEURON_DSPARK_STACK": "1"}), enabled({}), enabled({"VLLM_NEURON_DSPARK_STACK": "0"})
        (True, False, False)
    """
    raw = str((os.environ if environ is None else environ).get(ENV, "")).strip().lower()
    if raw in _FALSE:
        return False
    if raw in _TRUE:
        return True
    raise ValueError(f"{ENV}={raw!r} must be 1 or 0")


def covers(speculative_config, environ=None) -> bool:
    """Whether a start-up check that refuses speculation lets this speculative config through: the switch is on and
    the method is DSpark. A server without speculation never asks.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> covers(NS(method="dspark"), {"VLLM_NEURON_DSPARK_STACK": "1"})
        True
        >>> covers(NS(method="dflash"), {"VLLM_NEURON_DSPARK_STACK": "1"})
        False
        >>> covers(NS(method="dspark"), {})
        False
    """
    return speculative_config is not None and getattr(speculative_config, "method", None) == "dspark" and enabled(
        environ
    )

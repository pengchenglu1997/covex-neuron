# SPDX-License-Identifier: Apache-2.0
"""Unit tests run on CPU (no Neuron devices, no weights). The integration test must not inherit this."""

import os

import pytest

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: minutes of CPU (NKI simulator at the served group size); skipped unless ERGO_RUN_SLOW=1 or -m slow",
    )


def pytest_collection_modifyitems(config, items):
    if os.environ.get("ERGO_RUN_SLOW") == "1" or "slow" in (config.getoption("-m", default="") or ""):
        return
    skip = pytest.mark.skip(reason="slow test; set ERGO_RUN_SLOW=1 or run with -m slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)

# SPDX-License-Identifier: Apache-2.0
"""Platform checks for CPU KV offloading with DCP: what is accepted, what is refused, how the copy mode resolves.

    pytest test/unit/vllm/test_offloading_dcp_platform.py
"""

from types import SimpleNamespace

import pytest
from vllm.config import KVTransferConfig

from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
    resolve_xfer_mode,
)
from vllm_neuron.vllm.platform import NeuronPlatform


def make_config(
    connector="NeuronOffloadingConnector",
    extra=None,
    *,
    dcp=8,
    pp=1,
    pcp=1,
    dp=1,
    speculative=None,
    async_scheduling=None,
):
    """The fields ``_validate_dcp_config`` reads, as on Ergo (one KV head per rank, DCP 8)."""
    kv_transfer_config = (
        None
        if connector is None
        else KVTransferConfig(
            kv_connector=connector,
            kv_role="kv_both",
            kv_connector_extra_config=dict(extra or {}),
        )
    )
    return SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            tensor_parallel_size=8,
            cp_kv_cache_interleave_size=1,
            pipeline_parallel_size=pp,
            prefill_context_parallel_size=pcp,
            data_parallel_size=dp,
        ),
        model_config=SimpleNamespace(
            get_total_num_kv_heads=lambda: 1,
            hf_config=SimpleNamespace(num_attention_heads=64),
        ),
        cache_config=SimpleNamespace(block_size=32),
        scheduler_config=SimpleNamespace(
            long_prefill_token_threshold=0, async_scheduling=async_scheduling
        ),
    )


def validate(config):
    NeuronPlatform._validate_dcp_config(config)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"xfer_mode": "sync"},
        {"xfer_mode": "async"},
        {"xfer_mode": "sync", "batched_copy": True},
        {"xfer_mode": "auto", "cpu_bytes_to_use": 1 << 30},
        {"blocks_per_chunk": 1},
        {"offload_prompt_only": False, "verify": True},
    ],
)
def test_the_offloading_connector_is_accepted_with_dcp(extra):
    validate(make_config(extra=extra))


def test_nixl_and_no_connector_are_unchanged():
    validate(make_config("NeuronNixlConnector"))
    validate(make_config(None))


@pytest.mark.parametrize(
    "config, message",
    [
        pytest.param(
            make_config(extra={"xfer_mode": "async"}, async_scheduling=False),
            "in .async. mode needs async scheduling",
            id="async-without-async-scheduling",
        ),
        pytest.param(
            make_config(extra={"blocks_per_chunk": 2}),
            "one KV block per chunk",
            id="blocks-per-chunk",
        ),
        pytest.param(
            make_config(extra={"block_size": 64}),
            "one KV block per chunk",
            id="block-size",
        ),
        pytest.param(
            make_config(extra={"canonical_layout": True}),
            "canonical_layout",
            id="canonical-layout",
        ),
        pytest.param(
            make_config(pp=2), "pipeline parallelism .pipeline_parallel_size=2", id="pp"
        ),
        pytest.param(
            make_config(pcp=2),
            "prefill context parallelism .prefill_context_parallel_size=2",
            id="pcp",
        ),
        pytest.param(
            make_config(dp=2), "vLLM data parallelism .data_parallel_size=2", id="dp"
        ),
        pytest.param(
            make_config("MultiConnector"), "MultiConnector .* does not support DCP", id="multi"
        ),
        pytest.param(
            make_config("SomeOtherConnector"),
            "NeuronNixlConnector' or 'NeuronOffloadingConnector'.*SomeOtherConnector",
            id="other",
        ),
        pytest.param(
            make_config(speculative=object()),
            "offloading with DCP supports speculative decoding only with the DSpark",
            id="speculative-unknown",
        ),
        pytest.param(
            make_config(speculative=SimpleNamespace(method="eagle3")),
            "only with the DSpark method .speculative method 'eagle3'",
            id="speculative-eagle3",
        ),
        pytest.param(
            make_config(speculative=SimpleNamespace(method="dflash")),
            "only with the DSpark method .speculative method 'dflash'",
            id="speculative-dflash",
        ),
        pytest.param(
            make_config(
                extra={"xfer_mode": "async"}, speculative=SimpleNamespace(method="eagle3")
            ),
            "in .async. mode only supports DSpark speculative decoding",
            id="async-with-eagle3",
        ),
    ],
)
def test_uncovered_configurations_are_refused_with_their_own_message(config, message):
    with pytest.raises(ValueError, match=message):
        validate(config)


def test_dcp_one_leaves_the_offloading_options_alone():
    config = make_config(
        extra={"xfer_mode": "async", "blocks_per_chunk": 2}, dcp=1, pp=2, dp=2
    )
    validate(config)


def test_auto_resolves_to_sync_with_dcp_and_says_why():
    mode, reason = resolve_xfer_mode(make_config(), {})
    assert mode == "sync"
    assert "decode_context_parallel_size=8" in reason
    assert resolve_xfer_mode(make_config(), {"xfer_mode": "sync"}) == (
        "sync",
        "requested",
    )


def test_async_is_an_explicit_opt_in_with_dcp():
    assert resolve_xfer_mode(make_config(), {"xfer_mode": "async"}) == ("async", "requested")
    mode, reason = resolve_xfer_mode(make_config(), {"xfer_mode": "auto"})
    assert mode == "sync" and "explicit opt-in" in reason


def test_auto_never_picks_async_with_dcp_even_where_every_condition_holds(monkeypatch):
    from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as module

    monkeypatch.setattr(module, "_missing_nrta_ops", lambda: [])
    config = make_config(async_scheduling=True)
    assert resolve_xfer_mode(config, {}) [0] == "sync"
    # Without DCP the same configuration does resolve to async: the opt-in rule is DCP's alone.
    plain = make_config(dcp=1, async_scheduling=True)
    plain.parallel_config.distributed_executor_backend = "mp"
    plain.parallel_config.world_size = 8
    assert resolve_xfer_mode(plain, {})[0] == "async"


def test_the_platform_keeps_an_explicit_async_with_dcp_in_the_extra_config():
    config = make_config(extra={"xfer_mode": "async"})
    NeuronPlatform._resolve_neuron_offload_xfer_mode(config)
    assert config.kv_transfer_config.kv_connector_extra_config["xfer_mode"] == "async"


def test_batched_copy_is_refused_where_the_ops_are_missing(monkeypatch):
    from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as module

    monkeypatch.setattr(module, "_missing_nrta_ops", lambda: ["async_tensor_transfer_offload"])
    config = make_config(extra={"batched_copy": True, "xfer_mode": "sync"})
    with pytest.raises(ValueError, match="batched_copy needs the torch.ops.neuron ops"):
        NeuronPlatform._resolve_neuron_offload_xfer_mode(config)
    # Off by default, and meaningless in async mode: neither looks for the ops.
    for extra in ({"xfer_mode": "sync"}, {"xfer_mode": "async", "batched_copy": True}):
        NeuronPlatform._resolve_neuron_offload_xfer_mode(make_config(extra=extra))


def test_batched_copy_is_refused_under_a_lock_limit_below_the_tier(monkeypatch):
    from vllm_neuron.vllm.kv_connector import neuron_offloading_connector as module

    monkeypatch.setattr(module, "_missing_nrta_ops", lambda: [])
    monkeypatch.setattr(module, "_memlock_shortfall", lambda num_bytes: "RLIMIT_MEMLOCK is 64 MiB")
    config = make_config(
        extra={"batched_copy": True, "xfer_mode": "sync", "cpu_bytes_to_use": 1 << 30}
    )
    with pytest.raises(ValueError, match="page-locks the host tier: RLIMIT_MEMLOCK is 64 MiB"):
        NeuronPlatform._resolve_neuron_offload_xfer_mode(config)


def test_without_dcp_an_explicit_mode_is_kept():
    config = make_config(dcp=1)
    assert resolve_xfer_mode(config, {"xfer_mode": "async"}) == ("async", "requested")
    assert resolve_xfer_mode(config, {"xfer_mode": "sync"}) == ("sync", "requested")


def test_the_platform_writes_the_resolved_mode_into_the_extra_config():
    config = make_config(extra={"cpu_bytes_to_use": 1 << 30})
    NeuronPlatform._resolve_neuron_offload_xfer_mode(config)
    assert config.kv_transfer_config.kv_connector_extra_config["xfer_mode"] == "sync"


def test_dspark_with_dcp_is_accepted_without_a_connector_with_nixl_and_with_the_host_tier(monkeypatch):
    """DSpark with DCP stays as the DSpark branch left it (``_dcp_spec_allowed``); the host tier accepts it in the
    sync copy mode."""
    spec = SimpleNamespace(method="dspark")

    def config(connector):
        cfg = make_config(connector, speculative=spec)
        cfg.scheduler_config.async_scheduling = False
        return cfg

    # without a connector the generic DCP spec rule decides (refused unless the model verifies as rows)
    with pytest.raises(ValueError, match="DCP does not support speculative decoding"):
        validate(config(None))
    # with a model that verifies as rows, the same config passes
    monkeypatch.setattr(NeuronPlatform, "_dcp_spec_allowed", classmethod(lambda cls, cfg: True))
    validate(config(None))
    validate(config("NeuronNixlConnector"))
    # DSpark with the offloading connector in the sync copy mode (auto resolves to sync under DCP) is accepted
    validate(config("NeuronOffloadingConnector"))


HAS_DSPARK_GATE = hasattr(NeuronPlatform, "_dcp_spec_allowed")


@pytest.mark.skipif(
    HAS_DSPARK_GATE, reason="the DSpark branch replaces this gate with _dcp_spec_allowed"
)
@pytest.mark.parametrize("connector", ["NeuronOffloadingConnector", "NeuronNixlConnector", None])
def test_without_the_dspark_branch_dcp_refuses_every_speculative_method(connector):
    config = make_config(connector, speculative=SimpleNamespace(method="dspark"))
    with pytest.raises(ValueError, match="DCP does not support speculative decoding"):
        validate(config)


@pytest.mark.parametrize("method", ["eagle3", "dflash", "mtp"])
def test_the_offloading_message_names_the_method_and_the_fix(method):
    config = make_config(speculative=SimpleNamespace(method=method))
    with pytest.raises(ValueError) as error:
        validate(config)
    text = str(error.value)
    assert repr(method) in text
    assert "remove the CPU offloading connector" in text and "disable speculative" in text


def test_dspark_with_the_host_tier_accepts_sync_and_async(monkeypatch):
    monkeypatch.setattr(NeuronPlatform, "_dcp_spec_allowed", classmethod(lambda cls, cfg: True))
    spec = SimpleNamespace(method="dspark")
    for extra in ({}, {"xfer_mode": "auto"}, {"xfer_mode": "sync"}, {"xfer_mode": "sync", "batched_copy": True}):
        config = make_config(extra=extra, speculative=spec)
        config.scheduler_config.async_scheduling = False
        validate(config)
        assert resolve_xfer_mode(config, extra)[0] == "sync"
    # DSpark does not access paged KV in its draft graph, so async xfer_mode is allowed with async scheduling.
    config = make_config(extra={"xfer_mode": "async"}, speculative=spec, async_scheduling=True)
    validate(config)
    assert resolve_xfer_mode(config, {"xfer_mode": "async"}) == ("async", "requested")
    # Async xfer_mode still requires async scheduling.
    config_sync = make_config(extra={"xfer_mode": "async"}, speculative=spec, async_scheduling=False)
    with pytest.raises(ValueError, match="in .async. mode needs async scheduling"):
        validate(config_sync)


def test_the_host_tier_without_the_dspark_gate_still_refuses_dspark_under_dcp():
    """The accepted combination needs the target to verify as rows; the generic DCP rule stays for the rest."""
    config = make_config(extra={"xfer_mode": "sync"}, speculative=SimpleNamespace(method="dspark"))
    # the Ergo registration is not loaded in this test: the DSpark gate says no
    with pytest.raises(ValueError, match="DCP does not support speculative decoding"):
        validate(config)

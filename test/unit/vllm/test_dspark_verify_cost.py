# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the switches that keep a DSpark verify step close to a plain decode step.

A verify step runs ``bucket x (K + 1)`` rows of the decode graph, whatever the number of live requests. Two
switches, both off by default:

* ``VLLM_NEURON_DSPARK_VERIFY_BUCKETS=1`` adds the small request buckets (verify steps of 8, 16, 32 and 64 rows at
  K = 7) to an explicit ``num_seqs_buckets`` list, so one request does not pad to the largest bucket;
* ``VLLM_NEURON_DSPARK_K_TABLE`` picks the drafts per step from the server's ``max_num_seqs`` (a static table).

    pytest test/unit/vllm/test_dspark_verify_cost.py
"""

import types

import pytest

from vllm_neuron.utils.bucket_utils import get_decode_padded_batch_size
from vllm_neuron.vllm.platform import NeuronPlatform
from vllm_neuron.vllm.spec_decode import dspark as ds


def _server(max_num_seqs, buckets=None, k=None, block_size=8):
    """The fields ``_fit_dspark_draft_length`` reads."""
    spec = types.SimpleNamespace(
        method="dspark",
        num_speculative_tokens=block_size if k is None else k,
        draft_model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(block_size=block_size)),
    )
    neuron_config = {} if buckets is None else {"num_seqs_buckets": list(buckets)}
    return types.SimpleNamespace(
        speculative_config=spec,
        scheduler_config=types.SimpleNamespace(max_num_seqs=max_num_seqs),
        additional_config={"neuron_config": neuron_config},
    )


@pytest.fixture(autouse=True)
def _switches_off(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_DSPARK_VERIFY_BUCKETS", raising=False)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_K_TABLE", raising=False)


# -- the request buckets --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "buckets, k, max_num_seqs, want",
    [
        ([24], 7, 24, [1, 2, 4, 8, 24]),  # one request padded to 192 rows becomes a step of 8 rows
        ([32], 7, 32, [1, 2, 4, 8, 32]),
        ([32], 3, 32, [1, 2, 4, 8, 16, 32]),  # K = 3: 4, 8, 16, 32 and 64 rows
        ([1, 2, 4, 8, 16, 32], 7, 32, [1, 2, 4, 8, 16, 32]),  # already there: nothing changes
        ([4], 7, 4, [1, 2, 4]),  # never past max_num_seqs
        ([6], 7, 6, [1, 2, 4, 6]),
        ([16], 1, 16, [1, 2, 4, 8, 16]),
    ],
)
def test_the_small_request_buckets_are_added(buckets, k, max_num_seqs, want):
    got = ds.verify_row_buckets(buckets, k, max_num_seqs)
    assert got == want
    assert got[-1] == max_num_seqs and got == sorted(set(got))


def test_a_user_bucket_that_is_not_a_power_of_two_is_kept():
    assert ds.verify_row_buckets([3, 24], 7, 24) == [1, 2, 3, 4, 8, 24]


@pytest.mark.parametrize("live, rows", [(1, 8), (2, 16), (3, 32), (4, 32), (5, 64), (8, 64), (9, 192), (24, 192)])
def test_each_row_bucket_serves_the_live_requests_it_fits(live, rows):
    """K = 7, ``max_num_seqs`` 24: the verify step of ``live`` requests has ``rows`` rows with the buckets, and
    192 without them."""
    k = 7
    buckets = ds.verify_row_buckets([24], k, 24)
    padded = get_decode_padded_batch_size(live, k + 1, buckets, decode_token_threshold=k + 1)
    assert padded * (k + 1) == rows
    assert get_decode_padded_batch_size(live, k + 1, [24], decode_token_threshold=k + 1) * (k + 1) == 192


@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("max_num_seqs", [4, 8, 24, 32])
def test_small_buckets_stay_on_the_decode_kernels(k, max_num_seqs):
    """Every added bucket is a step of at most 64 rows: the busy-expert decode kernel (one or two 32-row chunks)
    on the MoE layers, and one attention kernel call per global layer. Plain decode takes the same kernels."""
    moe = pytest.importorskip("ergo_neuron.moe")
    model = pytest.importorskip("ergo_neuron.model")
    added = set(ds.verify_row_buckets([max_num_seqs], k, max_num_seqs)) - {max_num_seqs}
    for n in sorted(added):
        rows = n * (k + 1)
        assert rows <= ds.SMALL_VERIFY_ROWS
        assert moe.moe_path(rows) in ("tkg", "tkg_chunks")
        assert model.dcp_row_chunks(rows, 8, 65536) == [rows]


# -- the drafts per step ------------------------------------------------------------------------------------------


def test_the_k_table_parses_and_looks_up():
    assert ds.parse_k_table("8:7, 32:3") == ((8, 7), (32, 3))
    assert ds.parse_k_table("default") == ds.DEFAULT_K_TABLE
    assert [ds.k_from_table(ds.DEFAULT_K_TABLE, n) for n in (1, 8, 9, 24, 32, 33, 64, 100)] == [7, 7, 3, 3, 3, 1, 1, 1]


@pytest.mark.parametrize("bad", ["", "8", "8:", ":7", "8:7,8:3", "8:7,4:3", "0:7", "8:0", "a:b", "8:7,"])
def test_a_bad_k_table_is_refused(bad):
    with pytest.raises(ValueError, match="VLLM_NEURON_DSPARK_K_TABLE"):
        ds.parse_k_table(bad)


@pytest.mark.parametrize(
    "requested, max_num_seqs, want",
    [(None, 1, 7), (None, 8, 7), (None, 24, 3), (None, 32, 3), (None, 48, 1), (2, 24, 2), (5, 8, 5)],
)
def test_the_table_lowers_k_and_never_raises_it(requested, max_num_seqs, want):
    got = ds.dspark_num_speculative_tokens(requested, 8, max_num_seqs, ds.DEFAULT_K_TABLE)
    assert got == want
    assert max_num_seqs * (got + 1) <= ds.MAX_VERIFY_ROWS


def test_default_table_keeps_every_server_at_128_verify_rows_or_fewer():
    for max_num_seqs in range(1, 65):
        k = ds.dspark_num_speculative_tokens(None, 8, max_num_seqs, ds.DEFAULT_K_TABLE)
        assert max_num_seqs * (k + 1) <= 128, max_num_seqs


# -- the platform ------------------------------------------------------------------------------------------------


def test_with_both_switches_off_the_platform_changes_nothing_but_the_256_row_fit():
    server = _server(24, buckets=[24])
    NeuronPlatform._fit_dspark_draft_length(server)
    assert server.speculative_config.num_speculative_tokens == 8  # 24 x 9 rows fit the sampler
    assert server.additional_config["neuron_config"]["num_seqs_buckets"] == [24]


def test_the_k_table_sets_k_per_server(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_K_TABLE", "default")
    for max_num_seqs, want in ((1, 7), (8, 7), (24, 3), (32, 3)):
        server = _server(max_num_seqs)
        NeuronPlatform._fit_dspark_draft_length(server)
        assert server.speculative_config.num_speculative_tokens == want
    monkeypatch.setenv("VLLM_NEURON_DSPARK_K_TABLE", "4:5,16:2")
    server = _server(8)
    NeuronPlatform._fit_dspark_draft_length(server)
    assert server.speculative_config.num_speculative_tokens == 2


def test_the_bucket_switch_adds_the_small_buckets_after_k_is_fixed(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_VERIFY_BUCKETS", "1")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_K_TABLE", "default")
    server = _server(24, buckets=[24])
    NeuronPlatform._fit_dspark_draft_length(server)
    assert server.speculative_config.num_speculative_tokens == 3
    assert server.additional_config["neuron_config"]["num_seqs_buckets"] == [1, 2, 4, 8, 16, 24]
    # without the table K stays 8 and the buckets follow it: 9 rows per request, so up to 4 requests fit 64 rows
    monkeypatch.delenv("VLLM_NEURON_DSPARK_K_TABLE")
    server = _server(24, buckets=[24])
    NeuronPlatform._fit_dspark_draft_length(server)
    assert server.speculative_config.num_speculative_tokens == 8
    assert server.additional_config["neuron_config"]["num_seqs_buckets"] == [1, 2, 4, 24]


def test_the_bucket_switch_leaves_a_server_without_a_list_alone(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_VERIFY_BUCKETS", "1")
    server = _server(24)  # the defaults are powers of two already
    NeuronPlatform._fit_dspark_draft_length(server)
    assert server.additional_config["neuron_config"] == {}


def test_other_methods_are_untouched(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_DSPARK_VERIFY_BUCKETS", "1")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_K_TABLE", "default")
    server = _server(24, buckets=[24])
    server.speculative_config.method = "eagle3"
    NeuronPlatform._fit_dspark_draft_length(server)
    assert server.additional_config["neuron_config"]["num_seqs_buckets"] == [24]


# -- the compile-cache key ---------------------------------------------------------------------------------------


def _fingerprint(monkeypatch, attn=None):
    import vllm_neuron.vllm.inductor_cache as IC

    if attn is None:
        monkeypatch.delenv("VLLM_NEURON_ERGO_VERIFY_ATTN", raising=False)
    else:
        monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_ATTN", attn)
    for name, value in dict(
        _collect_buckets={"b": [1]},
        _kv_cache_sizing={},
        _prefix_match_unit=128,
        _platform_target="trn2",
        _compiler_options={},
        _versions={},
        _neff_cache_dir="",
    ).items():
        monkeypatch.setattr(IC, name, lambda *a, _v=value, **k: _v)
    inputs = IC.build_fingerprint_inputs(types.SimpleNamespace(compute_hash=lambda: "h"), None)
    return inputs, IC.compute_fingerprint(inputs)


def test_the_block_verify_graph_has_its_own_compile_cache_key(monkeypatch):
    for name in ("VLLM_NEURON_ERGO_HEAD_ROWS", "VLLM_NEURON_ERGO_ROUTE_LOCAL", "VLLM_NEURON_ERGO_EMBED_DTYPE"):
        monkeypatch.delenv(name, raising=False)
    base_inputs, base = _fingerprint(monkeypatch)
    assert "model_switches" not in base_inputs
    assert _fingerprint(monkeypatch, "rows")[1] == base  # the default does not change the key
    block_inputs, block = _fingerprint(monkeypatch, "block")
    assert block_inputs["model_switches"] == {"VLLM_NEURON_ERGO_VERIFY_ATTN": "block"}
    assert block != base


def test_the_k_table_enters_the_compile_cache_key_with_the_final_k(monkeypatch):
    import vllm_neuron.vllm.inductor_cache as IC

    for name in ("VLLM_NEURON_ERGO_HEAD_ROWS", "VLLM_NEURON_ERGO_ROUTE_LOCAL", "VLLM_NEURON_ERGO_EMBED_DTYPE"):
        monkeypatch.delenv(name, raising=False)
    _, base = _fingerprint(monkeypatch)

    def key(table, k):
        if table is None:
            monkeypatch.delenv("VLLM_NEURON_DSPARK_K_TABLE", raising=False)
        else:
            monkeypatch.setenv("VLLM_NEURON_DSPARK_K_TABLE", table)
        spec = types.SimpleNamespace(method="dspark", num_speculative_tokens=k)
        config = types.SimpleNamespace(compute_hash=lambda: "h", speculative_config=spec)
        inputs = IC.build_fingerprint_inputs(config, None)
        return inputs, IC.compute_fingerprint(inputs)

    assert key(None, 7)[1] == base  # table off: the key does not change
    on7, k7 = key("default", 7)
    _, k3 = key("default", 3)
    assert on7["model_switches"]["DSPARK_NUM_SPECULATIVE_TOKENS"] == "7"
    assert len({base, k7, k3}) == 3

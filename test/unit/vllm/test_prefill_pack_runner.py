# SPDX-License-Identifier: Apache-2.0
"""Runner side of ``VLLM_NEURON_PREFILL_PACK`` (several requests in one prefill chunk).

The pieces of the runner that a packed chunk uses, each on a stand-in runner object (no device):

* the padding rows of the chunk end on the last request of the batch, whatever order the scheduler named;
* the attention metadata of a packed step holds the per-request vectors, one entry per request slot, and the warm-up
  metadata has the same keys, shapes and dtypes, so a row bucket has one graph shape;
* with the switch off the metadata and the warm-up inputs are the old ones;
* the server refuses the switch at start when it cannot run a packed chunk;
* the sampled rows are one per request slot.
"""

import types
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec

from vllm_neuron.utils import prefill_pack
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

DCP = 8
GBLOCK, SBLOCK = 32, 16
MAX_LEN = 8192


class Table:
    def __init__(self, width):
        self.width = width
        self.block_table = SimpleNamespace(gpu=torch.zeros(1, width, dtype=torch.int32))
        self.slot_mapping = SimpleNamespace(gpu=torch.zeros(4096, dtype=torch.int64), cpu=torch.zeros(4096, dtype=torch.int64))

    def get_device_tensor(self, n):
        return torch.zeros(n, self.width, dtype=torch.int32)


def groups():
    g = FullAttentionSpec(block_size=GBLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    s = SlidingWindowSpec(block_size=SBLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=64, dcp_sharded=False)
    return [KVCacheGroupSpec(["layers.5.self_attn"], g), KVCacheGroupSpec(["layers.0.self_attn"], s)]


def widths():
    """Block-table widths of the two groups as the warm-up computes them (aligned to 128 / block size)."""
    out = []
    for block, dcp in ((GBLOCK, DCP), (SBLOCK, 1)):
        n = -(-MAX_LEN // (block * dcp))
        a = 128 // block
        out.append(-(-n // a) * a)
    return out


def runner(pack=2, **extra):
    ns = SimpleNamespace(
        _pack=pack,
        cp_world_size=DCP,
        _dcp_size=DCP,
        device="cpu",
        max_model_len=MAX_LEN,
        drafter=None,
        speculative_config=None,
        supports_mm_inputs=False,
        encoder_cache=None,
        enable_prompt_embeds=False,
        uses_mrope=False,
        rank_tensor=torch.zeros(1, dtype=torch.int32),
        is_synthetic=False,
        _is_synthetic_model=False,
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups()),
        input_batch=SimpleNamespace(block_table=[Table(w) for w in widths()]),
        neuron_config=SimpleNamespace(
            kv_segment_size_buckets=None, decode_context_length_buckets=None, enable_structured_outputs=False
        ),
    )
    ns._group_cp = lambda spec: (DCP if getattr(spec, "dcp_sharded", False) else 1, 0)
    ns._build_noop_logit_mask = lambda rows, device, compiled_graph_input=False: None
    ns._compute_swa_num_blocks = lambda *a: 10**6
    ns._derived_tensors = lambda *a: None  # VLLM_NEURON_SPEC_PREP_CACHE: nothing to reuse in this stand-in
    ns._rows_step = None  # no step of VLLM_NEURON_DSPARK_ROWS was planned
    for name in ("_build_warmup_attention_metadata", "_build_prefill_synthetic_inputs", "_rows_row_req_for"):
        setattr(ns, name, types.MethodType(getattr(NeuronModelRunner, name), ns))
    for k, v in extra.items():
        setattr(ns, k, v)
    return ns


# -- padding rows ---------------------------------------------------------------------------------------------


def sched(actual, padded):
    return SimpleNamespace(num_scheduled_tokens=dict(actual), num_scheduled_tokens_padded=dict(padded))


def test_padding_moves_to_the_last_request_of_the_batch():
    out = sched({"a": 700, "b": 300}, {"a": 700, "b": 324})  # the scheduler put the padding on b
    NeuronModelRunner._pack_step_padding(None, out, ["b", "a"])  # the batch order is b, a
    assert out.num_scheduled_tokens_padded == {"b": 300, "a": 724}
    NeuronModelRunner._pack_step_padding(None, out, ["b", "a"])  # a second prep of the same step
    assert out.num_scheduled_tokens_padded == {"b": 300, "a": 724}


def test_padding_total_is_the_bucket_for_any_number_of_requests():
    out = sched({"a": 100, "b": 50, "c": 20}, {"a": 100, "b": 50, "c": 106})
    NeuronModelRunner._pack_step_padding(None, out, ["a", "b", "c"])
    assert sum(out.num_scheduled_tokens_padded.values()) == 256
    assert [out.num_scheduled_tokens_padded[r] for r in "ab"] == [100, 50]


# -- attention metadata ---------------------------------------------------------------------------------------


def build(r, rows, pack_rows):
    total = sum(rows)
    return NeuronModelRunner._build_attention_metadata(
        r, padded_num_reqs=r._pack, total_num_scheduled_tokens=total, max_query_len=total, max_num_draft_tokens=0,
        cached_seq_len=max(pack_rows[0]), pack_rows=pack_rows,
    )


def test_packed_metadata_has_one_entry_per_slot_and_a_tensor_per_group():
    r = runner(pack=3)
    md = build(r, [100, 60], ([256, 0], [100, 60]))
    g, s = md["layers.5.self_attn"], md["layers.0.self_attn"]
    for m in (g, s):
        assert m["prefill_prior_tokens"].tolist() == [256, 0, 0]
        assert m["prefill_query_lens"].tolist() == [100, 60, 0]
        assert m["prefill_query_lens"].dtype == m["prefill_prior_tokens"].dtype == torch.int64
        assert m["block_table_tensor"].shape[0] == 3
    assert g["prefill_query_lens"] is not s["prefill_query_lens"], "a tensor must not appear in two groups"


def test_without_the_switch_the_metadata_is_the_old_one():
    r = runner(pack=1)
    md = NeuronModelRunner._build_attention_metadata(
        r, padded_num_reqs=1, total_num_scheduled_tokens=256, max_query_len=256, max_num_draft_tokens=0,
        cached_seq_len=0,
    )
    assert "prefill_query_lens" not in md["layers.5.self_attn"]
    assert "prefill_prior_tokens" not in md["layers.0.self_attn"]


def signature(md):
    return {
        layer: {k: (tuple(v.shape), v.dtype) if torch.is_tensor(v) else v for k, v in m.items()}
        for layer, m in md.items()
    }


def test_warmup_metadata_matches_a_packed_step_key_for_key():
    r = runner(pack=3)
    run = signature(build(r, [100, 60], ([256, 0], [100, 60])))
    warm = signature(
        r._build_warmup_attention_metadata(
            num_tokens=160, num_reqs=3, cached_seq_len=0, decode_token_threshold=1, kv_segment_size=0, packed=True
        )
    )
    for layer in run:
        assert list(run[layer]) == list(warm[layer]), "same keys in the same order"
        for key, want in run[layer].items():
            if key in ("slot_mapping", "cached_seq_len", "full_block_table_tensor"):
                continue  # slot mapping checked below; the full table is sized from the input batch here and from the model length in warm-up
            assert want == warm[layer][key], (layer, key, want, warm[layer][key])
        assert run[layer]["slot_mapping"][0] == warm[layer]["slot_mapping"][0]
        assert run[layer]["max_query_len"] == warm[layer]["max_query_len"] == 160


def test_warmup_metadata_without_the_switch_has_no_packed_keys():
    r = runner(pack=1)
    warm = r._build_warmup_attention_metadata(num_tokens=256, num_reqs=1, decode_token_threshold=1)
    assert all("prefill_query_lens" not in m for m in warm.values())
    assert warm["layers.5.self_attn"]["max_query_len"] == 256


def test_synthetic_prefill_inputs_have_one_row_per_slot_only_when_packed():
    packed = runner(pack=3)._build_prefill_synthetic_inputs(256, 512)
    assert packed["sampling_positions"].tolist() == [255, 255, 255]
    assert packed["sampling_params"].shape == (3, 3)
    assert packed["attn_metadata"]["layers.5.self_attn"]["prefill_query_lens"].tolist() == [256, 0, 0]
    assert packed["attn_metadata"]["layers.5.self_attn"]["block_table_tensor"].shape[0] == 3
    old = runner(pack=1)._build_prefill_synthetic_inputs(256, 512)
    assert old["sampling_positions"].tolist() == [255]
    assert old["sampling_params"].shape == (1, 3)
    assert "prefill_query_lens" not in old["attn_metadata"]["layers.5.self_attn"]
    assert old["attn_metadata"]["layers.5.self_attn"]["block_table_tensor"].shape[0] == 1


def test_sampled_rows_one_per_slot():
    rows = torch.tensor([99, 130])
    assert prefill_pack.pad_sample_rows(rows, 4).tolist() == [99, 130, 130, 130]
    assert prefill_pack.pad_sample_rows(rows, 2) is rows
    with pytest.raises(ValueError):
        prefill_pack.pad_sample_rows(rows, 1)


# -- refusals at start ----------------------------------------------------------------------------------------


def cfg(r):
    return (
        SimpleNamespace(kv_cache_groups=groups()),
        [GBLOCK, SBLOCK],
        [-(-r.max_model_len // (GBLOCK * DCP)), -(-r.max_model_len // SBLOCK)],
    )


def check(r, **over):
    for k, v in over.items():
        setattr(r, k, v)
    NeuronModelRunner._check_prefill_pack(r, *cfg(r))


def test_off_is_never_refused():
    check(runner(pack=1, _dcp_size=1, speculative_config=object()))


def test_a_server_that_can_run_a_packed_chunk_starts():
    check(runner(pack=3))


@pytest.mark.parametrize(
    "over, why",
    [
        ({"_dcp_size": 1}, "DCP"),
        ({"speculative_config": object()}, "speculative decoding"),
        ({"supports_mm_inputs": True}, "multimodal"),
        ({"max_model_len": 2**21}, "flat key buffer"),
    ],
)
def test_the_switch_is_refused_when_the_server_cannot_run_it(over, why):
    with pytest.raises(RuntimeError, match=why):
        check(runner(pack=2), **over)


def test_structured_outputs_refuse_the_switch():
    r = runner(pack=2)
    r.neuron_config.enable_structured_outputs = True
    with pytest.raises(RuntimeError, match="structured outputs"):
        check(r)


def test_the_v2_runner_refuses_the_switch():
    with pytest.raises(RuntimeError, match="Runner V2"):
        prefill_pack.refuse_v2_runner(True, {"VLLM_NEURON_PREFILL_PACK": "2"})
    prefill_pack.refuse_v2_runner(True, {})
    prefill_pack.refuse_v2_runner(True, {"VLLM_NEURON_PREFILL_PACK": "1"})
    prefill_pack.refuse_v2_runner(False, {"VLLM_NEURON_PREFILL_PACK": "2"})


def test_table_limit_matches_the_flat_kernel_for_the_served_context():
    # 2 slots: the table of every request may hold 65,536 keys per rank (524,288 tokens at DCP 8)
    assert prefill_pack.flat_table_fits(2, 2048, 32)
    assert not prefill_pack.flat_table_fits(2, 2176, 32)
    assert prefill_pack.flat_table_fits(1, 4096, 32)

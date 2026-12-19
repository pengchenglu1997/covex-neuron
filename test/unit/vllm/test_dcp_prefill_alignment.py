# SPDX-License-Identifier: Apache-2.0
"""The DCP prefill start rule: per prefill request, with the request named in the error.

With DCP 8 and KV block 32 a prefill chunk must start on a multiple of 256. The model
runner used to test the largest computed-token count of the whole batch, so a decode row
at 2042 next to an aligned prefill chunk raised, and the error named no request.

    pytest test/unit/vllm/test_dcp_prefill_alignment.py
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.utils.dcp_alignment import StepRow, dcp_prefill_cached_seq_len

DCP, BLOCK, THRESHOLD = 8, 32, 1  # no drafts in the step


def check(rows, cached=None, threshold=THRESHOLD):
    if cached is None:
        cached = max(r.num_computed_tokens for r in rows)
    return dcp_prefill_cached_seq_len(rows, cached, DCP, BLOCK, threshold)


def test_an_aligned_prefill_chunk_passes_and_gives_its_start():
    assert check([StepRow("p", 2048, 2048, 2048)]) == 2048
    assert check([StepRow("p", 0, 2048, 2048)], cached=0) == 0


def test_a_decode_row_at_2042_next_to_an_aligned_prefill_chunk_does_not_raise():
    rows = [StepRow("dec", 2042, 1, 1), StepRow("pre", 2048, 2048, 2048)]
    # The device gets the prefill start, not the decode row's 2042.
    assert check(rows) == 2048


def test_a_verify_row_is_not_a_prefill_row():
    # DSpark K = 7: a verify row runs 8 tokens; the threshold is 1 + 7.
    rows = [StepRow("dec", 2042, 8, 8), StepRow("pre", 256, 2048, 2048)]
    assert check(rows, threshold=8) == 256


def test_an_unaligned_prefill_start_raises_and_names_the_request():
    rows = [StepRow("dec", 300, 1, 1), StepRow("req-42", 2042, 2042, 2048)]
    with pytest.raises(ValueError) as err:
        check(rows)
    msg = str(err.value)
    assert "(8 * 32 = 256); got 2042" in msg
    assert "req-42" in msg
    assert "num_computed_tokens=2042" in msg
    assert "num_scheduled_tokens=2042" in msg
    assert "is_decode=False" in msg
    assert "dec(computed=300, scheduled=1, is_decode=True)" in msg


def test_the_batch_maximum_is_checked_when_the_rows_are_not_known():
    assert check(None, cached=512) == 512
    with pytest.raises(ValueError, match=r"\(8 \* 32 = 256\); got 2042"):
        check(None, cached=2042)


def test_padded_length_decides_what_a_prefill_row_is():
    # 17 tokens padded to a 256 bucket: a prefill chunk although it holds 17 tokens.
    with pytest.raises(ValueError, match="req-1"):
        check([StepRow("req-1", 100, 17, 256)])


class _Table:
    def __init__(self, n):
        self.slot_mapping = SimpleNamespace(
            gpu=torch.zeros(4096, dtype=torch.int64),
            cpu=torch.zeros(4096, dtype=torch.int64),
        )
        self.block_table = SimpleNamespace(gpu=torch.zeros(n, 4, dtype=torch.int32))
        self._n = n

    def get_device_tensor(self, n):
        return torch.zeros(n, 4, dtype=torch.int32)


def _runner():
    """Enough of a NeuronModelRunner for _build_attention_metadata up to the DCP check."""
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    return SimpleNamespace(
        cp_world_size=DCP,
        device="cpu",
        kv_cache_config=SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(["l"], spec)]),
        input_batch=SimpleNamespace(block_table=[_Table(2)]),
        _derived_tensors=lambda *args: None,  # VLLM_NEURON_SPEC_PREP_CACHE: nothing to reuse in this stand-in
    )


def build(rows, max_query_len, max_draft=0, cached=None):
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    if cached is None:
        cached = max(r.num_computed_tokens for r in rows)
    return NeuronModelRunner._build_attention_metadata(
        _runner(),
        padded_num_reqs=len(rows),
        total_num_scheduled_tokens=sum(r.query_len for r in rows),
        max_query_len=max_query_len,
        max_num_draft_tokens=max_draft,
        cached_seq_len=cached,
        step_rows=rows,
    )


def test_the_runner_lets_a_decode_row_at_2042_pass_next_to_an_aligned_prefill():
    rows = [StepRow("dec", 2042, 1, 1), StepRow("pre", 2048, 2048, 2048)]
    # The check passes; the stub then has no neuron_config, the next thing the runner reads.
    with pytest.raises(AttributeError, match="neuron_config"):
        build(rows, max_query_len=2048)


def test_the_runner_still_raises_for_an_unaligned_prefill_start():
    rows = [StepRow("req-9", 2042, 2042, 2048)]
    with pytest.raises(ValueError, match="req-9"):
        build(rows, max_query_len=2048)


def test_the_runner_does_not_check_a_decode_step():
    rows = [StepRow("a", 2042, 8, 8), StepRow("b", 301, 8, 8)]
    with pytest.raises(AttributeError, match="neuron_config"):
        build(rows, max_query_len=8, max_draft=7)

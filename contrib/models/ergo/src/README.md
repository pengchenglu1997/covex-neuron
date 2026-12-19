# Ergo on vLLM Neuron: implementation notes

How the model is laid out on one `trn2.48xlarge` (TP=64, DCP=8, LNC=2) and what each file does.

## Files

| File | What it holds |
|---|---|
| `__init__.py` | `register()`: the `ergo` HF config, vLLM's `ModelRegistry` entry and vLLM Neuron's model list |
| `factory.py` | Registry entry for `ErgoForCausalLM`; refuses settings Ergo cannot run with (FP8 KV on the sliding-window layers or without `fp8_packed_kv`, TP/DCP splits that do not divide the heads and experts, LNC other than 2) and warns for untested ones |
| `config.py` | `ErgoHFConfig` (registers `model_type: ergo`, keeps the MXFP4 `quantization_config` away from vLLM) and the model's `ErgoConfig` |
| `model.py` | The top of the model: norms, residual gate, rotary tables, dense MLP, decoder layer, `ErgoModel` / `ErgoForCausalLM`, KV-cache spec and binding, weight loading and the optional converted-weight cache. It imports the three modules below and still exports the names that moved out of it (`ErgoAttention`, `dcp_row_chunks`, `_write_packed_k_bytes`, ...), except the switch constants of `attention.py` and the three helpers a test replaces (`_clamp_rows_narrow`, `_decode_write_index`, `_write_packed_k_bytes_lane_scatter`): a test sets those on `ergo_neuron.attention`, the module that reads them |
| `attention.py` | `ErgoAttention` (prefill, decode, flat, exact, verify rows and block, the FP8 KV write calls) and the switch constants only it reads (`VLLM_NEURON_ERGO_FP8_*`, `KV_WRITE_KERNEL`, `OPROJ_FP32_OUT`, `PREFILL_QKV_PE_TRANSPOSE`, `DIAG_SKIP_KV_WRITE`, `VERIFY_ATTN`), each read once at import |
| `fp8_kv_write.py` | The write helpers of the packed FP8 K cache (two-pass, one-pass, lane scatter, hoisted indices, the narrow clamp) and the block-table widening for the packed FP8 decode kernel; no switches |
| `dcp_rows.py` | How many requests one DCP decode kernel call takes (`dcp_rows_per_kernel_call`, `dcp_row_chunks`) and the per-rank row state; no switches |
| `moe.py` | Router, expert-parallel routed experts, shared expert; picks the kernel or the torch reference path |
| `reduce.py` | The cross-chip reductions of the layers with FP32 accumulation (`VLLM_NEURON_ERGO_FP32_REDUCE`): cast the BF16 partial up, collective, cast the sum back |
| `decode_opt.py` | The per-graph compile-argument policy behind `VLLM_NEURON_DECODE_OPT_LEVEL`: the decode graphs at their own `-O` level; `None` (base arguments) for every other graph and while the switch is unset |
| `prefill_flat.py`, `kernels/prefill_flat.py` | Prefill attention of the 16 global layers over one flat key buffer: the request's local KV blocks are gathered once and nkilib's plain attention runs with a per-row key range, then the DCP partials are merged. Off by default (`VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1`); CPU, simulator and BIRSim tested, not run on a device: `test/unit/test_prefill_flat.py`, `test_prefill_flat_sim.py`, `test_prefill_flat_birsim.py`. `flat_window_prefill` does the same for the sliding-window layers of a packed chunk (`VLLM_NEURON_PREFILL_PACK`): the blocks of each request's window only: `test_prefill_pack_model.py` |
| `decode_exact.py`, `kernels/decode_exact.py` | Decode attention of the 16 global layers over each row's own pages: our NKI kernel loops over a work list exact to 512 slots per row and returns the core's partial softmax; the new token, the DCP merge and the output projection are torch. Off by default (`VLLM_NEURON_ERGO_DECODE_EXACT=1`, needs `VLLM_NEURON_ERGO_DECODE_FLAT=1`); CPU, simulator and BIRSim tested, not run on a device: `test/unit/test_decode_exact.py`, `test_nki_sim_decode_exact.py`, `test_nki_birsim_decode_exact.py` |
| `mxfp4.py` | MXFP4 → FP8 (e5m2, or e4m3 with `VLLM_NEURON_ERGO_EXPERT_FP8=e4m3`) + per-row scale conversion; exact for e5m2 |
| `kernels/moe_cte.py` | NKI block-sparse prefill MoE (nkilib's blockwise kernel with two Ergo hooks: ungated ReLU², per-expert RMSNorm; FP32 partial sums, cast to bf16 once) |
| `kernels/moe_tkg.py` | NKI decode MoE: one loop over the busy experts, FP8 weights read directly. With e5m2 weights it is tested in the NKI simulator (`test/unit/test_expert_e5m2_kernels.py`) and compiled for trn2 and run in BIRSim at every decode row count 1 to 32 and at the 2048-token prefill chunk (`test/unit/test_expert_e5m2_birsim.py`, opt-in `ERGO_RUN_BIRSIM=1`, with `-m slow`); not run on a device |
| `kernels/moe_tkg_rows.py` | NKI decode MoE for 33..256 rows in one call: each busy expert's weights are read once, rows are tiled inside the kernel. Off by default (`VLLM_NEURON_ERGO_MOE_ROWS_KERNEL=1`); simulator and BIRSim tested, not run on a device: `test/unit/test_moe_tkg_rows_sim.py`, `test_moe_tkg_rows_birsim.py` |
| `kernels/moe_compact.py`, `kernels/moe_tkg_compact.py` | Routed-row compaction for 33..256 decode rows: one GpSimd `nonzero_with_count` lists each local expert's routed rows (idea from the GLM-5.3 Trn2 MoE in aws-neuron/nki-library, Apache-2.0, credited in the file); the expert kernel then runs one item per (expert, 32 rows), gathering the rows with an indirect DMA. Off by default (`VLLM_NEURON_ERGO_MOE_COMPACT=1`); simulator and BIRSim tested, not run on a device: `test/unit/test_moe_compact_sim.py`, `test_moe_compact_birsim.py` |

## Feature status

| Feature | Status |
|---|---|
| BF16 KV cache, 512K context | tested |
| Decode context parallel on the 16 global layers | tested (DCP=8) |
| Prefix caching, chunked prefill (2,048 tokens) | tested |
| `kv_cache_overcommit` | tested, with the scheduler fix in #9 |
| On-device greedy sampling | tested |
| Sampling at temperature > 0 | not tested |
| FP8 KV cache on the global layers, BF16 on the sliding layers (`--kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window`, `fp8_packed_kv`) | not tested |
| FP8 KV cache on all layers | not supported: the factory refuses it |
| Speculative decoding | not tested |
| `global_attention_scale` in the config | not supported (`NotImplementedError`) |

## Layout across the 64 cores

| Part | Split |
|---|---|
| Query heads (64) | one per core |
| KV heads (8) | one per core; 8 cores share each head. On the global layers those 8 cores each keep 1/8 of the tokens (DCP); sliding layers keep all 512 window tokens on every core |
| Routed experts (256) | 4 whole experts per core (expert parallel), so the per-expert RMSNorm needs nothing from other cores |
| Shared expert, dense MLP, LM head | tensor parallel over the intermediate or vocabulary dimension |

## MoE kernels

Illustrative example (made-up routing): at batch 1, 8 of the 256 experts are busy, so most cores have 0 to 2 busy experts out
of their 4.

```
core:            0    1    2    3   ...
busy experts:    0    2    1    0          ← the decode kernel loops over these only
dense loop:      4    4    4    4          ← what a dense MoE would stream from HBM
```

- **Decode** (up to 32 tokens): `moe.py` sorts the busy experts first and passes their count; the kernel's single loop runs that
  many times and reads each expert's FP8 weights straight into the Tensor Engine. The two physical cores of a logical core split
  the expert's intermediate dimension.
- **Decode, 33 to 256 tokens** (a speculative verify step with many requests): today 33..128 tokens use the torch path and 129..256 the prefill kernel. With `VLLM_NEURON_ERGO_MOE_ROWS_KERNEL=1` all of 33..256 go to `kernels/moe_tkg_rows.py`, which streams each busy expert's weights once for all 32-row tiles. The switch stays off until a device run shows it faster. With `VLLM_NEURON_ERGO_MOE_COMPACT=1` (wins over the rows switch) the same 33..256 rows instead go through row compaction: each local expert runs only on the rows routed to it (about T/32 per expert for uniform routing), in 32-row items; an expert with more than 32 rows takes more items and its weights are read once per item.
- **Prefill** (more than 128 tokens): tokens are grouped into blocks of 256 per expert, and only real blocks run.
- Any other size, or `VLLM_NEURON_ERGO_MOE_REFERENCE=1`, uses the torch path in `moe.py` (every local expert on every token).
  Use it to check the kernels on a few prompts; it is too slow for serving.

# Amazon Ergo: decode steps between prefill chunks (AgentX `c24`)

**Internal and unofficial.** One concurrency of six; this is not a headline curve.

- **Change:** three scheduler options, off by default. This run uses `prefill_chunks_per_decode_step=1` and `decode_target_ms=200`.
- **Engine:** `https://github.com/pengchenglu1997/covex-neuron` at `c36e27f`. The box ran `414b4ef`, the same source tree before the branch history was rewritten. vLLM 0.32.0, Neuron SDK 2.34.
- **Instance:** one `trn2.48xlarge` (16 chips, `TP=64, DCP=8`, LNC 2).
- **Model:** `Amazon-FMR/Ergo` @ `746d7568` (MXFP4 routed experts converted to per-row FP8 at load, BF16 KV cache, KV pool 2,332,374 tokens).
- **A/B:** the same server process. The options were switched through `VLLM_NEURON_SCHEDULER_CONTROL_FILE`, with `POST /reset_prefix_cache` before each point.
- **Client and data:** `agentx-harness 1.0.12` on `semianalysis_cc_traces_weka_062126`, `--max-context-length 524288 --concurrency 24 --warmup-requests-per-lane 1`.
- **Server command:** `vllm serve /nvme/ergo --tokenizer /nvme/ergo-tok --served-model-name ergo --tensor-parallel-size 64 --decode-context-parallel-size 8 --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 --enable-chunked-prefill --enable-prefix-caching --gpu-memory-utilization 0.82 --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [1, 2, 4, 8, 16, 32], "decode_context_length_buckets": [65536, 262144], "kv_cache_overcommit": true}}'`

## Results

| `c24`, one hour | Window (`s`) | **P90 `tok/s/u`** | ITL p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | E2E p50 / p90 (`s`) | Output `tok/s/chip` | Total `tok/s/chip` | Profiling OK / Err | Warmup OK / Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| options off | 3,608.5 | 0.849 | 604.3 / 1177.9 | 386 / 508 | 544 / 1,340 | 0.989 | 201.1 | 107 / 0 | 15 / 36 |
| `decode_target_ms=200` | 3,621.0 | 5.375 | 180.5 / 186.1 | 984 / 1,317 | 1,050 / 1,492 | 1.242 | 213.0 | 98 / 0 | 20 / 31 |

- **P90 decode speed: 0.849 to 5.375 `tok/s/user`.** Total throughput +5.9 %.
- With 8 requests decoding and one 200K-token prompt arriving, the longest gap between tokens goes from 63.2 s to 0.82 s.

## Costs and limits

- **First tokens are much later.** TTFT p50 386 to 984 s (+155 %), p90 508 to 1,317 s (+159 %). Prefill now waits for decode steps.
- **End-to-end latency is also higher:** p50 +93 %, p90 +11 %.
- Both are far over the 2 % no-regression rule of `CONTRIBUTING-COVEX.md`. The options stay off by default, and reducing this cost is the next step.
- The two windows served different requests (107 and 98; mean input 107,995 and 125,160 tokens), so the throughput difference is not a like-for-like comparison.
- One run per side. The other concurrencies were not run.
- Warmup errors are the harness's one-token warmup requests that return no text. They are outside the score.

## Accuracy

GSM8K, reasoning off: 1,240 / 1,319 with this code and the options off (`gpu_memory_utilization` 0.86). Not run with the options on. They change the order of steps, not the computation of a step.

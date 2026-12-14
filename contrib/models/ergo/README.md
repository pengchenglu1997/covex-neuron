# Contrib Model: Amazon Ergo (`ErgoForCausalLM`)

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a 1.1T-parameter mixture-of-experts decoder: 64 layers, hidden size
8192, 64 query heads and 8 KV heads (head_dim 128), a 262,144-token vocabulary and up to 1M positions. Three of every four
layers use a 512-token sliding window (48 sliding, 16 global). Layer 0 is a dense MLP; the other 63 have 256 routed experts
(top 8, sigmoid router, ungated ReLU² experts, each with its own RMSNorm) plus a shared expert. The routed experts are released
in MXFP4.

This folder serves Ergo with vLLM on one `trn2.48xlarge` (16 Trainium2 chips, 64 logical NeuronCores at LNC=2) through the
`vllm-neuron` plugin, with a 512K context.

> **Note:** Contrib models are community contributions and may have limited testing or performance optimization compared to the
> officially-supported models under `vllm_neuron/model/`. The compatibility matrix below records exactly what was tested.

## How it runs

| Part | On Trn2 |
|---|---|
| Routed experts | MXFP4 converted at load to FP8 (e4m3) with one power-of-two scale per output row: exact except 13,571 of 33.8 billion blocks in three experts, whose tiny values are set to zero ([src/mxfp4.py](src/mxfp4.py)). Expert parallel: 4 experts per core. |
| Prefill MoE | NKI block-sparse kernel: each expert runs only on the tokens routed to it ([src/kernels/moe_cte.py](src/kernels/moe_cte.py)) |
| Decode MoE | NKI kernel that loops over the busy experts only, so idle experts cost no HBM traffic ([src/kernels/moe_tkg.py](src/kernels/moe_tkg.py)) |
| Attention | TP=64; the 16 global layers shard their KV over 8 ranks with decode context parallel (DCP=8); the sliding layers keep theirs replicated |
| KV cache | BF16 |

## Usage

Use a Neuron environment with `vllm-neuron` 0.29.0.1.2.0 (we used the Neuron DLAMI venv
`/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0`) and install this model. The install adds a `vllm.general_plugins`
entry point that registers Ergo in every vLLM process:

```bash
pip install -e contrib/models/ergo
```

**Tokenizer.** The checkpoint's `tokenizer_config.json` names an `ErgoTokenizer` class that transformers does not have. Make a
tokenizer folder that uses the same `tokenizer.json` with the generic fast tokenizer class:

```bash
CKPT=/path/to/Ergo TOK=/path/to/ergo-tok
mkdir -p $TOK
for f in tokenizer.json chat_template.jinja generation_config.json special_tokens_map.json; do
  [ -e $CKPT/$f ] && ln -sf $CKPT/$f $TOK/
done
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); c['tokenizer_class']='PreTrainedTokenizerFast'; \
json.dump(c, open(sys.argv[2], 'w'), indent=2)" $CKPT/tokenizer_config.json $TOK/tokenizer_config.json
```

### Serve with the OpenAI-compatible server

```bash
export NEURON_SKIP_EFA_AFFINITY=1
export NEURON_LOGICAL_NC_CONFIG=2   # vllm-neuron 0.32 defaults to LNC 1; Ergo needs LNC 2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_NEURON_ERGO_SHARD_CACHE=/path/to/ergo-shards   # optional: keeps the converted weights for the next start

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.86 \
    --additional-config '{"neuron_config": {
        "on_device_sampling_config": {},
        "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048],
        "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
        "decode_context_length_buckets": [65536, 262144],
        "kv_cache_overcommit": true}}' \
    --port 8000
```

- **`--tensor-parallel-size 64 --decode-context-parallel-size 8`**: the FP8 experts take most of the HBM; DCP shards the global
  layers' KV, which leaves room for a 512K context and about 3.2M KV tokens. Other splits are untested, and the factory warns.
- **Prefill** runs in 2,048-token chunks; **decode** batches are padded to 1, 2, 4, 8, 16 or 32 sequences (padding rows route to
  no expert, but a padded slot still costs step time, so a main agent with one to three subagents runs in
  the batch-2 or batch-4 graph instead of batch 8).
- **`kv_cache_overcommit`** lets more sequences run than worst-case KV sizing allows. Use it with the scheduler fix
  in [#9](https://github.com/Covex-Code/covex-neuron/pull/9): without it, a prompt that cannot get KV blocks stalls
  the server.
- **Start-up time** (2026-12-08): 47 min with an empty compile cache, 29 min with a warm one, both with the converted weights
  already cached (`VLLM_NEURON_ERGO_SHARD_CACHE`). Without that cache, a start also converts the experts from MXFP4.

Ergo reasons before it answers. Pass `"chat_template_kwargs": {"enable_thinking": false}` in a request to skip the reasoning.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "ergo",
    "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
    "max_tokens": 32, "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}}'
```

### Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `VLLM_NEURON_ERGO_SHARD_CACHE` | unset | Directory for a per-rank cache of the converted weights, keyed by checkpoint; later starts skip the MXFP4 conversion |
| `VLLM_NEURON_ERGO_NUM_LAYERS` | unset | `N` builds and loads only the first N decoder layers (same layer pattern: N=4 has three sliding-window layers and one global layer, one dense and three MoE), then the final norm and LM head. For a bring-up server that starts in minutes with the real weights, a small KV pool and the same code path. Later layers are never read. Output is not that of the full model; never use it for results. Must be set in the environment of every vLLM process; the shard cache is keyed by layer count |
| `VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY` | `0` | `1` makes the last built layer stop after its attention block (its MLP is skipped), so with `VLLM_NEURON_ERGO_NUM_LAYERS` the logits read the hidden state at any attention or layer output. For the layer trace below; output is not that of the full model |
| `VLLM_NEURON_ERGO_MOE_REFERENCE` | `0` | `1` runs the routed experts in plain torch instead of the NKI kernels, to check the kernels' accuracy (slow) |

### Layer trace: where two runs first differ

To find the first layer and stage where two device runs of the same prompt disagree (for example FP8 against BF16
global-layer KV), compare the logits of truncated models. The model forward is compiled and the runner returns only the
sampled logits, so the trace reads those: `VLLM_NEURON_ERGO_NUM_LAYERS=N` keeps the first N layers, and
`VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY=1` also skips the MLP of layer N-1. Final norm and LM head then read the hidden state
after the attention of layer N-1 (`attn`) or after the whole layer (`mlp`). Nothing changes with both variables unset.

With decode context parallelism the model needs a global layer, so N must be at least 4 on the real model (layer 3 is the
first global layer). Sliding-window layers keep BF16 KV in both FP8 and BF16 runs, so an FP8-against-BF16 sweep can first
differ at layer 3.

Start one server per (run, N, stage) with the usual command plus `--max-logprobs 20`, and query it:

```bash
python3 contrib/models/ergo/tools/layer_trace.py collect --url http://localhost:8000 --model ergo-l4 \
    --label fp8 --layers 4 --stage attn --out traces/fp8     # writes traces/fp8/L4_attn.json
```

`--stage attn` is for a server started with `VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY=1`, `--stage mlp` for one without it.
The default prompts are fixed token-id lists of 300, 1200 and 3000 tokens (inside the window, past it, and over a
second 2048-token prefill chunk), each asked for 4 greedy tokens: step 0 is the prefill's last position, steps 1 to 3 are decode
steps. Run the same command on the other configuration (`--out traces/bf16`), then:

```bash
python3 contrib/models/ergo/tools/layer_trace.py compare --a traces/bf16 --b traces/fp8 --threshold 0.02
```

The report has one line per (N, stage) point, in pipeline order, with the relative logit error of the prefill and decode
steps (`||a-b|| / ||a-mean(a)||` over the token ids both runs list), whether the top-1 token agrees, and the first point
above the threshold, with the case, the position and the prefill chunk it came from. Before reading a difference, run one
configuration twice at the same point (`--out traces/bf16b`) and compare the two: that is the noise floor of the device.
Steps after the first token mismatch are not compared, since their contexts differ. The tool sees only the last position
of each prompt per step, so the position resolution is the set of prompt lengths.

### FP8 KV cache

FP8 KV has not been run on Trainium with Ergo; the tested configuration is BF16 (`--kv-cache-dtype auto`). The factory
accepts FP8 only on the global layers, with the sliding-window layers kept in BF16:
`--kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window` together with `"fp8_packed_kv": true` in
`neuron_config`. It refuses FP8 on all layers (no `--kv-cache-dtype-skip-layers sliding_window`) and FP8 without
`fp8_packed_kv`. With DCP the platform also refuses this flag with `--distributed-executor-backend uni`, with an explicit
`--cp-kv-cache-interleave-size`, with Model Runner V2 and with speculative decoding.

The FP8 global layers and the BF16 sliding layers use the same bytes of one buffer, and a compiled graph may not take
two mutated inputs of different dtypes over one storage object. The runner therefore binds each FP8 layer as a `uint8`
tensor over a second storage object of the same bytes (a DLPack alias), and the model bitcasts it to FP8 with a
same-width view; no graph bitcasts a cache between widths. `VLLM_NEURON_FP8_KV_CARRIER=bf16` selects the earlier BF16
carrier, which needs a width-changing bitcast of the cache and did not compile at 2,048 or more blocks on trn2. The
uint8 layout is checked on CPU only. Two things need a device: whether a neuron tensor can be aliased this way (the
runner stops with an error if not), and whether the compiled graph writes both inputs over the same bytes in place.
The second is a real risk: AOTAutograd merges same-dtype views of one base into a single input but cannot merge the
uint8 alias with the BF16 views, and a backend that writes each mutated input back as a whole tensor would lose one of
the two writes (CPU `aot_eager` does; see `test_whole_tensor_write_back_loses_a_write_when_two_inputs_overlap`). Run the
probe case `q5_alias_pair_u8_bf16` before serving. If it fails, `VLLM_NEURON_FP8_KV_CARRIER=separate` binds the FP8
layers to their own uint8 allocation so no two inputs overlap; it costs one extra buffer per FP8 layer that vLLM's block
budget does not count. An FP8 layer whose buffer no BF16 layer uses is bound directly, with no carrier.

## Compatibility Matrix

| Instance | Neuron SDK | vLLM / vllm-neuron | Python | Parallelism | Max context | KV cache | Status |
|---|---|---|---|---|---|---|---|
| `trn2.48xlarge` | 2.33 | 0.29.0 / 0.29.0.1.2.0 | 3.14 | TP=64, DCP=8, LNC=2 | 524,288 | BF16 | tested (accuracy and AgentX c1–c32) |
| `trn2.48xlarge` | 2.33 | 0.29.0 / 0.29.0.1.2.0 | 3.14 | other TP/DCP | – | – | untested |
| any | – | – | – | – | – | FP8 on all layers, or without `fp8_packed_kv` | refused by the factory |

All results below used the same image, `ami-0a26df1b2cb2612ec` (us-east-2, Neuron DLAMI with vLLM 0.29.0.1.2.0 and SDK
2.33.1): `neuronx-cc` 2.28.7631.0, `nki` 0.7.0, `torch` 2.13.0, `transformers` 5.17.0, Neuron driver 2.31.8.0,
Python 3.14.4.

## Accuracy

On 2026-12-09, greedy decoding, the configuration above, this folder's code.

| Check | Result |
|---|---|
| GSM8K, all 1,319 test questions, reasoning off / on | **93.9 %** / **97.0 %** |
| Passkey in a haystack of 32K, 129K and 403K tokens, at 10 / 50 / 90 % depth | 12 / 12 |
| Copy a 219-word passage out of 30K and 128K contexts | exact |
| Tokenizer and chat template vs the checkpoint's files | 0 / 307 mismatches |

GSM8K sends many requests at once, so which requests share a decode step, and with it the float rounding, changes from
run to run. An earlier run (2026-12-08, the code before it moved here) scored 94.0 % / 97.2 %; 99 % / 97 % of its answers
were the same text, and the scores differ by 2 questions each. Single requests (passkey, copy, short prompts) gave the same
text in both runs.

The model card publishes no GSM8K score, so these are not compared with a reference deployment.

## Performance

AgentX (`semianalysis_cc_traces_weka_062126`, 512K context, one hour per point), P90 interactivity in tokens per second per user
([c1–c16](../../../benchmarks/results/2026-12-05-ergo-agentx-baseline.md),
c24–c32 with the scheduler fix in [#9](https://github.com/Covex-Code/covex-neuron/pull/9)):

| Concurrency | c1 | c4 | c8 | c16 | c24 | c32 |
|---|---:|---:|---:|---:|---:|---:|
| P90 `tok/s/user`, decode buckets `[1, 8, 16, 32]` | 13.97 | 11.48 | 4.34 | 0.97 | 0.57 | 0.46 |
| P90 `tok/s/user`, decode buckets `[1, 2, 4, 8, 16, 32]` (this recipe) | **19.87** | **12.76** | not rerun | not rerun | not rerun | not rerun |

The first row ran on the code before it moved into this folder; the results files name the commits. The second row
ran on this folder at `96f0d9e` ([results](../../../benchmarks/results/2026-12-10-ergo-decode-buckets.md)): with one
to three subagents beside the main agent, decode steps run in a batch-2 or batch-4 graph instead of batch 8. GSM8K is
unchanged; the cost is ~20 more minutes of compile on a cold start.

Above 8 users the KV cache holds far fewer tokens than the traces reuse, so evicted prefixes are computed again; that, not the
kernels, limits c16–c32.

## Example Checkpoints

- [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo), revision `746d7568105afa62f08e88f7632cef007897e1be` (tested).

## Testing

CPU tests (no Neuron devices, no weights), from the repository root. `scripts/cpu-tests.sh` is the one entry point: it sets the
environment, runs the named groups (`ergo`, `fp8`, `sched`, `dspark`, `diag`; `all` is the default) and prints one summary line per
group. `scripts/cpu-tests.sh --help` lists the groups and options.

```bash
scripts/cpu-tests.sh ergo fp8        # selected groups
scripts/cpu-tests.sh                 # all groups
scripts/cpu-tests.sh e2e             # the tiny end-to-end FP8 test (marker slow, minutes)
scripts/cpu-tests.sh lint            # ruff on the python files changed against origin/main
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ergo/test/unit -v   # plain pytest, same selection as the ergo group
```

Tests marked `slow` (the tiny end-to-end test `test_tiny_e2e_fp8.py`; its chunk 512 cases are xfail for now) and `device` (the
integration test below) are left out of the default pytest run; select them with `-m slow` or `-m device`.

The integration test serves the real checkpoint with the configuration above on a `trn2.48xlarge` and checks answers, a passkey
and greedy determinism:

```bash
pip install -e contrib/models/ergo
ERGO_MODEL_PATH=/path/to/Ergo ERGO_TOKENIZER_PATH=/path/to/ergo-tok NEURON_SKIP_EFA_AFFINITY=1 \
    pytest contrib/models/ergo/test/integration/test_model.py -v -s --timeout=10800
```

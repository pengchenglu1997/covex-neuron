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
| Routed experts | MXFP4 converted at load to FP8 (e5m2) with one power-of-two scale per output row: every MXFP4 value is kept (a block more than 28 binades below its row's largest is refused, none is zeroed; the released checkpoint's widest row spans 18). `VLLM_NEURON_ERGO_EXPERT_FP8=e4m3` selects the earlier e4m3 format, which sets 13,571 of 33.8 billion blocks in three experts to zero ([src/mxfp4.py](src/mxfp4.py)). Expert parallel: 4 experts per core. |
| Prefill MoE | NKI block-sparse kernel: each expert runs only on the tokens routed to it ([src/kernels/moe_cte.py](src/kernels/moe_cte.py)) |
| Decode MoE | NKI kernel that loops over the busy experts only, so idle experts cost no HBM traffic ([src/kernels/moe_tkg.py](src/kernels/moe_tkg.py)); it takes up to 32 tokens, so speculative verify steps of 33 to 128 tokens run it on 32-token chunks |
| Attention | TP=64; the 16 global layers shard their KV over 8 ranks with decode context parallel (DCP=8); the sliding layers keep theirs replicated |
| KV cache | BF16 |
| Speculative decoding (optional) | DSpark drafter [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) in BF16; see [Speculative decoding with DSpark](#speculative-decoding-with-dspark-not-yet-run-on-trainium). CPU-tested only |

## Usage

Use a Neuron environment with vLLM 0.32.0 and `vllm-neuron` 0.32.0.1.3.0 (Neuron SDK 2.34; the Neuron DLAMI venv whose
name starts with `/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32`) and install this model. The install adds a `vllm.general_plugins`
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

### Speculative decoding with DSpark (not yet run on Trainium)

The code is in place and passes the CPU tests, but it has not been served on a `trn2.48xlarge` yet: there are no
accuracy or speed results for it. The full command (the one above, with the drafter and less device memory for the KV
cache):

```bash
pip install -e contrib/models/ergo
huggingface-cli download Amazon-FMR/Ergo-dspark --local-dir /path/to/Ergo-dspark

export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_NEURON_ERGO_SHARD_CACHE=/path/to/ergo-shards
# Window: unset serves the checkpoint's shipped 32768. For the earlier reduced window: export VLLM_NEURON_DSPARK_WINDOW=4096

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.80 \
    --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark"}' \
    --additional-config '{"neuron_config": {
        "on_device_sampling_config": {},
        "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048],
        "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
        "decode_context_length_buckets": [65536, 262144],
        "kv_cache_overcommit": true}}' \
    --port 8000
```

The start-up log shows `DSpark: K=<drafts> drafts per step, window <w>, <slots> ring slots` and the ring's size per core.

- The drafter is a 5-layer model that reads Ergo's hidden states entering layers 2, 17, 32, 47 and 62 and proposes a block of
  drafts in one pass; Ergo then checks all of them in one decode step. The drafter borrows Ergo's embedding and LM head.
- **Drafts per step:** the checkpoint's `block_size` (8), lowered so that `max-num-seqs × (drafts + 1) ≤ 256`, the most
  tokens the on-device rejection sampler takes in one step. With `--max-num-seqs 32` that is 7; at 28 or fewer it is 8.
  A smaller `num_speculative_tokens` in `--speculative-config` is also accepted.
- **Async scheduling is turned off** for DSpark with DCP (the server logs a warning).
- **Prompt chunks stay 2,048 tokens** with DSpark, as without it. vLLM keeps `K - 1` input slots free for drafting, which cuts
  a chunk to 2,042, and with DCP every chunk after the first must start on a multiple of 256 (DCP size x KV block size): the
  runner raised `DCP prefill requires cached_seq_len to be divisible by ... (8 * 32 = 256); got 2042` at the second chunk of
  a prompt over 2,042 tokens. A step that holds prompt chunks only keeps no slots free; decode steps still do.
- **Drafter attention window:** unset, the drafter serves the window the checkpoint ships (`sliding_window` 32768 in
  Amazon-FMR/Ergo-dspark), with BF16 draft KV; `VLLM_NEURON_DSPARK_WINDOW=4096` selects the earlier reduced window (for A/B;
  the start-up log then warns that the run is below the shipped window). The start-up log has one `DSPARK_WINDOW_RECORD` JSON
  line with the effective window, the shipped window, the draft KV dtype read off the allocated ring and the ring bytes: it is
  the 'effective draft window, draft KV dtype' evidence of the promotion gate.
  The drafter keeps its own KV in device memory (the ring), `window + 8` positions for each of `max-num-seqs + 1` slots,
  outside vLLM's KV cache. Per core at TP 64 (one KV head of 128 per rank, 5 layers, BF16) it is
  `2 x 5 x (max-num-seqs + 1) x (window + 8) x 128 x 2` bytes plus 4 bytes per position: about 347 MB at window 4096 with
  `--max-num-seqs 32`, about 2.77 GB at 32768. The ring and the drafter's fused context K/V weight (about 21 MB per core)
  are counted as drafter buffers, so vLLM sizes its KV cache without them; the server logs the ring's bytes per core.
- **Ring attention kernel:** `VLLM_NEURON_DSPARK_RING_KERNEL=1` replaces the drafter's torch read of the ring (it gathers
  each request's whole ring, upcasts it to FP32 and builds the full score matrix) with an NKI kernel
  (`vllm_neuron/functional/attention/ring_attention.py`) that reads the ring in place, 512 positions at a time, with an
  online FP32 softmax, and visits only the ring rows a request has filled. Same math on the same BF16 ring (the
  probabilities are rounded to BF16 for the `P V` matmul; scores, softmax statistics and the accumulator are FP32). It runs
  on one physical core per rank (grid 1). Off by default; CPU tests (NKI simulator, and compile plus BIRSim on CPU)
  cover it, it has not run on Trainium. It needs a ring of at least 512 rows, else the torch path runs.
- **Window 32768 at low concurrency:** the ring grows with `--max-num-seqs`, not with the requests in flight. A server for
  c1 / c4 runs can use the trained window with a small `--max-num-seqs` (4 slots + 1 at 32768: about 420 MB per core).
  At `--max-num-seqs 32` the 32768 ring is 2.58 GiB per core, 2.26 GiB more than at 4096, and it comes off the KV pool: check
  the budget with `--dspark-window 32768` in the HBM budget tool before choosing `--gpu-memory-utilization`.
- **Device memory:** on vLLM 0.32, Ergo without DSpark ran out of device memory at `--gpu-memory-utilization 0.86` during an
  AgentX c24 hour and held at 0.82; with the drafter, start from 0.80.
- **Prefix caching:** a prompt prefix served from the cache has no Ergo hidden states, so the drafter sees no context there.
  The output is still exactly greedy; only fewer drafts are accepted until new tokens fill the window.
- **Known cost at long context:** a verify step runs each request's `K + 1` tokens as one-token rows of the DCP decode
  kernel, so the 16 global layers read each request's KV `K + 1` times and the DCP mask is `K + 1` times larger than in a
  plain decode step. At long contexts this can cancel the gain from accepted drafts. The DCP decode kernel (nkilib
  `attention_block_tkg`, Neuron SDK 2.34) takes at most 64 such rows per call (one batch tile per core; its DCP
  softmax-statistics export does not cover batch tiling), so a verify step of 32 sequences x 8 tokens runs 4 calls
  per global layer. `VLLM_NEURON_ERGO_VERIFY_ATTN=block` (default `rows`, not yet run on a device) keeps the block as
  requests of `K + 1` tokens (at most 8, DCP 4 or more): each request's KV is read and merged once per call; the calls per
  layer stay the same, because the per-call batch limit counts query tokens. `VLLM_NEURON_SPEC_MAX_CONTEXT` turns
  speculation off for a batch once its longest sequence reaches that length (it then decodes one token per step, as near
  `--max-model-len`), to compare both on the same server.
- **What checks `block` today (CPU only, nothing on a device):** `test_dspark_verify_block.py` (block vs token-by-token
  decode and vs rows, two and four ranks), `test_dspark_verify_block_combine.py` (the merge across 4, 8 and 16 DCP ranks vs
  dense attention over the unsharded KV), `test_nki_sim_verify_block.py` (the real nkilib kernel with its CP all-to-all
  in the CPU simulator, DCP 4, 8 and 16), `test_nki_birsim_verify_block.py` (opt-in `ERGO_RUN_BIRSIM=1`: compiles and runs
  the kernel in BIRSim at every shape the chunk planner emits, bf16 and FP8 KV). The device gate is
  `tools/k01_verify_gate.py`: `record` against a rows server and a block server, then `compare` (token-exact outputs
  except at near-ties, and a per-token time limit at the shortest and longest context). `rows` stays the default until
  that gate has passed on a device.

### Synthetic acceptance length (throughput runs only)

vLLM's `--speculative-config` options `rejection_sample_method` `"synthetic"` plus exactly one of
`synthetic_acceptance_length` (a float in `[1, K + 1]`) or `synthetic_acceptance_rates` (`K` unconditional rates, each in
`[0, 1]`, non-increasing) pin how many draft tokens each verify step accepts. They are off by default (`"standard"`, real
acceptance) and Ergo applies them in its verify graph. Use them to measure speed at an agreed acceptance length, never to
check output: accepted drafts need not match the target, so the generated text is not valid.

```bash
    --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark", "num_speculative_tokens": 7,
        "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 4.07}'
```

- **Meaning of the length:** `AL = 1 + accepted drafts per verify step`; the 1 is the target's own token. It is vLLM's
  definition, used unchanged. With `synthetic_acceptance_length` each step accepts `floor(AL - 1)` or `floor(AL - 1) + 1`
  drafts (AL 4.07, K 7: 3 drafts 93% of steps, 4 drafts 7%), so the mean is the length and no step is further off.
  Positions beyond that are drafted and verified for nothing. With `synthetic_acceptance_rates` position `i` is accepted
  with probability `rates[i]` (all of the first `i + 1` drafts), so a step's accepted count can vary widely.
- **What counts as accepted:** one coin per request and step decides the accepted count; accepted positions emit the drafts,
  the first rejected position emits the target's token, and a step that accepts all `K` drafts adds the bonus token. Same
  distribution as vLLM's per-position draws, for any rates. Rows that are plain decode steps (no drafts) are unaffected.
- **Choosing the length:** for a benchmark that compares with a published acceptance-length table, take its value for the
  same `K` and thinking mode. The InferenceX Ergo table (temperature 1.0, SPEED-Bench coding), `K = 1..8`:
  thinking on `1.85 2.52 3.06 3.44 3.73 3.96 4.07 4.28`, thinking off `1.85 2.54 3.13 3.49 3.76 4.10 4.20 4.28`.
  The agentic throughput leg uses thinking on unless its harness says otherwise.
- **`num_speculative_tokens`:** the length must be at most `K + 1`. If `--max-num-seqs` forces a smaller `K` (the platform
  lowers it so that `max-num-seqs x (K + 1) <= 256`), the rates are cut to the new `K`; the server refuses to start when
  that would drop an accepted position (for example AL 8.5 on a server limited to `K = 7`).
- **Refused combinations:** `enable_adaptive_verification` (its verify budget follows real acceptance), and a target that does
  not apply the option (the server would run real acceptance and look like a synthetic run).
- **Compile:** the rates are constants of the verify graph, so a synthetic server compiles its own verify graphs for each
  `K` and length, and does not reuse a real-acceptance server's. Start each one with its own compile cache and warm-up.
- **Check a run:** with `VLLM_NEURON_SPEC_STATS_EVERY` the step log shows the histogram of accepted drafts per row; at one
  request its mean over 200 or more steps should be `AL - 1` within 2%. A histogram that shows one count only means the
  per-step coin is not changing on the device (not checked on a device yet: CPU tests only).

### Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `VLLM_NEURON_ERGO_EXPERT_FP8` | `e5m2` | FP8 format the routed experts are stored in: `e5m2` keeps every MXFP4 value; `e4m3` is the earlier format and sets 13,571 blocks to zero. The kernels and the torch path read the format from the stored weights |
| `VLLM_NEURON_ERGO_SHARD_CACHE` | unset | Directory for a per-rank cache of the converted weights, keyed by checkpoint and expert FP8 format; later starts skip the MXFP4 conversion (a cache written before `VLLM_NEURON_ERGO_EXPERT_FP8` existed is not read) |
| `VLLM_NEURON_ERGO_NUM_LAYERS` | unset | `N` builds and loads only the first N decoder layers (same layer pattern: N=4 has three sliding-window layers and one global layer, one dense and three MoE), then the final norm and LM head. For a bring-up server that starts in minutes with the real weights, a small KV pool and the same code path. Later layers are never read. Output is not that of the full model; never use it for results. Must be set in the environment of every vLLM process; the shard cache is keyed by layer count |
| `VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY` | `0` | `1` makes the last built layer stop after its attention block (its MLP is skipped), so with `VLLM_NEURON_ERGO_NUM_LAYERS` the logits read the hidden state at any attention or layer output. For the layer trace below; output is not that of the full model |
| `VLLM_NEURON_ERGO_VERIFY_ATTN` | `rows` | `block`: a DSpark verify block runs on the DCP global layers as requests of `K + 1` query tokens (one KV read and merge per request) instead of `K + 1` one-token rows; needs DCP >= 4 and `K + 1` <= 8, else rows. Changes the decode graph (recompile). Not yet run on a device |
| `VLLM_NEURON_ERGO_FP8_PREFILL_GATHER` | `0` | With FP8 global KV and the BF16 prefill copy, convert only the blocks of the request's block table (`index_select`, table remapped) instead of the whole per-core pool each layer and chunk; same output, no device timing yet |
| `VLLM_NEURON_ERGO_MOE_REFERENCE` | `0` | `1` runs the routed experts in plain torch instead of the NKI kernels, to check the kernels' accuracy (slow) |
| `VLLM_NEURON_KV_SPLIT_POOL` | `0` | `1` splits the KV pool into an FP8 global pool and a BF16 sliding pool (see Split KV pool) |
| `VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS` | `4600` | S, the block ids of the sliding pool, with the split |
| `VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS` | `1` | Prefill chunks in flight, for the sizing rule and its warning |
| `VLLM_NEURON_DSPARK_WINDOW` | unset (the checkpoint's `sliding_window`, 32768) | Attention window of the DSpark drafter in tokens, capped by the checkpoint's `sliding_window`; must be positive when set (4096 = the earlier reduced window); only with `--speculative-config` method `dspark` |
| `VLLM_NEURON_DSPARK_RING_KERNEL` | `0` | `1` reads the drafter's KV ring with the NKI ring attention kernel instead of torch (same math; falls back to torch where the kernel cannot run); only with method `dspark` |
| `VLLM_NEURON_SPEC_MAX_CONTEXT` | `0` (off) | Context length at which a batch stops speculating: when its longest sequence reaches it, the batch decodes one token per step |
| `VLLM_NEURON_SPEC_STATS_EVERY` | `0` (off) | N > 0: every N speculative steps log the share of decode rows scheduled without drafts and the histogram of accepted drafts per row (0..K). It copies the rejection sampler's output to the host each step: for diagnosis, not for timed runs |
| `VLLM_NEURON_SPEC_STEP_TIMING` | unset (off) | A path prefix: each worker appends one JSON line per model step to `<prefix>.<pid>.jsonl` with the step's time split in milliseconds (`gap`, `verify`, `sample`, `draft`, `ring_clear`, `host`, `total`; field meanings in `vllm_neuron/vllm/spec_decode/step_timing.py`). It waits for the device at the end of each timed part, so a step is a little slower: for diagnosis, not for timed runs |
| `VLLM_NEURON_ERGO_FP32_REDUCE` | `all` | Accumulation dtype of the cross-chip TP/EP reductions (attention o_proj, dense layer, MoE routed + shared). `all`: FP32 in prefill reduce-scatters and decode all-reduces (the BF16 partial is cast up before the collective, the sum is cast back); `prefill`: FP32 in prefill only; `off`: BF16 collectives as before. FP32 sends twice the bytes ([src/reduce.py](src/reduce.py)) |
| `VLLM_NEURON_ERGO_MOE_ROWS_KERNEL` | `0` | `1` runs the routed experts of a 33..256-row decode step in one NKI kernel call that reads each busy expert once (`src/kernels/moe_tkg_rows.py`); not yet run on a device |
| `VLLM_NEURON_ERGO_MOE_COMPACT` | `0` | `1` runs the routed experts of a 33..256-row decode step on compacted rows: each local expert processes only the rows routed to it, 32 rows per kernel item (`src/kernels/moe_compact.py`, `src/kernels/moe_tkg_compact.py`); wins over `..._ROWS_KERNEL`; not yet run on a device |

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

### HBM budget before a start, headroom check after it

`gpu_memory_utilization` fixes the KV pool but not the memory the compiled graphs, scratchpad and rings need, so a
configuration can pass the start-up probe and still fail while loading graphs (several `num_seqs` buckets x three
context buckets x the DSpark graphs) or on the first large decode. Two tools in `tools/` check this without guessing:

```bash
# On any machine, no device: per-core bytes by category and a fits / does-not-fit verdict with the margin.
python3 contrib/models/ergo/tools/hbm_budget.py --mem 0.78 --spec dspark \
    --additional-config '{"neuron_config": {"num_seqs_buckets": [32], "decode_context_length_buckets": [65536, 262144]}}'
python3 contrib/models/ergo/tools/hbm_budget.py --calibrate    # reproduce the logged starts it was built from

# On the box, after the server is ready: send the largest shapes and read the device memory.
python3 contrib/models/ergo/tools/hbm_headroom.py --url http://localhost:8000 --batch 32 --log /path/server.log
```

`hbm_budget.py` takes weights, the DSpark ring and the KV block count and "KV cache size" tokens from the serving
settings with the same rules the worker and vLLM use (they match the logged values of six past starts exactly), and
takes the compiled-graph cost from `tools/hbm_calibration.json`: the memory tables the runtime printed at three
allocation failures, averaged per graph (within about 3 % on those runs). A graph of a shape not seen in those
tables can cost more; treat a margin under 0.5 GiB as tight. `hbm_headroom.py` reads the driver's per-core counters
(or a neuron-monitor report) before and after a long prompt, a full batch, and a full batch with one long context,
and exits 1 when the fullest logical core has under 0.5 GiB free, a request fails, or the log shows an allocation error.
Update the calibration file when a new start prints a memory table.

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

### FP8 decode write switches

The decode step of an FP8 global layer writes the new K and V rows into the cache outside the attention kernel. These
variables select how. Each is read once at import (a compiled graph keeps the path of its trace), and each new switch is
off by default, so the default graph is the one that was already served.

| Environment variable | Default | Meaning |
|---|---|---|
| `VLLM_NEURON_ERGO_FP8_DECODE_ONE_PASS` | `1` | One gather and one scatter for the packed K write of a decode step, instead of two parity passes |
| `VLLM_NEURON_ERGO_FP8_DECODE_CLAMP` | `1` | Clamp the prescaled decode rows to the largest finite FP8 value before the cast |
| `VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW` | `0` | `1` does that clamp without the float32 round trip: in the row dtype (BF16 / FP16 / FP32), or on the bytes of an FP8 row. Other dtypes or limits keep the float32 path. The written bytes are the same for every input except the sign bit of a NaN (see below). Only acts with `..._DECODE_CLAMP=1` |
| `VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX` | `0` | `1` builds the write indices of a decode step (blocks, heads, positions, live, odd, take) once per KV cache group and shares them across its FP8 global layers, instead of recomputing them in each layer. The first layer stores them in the group's metadata dict under `_ergo_decode_write_index`. Written bytes are unchanged. On CPU the write section is 44 graph ops per layer without it and 18 per layer with it (the first layer of a group still has 44) |
| `VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER` | `0` | `1` writes the decode K of a packed cache as one scatter of the new bytes into their lane (`k[block, head, pos // 2, :, pos % 2] = row`), replacing the gather of the stored slot, the select and the full-slot scatter. Needs `..._DECODE_ONE_PASS=1`; uint8-carrier and plain-FP8 caches only (the BF16 carrier keeps its word write). **Do not enable before the device microbench** (`tools/fp8_write_bench.py`): it writes single bytes at a stride of 2, which may lower to more and smaller DMA descriptors than the contiguous slot scatter it replaces |
| `VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE` | `0` | **Timing experiments only; the output is wrong.** `1` skips the K and V cache writes of every global layer in decode, to measure what the write costs. The server refuses to start unless `VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT=1` is also set, and then logs a warning block at start. Never use a result of such a server for accuracy, quality or a benchmark claim |
| `VLLM_NEURON_ERGO_DIAG_ALLOW_WRONG_OUTPUT` | `0` | The permission `..._DIAG_SKIP_KV_WRITE` needs; alone it changes nothing |

Microbench of the write: `contrib/models/ergo/tools/fp8_write_bench.py` compiles and times only the decode write
of 16 global layers (BF16 two `index_put_`, the current FP8 one-pass write with clamp, each switch above, all three
together, and a no-write floor) at N = 1,024 and 7,200 blocks and batch 1, 8, 32 (200 timed iterations after the
warm-up), and prints a table and JSON. `--cpu` is a dry run on CPU (eager timings, not device numbers).
`NEURON_RT_VISIBLE_CORES=0 python contrib/models/ergo/tools/fp8_write_bench.py --json out.json` runs it on one
NeuronCore; that path has not been run yet, so there are no device numbers: **to be measured**.

| Option | Meaning |
|---|---|
| `--preset default` / `served` | Shapes. `default` is block 32 for FP8 and BF16 (what the bench always ran). `served` is the per-rank served shape: one KV head per rank, block 32 for FP8 and 16 for BF16, 10,295 and 17,492 blocks per core (the block-id counts of the shared-pool FP8 build and of the split pool at MEM 0.82), batch 1, 8, 32. The preset is printed in the output header and stored in the JSON (`meta.preset`, and `block_size` in every row). `--blocks` and `--batch` override the preset's lists |
| `--parts both k v` | Default `both`. `k` times the K write alone (`name@k`: the V cache is a stand-in whose `index_put_` does nothing), `v` the V write alone (`name@v`: the K write functions are no-ops). Needs `--cache plain_fp8` |
| `--no-check` | Skips the check every variant gets by default: two steps on fresh caches with a poisoned block 0 and dead rows (slot 0) among the live ones, compared with a plain-torch CPU reference. A row records `cpu_reference` (`ok`, mismatching K and V bytes in blocks above 0) and `block0` (`unchanged`, `slot0_only` = only the null slot moved, or `VIOLATION`; `null_slot_finite`). On a device the check costs one more compile per variant |
| `--cores N` | After the single-core measurement, starts N worker processes, worker i pinned to logical core i (`NEURON_RT_VISIBLE_CORES=i`, `NEURON_LOGICAL_NC_CONFIG=2`), all running the same variant at the same shape at the same time behind a start barrier, so the chip's HBM bandwidth is shared as in the full model. A second table gives every core's median and the max over cores beside the single-core median; the JSON rows get a `concurrent` block (`per_core_median_ms`, `max_median_ms`, `max_p90_ms`, `bytes_equal_all`). Default 1: one process, as before. The parent process never opens the device; a failing worker aborts the barrier and stops the run. With `--cpu` the workers are CPU processes, so the barrier and the aggregation run in the dry run too |
| `--compare-to old.json` | Reads an earlier JSON of this bench and prints, per variant and shape, the change in the median, the change net of the no-op row and the change in the max over cores; a warning says when the two runs used a different preset, layer count, cache or device. Stored in the JSON as `compare_to` |
| `--g2-delta-ms X` | The full-model G2 step-time difference (`--g2-variant` minus `--g2-baseline`, default `fp8_current` minus `bf16`). The bench prints its own difference for the same pair (the max over cores when `--cores` ran, else the single core) and the ratio bench/G2, with a note when it is off by more than 30%: the bench then misses something (overlap, contention, a different lowering) and is looked into before L0 is trusted to drop candidates. Stored in the JSON as `g2` |

Example for the day record: `python contrib/models/ergo/tools/fp8_write_bench.py --preset served --cores 8 --compare-to
yesterday.json --g2-delta-ms 1.8 --json today.json`. None of the device path (workers on real cores, the barrier on a
chip) has been run; the CPU dry run and its tests cover the barrier, the aggregation, the JSON fields, the comparison
and the ratio note.

Lane scatter and block 0: every byte of every block above 0 equals the one-pass write (also for two rows of one slot,
which the one-pass write does not support). The one-pass write leaves block 0 unchanged for padding and non-owned rows.
The lane scatter writes zero bytes from those rows to lane 0 of slot 0 of block 0, so that lane reads zero afterwards.
Block 0 is the null block that padding and non-owned rows point at, and zero is finite; a block 0 that was zero stays
zero. Whether a device kernel ever reads block 0 unmasked has not been checked. The CPU tests check the byte equality
above and this block-0 behaviour.

NaN with `..._CLAMP_NARROW=1`: a NaN row value stays NaN, but torch's BF16 clamp on CPU flips the sign of some NaN
patterns, so the cache byte can be `0xFF` where the float32 path writes `0x7F`. Both are the e4m3fn NaN, which every
reader treats alike. The CPU test compares the two as equal and asserts that every non-NaN input has identical bytes.
What the Neuron clamp does with the sign of a NaN has not been checked on a device.

#### Split KV pool (`VLLM_NEURON_KV_SPLIT_POOL=1`)

The carriers above exist because the four KV groups (three sliding-window, one global) share one pool of block ids, so
the FP8 and BF16 layers overlay the same bytes. With `VLLM_NEURON_KV_SPLIT_POOL=1` (off by default; with it off the
code path is the one described above) the pool is split instead, and no two layers of different dtypes share bytes:

- **Global pool, G ids:** the 16 FP8 global layers, `layer_stride = G` pages, bound directly as FP8 (no carrier, no
  second allocation, no extra bytes outside vLLM's budget).
- **Sliding pool, S ids:** the 48 BF16 sliding layers (three groups of 16, which still share bytes with each other and
  have one dtype), after the global range. G + S is the stock id count N, so the bytes are the stock bytes.
- A second block pool serves the sliding groups. A request that cannot get sliding blocks is not scheduled and the
  scheduler preempts, as it does for global blocks. The attention math is unchanged; only where the blocks live changes.
- **Capacity:** the global layers get N - S ids, the whole stock id count except the sliding share. The start-up log line `KV split pool:`
  prints G, S, the global token count (G x 32 x DCP 8), the maximum concurrency at the model length, and the sizing rule.
- **Sizing S:** `VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS` (default 4600). The rule is
  `S >= max_num_seqs x 102 + concurrent_prefills x 867`: 102 ids per decoding sequence (three groups, window 512 plus
  two) and 867 ids per prefill chunk in flight (three groups, chunk 4096 plus window). With 32 sequences and one prefill
  at a time that is 4,131; the default leaves 469 spare. If the scheduler runs more prompts' prefills at once, set
  `VLLM_NEURON_KV_SPLIT_CONCURRENT_PREFILLS` to that number and raise S by 867 each, taking the ids from G.
  The log warns when S is below the rule, and the server refuses to start if one maximum-length sequence does not fit
  either pool.
- **Refused:** the offload connector, Model Runner V2, speculative decoding, the stacked GK KV layout, non-FP8 KV,
  and FP8 without `--kv-cache-dtype-skip-layers sliding_window`. The prefix cache works across both pools. `evict_blocks` and
  `take_events` act on the global pool only; both exist for connectors, which are refused.
- **Compile cache:** the sliding id count is part of the compile-cache key when the flag is on, so a new S compiles
  again; with the flag off the keys are unchanged.

What CPU tests show (`test/unit/vllm/test_split_kv_pool.py`): the config layout and bytes, admission numbers on the real
KV cache manager, exhaustion and preemption, prefix hits, the runner binding (16 FP8 plus 16 BF16 buffers, one dtype per
storage, disjoint ranges), and that a compiled graph with 16 FP8 plus 16 BF16 mutable inputs is accepted. What they do
not show: the neuronx-cc compile of the new shapes, the HBM left at the chosen memory fraction, and speed.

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
environment, runs the named groups (`ergo`, `fp8`, `sched`, `dspark`, `diag`, `offload`; `all` is the default) and prints one summary line per
group. `scripts/cpu-tests.sh --help` lists the groups and options.

```bash
scripts/cpu-tests.sh ergo fp8        # selected groups
scripts/cpu-tests.sh                 # all groups
scripts/cpu-tests.sh e2e             # the tiny end-to-end FP8 test (marker slow, minutes)
scripts/cpu-tests.sh lint            # ruff on the python files changed against origin/main
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ergo/test/unit -v   # plain pytest, same selection as the ergo group
```

The DSpark drafter's CPU tests (a plain-torch reference of vLLM's DSpark math, and speculative greedy decoding equal to plain
greedy decoding on a small model) are with the drafter, outside this folder:

```bash
VLLM_NEURON_CPU_MODE=1 pytest test/unit/model/test_dspark_drafter.py -v
```

Tests marked `slow` (the tiny end-to-end test `test_tiny_e2e_fp8.py`; its chunk 512 cases are xfail for now) and `device` (the
integration test below) are left out of the default pytest run; select them with `-m slow` or `-m device`.

`test_nki_sim_kernels.py` runs the real sliding-window and KV-parallel prefill kernels in the NKI CPU simulator against an
exact numpy reference (needs the `nki` package; skipped without it). Its served-size cases (DCP group of 8, several chunks)
take minutes and are marked `slow`; they are skipped unless `ERGO_RUN_SLOW=1` is set or `-m slow` is given. Two strict
`xfail` tests pin known kernel findings; their reasons are in the test file.

The integration test serves the real checkpoint with the configuration above on a `trn2.48xlarge` and checks answers, a passkey
and greedy determinism:

```bash
pip install -e contrib/models/ergo
ERGO_MODEL_PATH=/path/to/Ergo ERGO_TOKENIZER_PATH=/path/to/ergo-tok NEURON_SKIP_EFA_AFFINITY=1 \
    pytest contrib/models/ergo/test/integration/test_model.py -v -s --timeout=10800
```

### Golden records and the accuracy gate

[`tools/golden_record.py`](tools/golden_record.py) and [`tools/golden_gate.py`](tools/golden_gate.py) compare a candidate
server (FP8 KV, speculative decoding, a scheduler change) with the reference configuration (BF16 KV, official stack)
through the served OpenAI API only. They need no model code and no extra packages. Their stub-server tests are in
`test/unit/test_golden_gate.py` and run with the CPU tests above.

1. On the reference server, record a fixed prompt set (short, mid and long needle prompts up to the served maximum, a
   multi-turn conversation, three questions after one shared prefix). Each record holds the greedy continuation, the top-k
   logprobs and the margin (top-1 minus top-2 logprob) at every position, plus model, server settings, commit and date:

   ```bash
   python contrib/models/ergo/tools/golden_record.py --url http://localhost:8000 --model ergo \
       --out golden_bf16.jsonl --commit "$(git rev-parse HEAD)" --meta kv=bf16 --meta spec=off
   ```

2. On the candidate server, replay it:

   ```bash
   python contrib/models/ergo/tools/golden_gate.py --golden golden_bf16.jsonl --url http://localhost:8000 \
       --label fp8kv --out gate_fp8kv.json
   ```

   Teacher-forced: the candidate is sent prompt + golden continuation with `prompt_logprobs`, so its top-1 at every golden
   position is read with the golden prefix as context. A position is a flip when the candidate's top-1 differs from the
   golden token. Flips are counted by the golden margin: tier A (`--tier-a-margin`, default 1.5) must have none, tier B
   (`--tier-b-margin`, default 0.5) stays within `--tier-b-max-rate` / `--tier-b-max-flips`, tier C is reported only.
   Prompts above `--stepwise-above` tokens are checked at a few positions with `max_tokens=1` requests instead, because
   `prompt_logprobs` computes a vocabulary-wide row for every prompt token. A free-running greedy comparison reports the
   first divergence per prompt; one in tier A fails. Exit code 0 pass, 1 flips over budget, 2 error (unreachable server,
   malformed or short response, no tier-A position checked).

3. Calibrate the thresholds before trusting them. Whatever a correct BF16 engine flips is the noise floor. Gate a second
   BF16 run, and a BF16 run at another batch size (`--concurrency 4`), against the same golden file with `--report-only`,
   then `golden_gate.py --suggest-from run2.json run3.json` prints a tier-A margin 25 % above the largest flipped margin.
   Use that as `--tier-a-margin`, and set the tier-B budget from the highest tier-B flip rate seen there.

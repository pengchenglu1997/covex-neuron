## What this changes

<!-- One optimization per PR. Which models does it affect? Which flag controls it? -->

- Flag:
- Default on for models:
- Upstream: <!-- candidate / sent: vllm-project/vllm-neuron#N / COVEX-only (why) -->

## Benchmark

<!-- Required unless the PR has the `no-perf-change` label (note: `no-perf-change` does NOT exempt edits to the README Ergo benchmark block or docs/assets/ergo-*). Follow benchmarks/README.md. -->

- Instance / SDK / chips:
- Baseline SHA -> This PR SHA (same instance, same settings):
- Server & client commands:
- Workload (dataset, ISL/OSL or max-model-len, concurrency, prompts):
- Results file & sanitized exports: benchmarks/results/

<!-- Use this table for non-AgentX benchmarks (ASR, Embeddings, fixed-shape LLM/VLM): -->

| Metric | Concurrency | Baseline | This PR | Change |
|---|---|---|---|---|
| | | | | |

### Ergo AgentX (C1–C32)

> **Ergo AgentX results default to internal measurements.** Report `C1, C4, C8, C16, C24, C32` from `python3 -I benchmarks/agentx/score.py ARTIFACT_DIR --chips 16` (`base -> PR` on the same instance, changing only the feature under test). Mark any unmeasured point `not run (reason)` so targeted single-concurrency experiments (e.g. `C24`) can be reviewed as internal progress. Partial sweeps, unknown error phases, or unchecked precision items below keep the run out of `README.md` headline curves and external submissions.

| C | P90 decode tok/s/user (base -> PR) | Total tok/s/chip (base -> PR) | Output tok/s/chip (base -> PR) | P90 TTFT s (base -> PR) | P90 E2E s (base -> PR) | Window s / Profiled OK | Profiling / Warmup Err |
|---|---|---|---|---|---|---|---|
| C1 | | | | | | | |
| C4 | | | | | | | |
| C8 | | | | | | | |
| C16 | | | | | | | |
| C24 | | | | | | | |
| C32 | | | | | | | |

### Ergo Headline / SemiAnalysis Promotion Gate

<!-- Required whenever updating the README.md Ergo benchmark block or docs/assets/ergo-* (including chart/docs-only PRs). Replace each `Evidence:` placeholder with a link, repo path, or commit SHA. Leave unchecked for internal feature PRs. -->

- [ ] All 6 points (`C1, C4, C8, C16, C24, C32`) have full ~1h profiles (`>= 3500s`), `0` profiling errors (`profiling_requests_error == 0`), and distinct finalized `profile_export.jsonl` files committed per point — Evidence:
- [ ] Native BF16 `Amazon-FMR/Ergo-dspark` served at `32,768` window (effective draft window, draft KV dtype, and measured vs. named golden acceptance recorded) — Evidence:
- [ ] Native per-32-block `MXFP4` routed experts with `0` newly flushed/zeroed blocks — Evidence:
- [ ] `FP32` accumulation for local prefill expert sums and cross-chip TP/EP reductions (source or compiled NEFF evidence linked) — Evidence:
- [ ] Allowed KV cache dtypes (`BF16` sliding-window layers; `BF16` or `FP8` global layers) — Evidence:
- [ ] Reproducible public commit SHA, checkpoint revisions, exact server/client commands, accuracy result, and `unofficial` label until published by SemiAnalysis — Evidence:

## Accuracy

<!-- WER, GSM8K or logit match: baseline vs this PR -->

## Checklist

- [ ] Same settings for baseline and change on the same instance (median of 3 runs for short benchmarks, or full 1h windows for AgentX)
- [ ] At least +3% tok/s or −5% TTFT/ITL, with no reported metric at any tested concurrency worse by more than 2%
- [ ] Flag off restores stock behavior
- [ ] `COVEX_CHANGES.md` (and `benchmarks/README.md` / `README.md` if eligible for headline promotion) updated
- [ ] Every commit signed off (`git commit -s`, DCO, same as upstream)
- [ ] `upstream-candidate` label added if this should go to vllm-project/vllm-neuron

---
myst:
  html_meta:
    description: "Design of CPU KV offloading under decode-context parallelism (DCP) on Neuron: per-rank spill and fill of DCP-sharded and replicated KV groups, hit alignment, sliding-window tails, and the CPU test plan."
    keywords: "vLLM, Neuron, CPU KV offloading, DCP, decode context parallelism, hybrid KV cache, sliding window, prefix caching, Trainium"
    content_type: "conceptual-deep-dive"
    date-modified: "2026-12-12"
---

# CPU KV offloading with DCP: design

Status: implemented on branch `feat/host-kv-offload-dcp` (changes C1 to C7 and the
CPU tests T1 to T4 below), with the O1 preparation of branch `offload-o1-prep` on
top (changes C8 to C11, below). It has not run on a device: the on-device checks of
"Implementation order" step 8 are still open. It extends
[CPU KV offloading design](cpu-kv-offloading.md), which describes the connector
as it runs today without DCP. Read that document first.

Differences between this design and the code:

- The hit alignment (`hit_alignment`) is the scheduler's `alignment_tokens`, the
  span of the full-attention group (the largest group span when there is none):
  `block_size * decode_context_parallel_size` = 256 for Ergo, the stride the DCP
  prefill checks. Without DCP it is the block size, so the non-DCP path is unchanged.
- "Host budget" is confirmed by test T2: for the Ergo-like layout built by
  `get_kv_cache_config_from_groups`, `worker_kv_bytes_per_block` equals the bytes of
  the registered regions for one chunk, in BF16 and in the FP8 layout. The spec
  rounds the chunk bytes of all ranks up to its page alignment, which does not
  change a real Ergo chunk (256 KiB x 64 ranks).

Today the platform refuses CPU KV offloading when decode-context parallelism
(DCP) is on (`NeuronPlatform._validate_dcp_config`, `platform.py`). This design
lifts that refusal for one covered configuration and keeps it for every other.

## Goal and scope

Goal: a host-memory tier below HBM for a model that serves with DCP and a hybrid
KV cache. The reference case is Ergo on one trn2.48xlarge: TP 64, DCP 8, one
KV head per rank, 16 global-attention layers whose KV is sharded over the DCP
ranks, and 48 sliding-window layers (window 512) whose KV is replicated on the
DCP ranks.

The smallest version that can show a gain:

| Item | Covered by the first version |
| --- | --- |
| Copy mode | `sync` by default. `batched_copy` (sync, one job per call) and an explicit `xfer_mode: async` are accepted, behind switches that are off until a device has run them ("Batched copies and async mode under DCP") |
| Chunk | One KV block (`blocks_per_chunk` 1), as today |
| KV dtype | Any: the copy moves bytes. BF16 is the first device target |
| FP8 global plus BF16 sliding (carrier layout) | Designed here, covered by CPU tests, device run after the FP8 branch lands |
| Runner | Model Runner V1 (DCP already forces V1, `model_runner_v2_policy.py`) |
| Speculative decoding | DSpark only, where DCP itself allows DSpark ("Offloading with speculative decoding"). Every other method is refused |
| PP > 1, PCP, vLLM data parallelism, `canonical_layout`, `MultiConnector` | Refused with DCP |
| Sliding groups that are DCP-sharded | Refused (vLLM 0.32 refuses them too) |

Correctness comes before speed: a spill followed by a fill must give
byte-identical KV, and greedy output with a host hit must equal the output of a
cold run.

## Facts the design rests on

### KV layout under DCP

Each source below was read in this worktree or in the vLLM 0.32.0 sources.

- A DCP-sharded group has `block_size` 32 per rank. vLLM sees a logical block of
  `block_size * dcp` = 256 tokens (`resolve_dcp_kv_block_size`,
  `vllm/v1/core/kv_cache_utils.py`). A non-sharded group (`dcp_sharded=False`)
  keeps its block size. The runner builds the sliding-window specs of Ergo with
  `dcp_sharded=False` (`NeuronModelRunner.get_kv_cache_spec`).
- The slot mapping (`compute_slot_mapping_cpu`, `neuron_slot_mapping.py`) gives
  the DCP rank `r` the tokens `[256 i + 32 r, 256 i + 32 r + 32)` of logical
  block `i`, at offsets 0..31 of the block that the block table names. The
  interleave size equals the block size (checked in `_validate_dcp_config`).
  So a global block id is one page per rank, and each rank's page holds a
  different stripe of the same 256 tokens.
- A sliding-window group uses CP size 1 (`_group_cp`). Every rank of a DCP group
  writes the same 32 tokens into its own page of block `j`. The DCP ranks of one
  KV head hold identical sliding bytes.
- All groups share one pool of block ids. A block id belongs to one group at a
  time, so the groups overlay each other in the same buffers
  (`get_kv_cache_config_from_groups`: "groups alias from byte 0"). Ergo has four
  groups of 16 layers. Group g uses layer slot j of the 16 buffers.

| | BF16 (block 32 for every group) | FP8 global plus BF16 sliding (PR #26) |
| --- | --- | --- |
| Group token spans seen by the scheduler | 256 global, 32, 32, 32 sliding | 256 global, 16, 16, 16 sliding |
| Scheduler alignment (`lcm`) | 256 | 256 |
| Hash granularity (`tokens_per_hash`, `gcd`) | 32 | 16 |
| Page per rank (K and V) | 16,384 B | 8,192 B |
| Region (K or V slab) page | 8,192 B | 4,096 B |
| Registered regions per rank | 16 buffers x 2 = 32 | 32 |
| Host chunk per rank (one block of one group) | 256 KiB | 128 KiB |
| Window chunks per sliding group | 16 | 32 |

A host chunk is one block of one group in all 32 regions: every group has a
layer in every buffer, so the 32 regions are shared and no host page is wasted.

### What the upstream scheduler already does with DCP

vLLM 0.32's offloading scheduler and config are DCP-aware where it matters:

- `build_offloading_config` sets `tokens_per_block` of each group with
  `resolve_dcp_kv_block_size` and rejects a hash granularity that does not
  divide it (`v1/offloading/config.py`).
- The lookup works on chunk keys per group. The full-attention group is a prefix
  lookup, each sliding group a lookup of the last window of consecutive chunks,
  repeated until the groups agree (`_lookup_complete_chunks`,
  `v1/offloading/scheduler.py`).
- The store path keeps only reachable sliding blocks
  (`_reachable_store_block_mask`). The default
  `prefix_cache_retention_interval` is 0, so a sliding tail is kept at the last
  aligned boundary of the prompt, at a shared-prefix boundary, and at the end of
  a finished request.
- The partial-tail feature is off for DCP. It is also off for this design.

### What already works unchanged

- `NeuronOffloadingConnectorWorker.register_kv_caches` registers int8
  `(num_blocks, slab_page)` views per layer and merges the layers that alias the
  same bytes. It never looks at the token layout, so a DCP page is a page.
- `NeuronCPUOffloadingWorker` copies the block ids that the scheduler gives it,
  per group, for the regions of the group (`_transfer`). Each rank copies its own
  page to its own host tensor. No rank reads another rank's pages. No transfer
  crosses ranks, so no collective is added.
- The scheduler gives the same job to all 64 ranks. A job is complete only after
  every rank has reported it (`pending_count = num_workers`), so a chunk becomes
  a hit only when all ranks hold their part of it.
- Host memory checks, rank agreement, failure handling (a failed load of a
  multi-group request is a failed receive, computed from its start), the drain
  and the debug checks (`verify`, `verify_host_hash`) are rank-local or
  rank-symmetric. They need no change.

## Spill and fill per rank

### A global (DCP-sharded) block

Take the logical block `i` of a request: 256 tokens, device block id `g_i`, and
the chunk key `K0(i)` (group 0, hash at token `256 (i + 1)`). The manager gives
the key a host chunk `h_i`, the same number on all ranks.

- Store: rank `r` copies its page `g_i` of each of its 32 regions to page `h_i`
  of the matching host region. The page holds the tokens
  `[256 i + 32 r, +32)`. Nothing of the other 7 stripes moves through rank `r`.
- Fill: the reverse copy into the page `g'_i` that the new request got. The
  stripe layout does not depend on the block id, so the page is valid wherever
  the allocator put it.
- Bytes per rank for 125,000 tokens (489 chunks): 489 x 256 KiB = 122 MiB in
  BF16, 61 MiB in FP8 layout. Copy calls: up to 489 x 32 = 15.6 thousand in the
  worst case, fewer when device blocks are consecutive (`_plan`).

Only complete 256-token blocks have a key, so a prompt tail shorter than 256
tokens is never stored or loaded.

### A sliding-window block

The sliding group s (1 to 3), block `j`, 32 tokens (16 with the FP8 layout),
device id `s_j`, key `Ks(j)` (hash at token `32 (j + 1)`), host chunk `h`.

- Store: every rank of the DCP group copies its page `s_j` to its own page `h`.
  The 8 copies hold the same bytes. This 8x duplication in host memory is the
  price of keeping the connector rank-local. A "write once, share" scheme needs
  a shared host region across ranks and is not part of this design.
- Fill: the reverse copy on every rank.

### Mixed jobs

A store or load job lists block ids per group (`group_sizes`). It may mix
global and sliding blocks. `_transfer` loops over the groups and copies each
group's block ids for the group's own regions, so mixed jobs need no change.

## Hit-length alignment to 256

The DCP prefill raises `ValueError` unless `cached_seq_len` is a multiple of
`dcp * block_size` = 256 (`neuron_model_runner.py`, `_build_attention_metadata`).
The HBM prefix cache already gives a local hit that is a multiple of the
scheduler block size, which is the `lcm` of the group block sizes (256). The
host hit must keep that.

Two things break it today:

1. The Neuron hit cap rounds to `cache_config.block_size` (32), not to 256
   (`NeuronOffloadingConnector.get_num_new_matched_tokens`). With DCP the cap
   can cut a hit to a number that is not a multiple of 256.
2. Upstream bounds a hit by `num_tokens - 1` when a sliding group exists, and a
   sliding lookup can end on any stored 32-token boundary, for example at the end
   of a request's final tail.

Rounding the result down afterwards is wrong. After the cut, a sliding group
would need a window that ends at the new boundary, and nothing guarantees that
the host holds it. A load of an absent chunk is an error, not a miss.

Design: the hit is found again with a bound, never trimmed.

```text
A      = lcm of tokens_per_chunk of the offloaded groups   (256; = dcp * block_size)
bound  = (request.num_tokens - 1) // A * A                 (last aligned boundary the request may reuse)
repeat at most N times:
    if bound - num_computed < A: return 0
    hit = scheduler.get_num_new_matched_tokens(request, num_computed,
              max_num_new_tokens = bound - num_computed + (1 if a sliding group exists else 0))
    if hit is None: return None                            (deferred lookup; keep the state of the caller)
    end = num_computed + hit
    if hit == 0:      return 0
    if end % A == 0:  return hit
    bound = end // A * A
return 0
```

- The `+ 1` accounts for upstream's "last prompt token is recomputed" step that
  subtracts one token when a sliding group exists.
- `num_computed` is the block-aligned local hit that vLLM passes in, a multiple of
  256.
- Every lookup is read-only (`CPUOffloadingManager.lookup` does not touch the
  policy), so repeating it is safe. A call is `O(keys)`. The loop usually runs
  once or twice. `N` is 8; past it the request computes its tokens.
- The result of the loop is aligned and consistent: each group's lookup ran with
  the same bound, so every sliding window it returns ends at or below `bound`,
  and the host holds all of its chunks.
- A hit shorter than one aligned block is 0, as before.
- The same helper replaces the old 32-token cap. With `dcp = 1` the alignment
  is the old `block_size` (32), so the non-DCP path is unchanged.

## Sliding-window groups on a hit

Only the last window of each sliding group matters at a hit boundary `B`.
vLLM's allocator gives the request real blocks only for the window that ends at
`B`; the blocks below it are null blocks, as after an HBM hit. The connector
loads exactly those blocks: the last `load_window_size_in_chunks` chunks of each
sliding group (16 per group for BF16, 32 for FP8; 48 or 96 chunks over the three
groups; 12 MiB per rank in both layouts).

Refill, not recompute. A recompute of the last 512 tokens needs the sliding KV of
the 512 tokens before them, and that needs the 512 before those. There is no
starting point except the start of the prompt. So the host must hold the
window, and the store policy decides where.

Store policy (upstream, with the DCP fix of the next section):

- Dense storage of every sliding block costs 24 KiB per token per rank (48 layers x 2
  x 128 x 2 B), 24 times the global KV (1 KiB). It is not used.
- With the default `prefix_cache_retention_interval` 0, the host keeps one tail
  per boundary that a later request can reuse: `aligned(num_prompt - 1)`, a
  shared-prefix boundary, and the final tail when the request finishes. Each tail
  is the window of 16 (or 32) chunks per sliding group that ends at an aligned
  boundary.
- A conversation turn reuses its previous turn's prompt and answer. Set
  `offload_prompt_only` to `false`, so the generated tokens and the final tail
  are stored too.

Host cost of one tail: 48 chunks x 256 KiB = 12 MiB per rank, 768 MiB over the 64
ranks. A 125K-token prompt is 122 MiB per rank of global KV, so a tail adds about
10 % per stored boundary.

If a tail is not on the host (freed before its store, or evicted), the lookup
finds an earlier window or none. The hit is then shorter or zero. It is never
wrong, because the loop above returns only boundaries where every group's chunks
are present.

## Interaction with the HBM prefix cache and the hybrid allocator

- Order of lookups. vLLM first asks the HBM prefix cache
  (`HybridKVCacheCoordinator`), which returns a hit that is a multiple of 256.
  The connector then looks for the tokens after it (`num_computed_tokens` is that
  local hit). The host lookup starts at chunk `num_computed // tokens_per_chunk`
  of each group. An HBM hit and a host hit therefore compose.
- Allocation. A host hit is an external hit: `allocate_slots` gets
  `num_external_computed_tokens`, allocates blocks for the global group from the
  start of the hit and for the sliding groups only from the window. The
  connector's `update_state_after_alloc` loads into the new blocks that carry no
  hash. It asserts that each sliding group has at most
  `window_chunks + 1` such blocks.
- After a load. vLLM caches the loaded blocks in the HBM prefix cache with the
  sliding reachable-block mask of the HBM manager. That manager already
  scales by `dcp` only for DCP-sharded specs, so it is correct for Ergo.
- Free blocks. Blocks whose store is pending are fenced
  (`_block_id_to_pending_jobs`, `jobs_to_flush`). A sliding block that the
  allocator reuses before its store ran is flushed first. In `sync` mode the flush
  runs the store at once. This is upstream logic, rank-independent.
- Preemption and abort. Upstream handles both with the same fence. A rank does
  not need extra state.

### The DCP bug in the store mask

`OffloadingConnectorScheduler._reachable_store_block_mask` passes
`SchedulerOffloadConfig.dcp_world_size` (8) to every group's
`reachable_block_mask`. For a sliding group that mask computes
`block_size = spec.block_size * dcp_world_size`. That is right for a DCP-sharded
sliding spec and wrong for Ergo's `dcp_sharded=False` spec, whose block is 32
tokens: the mask then works with 256-token blocks, counts 2 contiguous blocks
instead of 16, and puts the boundary tail at block `aligned / 256` instead of
`aligned / 32`. The wrong blocks are stored, so a later sliding lookup finds no
window at an aligned boundary and every host hit is lost. The HBM manager gets
this right (`SingleTypeKVCacheManager.__init__`:
`dcp_world_size if kv_cache_spec.dcp_sharded else 1`).

Fix: in `NeuronOffloadingConnector.__init__` (scheduler role), replace the
config's DCP size by 1 when no offloaded group is a DCP-sharded sliding or
recurrent group (`config._replace(dcp_world_size=1)`). The only users of that
field are the masks of non-full-attention groups. Registration refuses a
DCP-sharded sliding group, so the replacement is always right. The partial-tail
switch is computed from `vllm_config` before and is unaffected.

## Host budget

`NeuronCPUOffloadingSpec` sizes `num_chunks` from
`worker_kv_bytes_per_block = kv_cache_tensors[0].size // num_blocks`
(`build_offloading_config`). In vLLM 0.32 that tensor spans the 16 layer slots of
one group, so the value is the bytes of one block id over all 16 buffers: 256 KiB
(BF16) or 128 KiB (FP8 layout). That equals the bytes the worker registers per
chunk (32 regions x slab page), so `_check_budget` should report no mismatch.
This is an assumption until a test builds the real `KVCacheConfig` for Ergo and
compares the two figures (test T2). If they differ, the spec computes the chunk
bytes from the registered layout.

Per-rank host bytes are `num_chunks x chunk`. Over 64 ranks, 600 GiB of
`cpu_bytes_to_use` is 9.4 GiB per rank, about 38 thousand BF16 chunks. A prompt of
125K tokens takes 489 global chunks, so the tier holds about 78 such prompts
before tails.

`_warn_if_not_larger_than_hbm` prints tokens per chunk from group 0. With
hybrid groups that number is a sliding group's block size for one of the groups
and misleads. It reports chunks of the full-attention group (256 tokens under
DCP) instead.

## FP8 carrier layout compatibility

PR #26 (`exp/fp8-global-kv-032`) binds global FP8 layers at block 32 and sliding
BF16 layers at block 16. All pages are 8,192 B. The runner binds a 1-byte FP8
layer as a BF16 carrier of the same bytes: shape `(2, nb, heads, block // 2,
head)`, which for Ergo is the very slice that the sliding BF16 layers of the
same buffer use (`initialize_kv_cache`, `_shared_kv_slices`).

Checked against `register_kv_caches`, by reading the code of that branch:

| Check in `register_kv_caches` | FP8 global layer (carrier) | BF16 sliding layer (block 16) |
| --- | --- | --- |
| `page == unpadded_page_size_bytes` | 2 x 32 x 128 x 1 = 8,192 | 2 x 16 x 128 x 2 = 8,192 |
| `cache.shape[0] == 2`, `shape[1] == num_blocks` | yes | yes |
| slab contiguous | yes | yes |
| `stride(0) x element_size == page / 2` | 1 x 16 x 128 x 2 B = 4,096 | the same tensor |
| Region key `(data_ptr, stride)` | the same as the sliding layers of its buffer | one region shared |

So the registration passes, and the 32 regions are int8 views of the raw buffer.
A byte copy preserves the packed-FP8 K swizzle (it is within a block), NaN and
infinity bit patterns, and the BF16 bytes. The KV scales are static per layer, not
per block, so they are not part of a page. The host tier does not outlive the
process, so a dtype change between runs cannot reuse stale bytes.

What the FP8 branch changes for this design:

- Hash granularity 16 and sliding window chunks 32 (table above). The hit
  alignment loop and the mask use the group's own `tokens_per_chunk`, so they need
  no FP8-specific code.
- Test T2 and T1 include the carrier shapes, so the registration claim above is
  checked on CPU as soon as the branch is merged. Until then the tests build the
  carrier tensors themselves.

## What changes

| # | File | Function or place | Change |
| --- | --- | --- | --- |
| C1 | `vllm_neuron/vllm/platform.py` | `_validate_dcp_config` | Accept `NeuronOffloadingConnector` next to `NeuronNixlConnector` when the covered conditions hold (below). The message for every other connector says what is accepted |
| C2 | `vllm_neuron/vllm/platform.py` | `_resolve_neuron_offload_xfer_mode`, `resolve_xfer_mode` | With DCP, `auto` resolves to `sync` and says so; an explicit `async` is kept, and refused without async scheduling or with speculative decoding. `batched_copy` is refused where the transfer ops or the lock limit are missing |
| C3 | `neuron_offloading_connector.py` | `NeuronOffloadingConnector.__init__` (scheduler role) | `config._replace(dcp_world_size=1)` when no offloaded group is DCP-sharded and non-full-attention |
| C4 | `neuron_offloading_connector.py` | `NeuronOffloadingConnector.get_num_new_matched_tokens` | The aligned re-lookup loop replaces the 32-token cap |
| C5 | `neuron_offloading_connector.py` | `NeuronOffloadingConnectorWorker.register_kv_caches` | Under DCP, check each offloaded group: `tokens_per_block == block_size x dcp` for a sharded group, `== block_size` otherwise; refuse a DCP-sharded sliding group; log the DCP size and the chunk bytes |
| C6 | `neuron_offloading_connector.py` | `NeuronCPUOffloadingSpec.__init__`, `_warn_if_not_larger_than_hbm` | Confirm the chunk bytes against the registered layout (T2); report tokens per chunk of the full-attention group |
| C7 | docs | `cpu-kv-offloading.md`, `how-to-cpu-kv-offloading.md`, `features-guide.md` | Replace "DCP is not supported" (limitations, prerequisites, the DCP troubleshooting entry), update the source files table, state the covered DCP configuration |

Covered conditions of C1 (all checked at config time, with one message each):

- DCP is on and `kv_connector` is exactly `NeuronOffloadingConnector`. A
  `MultiConnector` with an offloading child is refused.
- `xfer_mode` is `sync` or `auto` (C2).
- `blocks_per_chunk` is 1 (no `block_size` key either), no `canonical_layout`.
- No speculative decoding, or DSpark (C9); the other methods are refused.
  `pipeline_parallel_size` and `prefill_context_parallel_size` are 1,
  `data_parallel_size` is 1.
- Hybrid KV cache on. A single-group model is allowed.

O1 preparation changes (branch `offload-o1-prep`):

| # | File | Function or place | Change |
| --- | --- | --- | --- |
| C8 | `scheduler.py`, `neuron_offloading_connector.py` | `_order_waiting`, `_host_hit_tokens`; `NeuronOffloadingConnector.peek_host_hit` | The waiting order counts the host-tier hit as cached ("Waiting order with a host tier") |
| C9 | `platform.py` | `_validate_dcp_offloading_config` | Speculative decoding with the offloading connector under DCP: DSpark only; the message names the method ("Offloading with speculative decoding") |
| C10 | `test_tiny_e2e_offload.py`, `ergo_tiny_ckpt.py`, `test_tiny_e2e_fp8.py` | tiny model | Hidden size 2048 and MoE intermediate size 1024, MoE kernel path by default, so the end-to-end test runs in this tree |
| C11 | `neuron_offloading_connector.py` | `NeuronOffloadingConnectorWorker._log_step_copies`, `_XferStats`, `_StepTotals` | One info line per step with copies: calls, bytes, ms, stall ("Copy log") |

Everything else of the connector stays: the worker, the host memory checks, the
failure handling and the drain. The changes touch the scheduler-side decisions
(C3, C4), registration checks (C5), and the fence (C1, C2).

Code reuse. The lookup helper uses upstream's public scheduler call only. No
upstream block is copied. A test harness may adapt
`tests/v1/kv_connector/unit/offloading_connector/utils.py` of vLLM 0.32.0
(Apache-2.0); the file that does names the path in a comment. vllm-ascend's
`swap_blocks_batch` path is the template for a later batched copy op and is not
used in the first version.

## Waiting order with a host tier

`waiting_order` `uncached_first` and `aged_cost` put the waiting requests that have
not started in order by their uncached prompt tokens. The count used to be the
prompt minus the HBM prefix hit (`find_longest_cache_hit`). With a host tier a
request whose prefix is only on the host looked as expensive as a cold one, so a
request that a load would serve in a few copy calls waited behind cold prompts of
the same size. `scheduler.py` now takes the host hit past the HBM hit from the
connector (`peek_host_hit`, C8): the uncached count is the prompt minus the HBM hit
minus the host hit. The order, not the admission, changes: the base scheduler still
asks the connector for the real hit when it admits a request, so the tokens a
request loads or computes, and the output, do not change. The admission limits of
`can_schedule` do not use hit counts and need no change. `prefix_refresh_s` keeps
HBM blocks only on purpose: a host hit is loaded into new blocks, so no free block
of the HBM cache protects it.

`peek_host_hit(request, num_computed_tokens)` runs the same aligned lookup as
`get_num_new_matched_tokens` (the loop moved into `_aligned_lookup`, which both
use) but calls upstream's `_lookup_complete_chunks`, which reads the host index
only. It does not clear the request's block ids, count a lookup event or a latency
sample, take the failed-load flag, or note a deferred lookup, and it restores
`num_locally_computed_tokens`. A pending lookup, a request with transfers of its
own, a request that skips the prefix cache and an unknown request give 0, so the
order falls back to the HBM-only count. The scheduler caches the count for 5 s per
request, as before, and a failing peek switches `waiting_order` off for the run
like any other optional feature (`_run_optional`). The partial-tail hit is not
counted (a lower bound; the feature is off under DCP).

Not done: the ordering does not weigh the copy cost of a host hit against computing
the tokens. A host hit counts as free. At the 1 ms per page the replay assumed, a
125K-token hit costs about 0.5 s against tens of seconds of prefill, so this is the
right side of the error, but the device probe (checklist step 3) decides.

## Offloading with speculative decoding

Question: does the host tier stay correct when DSpark verifies drafts under DCP? Two
places answered it differently. `_validate_dcp_config` refused every speculative
method under DCP (`platform.py`, "DCP ownership is computed from one active
position per request"). The DSpark branch replaced that gate with
`_dcp_spec_allowed`, which lets DSpark run with DCP on a target whose model class
sets `supports_dcp_row_verify` (Ergo verifies a block as one-token rows, each with
its own position and owner rank). Merged, DSpark with the host tier would have
passed without any check of the offloading side. This section is that check.

What the connector touches: the paged KV of the target's four groups, by block id,
in the registered regions. What DSpark keeps outside it, and what it writes into it:

| DSpark state | Where | Offloading consequence |
| --- | --- | --- |
| Draft KV | A per-slot ring on the device, `[slots + 1, window + block, kv heads, head dim]` per draft layer, allocated by the drafter (`dspark_model.allocate_ring`), not in vLLM's paged cache; `DSparkProposer.validate_same_kv_cache_group` says the drafter keeps no layers there | The connector never registers it, so it is never copied. No draft KV group exists to offload |
| Ring slot clear | `DSparkProposer._slot_for` clears the slot (`free_slot`) when a request gets its slot at its first proposal; slots return at finish and at preemption (`release_for_step`) | Independent of a load: a request is proposed for only after its prefill, and a host load happens before the request's first scheduled prefill step. The slot clear touches the ring only |
| Verify rows | K + 1 one-token rows write target KV at positions `n - 1 .. n - 1 + K`, `n` = confirmed tokens; the scheduler rolls `num_computed_tokens` back by the rejected count in `update_from_output` | A store takes a chunk only if it has a key, and a key exists only for confirmed tokens (a block hash). So a stored chunk ends at or below `n`, and position `n - 1` is the row 0 of the same step (the confirmed token, correct whatever the drafts do). The store itself runs at the start of the next step, after the rollback. Upstream also clamps a finished request to `num_tokens - 1` ("under spec decode it holds a rejected draft's KV") |
| Draft rows beyond `n` | Target KV above the confirmed length, rewritten by the next step | In no hashed block, so never stored |

So the stored KV is the KV of confirmed tokens, as without drafts. The load side
sees nothing different: the hit is a multiple of 256 and the request computes its
tail, then drafts from the first decode step.

What is not safe for free:

1. The draft context after a hit. The drafter builds its context rows from the
   target's auxiliary hidden states of the tokens the target computes in a step. A
   host hit (like an HBM prefix hit today) computes none for the cached prefix, so
   the ring holds only the rows of the new tail and the drafter sees a much shorter
   context than a cold run. Output stays correct, because the target verifies every
   draft, but acceptance length drops after a hit. `_slot_for` already says so for
   the HBM hit ("a prefix-cache hit leaves the new request's first positions
   unwritten"). The host tier raises the share of tokens served from cache, so it
   raises the share of requests that start with an empty ring. The size of the
   effect is not measured; the device checklist (step 9) measures acceptance length
   with and without a hit. A cap on the hit at `prompt - window` would trade the
   hit for the context; it is not built.
2. Chunk alignment. DSpark takes drafting slots out of the scheduler's chunk
   budget (2048 - 6), so a chunk after a 256-aligned start could end off the
   stride. Branch `dspark-prefix-align` (97a3a33) fixes this for prompt chunks and
   the second turn of a prefix hit; the host hit ends on the same stride (256), so
   the same fix applies and is required for the combination. It is not in the
   offloading branch; the integration branch must carry it.
3. Async scheduling. DSpark with DCP runs synchronous (`_dcp_spec_sync_scheduling`).
   The copy modes are independent of this: DCP allows `sync` copies only, and the
   drain handles either scheduling mode.
4. Preemption and abort while a copy runs, an evict while a load is pending: not
   tested without drafts either ("Not tested").

Decision (C9): support it, by structure and by the tests below, and refuse every
other method. `_validate_dcp_offloading_config` refuses a speculative method other
than `dspark` with a message that names the method and the three ways out (DSpark,
no offloading connector, no speculative decoding). Whether DCP allows DSpark on the
target stays the single decision of the DCP gate (`_dcp_spec_allowed`), and a DSpark
server with the host tier in the sync copy mode passes the offloading check. The
explicit async mode is refused with any speculative method. The CPU tests below
cover the combination; a device has not run it. EAGLE3, DFlash and MTP keep draft layers
in the paged cache or verify without the row layout; none was checked with the host
tier, so they are refused.

CPU tests (`test_offloading_dcp_spec.py`, `test_offloading_dcp_platform.py`):
`SpecRig` gives each decoding request K = 7 drafts per step and a fixed acceptance
cycle (0, 3, 7, 1, 5), so the scheduler rolls `num_computed_tokens` back. Checked:
a speculative run stores exactly the chunks that a plain run of the same tokens
stores; no stored chunk ends above the confirmed length when its job is built, or
above `num_computed_tokens` after that step's rollback; the final tail of a finished
request stays below `num_tokens - 1`; a replay after an HBM eviction hits up to the
aligned boundary and then runs to the end with drafts. These tests use vLLM's
scheduler and the real host manager; they do not run the DSpark drafter, the verify
kernels or a device copy.

## Batched copies and async mode under DCP

Branch `offload-async` (2026-12-14). Both features sit behind switches that default
to the path above, and neither has run on a device.

### Batched copies (`"batched_copy": true`, sync mode)

The default sync path issues one `Tensor.copy_` per run of device-contiguous blocks
and region, so a hit on fragmented device blocks costs about one call per block and
region. The batched path submits one job per `start_kv_transfers` call through
`torch.ops.neuron.async_tensor_transfer_offload` or `_prefetch` (all groups and
regions, with block-id lists on both sides) and polls `async_tensor_transfer_finish`
on the step thread. It is the one primitive that takes block-id lists without
tracing a graph; a device-side gather would add graphs, which costs HBM, and `copy_`
on views of device buffers is a known hazard. The host-side effect is the same as
the default path (byte-identical pages, tested in BF16 and the FP8 carrier layout
with contiguous, scattered and staged plans).

What it changes: calls per job fall from `blocks x regions` to 1. What it does not
change: the library still issues one DMA per pair of blocks that are not
consecutive on both sides, so `dmas` stays near `blocks x regions` when the device
blocks are scattered. Whether one call of many DMAs is cheaper than many calls is
the question of device checklist step 3.

It page-locks the host tier (the library reads host memory by DMA), so it needs the
same lock limit as async mode, and it is refused at start-up without the ops or
without the limit. Options: `batched_copy` (default false),
`batched_copy_timeout_s` (default 30; a job that does not finish raises and stops
the worker), `async_staging_bytes` (arena, default 128 MiB here). A job whose DMAs
fail is copied by the default path afterwards (all DMAs have ended first); a job
whose end cannot be observed stops the worker, since the state of its blocks is
unknown. Both directions first wait for the model's pending KV writers.

### Async mode under DCP (`"xfer_mode": "async"`)

The async mode of the connector (transfer thread, readback gate, staging arena,
flush) is unchanged. Under DCP:

- `auto` still resolves to `sync`: the async mode is an explicit opt-in until a
  device has run it. An explicit `async` is accepted when async scheduling is on and
  there is no speculative decoding (and the executor and lock limit conditions of the
  non-DCP case hold).
- Each rank copies its own pages by block id behind the readback gate of its own
  graphs. Ranks do not talk to each other. For the scheduler, a transfer is complete
  when every rank has reported it: upstream's `completed_jobs` counts per worker and
  the scheduler retires a job at `world_size`, and `KVOutputAggregator` counts
  `finished_recving` per request across ranks. A request waits for its load until
  every rank has the bytes, and a stored key is not a hit until every rank has
  stored.
- Order: a load finishes before the request's prefill reads its blocks (the request
  stays in WAITING_FOR_REMOTE_KVS until all ranks report it); a store reads its
  blocks before the allocator reuses them (the scheduler's flush list makes the
  worker wait for the jobs that hold them, then the next step may overwrite); an abort
  while a load is in flight keeps the blocks until the load ends (upstream
  `delay_free_blocks`); a failed or unobservable transfer on one rank is reported as
  a failed receive for the request, its blocks are quarantined if the end was not
  observed, and the request recomputes (policy `recompute`).

### CPU tests of this branch

All run against a stand-in for the four transfer ops (`cpu_transfer_ops.py`), which
exists only in `VLLM_NEURON_CPU_MODE` and only where the real ops are missing. It
copies in the order a DMA queue would, lets a test hold, slow, fail or hide the end
of one rank's transfers, and counts the DMAs by the library's merge rule as read
from its documentation strings. It shows the connector's logic; it does not show the
library.

- `test_offloading_batched_copy.py`: byte identity against the default path, call
  counts, fallback, fatal cases, fence.
- `test_offloading_async_worker.py`: the async worker on 8 DCP ranks: byte identity,
  one submit per job, readback gate (output index and graph count), flush, deadlines,
  failures, `verify`.
- `test_offloading_async_cluster.py`: upstream's real scheduler over real workers on
  every rank of a tiny DCP geometry, with an oracle that derives every KV byte from
  (token, position, layer, K or V) and checks the blocks a step reads. Scenarios:
  load before read with slow DMAs; load done on one rank only; store done on one
  rank only; reuse of a block whose store is in flight (flush); abort during a load;
  preemption; failed load or store on one rank; a load whose end cannot be
  observed. Each ordering guard has a control that removes the guard (a lying
  completion report, one rank counted for all, a `wait` that does nothing, an abort
  that frees at once) and must make the oracle fail.
- The tiny end-to-end test runs the real engine in sync, batched and async modes.

## Copy log

The device bandwidth probe (checklist step 3) reads its numbers from the worker log
(C11). `NeuronCPUOffloadingWorker` counts what its copies moved (`_XferStats`: jobs,
device blocks, device copy calls, bytes, seconds, per direction), and the connector
worker writes one info line when a step has copied something, at the end of
`start_kv_transfers`:

```text
kv-offload step=<n> rows=<scheduled requests> decode_rows=<of them past their prompt>
  load: jobs=.. blocks=.. calls=.. dmas=.. MiB=.. ms=.. MiB_s=.. ms_block=..
  store: jobs=.. blocks=.. calls=.. dmas=.. MiB=.. ms=.. MiB_s=.. ms_block=..
  drain_ms=.. hook_ms=.. decode_stall_ms=..
```

- `calls` are device copy calls (one per run of device-contiguous blocks, per
  region, in the default sync mode; one per job when `batched_copy` or async mode
  submits the job through the transfer ops). `dmas` is the number of DMA
  operations the transfer library reports for the job (the library merges pairs that
  are consecutive on both sides); in the default mode, which has no such count, it
  equals `calls`; `blocks` are block ids copied (all regions of a block count once);
  `ms_block` is the copy time per block, the "per page" cost of the replay.
- `ms` is the time of the copies themselves. `MiB_s` is per rank, not summed.
- `hook_ms` is how long the step's connector hooks held the engine thread
  (`handle_preemptions` and `start_kv_transfers`: the drain of the in-flight output,
  the deferred stores of the previous step, this step's loads and any flush wait).
  `drain_ms` is the part spent reading the in-flight output back.
  `decode_stall_ms` is `hook_ms` when the step also carries decode rows, else 0: in
  sync mode those rows' tokens come out that much later. `rows` and `decode_rows`
  are stamped on the connector metadata by the scheduler side
  (`NeuronOffloadingConnector.build_connector_meta`, before the scheduler advances
  `num_computed_tokens`); a metadata without them prints `?`.
- Once a minute, while copies happen, a `kv-offload totals` line gives the same
  fields summed over the run.
- Async-mode copies run on the transfer thread; they are counted in the step that
  reaped them, with `calls` 1 per job and the DMA op count as `dmas`, and their `ms`
  is not a stall.
- Cost: two `perf_counter` reads per hook and one lock per job; no line on a step
  without copies.

## Risks and open points

1. Device behaviour of a load into a DCP prefill. The cached length is a
   multiple of 256 by construction (loop above) but only a device run shows
   that the loaded stripes equal the computed ones. `verify: true` compares every
   copied block byte for byte on the device, and greedy output must equal the
   cold run.
2. Sliding tail not stored. The store of a tail is deferred to the next step. The
   fence flushes a tail whose blocks the allocator reuses in the same step.
   Whether the flush is reached for every tail of a chunked prefill needs a log
   check on the device: count tails stored per finished request.
3. Sizing. See "Host budget"; the check is test T2.
4. Sync-mode stall. Every step that copies drains the in-flight output. A 125K
   hit is up to 17 thousand copy calls per rank on the step thread. The first
   version measures it. `batched_copy` and `async` under DCP exist behind switches
   ("Batched copies and async mode under DCP"); which one wins is a device result.
5. 8x host duplication of sliding tails. Accepted in the first version.
6. The upstream test suite for the offloading scheduler has no case with a
   non-sharded sliding group under DCP, so C3 and C4 carry the only coverage of
   that combination.

## CPU test plan

All tests run with `VLLM_NEURON_CPU_MODE=1` and fake small tensors. Test files
go under `test/unit/vllm/`. No test needs a device. Fake geometry keeps the
Ergo ratios (4 groups, 4 layer slots per group, DCP 8, block 4 tokens,
head size 8) so the page arithmetic matches.

T1. Worker byte identity (`test_offloading_dcp_worker.py`)

- Eight workers, one per DCP rank, each with its own fake device regions filled
  with a pattern that depends on rank, group, block id and region.
- For each group: store a block list (consecutive and scrambled, so both the
  plain and the staged `_plan` paths run), clear the device pages, load into
  other block ids, and compare. The loaded pages must equal the stored pages
  byte for byte. Pages of other groups and other blocks stay unchanged.
- Rank isolation: the host tensors of two ranks differ for a global block and are
  equal for a sliding block; no rank's host page changes when another rank
  stores.
- FP8 carrier: raw int8 storage with NaN and infinity bit patterns, viewed as the
  BF16 carrier through the real registration; bytes survive store and load.
- `verify` and `verify_host_hash` on: counters show no difference; a flipped
  host byte is counted.

T2. Registration and sizing (`test_offloading_dcp_registration.py`)

- Build the Ergo-like `KVCacheConfig` with `get_kv_cache_config_from_groups` for
  BF16 (32 for all groups) and for the FP8 layout (global block 32 as carrier,
  sliding block 16). Check the region count (32), `group_data_refs` per group,
  region page, aliasing of the global and sliding layers of one buffer, and that
  `config.worker_kv_bytes_per_block` equals the registered bytes per chunk.
- `num_chunks` equals `cpu_bytes_to_use` less staging, divided by the chunk bytes
  times the world size; `_check_budget` raises nothing.
- Refusals: a DCP-sharded sliding group, a padded page, a slab with a wrong
  stride, a non-attention layer.

T3. Scheduler (`test_offloading_dcp_scheduler.py`)

- Mask regression: with the Ergo config and DCP 8, a prompt of 2,304 tokens
  stores the sliding tail that ends at token 2,048 (blocks 48 to 63 of each
  sliding group), not blocks near index 8. The same test with `dcp_world_size`
  left at 8 fails; it documents the bug.
- Tail count: for prompts up to 4,096 tokens the host holds the global chunks
  and at most the three tails of "Sliding-window groups on a hit".
- Hit alignment. For prompt lengths from 256 to 4,096 in steps that include
  multiples of 256, off-by-one lengths and lengths below 256: the replayed prompt
  returns a hit with `(num_computed + hit) % 256 == 0`, the hit is at most
  `num_tokens - 1`, and `prepare_load` finds every key of the hit (global chunks
  and each sliding group's window).
- Forced unaligned result: the upstream lookup is patched to return 1,000 tokens;
  the loop returns an aligned hit or 0, and never a trimmed one.
- HBM hit plus host hit: `num_computed` 512, hit the next 1,024 tokens.
- Deferred lookup (`None`) is passed through; a failed load is not retried (the
  existing behaviour).
- FP8 geometry: groups 256 / 16 / 16 / 16, window chunks 32.
- Group order does not change the result.

T4. Platform (`test_offloading_dcp_platform.py`)

- `_validate_dcp_config`: accepts `NeuronOffloadingConnector` with the covered
  conditions, and `NeuronNixlConnector` as before. Each refusal of C1 raises with
  its own message: `MultiConnector`, async without async scheduling, async with
  speculative decoding, `blocks_per_chunk` 2, `canonical_layout`, PP 2, DP 2, a
  connector that is neither.
- `resolve_xfer_mode` with DCP: `auto` gives `sync` and the reason names DCP;
  an explicit `async` is kept (`resolve_xfer_mode` returns `async`, `requested`).
- `batched_copy` is refused where the ops are missing or the lock limit is below the
  tier, and ignored where it means nothing (off, or async mode).
- DCP 1 is unchanged: the existing offloading tests still pass.

Not coverable on the CPU: DMA ordering, the drain, the copy rates and byte
equality on the device. The first device run uses `verify: true` and
`verify_host_hash: true`, a short prompt, a 200K prompt, and a greedy
comparison of the cold run and the host-hit run.

## Implementation order

1. Test scaffolding: fake Ergo `KVCacheConfig` builders (BF16 and FP8 carrier),
   fake workers per rank, scheduler harness with the real `CPUOffloadingManager`.
2. T1 and T2 against the unchanged worker and registration. They must pass
   without code changes; a failure is a finding to fix before step 3.
3. C3 with the T3 mask regression.
4. C4 with the T3 alignment cases.
5. C5 and C6.
6. C1 and C2 with T4.
7. C7: the documents and indexes.
8. Device bring-up outside this branch: `verify` on, the re-send experiment of
   the feasibility note, greedy equality, stall of running decodes.
9. Follow-ups after the first A/B: the device run of async mode under DCP and of
   `batched_copy` (built, CPU-tested, off), the FP8 layout on the
   device, a host tier shared by the DCP ranks for sliding tails.

## Status

Date: 2026-12-12. Branch `feat/host-kv-offload-dcp`, based on
`sync/vllm-neuron-0.32`. Nothing in this document has run on a device.

### O1 preparation (branch `offload-o1-prep`, 2026-12-14)

- 199 offloading tests pass (`test_offloading_*` in `test/unit/vllm`: worker 20,
  registration 21, scheduler 85, platform 30, cpu-mode sync 3, speculative 24, copy
  log 16), and 77 in `test_scheduler_ttft_guard.py`. `test/unit/core` plus
  `test/unit/vllm` together pass (about 475 tests).
- The tiny end-to-end test (`ERGO_E2E_OFFLOAD=1 pytest -m slow
  contrib/models/ergo/test/unit/test_tiny_e2e_offload.py`, needs `ergo_neuron` on
  `PYTHONPATH`, as `scripts/cpu-tests.sh` of the CPU-tests branch sets it) ran in this
  tree: 3 passed in 578 s on a loaded 16-core box. Control: 0 cached tokens after the
  fillers. Host run: 448 cached tokens on the fourth send, as the HBM hit, same
  tokens, bitwise equal logits; 524288 load bytes and 3670016 store bytes. The model
  is the tiny Ergo with hidden size 2048 and MoE intermediate size 1024; no
  `moe_tkg` assertion fired. Not checked: that every MoE call took the kernel path
  (no path probe in this test).
- The copy log appears in that run: 116 `kv-offload step=` lines; one load line shows
  8 blocks, 32 calls, 0.25 MiB. Rates on CPU memory say nothing about the device.

### What works on the CPU

- The 127 offloading tests in `test/unit/vllm/test_offloading_dcp_*.py` pass.
  They cover the worker (T1), registration and sizing (T2), the scheduler with
  upstream's real `Scheduler` and `CPUOffloadingManager` (T3), and the platform
  checks (T4).
- Per-rank store and load round-trip with byte-identical pages, for a global
  (striped) group and for replicated sliding groups, with plain and staged copy
  plans, in the BF16 layout and in the FP8 carrier layout.
- The store mask of an unsharded sliding group does not use the DCP size, so a
  tail is stored at the right block indexes.
- The hit ends on a multiple of 256 (the DCP ownership stride), is at most
  `num_tokens - 1`, and every key of the hit, global chunks and sliding tails,
  is found by `prepare_load`. The test runs 12 prompt lengths without DCP and a
  range of lengths with DCP 8.
- The hit alignment comes from the offloaded groups' spans, not from
  `cache_config.block_size`, which the engine core sets to the smallest group
  block size (16 in the FP8 layout).
- Every uncovered combination is refused at start-up with its own error: async
  mode without async scheduling or with speculative decoding, `blocks_per_chunk` other than 1, `canonical_layout`, pipeline
  parallelism, prefill context parallelism, vLLM data parallelism,
  `MultiConnector`, and a DCP-sharded sliding group.
- The branch merged with `exp/fp8-global-kv-032` (one conflict, in
  `platform.py`, both sides add a validator) passes the same 127 tests; the
  combined `test/unit` and `contrib/models/ergo/test/unit` selection gives 272
  passed and 3 failed. The same 3 tests fail on the base commit `b1c2124`
  (`test_runner_group_cp.py`), so they are not caused by this branch. Their cause
  was a stale test stand-in, not a runner bug: the runner reads a spec's sharding
  through `_spec_is_dcp_sharded` (vLLM 0.32), which a bare `SimpleNamespace` lacks,
  and the test's sliding spec lacked `dcp_sharded=False`, which vLLM 0.32 defaults
  to True. The stand-in and the spec now match the runner, and the file passes.

### Tiny end-to-end on the CPU (2026-12-13)

`contrib/models/ergo/test/unit/test_tiny_e2e_offload.py` (opt in with
`ERGO_E2E_OFFLOAD=1`, needs the tiny-model helper files next to it) runs the real
vLLM engine with the random-weight tiny Ergo (TP 2, DCP 2, block 32, so a global
span of 64 tokens), a 40-block HBM pool, the connector in sync mode with
`verify` and `verify_host_hash`, and `cp_kv_cache_interleave_size` equal to the
block size. It sends a 484-token prompt, sends it again (HBM hit, 448 cached),
sends six other prompts, and sends it a fourth time.

- A control engine without the connector and with the same pool shows that the
  fillers evict the prefix: the fourth send has 0 cached tokens.
- With the connector the fourth send has 448 cached tokens (a host hit, a multiple
  of 64), the same tokens and bitwise the same logits as the HBM-hit send, and
  logits equal to the cold run to the printed precision. The engine's offload
  metrics record 524288 load bytes and 3670016 store bytes, summed over the ranks.
- The only CPU-mode change was `_device_synchronize`, which called
  `libtorch_neuronx_lite._neuron_synchronize` and failed on the missing `libnrt`.
  It is skipped when `VLLM_NEURON_CPU_MODE=1`. The copies are plain torch
  `copy_` calls and run on CPU tensors.
- What this does not show: the device copy path (DMA, drain ordering), the FP8
  carrier. (Async mode: see "Async offload branch" below.)

### Async offload branch (`offload-async`, 2026-12-14)

See "Batched copies and async mode under DCP". CPU results (stand-in ops, memory
copies): `test/unit/vllm -k offloading` 319 passed, 1 skipped (199 on O1
preparation); `test/unit/core` plus `test/unit/vllm` 528 passed, 1 skipped; the
three new test files repeat with 113 passed, 1 skipped. Tiny end-to-end, 3 passed per
mode: sync, batched and async arms all give 448 cached tokens on the fourth send and
the same tokens. Sync and batched give bitwise equal logits; the async arm returned no
logprobs and compares tokens, with `verify` on. The 8-block load of that test is
`calls=32 dmas=32` in sync, `calls=1 dmas=32` batched and async. What a device must still show: the real ops' ordering, DMA merging and
error reporting; the cost of a job with scattered blocks against many `copy_` calls;
async mode under DCP with every rank reading its own outputs back (the readback gate
is per process); `note_graph_submit` coverage of the DCP segmented-prefill graphs;
step stall; the lock limits of a 64-rank host.

### With DSpark, the split pool and the FP8 carrier (device batch branch, 2026-12-15)

- DSpark with DCP is allowed on its own (`_dcp_spec_allowed`, a target that verifies as one-token rows). Together
  with the offloading connector it is refused at start-up (`_validate_dcp_offloading_config`): the connector's tests
  cover plain decode only, and neither the K/V rows a rejection leaves behind nor the per-request draft ring are known
  to a copy job. Offloading is for the BF16 path without speculation.
- The split KV pool (`VLLM_NEURON_KV_SPLIT_POOL=1`) works with this connector in sync mode (`batched_copy` on or
  off) with DCP above 1; async mode, DCP 1 and other connectors are refused at start-up. Its two block pools both
  number blocks from 0, so the scheduler side of the connector turns each block id into a unique one before the
  offloading scheduler sees it (a global id as it is, a sliding id plus G, the null block stays 0) and the worker turns
  it back per group before it copies. The regions of the two pools share host pages, so the host tier is the size of
  the unsplit one. No new switch. With DSpark (`VLLM_NEURON_DSPARK_STACK=1`) the same holds: the rejected rows of a
  verify step are rolled back by the scheduler in both pools, and only confirmed full blocks are stored
  (`test/unit/vllm/test_offloading_split_pool_spec.py`).
- Transfer totals at info level, per worker and direction: jobs, blocks, device calls, MiB, copy time, the time a
  load waited for the KV writers (async: the gate wait), and the cost per block, per MiB and per call. One line per
  direction every 30 s while jobs run (the interval since the last line) and the totals at shutdown. They answer what
  a page costs on a device (the replay assumes 0.3 / 1 / 3 ms per page) without a debug log.
- Not done: the scheduler counts HBM prefix hits only when it orders the waiting queue, so a host hit does not move a
  request forward in `waiting_order`, `ttft_guard` or `prefix_refresh_s`.

### Not tested

- The device copy path: DMA ordering, the drain before a copy, copy rates.
- Failure, preemption and partial rank completion while a copy job is in flight
  are covered on the CPU only through a stand-in for the transfer ops (async branch
  below); the real library's ordering, merging and error reporting are not.
  A sliding tail whose blocks are freed before its store is covered the same way.
- The FP8 carrier layout as the real runner builds it (the tests use a
  fake layout with the same ratios), and the real stripe and slot ownership.
- The `--kv-offloading-size` redirect end to end (the platform tests call
  `_validate_dcp_config` on a stand-in config).
- A prompt whose length is an exact multiple of 256.
- On the FP8 branch, `_check_dcp_groups` on the carrier spec subclass. It fails
  closed (a refusal), so a failure shows at start-up.
- Sync-mode stall of running decodes during a large load.

### Device checklist

Run in this order; each step needs the one before it. Read each result before
the next step.

1. Start-up. The server starts with the flags below. The log shows the offload
   registration line with 32 regions, and no refusal. If a refusal appears, its
   message names the setting.
2. On the runner: the stride the runner checks (`cache_config.block_size` times
   DCP on the worker side) equals the 256 that `hit_alignment` returns. Check it
   in BF16 and in the FP8 layout.
3. Bandwidth probe. Time a store and a load of a known number of blocks per rank
   (for example 1,024 global blocks and the matching sliding tails) with
   `verify` off, three times: default sync, `"batched_copy": true`, and
   `"xfer_mode": "async"`. Read it from the `kv-offload step=` lines ("Copy log"):
   `MiB_s`, `ms_block`, `calls` and `dmas` per direction, and `hook_ms` for the step.
   Report bytes per second per rank and in total, and per mode the calls and the DMAs per
   block. A 125K hit is up to 17 thousand copy calls per rank in the default mode and
   one call per job when batched; the DMA count does not fall when the device blocks are
   scattered, so only this probe shows whether one call of many DMAs costs less than
   many calls ("Batched copies and async mode under DCP"). The probe also decides
   whether the default may change.
4. Byte-identity cycle with `"verify": true` and `"verify_host_hash": true`:
   1. Send a 4,096-token prompt (prefill).
   2. Evict it from HBM: send enough other prompts to push it out of the
      prefix cache.
   3. Check that the stores reached the host (`vllm:kv_offload_store_bytes`
      grows; the per-request tail count is logged).
   4. Send the same prompt again. Check `vllm:external_prefix_cache_hits`
      grows by a multiple of 256 and `vllm:kv_offload_load_bytes` grows.
   5. `verify` must log no `offload verify mismatch`, and `verify_host_hash` no
      `offload host hash mismatch`. Compare the byte totals of the copies.
   6. Repeat with prompt lengths of 255, 256, 257, 2,304 and 4,096, and with a
      200K prompt.
5. Greedy identity. With `temperature 0`, generate 256 tokens for the same
   prompts with and without a host hit (cold run against host-hit run). The
   token ids must be equal. Run it also with the tier off, as the reference.
6. Decode stall. Run a decode load and send a long prompt that hits the host
   tier; record the p90 inter-token latency of the running decodes during the
   load, and `decode_stall_ms` of the steps that loaded.
7. A/B at concurrency 24 for one hour: the same trace, tier off against tier on
   (same flags otherwise). Report p90 tokens per second per user, total tokens
   per second per chip, and the host hit rate. Stop at the first mismatch in
   step 4 or 5.
8. Repeat steps 4 and 5 in the FP8 layout after the FP8 branch is merged.
9. With DSpark (after the DSpark and offloading branches are merged): greedy identity
   as in step 5 with drafts on, and the mean acceptance length of a request that
   starts from a host hit against the same request cold. A lower length after a hit
   is expected (point 1 of "Offloading with speculative decoding"); the number
   decides whether a hit cap is worth building.

### Serve flags

The Ergo command in `contrib/models/ergo/README.md` with the tier added. Host
memory is `cpu_bytes_to_use` in bytes for the whole engine (all 64 ranks,
staging included):

```bash
vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.86 \
    --kv-transfer-config '{
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": 274877906944,
            "xfer_mode": "sync",
            "verify": true,
            "verify_host_hash": true}}' \
    --additional-config '{"neuron_config": { ...as in the README... }}' \
    --port 8000
```

- `verify` and `verify_host_hash` are for the checks in steps 4 and 5. Remove
  both for steps 6 and 7.
- The platform redirects `OffloadingConnector` to the Neuron connector.
- `xfer_mode` `sync` is the only mode that DCP accepts; `auto` also gives
  `sync`. Do not set `blocks_per_chunk`, `block_size` or `canonical_layout`.
- For the FP8 layout, add `--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers
  sliding_window --distributed-executor-backend mp` (the FP8 branch's
  requirements).
- The host-tier size per rank is `(cpu_bytes_to_use - 64 x staging) / 64`; see
  the sizing section of
  [CPU KV offloading how-to](../../guides/how-to-cpu-kv-offloading.md).

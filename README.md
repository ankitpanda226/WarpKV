# WarpKV

Maintained by [Ankit Panda](https://github.com/ankitpanda226).

CUDA C++ paged decode attention with online stable softmax and Split-KV reduction.

**Status:** MHA/GQA/MQA decode, memory checks, repeated benchmarks and a fixed
split selector are GPU-validated on GTX 1080 Ti. The eager PyTorch adapter and
matched FP32 SDPA math comparison are validated on T4. FP16, ring-prefix eviction,
native variable-length batching and sanitizer checks are also validated on T4.

## Implemented

- FP16/FP32 query and KV storage, FP32 accumulation/output, with page size 16.
- Single-sequence Split-KV and one-partition variable-length native batch decode.
- Reserved storage, strided fused append and ring-prefix eviction/refill.
- Separate query/KV heads for MHA, grouped-query (GQA) and multi-query (MQA) attention.
- One warp per head/split; stable online softmax without a full score matrix.
- A second CUDA kernel merges partial maxima, denominators and weighted values.
- Split counts 1,2,4,8, validated against an independent CPU dense-softmax oracle.
- Reversed physical page mapping, ragged head dimensions and empty partitions.
- Reproducible Q/K/V seeds, rotated timing order, scratch accounting and an
  auditable repeated-trial runner.

## Verified GPU result

For **8 heads, 513 tokens, dimension 64 on GTX 1080 Ti**, split-8 took
**66.05 µs versus 448.77 µs for split-1 (6.79×)**. Timing includes decode plus
merge, with three warmups and 20 CUDA-event iterations. All seven checks in the
historical job passed, with maximum absolute error 4.29e-8 across split variants.

This is one workload from one allocation, not a repeated-trial result or a
comparison against PyTorch, FlashAttention or a vendor library.

[Run report](docs/RUN_3743.md) · [Benchmark CSV](evidence/run-3743/benchmark.csv) ·
[Evidence provenance](evidence/README.md)

## Repeated 16-workload evaluation

Job 3797 passed **10/10 correctness/tooling checks** and both Compute Sanitizer
memory checks. All 64 process trials, 256 samples and 64 summary rows were
audited. Workloads span 1–32 heads, 1–8192 tokens and dimensions up to 256.
Inputs vary across processes and all four starting split orders are balanced.

On GTX 1080 Ti, split-8 provided a **4.32× geometric-mean speedup over split-1**
across the 16 workloads, with a maximum of 7.95×. It had the lowest median on
12/16 workloads; split-4 won the three 17-token cases, while splits 1/2 tied
on the single-token case. Split-8 slowed that single-token case by 16% versus
the best median. These fixed-candidate measurements do not evaluate the new
experimental selector described below.

Largest observed absolute error against the CPU reference was 6.62e-8. Each
process measures decode plus merge after three warmups, with 20 CUDA-event
iterations; generation, allocation, transfers and CPU validation are excluded.
These are four-trial results from one allocation, without a vendor baseline.

[Repeated-run report](docs/RUN_3797.md) ·
[Summary CSV](evidence/run-3797/splitkv-sweep/summary.csv) ·
[Trial CSV](evidence/run-3797/splitkv-sweep/trials.csv) ·
[Evaluation protocol](docs/BENCHMARK_SUITE.md)

## Build and run

CPU-only checks (CMake ≥3.24, C++17, Python 3; rsync for workflow checks):

```bash
bash scripts/test-local.sh
```

On a compatible NVIDIA GPU with CUDA:

```bash
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-gpu --parallel 4
ctest --test-dir build-gpu --output-on-failure
./build-gpu/warpkv 8 513 64 --seed 3 --iterations 20 --order 1
```

Input layouts: query `[query_heads,dim]`, page table `[kv_heads,ceil(tokens/16)]`,
and physical K/V `[physical_pages,16,dim]`. Contiguous groups of query heads
share a KV head; default `kv_heads=query_heads` preserves MHA. `--kv-heads`
must divide the query head count.
Limits: query heads ≤32, tokens ≤8192, dimension ≤256. Attention covers all existing
tokens for the single query. Scratch uses `heads*splits*(dim+2)` FP32 values.

## COOK workflow

Edit `config/ssh_config` and `config/modules.sh` for your account/environment.
The checked-in files document the development cluster; credentials are excluded.
All GPU execution occurs in Slurm allocations from immutable source snapshots.

```bash
bash scripts/cook.sh submit gtx
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

[Validation history](docs/STATUS.md) · [Environment](docs/COOK_ENVIRONMENT.md) ·
[References](docs/REFERENCES.md).

## Optional split selector

Use `--splits auto` for the frozen tokens-v1 rule: one split for one token,
four splits for 2–32 tokens, and eight for larger counts. `--splits 1|2|4|8`
chooses explicitly; omitting the flag still compares all four candidates.

Job 3826 passed **14/14 checks** and both memchecks. The rule chose the
lowest-median split on **13/16 fresh workloads** (64 processes / 256 samples).
Selected candidates were 2.66× faster than split-1 and 1.052× faster than always
split-8 by geometric mean, with a 1.09% latency gap to the best measured choices.
The three misses cost 1.08–8.55%; recorded trial ranges overlap. These ratios use
all-candidate distributions, not separately timed auto-mode or CPU dispatch.

[Fresh evaluation report](docs/RUN_3826.md) ·
[Selector rule](docs/SPLIT_SELECTION.md) ·
[Summary CSV](evidence/run-3826/splitkv-heldout/summary.csv)

## Grouped-query and multi-query attention

Use `--kv-heads` to share a paged KV cache across query-head groups:

```bash
./build-gpu/warpkv 8 513 64 --kv-heads 2
./build-gpu/warpkv 8 513 64 --kv-heads 1 --splits auto
```

Job 3837 passed **19/19 checks** and both memchecks. All **192 samples** across
nine shared-KV layouts and three MHA controls were audited; maximum absolute
error was **7.08e-8** against the independent CPU reference. The largest group
used 32 query heads and one KV head: **72 KiB K+V payload versus a 2.25 MiB
full-head payload formula (32× reduction)**. That ratio excludes queries, outputs,
page tables, scratch and allocator overhead; it is not a latency speedup.

Each query-head warp issues its own loads of shared KV data; there is no
explicit grouped load reuse. MHA controls use independently generated layouts, so no matched-input
GQA-over-MHA speedup is claimed. CSV schema 2 records KV heads and K+V bytes.

[GQA design](docs/GROUPED_QUERY_ATTENTION.md) · [Validated report](docs/RUN_3837.md) ·
[Summary CSV](evidence/run-3837/gqa-sweep/summary.csv) ·
[Raw trial evidence](evidence/run-3837/gqa-sweep/raw)

## Eager PyTorch tensor interface

The adapter uses Torch-owned tensors and the current CUDA stream through a
small CUDA C ABI; it supports optional output/scratch reuse. Job 3872 passed
**22/22 checks**, including native CUDA, adapter and non-default-stream cases.
All **36 processes / 108 samples** in the six-workload comparison were audited
with PyTorch 2.13.0+cu126 on T4. Maximum timed-path error was 2.98e-8.

Against explicitly selected **FP32 SDPA MATH**, prepared-cache call speedups
were **2.02× eager** and **2.40× preallocated** by equal-shape geometric mean.
Both WarpKV paths had lower recorded medians on all six shapes; this is not a
confidence statement, and the long-MQA ratios were only 1.037–1.053×. Allocation
policies are separate labels, and CUDA-event intervals include host-launch gaps.

Cold page-packing medians were **26.7–28.3 ms**, measured separately and excluded
from those call timings. Input transfer, allocation and first-use costs are
recorded. Packing is not amortized by an end-to-end model benchmark; cache
append was separately validated by job 3913; eviction is absent.
The comparator is SDPA MATH, not automatic or
fused-backend selection. No broader PyTorch or model-level speedup is claimed.

```python
from warpkv_torch import pack_kv, paged_decode
cache = pack_kv(key, value)  # Dense FP32 [KV heads,tokens,dim] CUDA inputs.
output = paged_decode(query, cache)  # Contiguous FP32 [query heads,dim].
```

Add `python/` to PYTHONPATH and build the optional CUDA bridge; see the
[interface/build guide](docs/PYTORCH_INTERFACE.md). It is an eager inference
adapter, without autograd or registered/compiled operator support.

[Matched comparison report](docs/RUN_3872.md) ·
[Summary CSV](evidence/run-3872/torch-sweep/summary.csv) ·
[Raw worker records](evidence/run-3872/torch-sweep/raw)

## FP16, eviction and variable-length batching

Job **3937** validated FP16 storage/inputs, ring-prefix eviction/refill and native
variable-length batch decode. All **27 regression checks** and four unfiltered
sanitizer executions of **99 attention checks each** passed, with maximum
instrumented error **5.31e-8**. Accumulation and output remain FP32.

Batching supports up to 32 sequences in one native attention launch, with one
partition per sequence/head. There is no new FP16/batch speedup claim. See the
[API guide](docs/CACHE_FEATURES.md) and [audited report](docs/RUN_3937.md).
INT8/INT4 quantization, registered/autograd operators, Triton and prefill attention
remain outside this completion pass. Broader selector evaluation remains research work.

Related projects: [TensorForge](https://github.com/ankitpanda226/TensorForge) ·
[CollectiveForge](https://github.com/ankitpanda226/CollectiveForge).

## Incremental cache append

Reserved-capacity K/V caches now append new token rows without reallocating
physical storage or repacking earlier tokens. Job **3913** passed all **22 checks**,
plus **594 growing-prefix oracle comparisons** across 18 worker processes on T4.
Maximum recorded absolute error was **4.47e-8**. MHA/GQA/MQA, reserved page-table
strides and non-default-stream execution were checked.

For 33 updates plus decodes, repack/append ratios of median sequence times were
**0.947×, 1.059× and 1.112×** across three predeclared shapes. Append regressed the
short case, and the middle case had mixed paired outcomes. This is a resident-input
update-plus-attention comparison with fixed split-8 and reusable decode workspace;
it excludes initial packing, transfer and full-model execution. No universal
speedup is claimed. The append uses eager Torch indexing, not a fused append kernel.

[Append API and COOK command](docs/APPEND_CACHE.md) ·
[Audited report](docs/RUN_3913.md) · [Comparison CSV](docs/RUN_3913_COMPARISON.csv)

## Fused CUDA append

The explicit `backend='cuda'` path writes incoming K/V rows in one CUDA launch,
including strided input views. Job **3915** passed **24 checks**, **18 workers** and
**1188 growing-prefix oracle comparisons**, with maximum recorded error **4.47e-8**.
The default append backend remains Torch.

Across three T4 workloads, median 33-update-plus-decode speedups were
**1.13–2.30× versus Torch append** and **1.28–2.16× versus full-prefix repacking**.
CUDA was faster in every recorded paired trial, with substantial timing variation
in some groups. These are synchronized host-wall sequence measurements with
resident inputs and initial preparation excluded, not isolated append-kernel or
full-model speedups. All three paths were measured in the same fresh allocation.

[Fused append API and protocol](docs/FUSED_APPEND.md) ·
[Audited report](docs/RUN_3915.md) · [Comparison CSV](docs/RUN_3915_COMPARISON.csv)

## Bridge and fused append sanitizer validation

Job **3925** passed **25 regression checks** and **eight unfiltered sanitizer
processes** on T4 with Compute Sanitizer 2024.3.0.0. Both bridge and append probes
reported **zero memcheck/initcheck/synccheck errors** and **zero racecheck hazards,
errors or warnings**. Verified probe records include 48 appends, 160 decodes and
32 exact K/V roundtrips; maximum attention error was **5.96e-8**.

Coverage includes reserved pages, empty split partitions, strided/broadcast
inputs, full capacity and explicit stream handoffs. These are selected-case tool
results; racecheck does not prove global-memory or cross-stream race freedom.
No instrumented timing or new speedup claim is made.

[Sanitizer protocol and command](docs/SANITIZER_VALIDATION.md) ·
[Audited report](docs/RUN_3925.md) · [Eight-run summary](docs/RUN_3925_SUMMARY.csv)

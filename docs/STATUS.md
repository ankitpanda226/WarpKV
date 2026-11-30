# Validation status — November 29, 2026

## FP16 / prefix eviction / native batching verified — job 3937

All 27 checks and four unfiltered sanitizer runs of the 99-check feature test
passed on T4 / Torch 2.13.0+cu126. All 38 source hashes matched; maximum recorded
instrumented attention error was 5.30853868e-8. ABI 4 FP16/FP32 dispatch, wrapped
prefix eviction/refill and variable-length native batching are validated on the
tested cases. Accumulation/output remain FP32. No new performance claim is made;
see RUN_3937.md for exact scope and tool limits.

## FP16 / eviction / batch completion pass prepared — GPU validation pending

ABI 4 adds typed FP16/FP32 input dispatch, ring-prefix eviction and wrapped
refill, and one native variable-length batch attention launch. Accumulation/output
remain FP32. CPU storage, wraparound, payload and contract checks pass. The features
job prepares 27 regression checks and four unfiltered sanitizer executions of the
new 99-check GPU feature test. Prior FP32 source-commit evidence does not establish
these new paths. See CACHE_FEATURES.md.

## Bridge / fused append sanitizer validation verified — job 3925

All 25 regression checks and all eight unfiltered sanitizer processes passed on
T4 / Torch 2.13.0+cu126 / Compute Sanitizer 2024.3.0.0. All 35 source hashes matched.
Memcheck, initcheck and synccheck each reported zero errors for both probes;
racecheck reported zero hazards, errors and warnings. Probe records verified
48 append calls, 160 decodes and 32 exact K/V roundtrips, with maximum attention
error 5.96046448e-8. No performance measurements were made. These are scoped tool
results, not proof of global/cross-stream race freedom. See RUN_3925.md.

## Bridge and fused append sanitizer job prepared — GPU validation pending

A separate sanitizer.sbatch rebuilds with line information and runs the full
25-check regression suite, followed by two compact probes under memcheck,
initcheck, racecheck and synccheck (eight instrumented processes). No kernel
filters, suppression files, forced blocking launches or benchmark timing are used.
Probes check reserved-page decode, empty split partitions, chunked strided append,
broadcast/full capacity and explicit stream handoffs. The runner requires clean
tool summaries and successful numerical/layout checks; failures retain evidence.
All seven local CPU CTest groups pass. Actual GPU/tool compatibility and sanitizer
results remain pending. See SANITIZER_VALIDATION.md for scope and run instructions.

## Fused CUDA append verified — job 3915

All 24 tests, 18 worker processes and 1188 growing-prefix oracle checks passed
on T4 / Torch 2.13.0+cu126. All 31 source hashes matched, and all 54 path samples
were audited. Maximum recorded absolute error was 4.47034836e-8. CUDA append
plus decode had lower times than Torch append and repack in every paired worker.
Ratios of medians were 1.135–2.300× versus Torch append and 1.276–2.161× versus
repack across three shapes. These are synchronized 33-step sequence times,
with variation, resident inputs and initial preparation excluded; they are not
isolated append-kernel or full-model speedups. See RUN_3915.md.

## Fused CUDA append prepared — GPU validation pending

An explicit backend='cuda' now copies incoming K/V rows in one CUDA launch,
using the existing page table and independent source tensor strides. The default
Torch backend remains unchanged. ABI 3 adds the native append entry point.
All six local CPU groups pass, including three-path benchmark protocol checks.
A new GPU group covers strided/broadcast inputs, page boundaries, capacity,
queued side-stream decodes and explicit producer/consumer stream waits.
fused-append.sbatch prepares 24 checks and a fresh three-path study using the
same shapes/seeds as job 3913. No fused correctness or speedup claim is made
until the fetched run is audited. See FUSED_APPEND.md.

## Incremental cache append verified — job 3913

All 22 CTest checks and all 18 worker processes passed on T4 / Torch 2.13.0+cu126.
All 27 source hashes matched, with 594 growing-prefix oracle checks and maximum
recorded absolute error 4.47034836e-8. ABI 2 and fixed-storage append are validated.
Append/repack median sequence times were 6.013/5.694, 6.101/6.460 and 20.460/22.755
ms for the three predeclared shapes. The short case regressed; the middle case
had overlapping ranges and mixed paired outcomes. No universal or model-level
speedup is claimed. See RUN_3913.md for raw evidence and timing scope.

## Incremental cache append prepared — GPU validation pending

Reserved-capacity caches and append_kv_ update only incoming token rows without
reallocating physical K/V or the page table. CPU roundtrip, boundary, pointer
stability and rejected-input checks pass. All five local CTest groups pass.
ABI 2 supports the reserved table stride; the GPU group now checks growing MHA,
GQA and MQA prefixes on a side stream. append.sbatch retests the full suite and
runs a separate 18-process append/repack study. No new GPU correctness or speedup
claim is made until the fetched run is audited. See APPEND_CACHE.md.

## Eager PyTorch interface verified — job 3872

All 22 tests passed on T4 with Torch 2.13.0+cu126, including native CUDA cases
and the adapter/side-stream group. All 25 source hashes, 36 worker processes,
108 samples and 18 recomputed summaries matched. Maximum timed-path error was
2.98023224e-8. Prepared-call geometric-mean speedups versus explicit FP32 SDPA
MATH were 2.01635× eager and 2.39781× preallocated. Cold packing medians were
26.729–28.253 ms and excluded from those comparisons. See RUN_3872.md for all
baseline, allocation and preparation limits. No fused-backend or model-level
speedup is claimed.

## Eager PyTorch adapter prepared

A Torch-independent CUDA shared library reuses the standalone attention kernels.
The eager Python tensor interface supports MHA/GQA/MQA, current-stream launches,
allocator lifetime recording and optional output/scratch reuse. A dedicated
Torch-module Slurm job retests the native path and compares eager/preallocated
WarpKV with matched FP32 SDPA MATH: 36 processes / 108 samples on six workloads.
All five local CPU groups pass, including real CPU Torch layout/contract checks
and runner fixtures. Native bridge compilation, Torch GPU behavior and all new
framework measurements remain pending. See PYTORCH_INTERFACE.md.

## GQA/MQA verified — job 3837

All 19 tests and both memchecks passed on GTX 1080 Ti. All 16 source hashes,
48 process records, 192 unique samples and 48 recomputed summaries matched.
Nine shared-KV workloads and three MHA controls passed, with maximum absolute
error 7.07805157e-8. Requested K/V payload reduction reached 32× versus the
full-head allocation formula; this is not total-memory or latency reduction.
See RUN_3837.md for storage/timing evidence and limits. The prototype now
supports MHA, GQA and MQA; no explicit cross-query-warp reuse is implemented.

## GQA/MQA implementation prepared

Separate query/KV heads are implemented with `--kv-heads`; the default remains
MHA. The CPU oracle supports contiguous sharing groups and passes known-answer
and expanded-MHA equivalence checks. CSV schema 2 adds KV heads and K+V bytes;
aggregation keeps different KV layouts separate. The next GTX run adds five
GPU cases (19 total checks), two GQA memory checks and a 12-workload profile
(48 processes / 192 samples). GPU compilation and all GQA measurements are
pending. See GROUPED_QUERY_ATTENTION.md for semantics and measurement limits.

## Frozen split selector verified — job 3826

All 14 tests and both memchecks passed on GTX 1080 Ti. All 16 source hashes,
64 processes, 256 unique samples and 64 recomputed summaries matched. Tokens-v1
chose the lowest median on 13/16 fresh workloads; its geometric-mean latency
gap to the best measured split was 1.010861×. Selected candidates gave 2.66273×
speedup over split-1 and 1.052165× over split-8 by geometric mean. Max absolute
error was 6.70552254e-8. See RUN_3826.md for misses, timing spread and scope.
The rule remains unchanged; further selection changes require new fresh data.

## Token-based split selection prepared

An optional `--splits auto` now uses frozen tokens-v1; numeric split overrides
are also available. Default all-candidate comparison is preserved. The next
batch job evaluates 16 fresh workloads and runs 14 tests, including all auto
branches. GPU compilation and selector performance remain pending. Local CPU
and runner checks pass. See SPLIT_SELECTION.md for the rule and evaluation scope.

## Repeated Split-KV sweep verified — job 3797

The expanded build passed all 10 tests on GTX 1080 Ti; both memchecks reported
zero errors. All 16 source hashes, 64 process records, 256 unique samples and
64 independently recomputed summary rows were verified. Split-8 was fastest by
median on 12/16 workloads, with a 4.31562× geometric-mean speedup over split-1.
Split-4 won all three 17-token workloads; splits 1/2 tied on the single-token
case. Max absolute error was 6.61239028e-8. See RUN_3797.md for timing scope,
spread and limitations. Adaptive dispatch and vendor comparisons remain pending.

## Repeated Split-KV sweep prepared

The CLI now accepts reproducible Q/K/V seeds, timing iterations and rotated
split order, with scratch-size CSV accounting and NaN-poisoned validation
buffers. GPU kernel implementations are unchanged. A 16-workload, four-process
trial sweep is prepared: 64 processes, 256 split measurements, 64 summaries.
All three local CTest groups passed. New CUDA build, seven GPU cases, memory
checks and measured results remain pending. See BENCHMARK_SUITE.md.

## Verified locally

- CMake CPU Debug configure/build with AppleClang 21.0.0.
- CTest CPU reference suite: passed.
- Bash syntax for setup, sync and Slurm scripts: passed.
- Direct invocation of cook.sbatch without SLURM_JOB_ID: rejected.
- Sync, immutable submission snapshot, sbatch invocation and result fetch: passed against a
  temporary local SSH/Slurm test double using real rsync and tar, including
  repository paths containing spaces.
- Invalid partition input: rejected before connecting.

## COOK configuration

User-supplied module and partition output confirmed cuda/12.6.3,
cmake/3.31.10, ninja/1.13.0 and python/3.10.21. config/modules.sh now loads
these exact module names. gtx is the reported default partition; each partition
has a two-hour maximum. See COOK_ENVIRONMENT.md for the evidence boundaries.

The selected workflow uses the user's password-authenticated Terminal:
code locally, upload a source snapshot, submit via Slurm, download results,
and analyze locally. No SSH key is required. The assistant does not authenticate
to COOK or receive passwords.

## Verified on COOK — job 3743

The CUDA executable built with CUDA compiler 12.6.85 and GNU C++ 11.5.0.
All seven CTest checks passed, including five GPU correctness cases. The final
8-head, 513-token, dimension-64 benchmark completed with exit status 0 on a
GTX 1080 Ti (compute capability 6.1). Source-manifest hashes matched local
kernel/build/script sources. See RUN_3743.md for timings and limitations.

## Remaining work

Expand shapes and repeat independent timing trials before adaptive split
selection. Add a fair external library comparison separately. Advanced roadmap
features listed in the README remain unimplemented.

## Snapshot workflow correction — November 29, 2026

The first TensorForge COOK run exposed a basename assumption in the workflow
test: remote snapshots have timestamped directory names. Project identity now
comes from config/project-name instead. Each project's workflow regression
fixture executes from a timestamped folder with spaces in its parent path.
The correction is shared across all three projects.

## Professor-guide review — November 29, 2026

Read both supplied COOK guides and reviewed execution, resource usage, GPU
visibility, storage, authentication and module setup. See COOK_GUIDE_REVIEW.md
for page references and differences. Batch scripts now keep nounset disabled
through profile/module setup and bound CPU-library threads to the allocation.
These shell edits are locally checked; execution on COOK remains pending the
next actual workload, with no extra GPU job requested solely for this review.

## SSH convenience configuration

User chose a dedicated SSH key while keeping user-operated uploads/jobs. The
project config now references ~/.ssh/id_ed25519_cook with macOS agent/keychain
support. Both key files were absent at inspection; creation, public-key upload
and authentication remain pending the user's Terminal steps. No encryption
settings or warning suppression changed. See SSH_KEY_LOGIN.md.

## SSH key verified in user Terminal

User-supplied output showed SSH_OK for the project configuration with BatchMode
on after key creation/public-key installation/agent loading. User-operated
uploads and jobs remain the chosen workflow. No warning suppression or server
SSH configuration change was made.

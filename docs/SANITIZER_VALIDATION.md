# CUDA bridge / fused append sanitizer validation

Status: validated by job 3925 on T4 with Compute Sanitizer 2024.3.0.0. All 25
regression checks and eight instrumented processes passed; memcheck, initcheck
and synccheck reported zero errors, and racecheck reported zero hazards, errors
and warnings. See RUN_3925.md for original evidence, coverage and limitations.
Jobs 3872, 3913 and 3915 remain the distinct correctness/performance milestones.

## Dedicated COOK job

From the local WarpKV directory:

```bash
bash scripts/cook.sh sanitize t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

sanitizer.sbatch requests one T4, four CPUs, 8 GiB and 15 minutes. It loads the
existing Torch/CUDA modules and uses the user-directory Compute Sanitizer installed
previously for TensorForge:

```
~/.local/opt/cook-gpu-tools/cuda-12.6.3/cuda_sanitizer_api-linux-x86_64-12.6.77-archive/compute-sanitizer/compute-sanitizer
```

WARPKV_SANITIZER can select a different executable explicitly. Missing tools cause
a failure; there is no installation, shared-software change or fallback to a
skipped check. The job records the actual tool version/help/path and executable
hash. It builds the current ABI 4 bridge in build-sanitizer with Release
optimization and -lineinfo, saving source hashes, library hash, linkage and
Torch/GPU metadata. The ordinary regression suite now has 27 checks: eight
CPU/tooling groups, sixteen native cases and three adapter GPU groups.

The job then invokes scripts/sanitizer_suite.py: two cases under each of
memcheck, initcheck, racecheck and synccheck, for eight instrumented processes.
Every process uses --error-exitcode 99 and a separate --log-file. There are no
kernel filters or suppressions: custom kernels and the framework kernels used
for probe preparation are eligible for checking. No forced blocking launches,
launch limits, retries, profiling counters or performance measurements are used.
CUDA_LAUNCH_BLOCKING is unset. Instrumented runs must not be used for timing claims.

## Probe coverage

The bridge probe tests four (query heads, KV heads, tokens, dimension) shapes:
(1,1,1,1), (8,2,17,33), (8,1,33,256), (32,8,65,7). Every cache reserves sixteen
extra tokens. It checks all four fixed split counts plus automatic selection,
for twenty decode calls. This includes empty split partitions at one token,
shared KV layouts, ragged dimensions and maximum dimension 256. Reusable-path
workspaces are allocated without pre-filling scratch/output, allowing initcheck
to observe uninitialized reads where memory has not previously been initialized.
All outputs are compared to the independent CPU FP64 attention reference.

The append probe makes twelve successful CUDA append calls and twenty decode
calls across three scenarios:

- Strided K and transposed V, two KV heads / eight query heads / dimension 33,
  reserved capacity 65, prefixes 1, 15, 16, 17, 31, 32, 33, 64 and 65. Each
  prefix runs fixed split-8 and automatic decode on a side stream, with outputs
  retained until after the queued sequence. Storage pointers must stay fixed.
- A broadcast-stride append filling all 8192 tokens, followed by decode and
  overflow rejection. The overflow must preserve token count and stored values.
- A producer/consumer stream handoff with an explicit wait, a partial-page append
  on the consumer and final decode.

Each case also performs four exact K/V roundtrip checks. Physical cache tensors
are copied back and gathered on CPU, avoiding a GPU gather as the layout oracle.
Attention uses atol=2e-5 / rtol=2e-3; K/V roundtrips require exact equality.
Both probes require CUDA and the configured bridge and cannot silently skip.

These are compact selected workloads, not exhaustive coverage of every shape,
allocation reuse pattern or stream schedule. Scratch allocated from Torch's cache
may have previous initialization history; initcheck is not proof of complete
write coverage. Numerical/layout checks and previous poisoning tests complement it.

## Result gates and evidence

The runner requires process exit 0, exactly one successful probe record, expected
append/decode counts, all four roundtrips, runtime metadata and a finite reference
error within the validation bound. It also requires a single zero-error tool
summary; racecheck specifically requires zero hazards, errors and warnings.
Missing/duplicate summaries and nonzero results fail the run. No clean claim is
made solely from process completion.

Under results/cook-JOB/sanitizer-suite, each invocation retains its structured
command/status/return code, probe stdout, process stderr and tool report. The
manifest records the fixed tool/case plan, no-filter policy, executable/library
hashes and completed cases. A nonzero return, malformed evidence or 180-second
timeout stops the suite and retains partial output. Original logs require audit
before publishing a clean result.

memcheck checks memory accesses; initcheck checks uninitialized global-memory
reads. Racecheck addresses shared-memory data hazards, and synccheck checks
supported synchronization primitives. These tools do not prove general host,
allocator-lifetime, global-memory or cross-stream race freedom. The append kernel
uses global memory and has no shared-memory communication, so a clean racecheck
alone would not prove that concurrent cache mutation is safe. Caller serialization
and normal stream dependencies remain required.

These scopes and command semantics follow NVIDIA's
[Compute Sanitizer manual](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
and [tool overview](https://developer.nvidia.com/compute-sanitizer). The CUDA 12.6.3
archived sanitizer manual URL did not resolve during preparation; installed
2024.3 tool compatibility was subsequently established by job 3925, with
help/version captured by the job. No administrative counter permission is needed or requested.

## Local checks

All seven CPU CTest groups pass, including fixture checks for rejected probe
coverage, missing/nonzero/duplicate summaries, runtime metadata, process failures
and timeouts. The mocked COOK workflow exercises the new sanitize action, immutable
snapshots, fetch, path quoting, partition validation and allocation guard.
These fixtures execute no CUDA or sanitizer workload.

Job 3925 validated ABI 3 FP32 probes. ABI 4 FP16/eviction/batch validation passed in job 3937; see CACHE_FEATURES.md.

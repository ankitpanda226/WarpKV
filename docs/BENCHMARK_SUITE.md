# Repeated Split-KV evaluation

The next batch run evaluates the existing FP32 paged decode kernels over 16
workloads. There is no adaptive policy or new kernel optimization in this step.
The single-shape job 3743 result motivates measurement across a broader range;
it does not imply split-8 wins universally.

## Workloads and schedule

Shapes are `(heads,tokens,dimension)`:

```
1,1,1         1,17,7        1,129,32       1,513,64
1,2048,128    1,8192,256    8,17,33        8,129,64
8,513,64      8,2048,128    8,8192,64      32,17,256
32,129,64     32,513,128    32,2048,64     32,8192,128
```

For each shape, four independent processes vary Q/K/V seeds (3001–3004) and
rotate the starting order of splits 1,2,4,8. Every process validates all four
choices against the same CPU double-precision dot-product, dense stable-softmax
and weighted-sum reference, using atol=2e-5 and rtol=2e-3. Reversed physical
page mapping and page size 16 are unchanged. Small token counts exercise empty
splits; ragged dimensions exercise inactive output lanes. NaN-poisoned scratch
and output precede validation to reveal missing writes.

Task order uses a recorded fixed shuffle seed. Each split measurement includes
three warmup executions and then 20 timed iterations. CUDA events cover both
decode and merge kernels; allocation, generation, transfers and CPU reference
are excluded. Scratch is allocated separately for each split and its exact
bytes are reported as `heads*splits*(dimension+2)*sizeof(float)`.

Expected totals: 64 processes, 256 unique split measurements, 64 summary rows.
Four trials are an initial sweep, not a confidence interval. A process timeout
is 180 seconds; the entire Slurm job has a 15-minute maximum. Every failure and
partial output is preserved; no silent dropping or retrying occurs. Existing
result directories are never overwritten.

## Outputs

The executable accepts `--seed`, `--iterations` and `--order` after the shape,
while keeping its original defaults and positional invocation. CSV adds
`scratch_bytes` and uses nine-digit precision.

`splitkv-sweep/manifest.json` records the binary hash, task list, versions of the
data schema, timing scope and completion state. `raw/` retains each command,
exit status and stdout/stderr. `trials.csv` contains all samples; `summary.csv`
contains median/min/quartiles/max, maximum numerical error, scratch size,
speedup relative to split-1 and the lowest-median measured split per shape.
That lowest-median split is a descriptive oracle, not deployed dispatch.

After fetch, verify source hashes, all 10 CTest checks, sanitizer summaries,
manifest completion, balanced ordering and sample uniqueness; independently
recompute the summaries and inspect timing spread before making conclusions.
The installed user-directory Compute Sanitizer is reused for two memory checks
(ragged dimensions and empty splits). If absent, an explicit skip is recorded.
Nsight Compute is not invoked.

Use the normal Terminal workflow from WarpKV:

```bash
bash scripts/cook.sh submit gtx
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

GTX is adequate for this FP32 implementation. The job excludes cook033/cook034,
which previously failed GPU-related queries in these projects. Allocation and
GPU metadata must still be inspected. Do not compare absolute performance
across GPU models as if it were an implementation improvement.

## Validation status

Job 3797 completed this protocol: 10/10 checks passed, both memchecks reported
zero errors, and all 64 processes / 256 samples / 64 summary rows were audited.
See RUN_3797.md for measured results and limitations. The preparation notes below
describe validation performed before that GPU run.

Local CPU reference/options tests, parser/statistics/scheduling tests, simulated
process-failure/timeout evidence checks and the mocked remote snapshot workflow
passed. Bash syntax passed. New CUDA compilation, seven GPU correctness cases,
memory checks and the repeated sweep remain pending on COOK.

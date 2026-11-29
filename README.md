# WarpKV

Paged decode attention and Split-KV laboratory.

## Implemented milestone

- Single-query decode per head over a paged FP32 KV cache (page size 16).
- One warp per head/split with online stable softmax and register accumulation.
- A second kernel merges partial maximum, denominator and weighted value states.
- Splits 1, 2, 4 and 8 checked against an independent CPU dense-softmax oracle.
- Reversed physical page mapping, ragged dimensions and empty splits exercised.

Inputs: query [heads,dim], page table [heads,ceil(tokens/16)] and physical K/V
[physical_pages,16,dim]. Each head has its own page table. Supported CLI limits:
heads <=32, tokens <=8192, dim <=256. Decode attends all existing tokens;
there is no prefill or arbitrary attention mask. The scratch allocation is
heads × splits × (dim+2) FP32 values, with no full attention score matrix.

Adaptive dispatch, cache append/eviction, GQA, FP16, INT8/INT4 quantization,
PyTorch bindings, Triton and prefill attention remain future work. Timings compare
split choices, not a vendor attention baseline, and make no claim against vendor libraries.

## Local checks (Mac or Linux, no CUDA required)

```bash
bash scripts/test-local.sh
```

When Python 3 and rsync are present, CTest also verifies the remote workflow
with a local SSH/Slurm test double. It does not contact COOK.

## GPU build (Linux NVIDIA host, inside an allocation on COOK)

```bash
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-gpu --parallel 4
ctest --test-dir build-gpu --output-on-failure
./build-gpu/warpkv 4 131 64
```

Compiler/toolkit compatibility is checked by CMake on the target host. Job 3743
verified a GPU build with CUDA 12.6.85 and GNU C++ 11.5.0. The expanded benchmark
build is pending. CUDA 12.6 cannot compile native Blackwell code; use a compatible
newer toolkit for Blackwell, or select a supported T4/1080 Ti allocation.

## COOK remote execution

```bash
bash scripts/cook.sh inspect
# The supplied module names are configured in config/modules.sh.
bash scripts/cook.sh submit gtx
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

SSH uses config/ssh_config for cook.cs.umass.edu and ankitpanda@umass.edu.
Run these scripts in your own Mac Terminal and enter your university password
when SSH prompts. A submit may prompt multiple times (mkdir, upload, submission).
Connect to the university VPN if required. The user selected a dedicated SSH key for convenience; see docs/SSH_KEY_LOGIN.md
for one-time Terminal setup. You still control uploads and jobs. Password
fallback remains available. No passwords or private keys belong in this repository.
The scripts use the SSH config directly and do not change ~/.ssh/config.

Project identity is stored in `config/project-name`, so scripts also work from
timestamped source snapshots.

`submit` syncs source without deleting remote files, creates an independent
source snapshot under ~/gpu-projects/WarpKV/runs/, and queues a 15-minute
single-node Slurm job. Pass a discovered partition name instead of gtx when
needed. The batch file requests 1 GPU(s), four CPUs and 8 GiB RAM.
Existing remote starter directories are preserved. Compilation, GPU inspection,
tests and benchmarks execute inside the allocation. No CUDA_VISIBLE_DEVICES
is set. Job IDs, source checksums, tool versions, topology, validation output,
CSV and exit status are retained. A failed build/test stops the job.

`fetch` retrieves snapshots and results under results/remote/. Check exit-code.txt,
tests.txt, benchmark.csv and Slurm accounting; COMPLETED alone is insufficient.

## Status and references

Job 3743 compiled on COOK, passed all seven tests and produced Split-KV timings.
See docs/RUN_3743.md for the measured baseline and its limits.

The next batch run adds a repeated 16-workload sweep over head counts 1/8/32,
token counts up to 8192 and dimensions up to 256. It measures splits 1/2/4/8
with varied Q/K/V seeds and rotated timing order: 64 processes and 256 samples.
All three local test groups pass; the expanded GPU run is pending. See
docs/BENCHMARK_SUITE.md for timing scope, scratch accounting and audit steps.

See docs/STATUS.md for the actual validation performed, and docs/REFERENCES.md
for the primary API documentation used. GPU measurements are generated only by
successful runs; the measured run is documented with links to its preserved local artifacts.

## Professor's COOK guides

See docs/COOK_GUIDE_REVIEW.md for the reviewed cluster practices, source page
references, resource-selection reasons and shell setup adjustments. User-operated SSH with optional key
convenience remains the selected workflow. Native CUDA jobs use the verified compiler
environment, with all computation inside Slurm and GPU visibility left intact.

# WarpKV

CUDA C++ paged decode attention with online stable softmax and Split-KV reduction.

**Status:** first GPU milestone validated on GTX 1080 Ti. A broader repeated
benchmark sweep is implemented and tested locally; its GPU run is pending.

## Implemented

- FP32 single-query decode over a paged KV cache, with page size 16.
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

## Prepared broader evaluation

The next Slurm run covers 16 workloads spanning 1–32 heads, 1–8192 tokens and
head dimensions up to 256: 64 independent processes and 256 split measurements.
Each process varies inputs, rotates split order and validates every candidate.
Summaries record medians, quartiles, ranges, errors and scratch bytes.

All three local test groups pass, including benchmark parser, aggregation,
process-failure and timeout handling. The expanded 10-check GPU suite, memory
checks and broader performance results are **pending**, so the first-run numbers
above remain the only measured performance claim.
[Evaluation protocol](docs/BENCHMARK_SUITE.md).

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

Input layouts: query `[heads,dim]`, page table `[heads,ceil(tokens/16)]`, and
physical K/V `[physical_pages,16,dim]`. Each head has its own page table.
Limits: heads ≤32, tokens ≤8192, dimension ≤256. Attention covers all existing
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

## Next work

Run and audit the broader sweep before adaptive split selection. Cache
append/eviction, GQA, FP16, INT8/INT4 quantization, PyTorch bindings, Triton and
prefill attention are not implemented.

Related projects: [TensorForge](https://github.com/ankitpanda226/TensorForge) ·
[CollectiveForge](https://github.com/ankitpanda226/CollectiveForge).

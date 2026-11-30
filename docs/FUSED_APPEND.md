# Fused CUDA KV-cache append

Validated on T4 by job 3915: all 24 CTest checks, 18 workers and 1188 growing-prefix
oracle comparisons passed. Median 33-step update-plus-decode speedups were
1.135–2.300× versus Torch append and 1.276–2.161× versus full-prefix repacking.
See RUN_3915.md for trial variation, raw evidence and measurement limits.
Job 3913 separately validated the original Torch indexing append.

```python
append_kv_(cache, key_chunk, value_chunk, backend='cuda')
```

The existing default backend='torch' is retained. Both backends share all input
contracts, capacity validation, mutable cache semantics and stream requirements
from APPEND_CACHE.md. The CUDA path requires CUDA FP32 tensors and a rebuilt
ABI 4 shared library in this checkout. Job 3915 validated ABI 3; job 3937 validated the completion
pass ABI 4 paths. Old libraries are explicitly rejected on load.

One block handles an incoming KV-head/token row, with 128 threads copying both K
and V across dimensions. Each thread resolves the physical row through the same
factory-owned reversed page table. Independent 64-bit input strides allow sliced,
transposed and broadcast K/V views without contiguous copies. There are no Torch
index tensors or intermediate GPU allocations in the CUDA append call. Python,
ctypes and allocator-lifetime recording still contribute host overhead. This fuses
the two cache writes; attention remains a separate operation.

The C ABI checks pointers, head/dimension/capacity limits, active-prefix bounds,
page-table stride and nonnegative source strides before launch. It preserves the
calling CUDA device and uses PyTorch's current stream. Metadata advances after a
successful enqueue, not after synchronization. Runtime device errors may surface
later; discard the cache after such an error. Private tables/storage must not be
modified or aliased as append inputs. Calls sharing a cache must be serialized,
and cross-stream producers/consumers must insert normal waits.

## Validation and experiment

All six local CPU CTest groups pass, including backend rejection on CPU, preserved
cache contents, balanced measurement rotation, invalid result rejection and the
mocked COOK submit/snapshot/fetch workflow. The local machine did not compile CUDA; job 3915 subsequently built and tested
the ABI 3 bridge on COOK.

The new mandatory fused_append_gpu group adds:

- Exact K/V roundtrips with independently strided sources, dimensions 1, 7, 33,
  128, 256 and 3, and KV head counts through 32.
- Prefixes 1, 15, 16, 17, 31, 32, 33, 64 and 65, stable storage pointers, and
  side-stream appends/decodes queued before a final wait. Attention outputs use
  the CPU FP64 oracle with atol=2e-5 / rtol=2e-3.
- A multi-page append filling capacity 8192 from stride-zero broadcast views,
  overflow rejection with preserved storage, and explicit producer/consumer waits.
- Native scalar-contract rejection before launch.

The full GPU build has 24 CTest groups/cases: six CPU/tooling groups, sixteen
native attention cases and two adapter GPU groups. No sanitizer/counter profiling
is requested by this job.

```bash
bash scripts/cook.sh fused t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

fused-append.sbatch requests one T4, four CPUs, 8 GiB and 15 minutes using the
existing Torch modules. It freezes sources, records environment and library hashes,
rebuilds, runs CTest, then invokes append_benchmark.py --fused. Evidence is written
to results/cook-JOB/fused-append-sweep, separate from the original append study.
Failures/timeouts stop the study and preserve available raw evidence.

The fresh comparison includes append_cuda, append_torch and repack in each
worker. It uses the same three shapes, seeds 6100–6105, 33 one-token updates,
resident inputs, fixed split-8, reusable decode workspace and synchronized
host-wall sequence timing as job 3913. Initial cache preparation is excluded;
update allocations, dispatch and the final GPU wait are included. Every path gets
one full-sequence warmup. Three cyclic measurement orders each occur twice.
Each append backend checks all 33 prefixes independently before timing, for
1188 expected oracle comparisons across 18 workers. There are 54 path measurements;
final outputs from all warmups and measured sequences are also validated.

Compare all three paths within this fresh allocation. Do not attribute a timing
difference from historical job 3913 solely to the kernel. Report timing ranges,
paired outcomes, allocation policies and misses. This is not an append-only kernel
microbenchmark or full-model speedup, and no improvement is assumed.

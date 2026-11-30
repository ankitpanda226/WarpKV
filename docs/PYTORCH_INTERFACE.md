# PyTorch eager interface and matched SDPA math experiment

Status: the eager tensor adapter, CUDA C ABI, shared-kernel refactor and benchmark
are implemented locally. GPU compilation, current-stream execution and framework measurements were
subsequently validated by job 3872. All 22 checks and all 36 worker trials
passed; see RUN_3872.md for audited timing and preparation costs.

## Interface

The adapter uses a small CUDA shared library, not LibTorch C++ headers or a JIT
extension. PyTorch owns allocations; Python passes tensor pointers and its current
CUDA stream through ctypes. Both the standalone executable and bridge compile
the same attention_kernels.cuh implementation. No data is copied through CPU in
the decode call. Native launches are asynchronous, preserve the calling device,
and return immediate launch errors. GPU errors may surface at synchronization.

```python
import torch
from warpkv_torch import pack_kv, paged_decode, make_workspace

key = torch.rand(2, 513, 64, device='cuda', dtype=torch.float32)
value = torch.rand_like(key)
query = torch.rand(8, 64, device='cuda', dtype=torch.float32)
cache = pack_kv(key, value)              # Explicit preparation, not timed decode.
output = paged_decode(query, cache)     # tokens-v1 selects a split count.
workspace = make_workspace(query, cache, splits=8)
output = paged_decode(query, cache, splits=8, workspace=workspace)
```

Add the repository's python directory to PYTHONPATH. Build with ENABLE_CUDA=ON
and ENABLE_TORCH_BRIDGE=ON. WARPKV_LIBRARY selects the resulting shared library;
its default is build-torch/libwarpkv_cuda.so. Set it before the first decode
call; the loaded library is cached. ABI version 4 is now checked on load; rebuild the bridge after updating.
Job 3872 validated version 1. Version 2 permits a reserved page-table stride
larger than the active prefix; job 3913 validated it and incremental append.
Version 3 added fused append, validated by job 3915. Version 4 adds FP16, ring
eviction and native batching, validated by job 3937. See CACHE_FEATURES.md.
See APPEND_CACHE.md, RUN_3913.md and FUSED_APPEND.md.

Input shapes are query [query_heads,dim] and dense K/V [kv_heads,tokens,dim].
FP32, one query per head and the existing shape limits are supported. KV heads
must divide query heads. pack_kv creates a reversed, in-bounds int32 page table
and independent padded physical storage. Private cache internals are opaque
and must not be modified. There is no arbitrary page-table-input API yet.
Query tensors must be contiguous, on the same CUDA device as the cache and
without requires_grad. The adapter is inference-only, with no CPU decode,
autograd formula, dispatcher registration, torch.compile or CUDA Graph support.

Workspace reuse overwrites the previous returned output. Concurrent use of one
workspace must be serialized by the caller. Cross-stream data dependencies follow
normal PyTorch rules: wait for producing streams before consuming tensors. The
adapter records tensor stream use to preserve allocator lifetimes; it does not
insert producer/consumer waits. Tests exercise a non-default stream and default
per-call output independence. CPU pack/unpack is supported for layout testing.

## Dedicated COOK run

From the local WarpKV Terminal:

```bash
bash scripts/cook.sh torch t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

This freezes an immutable snapshot and submits torch.sbatch: one T4, four CPUs,
8 GiB host RAM and a 15-minute limit. config/torch_modules.sh loads CUDA 12.6.3,
CMake 3.31.10, Ninja 1.13.0 and pytorch-r580/2.13-cu126. It avoids the ordinary
python/3.10 environment. No package installation or shared-software modification
is required. All imports, compilation, GPU queries and workloads run in Slurm.
CUDA_VISIBLE_DEVICES is never overridden.

The job records actual Torch/Python/CUDA versions, device, supported architectures,
source hashes, bridge linkage and binary hash. With the expected Torch module,
job 3872 ran 22 groups/cases: five CPU/tooling groups, sixteen native CUDA
cases and the adapter GPU group. The current suite adds append protocol and
fused append GPU groups (24 total), validated by job 3915. The latter validates four split counts for MHA,
GQA, MQA, ragged dimensions, page boundaries and a side stream, plus SDPA outputs.
The existing standalone path is retested after extracting the shared kernel header.
No sanitizer or hardware-counter profiling is requested by this job.

## Matched comparison

Six workloads `(query_heads,kv_heads,tokens,dim)`:

```
1,1,1,1       8,8,17,33       8,2,129,64
16,4,513,128  32,8,2048,64    8,1,8192,256
```

Each uses six independent processes, seeds 5001–5006, with three cyclic starting
orders each represented twice. Expected totals: 36 processes, 108 samples and
18 summaries. Each process validates every fixed WarpKV split against an
independent CPU FP64 dense reference, then measures these three paths:

- warpkv_eager: the tensor adapter allocates output and scratch per invocation.
- warpkv_preallocated: the same adapter with reusable output/scratch.
- torch_sdpa_math: explicit PyTorch SDPA MATH backend, FP32 inputs, TF32 disabled,
  dropout=0 and is_causal=False. Native enable_gqa is used when query/KV counts
  differ. Dense inputs contain exactly the same FP32 values as the paged cache.

A single decode query attends all valid cached tokens. is_causal=True would not
express this prefix semantics for an upper-left 1-by-T mask, so it is false.
The backend restriction is selected outside the timed loop. This is not a
FlashAttention or cuDNN-attention comparison, and it does not establish PyTorch's
best available production backend.

Dense H2D transfer and page-packing costs are recorded separately using host-wall
intervals with synchronization. These preparation intervals include allocations
and Python dispatch, not only DMA time. Input generation and CPU reference are excluded.
Prepared inference timing uses five warmups and twenty iterations for every path.
CUDA-event elapsed time per invocation and synchronized host-wall average are
both retained. CUDA events across Python loops include GPU idle gaps between host
launches; these are not isolated kernel instruction timings. Eager output and
internal backend allocations remain inside their invocation; preallocated reuse
is a separately labeled lower-overhead interface, not an unlabeled advantage.
Math SDPA's internal GQA expansion/temporary allocations are part of that API call.

All outputs are checked against the CPU reference with atol=2e-5 / rtol=2e-3.
The manifest, raw command/result/stderr files, preparation metrics, trial CSVs and
median/quartile/range summaries are saved under torch-sweep/. The explicit frozen
selector and actual splits are recorded. Failures and 240-second timeouts retain
partial evidence and stop the run; nothing is silently skipped or retried.
Do not infer GQA-over-MHA speedup across different workload shapes, compare these
T4 adapter results with historical GTX latencies as a kernel improvement, or
claim an end-to-end model speedup. CPU reference, layout preparation, precision,
backend and allocation policies must accompany any performance claim.

## Local validation and references

All five local CPU CTest groups passed, including real pack/unpack and contract
tests using locally installed CPU Torch 2.2.2, plus framework-independent runner
fixtures for shapes, precision/backend settings, rotation, aggregation and failed
process/timeout evidence. The local Torch version lacks the modern SDPA selector;
those CPU tests do not claim to execute the CUDA bridge or SDPA benchmark.
Job 3872 subsequently validated the remote module and its runtime APIs.

Current official API references consulted:

- https://docs.pytorch.org/docs/stable/generated/torch.cuda.current_stream.html
- https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html
- https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html

Version-specific 2.13 documentation could not be retrieved in this session;
compatibility with the installed COOK 2.13.0+cu126 module was subsequently
established by job 3872.

# Incremental append-only cache

Validated by job 3913: all 22 tests, 18 worker processes and 594 growing-prefix
oracle checks passed. Append is slower for the short tested prefix and modestly
faster by median for the two larger cases. See RUN_3913.md for measurements and
variation. These results are separate from prepared-cache measurements in RUN_3872.md.

```python
from warpkv_torch import empty_kv_cache, append_kv_, paged_decode, pack_kv

cache = empty_kv_cache(kv_heads=2, dim=64, capacity=1024, device='cuda')
append_kv_(cache, key_chunk, value_chunk)  # [2, new_tokens, 64], CUDA FP32
output = paged_decode(query, cache)      # [query_heads, 64]
# Alternatively, reserve while packing an existing nonempty prefix:
cache = pack_kv(key_prefix, value_prefix, capacity=1024)
```

The cache is mutable, represents one sequence and is not a branching/persistent
cache. Append returns the same object and advances its active token count after
enqueueing writes. Capacity is fixed and at most 8192 tokens. Storage rounds up
to 16-token pages; kv_bytes reports allocated physical K/V payload including
unused reserved rows. Appending beyond the requested capacity is rejected even
when the final physical page has padding. Decode rejects empty caches.

The reversed page table covers the full reservation. Append computes physical
rows for new logical positions and uses Torch index_copy_ to write only those
K/V rows; existing tokens and storage/table pointers stay fixed. Temporary index
and possible input-contiguity allocations remain part of append. This is an eager
Torch implementation, not a specialized fused CUDA append kernel.

All shape, dtype, device, inference-only and capacity checks precede writes.
Rejected input contracts preserve storage and token count. Runtime/device failures
are not transactional: discard a cache after such a failure. Private fields must
not be modified. Appends and decodes sharing one cache must be serialized. Use
normal PyTorch stream waits across producers/consumers; allocator stream recording
does not insert those waits. Prefix eviction and variable-length batching are now available through the
separate APIs in CACHE_FEATURES.md. There is no resizing, rollback or graph/autograd support.

Job 3913 validated ABI 2, which treats pages as the full table row stride,
which can exceed ceil(active_tokens/16). Rebuild the shared library; the wrapper
now requires ABI 4, which adds an optional fused append entry point.
Older ABI 1/2/3 libraries are rejected. Job 3915 validated the fused path; see
FUSED_APPEND.md and RUN_3915.md. The default append backend remains Torch.
With automatic splits, growing past token 1 or 32 changes the selected workspace
size. Recreate the workspace or explicitly use a fixed split count for reuse.

## Local checks and GPU validation

CPU tests exercise empty caches, exact roundtrips after prefixes 1, 15, 16, 17,
31, 32, 33, 64 and 65; chunked/noncontiguous input; reserved initial packing;
fixed storage pointers; and invalid capacity, shape, dtype and gradient inputs.
The expanded GPU test covers those prefixes for MHA, GQA and MQA with all four
fixed split counts plus automatic selection against the independent CPU FP64
oracle, on a non-default stream. It also retains the previous adapter checks.
GPU tests require CUDA and cannot silently skip.

From the local WarpKV directory:

```bash
bash scripts/cook.sh append t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

append.sbatch uses the existing Torch module setup and a one-GPU, four-CPU, 8 GiB,
15-minute Slurm allocation. It records sources, environment and bridge hashes,
rebuilds the current ABI 4 library, and runs the full CTest suite (now 27 groups/cases with completion-pass checks). It then runs
scripts/append_benchmark.py, retaining command, stdout, stderr and exit records
plus a progress manifest under results/cook-JOB/append-sweep. Failures stop the
run without retries; timed-out workers retain partial output.

## Separate append/repack experiment

Three shapes (query heads, KV heads, initial tokens, dimension):
(8,2,15,64), (16,4,513,128), (8,1,2048,256). Each has six independent worker
processes, seeds 6100–6105, for 18 processes and 36 path measurements. Every worker
adds 33 single tokens and checks every growing-prefix output against the CPU
oracle outside timing. Input Q/K/V data are already on the GPU.

Both paths use fixed split-8 and the same reusable output/scratch workspace:

- append: reserve the full final capacity, append one token, then decode.
- repack: pack the complete new dense prefix each step, then decode.

Initial cache packing/allocation is excluded for both paths. Each path gets one
full-sequence warmup. Measurement order alternates across trials, three in each
order. Synchronized host-wall time covers all 33 updates and decodes, including
Python dispatch, update/index/packing allocations and the final GPU wait. Final
outputs from warmups and measured sequences are checked again. This measures an
update-plus-attention pipeline on resident synthetic data, not isolated kernel
latency, token generation, H2D transfer or a full language model. The append path
holds its full reserved capacity; the repack path allocates for each prefix, so
memory allocation policies differ explicitly. No speedup is assumed.

Prefix eviction/refill is validated by job 3937; see CACHE_FEATURES.md.

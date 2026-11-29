# Grouped-query paged decode — initial implementation

WarpKV now accepts separate query and KV head counts. This adds inference
semantics and reduced KV allocation; job 3837 validated the new CUDA paths.
It does not implement model training, uptraining, quantization or framework bindings.

The terminology follows [Ainslie et al., GQA (2023)](https://arxiv.org/abs/2305.13245):
query heads can share fewer KV heads. Equal counts give the existing multi-head
case; one KV head gives multi-query attention. No model-quality claims from that
paper are claimed for this standalone kernel experiment.

## Interface and mapping

```bash
./build-gpu/warpkv 8 513 64 --kv-heads 2
./build-gpu/warpkv 8 513 64 --kv-heads 1 --splits auto
```

Positional HEADS means query heads. `--kv-heads` defaults to HEADS, preserving
the original MHA behavior. KV heads must be positive, no greater than query
heads, and divide the query head count exactly. Query head q reads KV head
`q / (query_heads / kv_heads)` using contiguous groups. The page table and
physical storage are allocated per KV head; queries, outputs and split scratch
remain per query head. Limits remain 32 query heads, 8192 tokens and dimension 256.

Each warp still computes one query head/split. Warps sharing a KV head do not
explicitly share register/shared-memory loads. This is an initial GQA path,
not an optimized grouped-reuse kernel. CUDA cache behavior is not profiled.

The double-precision CPU oracle computes dense attention from the shared cache.
Local known-answer tests check two KV groups and MQA. A separate layout check
expands canonical KV data into a full MHA cache and requires exactly identical
CPU-reference results, including reversed physical paging across a page boundary.
Invalid group ratios are rejected before GPU access.

## Storage accounting and CSV version

CSV adds `kv_heads` and `kv_cache_bytes`; the benchmark manifest is schema 2.
K+V allocation is `2 * kv_heads * ceil(tokens/16) * 16 * dim * sizeof(float)`.
It includes page padding and excludes queries, outputs, page tables and scratch.
Scratch remains `query_heads * splits * (dim+2) * sizeof(float)`.

Summaries retain KV head count in their grouping keys so layouts with otherwise
identical shapes cannot be merged. They record actual K+V bytes, the theoretical
full-MHA allocation and its ratio to the actual allocation. That storage ratio
is arithmetic, not a measured speedup or a total-device-memory reduction claim.

Existing schema-1 CSVs and evidence are preserved unchanged. Use their historical
source version or fetched source snapshot to re-audit old runs; the new parser
intentionally rejects older headers rather than interpreting them as GQA data.

## Allocated validation plan

Job 3837 ran 19 CTest checks: three CPU/tooling groups and
sixteen GPU cases. Five added cases exercise GQA, MQA with empty splits, page
boundaries, longer contexts and the existing auto selector. Compute Sanitizer
memcheck covers 8 query / 2 KV heads with 17 tokens and dimension 33, and
8 query / 1 KV head with one token and dimension 256. Existing default-MHA
correctness cases remain in the suite.

The `--profile gqa` runner uses these tuples `(query_heads,tokens,dim,kv_heads)`:

```
1,1,1,1         8,17,33,8       8,17,33,2       8,17,33,1
8,129,64,8      8,129,64,2      16,513,128,4    32,2048,64,8
32,129,64,1     8,8192,256,1    16,1,256,1      4,65,7,2
```

Twelve workloads × four processes × four split choices give 48 processes,
192 samples and 48 summary rows. All input seeds, rotated starting orders,
KV counts, raw commands/errors and byte counts are retained. Outputs are under
`gqa-sweep/`. Timing still includes decode+merge after three warmups and twenty
CUDA-event iterations; generation, allocation, transfer and CPU reference are
excluded. A failed trial preserves evidence and stops the sweep.

MHA controls use independently generated KV layouts, not a GPU materialization
of identical GQA data. Do not treat their latency ratios as matched-input
GQA-versus-MHA speedups. Split comparisons within a workload use identical data.
The frozen tokens-v1 selector is unchanged; its performance validation on MHA
does not establish GQA policy quality. The GQA sweep compares all fixed splits.
No vendor attention baseline or end-to-end inference benchmark is included.

## Status

CPU reference/options tests, expanded-cache equivalence, storage accounting,
KV-aware aggregation and failure-evidence tests pass locally. Job 3837 subsequently passed
all 19 tests and both memory checks. Its 48 processes, 192 samples and 48
summary rows were audited, including all KV byte counts. See RUN_3837.md for
timing scope, storage comparisons and limitations.

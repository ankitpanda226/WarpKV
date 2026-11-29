# Fixed token-based split selection — tokens-v1

This experimental rule was frozen after auditing job 3797 and before measuring
the new workload set. It depends only on logical token count, not on measured
latency, GPU occupancy, head count or head dimension:

- 1 token: split-1;
- 2–32 tokens: split-4;
- 33–8192 tokens: split-8.

Job 3797 observed split-4 wins at 17 tokens and split-8 wins at 129 tokens and
above. The threshold of 32 is a hypothesis within an unmeasured interval, not
an established optimum. Token counts 2,7,15,16,18,31,32,33,63,64,65,127 and
larger fresh shapes deliberately test this generalization. Other split counts
may win, and the four choices do not establish the best possible kernel design.

## CLI behavior

```bash
./build-gpu/warpkv 8 513 64 --splits auto
./build-gpu/warpkv 8 513 64 --splits 4
./build-gpu/warpkv 8 513 64 --splits all
```

`all` remains the default. Auto and explicit modes validate and time only the
requested candidate, using the same CPU reference and NaN-poisoned buffers.
Selection occurs before allocation/timing. CSV exposes the actual numeric split
count; auto mode also records `split_policy=tokens-v1` and its choice on stderr.
Numeric modes are restricted to 1,2,4,8. `--order` still sets the comparison
rotation, without changing which candidate a single-candidate mode executes.
Both device kernel implementations are unchanged.

## Fresh evaluation

Job 3826 ran 14 CTest checks, including the three auto branches and an explicit
split choice. Existing memchecks remained enabled. The benchmark ran all four
candidates on 16 new `(heads,tokens,dimension)`
workloads, with four process trials each, balanced starting orders and varied
inputs: 64 processes, 256 samples and 64 summary rows.

```
2,1,17       1,2,16       4,7,31       8,15,64
2,16,33      4,18,128     16,31,64     8,32,129
4,33,64      16,63,128    2,64,256     8,65,96
16,127,64    4,255,128    16,1024,32   2,4097,128
```

There is no exact shape overlap with the 16 workloads from job 3797. The
manifest stores the frozen policy text and `shape_profile=heldout-v1`. Outputs
are under `splitkv-heldout/`. The standalone runner's `--profile training`
option retains the older workload set; the batch explicitly requests heldout.

Evaluate the policy by comparing its selected candidate's median with the
lowest custom median for each shape. Report choice counts, latency ratios,
timing spread and scratch costs, plus comparisons against always split-8 and
split-1. This uses all-candidate timing distributions; it does not measure a
separate auto-mode timing distribution, CPU selection overhead, or end-to-end
inference latency. Keep v1 frozen if these results motivate a new rule, and use
another fresh set to assess that rule. There is no vendor-library comparison.

Status: job 3826 compiled and passed all 14 tests, including the four new GPU
paths. Both memchecks passed. The audited fresh profile completed 64 processes
and 256 samples; the rule chose the lowest median on 13/16 workloads, with a
1.09% geometric-mean latency gap to the best measured choices. See RUN_3826.md
for misses and limits. This fresh set is now consumed; tokens-v1 stays frozen.

# COOK professor-guide review — November 29, 2026

## Sources and scope

Read both user-supplied PDFs completely through text extraction; visually checked
the relevant rules, SSH and troubleshooting pages. This review treats the PDFs
as operating guidance for the already authorized CUDA projects. Their examples
are not requests to download models, create keys, run programs or contact staff.
No remote command, GPU submission, shared-software modification or message to
another person was performed for this review.

Source fingerprints:

- `COOK_Student_Guide_2026-11(1).pdf`: `bc4be3cfc7eda212a18acaea26ab6d2725ed6acdd617d68dc3abf4bb066c78ac`
- `Cook GPU Cluster Quick Guide.pdf`: `90e201ce4b5fed3a9e3e66cafafc79429bdc26e3ec7a18f7b467799990c20c25`

The Student Guide explicitly says updated 11 November 2026; the Quick Guide has
no verified edition date. Live module/GPU behavior is separately documented in
COOK_ENVIRONMENT.md and the downloaded job reports. Resource counts in the
Student Guide are dated inventory snapshots, not proof of current availability.

## Review against our implementation

| Guide guidance | Source pages | Current project behavior |
| --- | --- | --- |
| Run CPU/GPU computation through Slurm; login node is for preparation/submission | Student pp. 1, 3, 6; Quick p. 6 | CUDA compilation, numerical references, tests and benchmarks are inside batch allocations; analysis/code editing are local. Login-side work is metadata, transfer and source snapshot preparation. |
| Let Slurm select nodes; no direct SSH to compute nodes | Student p. 3; Quick p. 6 | SSH targets cook.cs.umass.edu only. Documented node exclusions constrain scheduling without directly connecting to nodes. |
| Keep assigned GPU visibility unchanged | Student p. 13; Quick p. 7 | No CUDA_VISIBLE_DEVICES override. Device indices in applications are logical visible-device indices. Node-level nvidia-smi may report unassigned devices; it is diagnostic, not permission to use them. |
| One process, only resources actually used | Student p. 3; Quick pp. 3, 6 | --ntasks=1 everywhere. TensorForge/WarpKV use one GPU; CollectiveForge allocates and uses two for the multi-device collective. |
| Two-hour maximum, request only needed time | Student pp. 3, 12 | All current scripts request 15 minutes and terminate after their sequential workload. No idle interactive allocations are used. |
| Initialize shell/modules in every job | Student pp. 5, 8, 13; Quick p. 7 | Each script sources /etc/profile and its checked-in module setup inside the allocation. Setup now explicitly keeps nounset disabled until modules finish, then enables strict unset-variable checking for project commands. |
| Bound numerical-library CPU threads | Student p. 9 example | Batch scripts now set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to the requested CPU count. |
| Do not modify shared software or stack Python environments | Student pp. 4–5; Quick pp. 3, 6 | Modules are purged first; only one Python module is loaded. CUDA/CMake/Ninja are tool modules. Shared NCCL headers/library are read directly, never modified. |
| Save in own home/assigned storage | Student p. 4 | Remote source and results use ~/gpu-projects/PROJECT, not shared /nfs/opt or unassigned project storage. |
| Verify output as well as scheduler status | Student pp. 8, 12 | Saved exit status, CPU/GPU correctness checks, manifests and raw benchmark rows are inspected after download. A submitted/COMPLETED job is not treated as a performance claim by itself. |

## Resource selection

The Student Guide (pp. 1–3, 11–12) prefers GTX whenever it meets the workload's
needs; T4/RTX are scarce. This is a resource preference, not a ban on those
partitions. We should not default to scarce hardware without a concrete reason.

- WarpKV retains gtx as its default; its validated first job ran there.
- TensorForge began on gtx. Its later T4 experiments followed documented NVML/
  CUDA failures on cook033/cook034, and shape-v1 is specifically evaluated with
  T4 data. The planned Tensor Core milestone needs Tensor Core-capable hardware;
  it should request one T4 rather than RTX when T4 meets those requirements.
- CollectiveForge's two-GPU GTX attempts failed due to documented NVML/CUDA
  initialization issues on cook033/cook034. Its two-T4 job passed. T4 remains a
  documented workaround; reconsider GTX after administrators resolve the issue.
- Exclusions are temporary and site-specific. The prepared administrator report
  remains unsent; share the job IDs and exact error lines with course staff when
  requesting assistance. Do not attempt driver resets or visibility overrides.

We will keep waits normal, avoid duplicate submissions, cancel obsolete jobs,
and avoid allocating a GPU while editing locally. No new run is needed solely
to recheck these guide-related shell changes.

## Clarifications and differences between guides

1. **SSH keys:** Quick Guide pp. 1–2 explicitly labels them optional/recommended.
   This resolves our earlier uncertainty about basic key setup. It does not
   require recreating a key or changing the user's chosen password workflow,
   and neither PDF explicitly states a policy for AI-assisted account access.
2. **Model files:** Quick Guide pp. 4–6 shows per-home downloads. Student Guide
   pp. 2, 4 and 10–11 directs students to centrally provided /nfs/opt/models.
   These CUDA projects require no model downloads. If later needed, inspect
   central files first and follow the Student Guide's avoid-duplicate guidance.
3. **Example software:** llama.cpp/PyTorch modules in model examples do not
   replace the native CUDA compiler environment used by our custom kernels.
   The actual CUDA/CMake/Python/NCCL paths are backed by module inspection and
   successful job artifacts. Do not copy inference-example module names into
   unrelated native CUDA jobs just because they use the same partition.
4. **Node/GPU snapshots:** Inventory numbers and examples are not live health
   checks. Preserve exact current failures and let staff investigate affected
   devices, including when a single-GPU application succeeds but NCCL's
   broader NVML discovery fails.

## Changes and validation

Updated all three cook.sbatch files to use explicit `set +u` for profile/module
initialization, enable `set -u` afterward, and bound CPU-library threads to
SLURM_CPUS_PER_TASK. Existing job guards, GPU requests, source manifests and
no-visibility-override behavior remain in place. Shell syntax checks and local
CTest reference/workflow checks are used to verify these edits. The revised
batch initialization is not yet executed on COOK; historical measurements apply
to their original preserved source snapshots.

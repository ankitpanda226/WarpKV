# Validation status — November 29, 2026

## Verified locally

- CMake CPU Debug configure/build with AppleClang 21.0.0.
- CTest CPU reference suite: passed.
- Bash syntax for setup, sync and Slurm scripts: passed.
- Direct invocation of cook.sbatch without SLURM_JOB_ID: rejected.
- Sync, immutable submission snapshot, sbatch invocation and result fetch: passed against a
  temporary local SSH/Slurm test double using real rsync and tar, including
  repository paths containing spaces.
- Invalid partition input: rejected before connecting.

## COOK configuration

User-supplied module and partition output confirmed cuda/12.6.3,
cmake/3.31.10, ninja/1.13.0 and python/3.10.21. config/modules.sh now loads
these exact module names. gtx is the reported default partition; each partition
has a two-hour maximum. See COOK_ENVIRONMENT.md for the evidence boundaries.

The selected workflow uses the user's password-authenticated Terminal:
code locally, upload a source snapshot, submit via Slurm, download results,
and analyze locally. No SSH key is required. The assistant does not authenticate
to COOK or receive passwords.

## Pending on COOK

The local session has no CUDA compiler or NVIDIA GPU. GPU source has been
written and reviewed but has not been compiled, correctness-tested or timed.
Loading the listed modules and compiler compatibility still require the first
allocated smoke job. No actual jobs have been submitted from these repositories.

Only mark GPU correctness and performance verified after inspecting job exit
status, test output and benchmark CSV. Advanced roadmap features listed in the
README remain unimplemented.

## Snapshot workflow correction — November 29, 2026

The first TensorForge COOK run exposed a basename assumption in the workflow
test: remote snapshots have timestamped directory names. Project identity now
comes from config/project-name instead. Each project's workflow regression
fixture executes from a timestamped folder with spaces in its parent path.
The correction is shared across all three projects.

# Validation status — November 27, 2026

## Verified locally

- CMake CPU Debug configure/build with AppleClang 21.0.0.
- CTest CPU reference suite: passed.
- Bash syntax for setup, sync and Slurm scripts: passed.
- Direct invocation of cook.sbatch without SLURM_JOB_ID: rejected.
- Sync, immutable submission snapshot, sbatch invocation and result fetch: passed against a
  temporary local SSH/Slurm test double using real rsync and tar, including
  repository paths containing spaces.
- Invalid partition input: rejected before connecting.

## Pending on COOK

SSH reached cook.cs.umass.edu but noninteractive authentication failed with
Permission denied (publickey,gssapi-keyex,gssapi-with-mic,password,keyboard-interactive).
The local session has no CUDA compiler or NVIDIA GPU. GPU source has been
written and reviewed but has not been compiled, correctness-tested or timed.

config/ssh_config contains the recovered hostname/account. config/modules.sh
is intentionally empty until actual COOK module names can be inspected. No
remote files were changed, Slurm jobs submitted or starter directories deleted.

After authentication works, run scripts/cook.sh inspect, configure module
loads, submit the smoke job and fetch its results. Only then mark CUDA build,
GPU correctness and measured performance as verified. Advanced roadmap features
listed in README.md remain unimplemented.

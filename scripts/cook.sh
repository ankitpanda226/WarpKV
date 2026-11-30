#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# A queued job runs from a timestamped snapshot, not the local repo directory.
PROJECT=$(cat "$ROOT/config/project-name")
case "$PROJECT" in TensorForge|WarpKV|CollectiveForge) ;; *) echo 'Invalid project identity' >&2; exit 2;; esac
REMOTE="gpu-projects/$PROJECT"
SSH=(ssh -F "$ROOT/config/ssh_config" cook-gpu)
# rsync parses quotes in -e itself; shell-style backslash escaping is not
# supported by macOS openrsync. Double quotes preserve paths with spaces.
RSH="ssh -F \"$ROOT/config/ssh_config\""
ACTION=${1:-help}
case "$ACTION" in
  inspect)
    "${SSH[@]}" 'hostname; command -v sbatch; command -v rsync; module avail 2>&1; sinfo -o "%P %a %l %G"; if [ -d ~/gpu-projects ]; then ls -la ~/gpu-projects; fi'
    ;;
  sync)
    "${SSH[@]}" "mkdir -p $REMOTE"
    rsync -az -e "$RSH" --exclude='.git/' --exclude='build*/' --exclude='results/' --exclude='runs/' --exclude='__pycache__/' --exclude='*.pyc' \
      "$ROOT/" "cook-gpu:$REMOTE/"
    ;;
  submit|torch|append|fused|sanitize|features)
    DEFAULT_PARTITION=gtx
    BATCH=cook.sbatch
    if [[ "$ACTION" == torch ]]; then DEFAULT_PARTITION=t4; BATCH=torch.sbatch; fi
    if [[ "$ACTION" == append ]]; then DEFAULT_PARTITION=t4; BATCH=append.sbatch; fi
    if [[ "$ACTION" == fused ]]; then DEFAULT_PARTITION=t4; BATCH=fused-append.sbatch; fi
    if [[ "$ACTION" == sanitize ]]; then DEFAULT_PARTITION=t4; BATCH=sanitizer.sbatch; fi
    if [[ "$ACTION" == features ]]; then DEFAULT_PARTITION=t4; BATCH=features.sbatch; fi
    PARTITION=${2:-$DEFAULT_PARTITION}
    [[ "$PARTITION" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid partition' >&2; exit 2; }
    bash "$0" sync
    # Freeze a separate source snapshot before queueing. Subsequent syncs cannot alter it.
    "${SSH[@]}" bash -s -- "$REMOTE" "$PARTITION" "$BATCH" <<'REMOTE_SCRIPT'
set -euo pipefail
project=$1
partition=$2
batch=$3
run="$project/runs/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$run"
tar -C "$project" --exclude='./runs' --exclude='./results' --exclude='./build*' --exclude='__pycache__' --exclude='*.pyc' -cf - . | tar -C "$run" -xf -
cd "$run"
echo "Source snapshot: $PWD"
sbatch --partition="$partition" "$batch"
REMOTE_SCRIPT
    ;;
  status) "${SSH[@]}" 'squeue -u "$(id -un)"; sacct -S today --format=JobID,JobName,State,Elapsed,ExitCode' ;;
  fetch)
    mkdir -p "$ROOT/results/remote"
    rsync -az -e "$RSH" --exclude='build*/' "cook-gpu:$REMOTE/runs/" "$ROOT/results/remote/"
    ;;
  *) echo 'Usage: scripts/cook.sh {inspect|sync|submit [partition]|torch [partition]|append [partition]|fused [partition]|sanitize [partition]|features [partition]|status|fetch}'; exit 2 ;;
esac

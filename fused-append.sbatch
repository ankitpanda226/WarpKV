#!/usr/bin/env bash
#SBATCH --job-name=warpkv-fused-append
#SBATCH --nodes=1
#SBATCH --partition=t4
#SBATCH --exclude=cook033,cook034
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
set -eo pipefail
set +u
: "${SLURM_JOB_ID:?Submit via sbatch; no workloads on the login node}"
. /etc/profile
cd "${SLURM_SUBMIT_DIR:?}"
RUN="$PWD/results/cook-$SLURM_JOB_ID"
mkdir -p "$RUN"
exec > >(tee "$RUN/run.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit-code.txt"' EXIT
source config/torch_modules.sh
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
unset CUDA_LAUNCH_BLOCKING
export WARPKV_LIBRARY="$PWD/build-torch/libwarpkv_cuda.so"
date -u +%FT%TZ > "$RUN/start-utc.txt"
module list > "$RUN/modules.txt" 2>&1
nvcc --version > "$RUN/nvcc.txt"
srun --ntasks=1 nvidia-smi > "$RUN/gpus.txt"
find kernels include python tests scripts config CMakeLists.txt cook.sbatch torch.sbatch append.sbatch fused-append.sbatch -type d -name __pycache__ -prune -o -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > "$RUN/source-sha256.txt"
srun --ntasks=1 python3 - <<'PY' > "$RUN/torch-environment.json"
import json,sys,torch
print(json.dumps(dict(python=sys.version,executable=sys.executable,torch=torch.__version__,torch_cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),arch_list=torch.cuda.get_arch_list(),device=torch.cuda.get_device_name(0)),indent=2))
PY
cmake -S . -B build-torch -DENABLE_CUDA=ON -DENABLE_TORCH_BRIDGE=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native -DPython3_EXECUTABLE="$(command -v python3)" 2>&1 | tee "$RUN/configure.txt"
cmake --build build-torch --parallel "$OMP_NUM_THREADS" 2>&1 | tee "$RUN/build.txt"
ldd "$WARPKV_LIBRARY" > "$RUN/bridge-libraries.txt"
sha256sum "$WARPKV_LIBRARY" > "$RUN/bridge-sha256.txt"
srun --ntasks=1 ctest --test-dir build-torch --output-on-failure 2>&1 | tee "$RUN/tests.txt"
srun --ntasks=1 python3 scripts/append_benchmark.py --fused --output "$RUN/fused-append-sweep" 2>&1 | tee "$RUN/fused-append-progress.txt"
date -u +%FT%TZ > "$RUN/end-utc.txt"

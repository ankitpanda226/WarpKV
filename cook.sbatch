#!/usr/bin/env bash
#SBATCH --job-name=warpkv-sweep
#SBATCH --nodes=1
#SBATCH --exclude=cook033,cook034
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

set -eo pipefail
# Keep profile/Lmod initialization compatible with the professor guide.
set +u
: "${SLURM_JOB_ID:?Submit via sbatch; no workloads on the login node}"
. /etc/profile
cd "${SLURM_SUBMIT_DIR:?}"
RUN="$PWD/results/cook-$SLURM_JOB_ID"
mkdir -p "$RUN"
exec > >(tee "$RUN/run.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit-code.txt"' EXIT
source config/modules.sh
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
command -v nvcc >/dev/null || { echo 'nvcc missing: configure config/modules.sh with verified COOK module names'; exit 1; }
date -u +%FT%TZ > "$RUN/start-utc.txt"
module list > "$RUN/modules.txt" 2>&1 || true
nvcc --version > "$RUN/nvcc.txt"
cmake --version > "$RUN/cmake.txt"
srun --ntasks=1 nvidia-smi > "$RUN/gpus.txt"
srun --ntasks=1 nvidia-smi topo -m > "$RUN/topology.txt"
find kernels include tests scripts config CMakeLists.txt cook.sbatch -type d -name __pycache__ -prune -o -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > "$RUN/source-sha256.txt"
# native requires CMake >=3.24; set CUDA_ARCHITECTURES=61/75/etc. only after checking the assigned GPU.
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-native}" 2>&1 | tee "$RUN/configure.txt"
cmake --build build-gpu --parallel "${SLURM_CPUS_PER_TASK:-4}" 2>&1 | tee "$RUN/build.txt"
srun --ntasks=1 ctest --test-dir build-gpu --output-on-failure 2>&1 | tee "$RUN/tests.txt"
srun --ntasks=1 ./build-gpu/warpkv 8 513 64 > "$RUN/benchmark.csv"
if command -v compute-sanitizer >/dev/null; then
  compute-sanitizer --version > "$RUN/sanitizer-version.txt"
  srun --ntasks=1 compute-sanitizer --tool memcheck --error-exitcode 99 \
    ./build-gpu/warpkv 8 17 33 --kv-heads 2 --iterations 1 > "$RUN/memcheck-ragged.txt" 2>&1
  srun --ntasks=1 compute-sanitizer --tool memcheck --error-exitcode 99 \
    ./build-gpu/warpkv 8 1 256 --kv-heads 1 --iterations 1 > "$RUN/memcheck-empty-splits.txt" 2>&1
else
  echo 'compute-sanitizer unavailable; memory checks not run' > "$RUN/sanitizer-status.txt"
fi
srun --ntasks=1 python3 scripts/benchmark_suite.py --executable ./build-gpu/warpkv \
  --output "$RUN/gqa-sweep" --profile gqa --trials 4 --iterations 20 2>&1 | tee "$RUN/sweep-progress.txt"
date -u +%FT%TZ > "$RUN/end-utc.txt"

# Sourced inside a COOK Slurm allocation after /etc/profile.
# Exact module names supplied from COOK's module avail on November 29, 2026.
# Module loading and compiler compatibility remain to be validated by the GPU job.
module purge
module load cuda/12.6.3 cmake/3.31.10 ninja/1.13.0 python/3.10.21
if [ -f "$HOME/.local/opt/cook-gpu-tools/cuda-12.6.3/env.sh" ]; then
  source "$HOME/.local/opt/cook-gpu-tools/cuda-12.6.3/env.sh"
fi

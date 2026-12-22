#!/bin/bash
#SBATCH --job-name=rw-gpu65
#SBATCH --partition=gpu
#SBATCH --constraint=a100-80gb&rocky9
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=output/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_FLAGS JAX_PLATFORMS
cpu=${1:?Pass the CPU timing log and the 1024-cell flat wind archive}
archive=${2:?Pass the path to the 1024-cell flat wind archive}
JAX_COMPILATION_CACHE_DIR=$(mktemp -d /tmp/rw-gpu65.XXXXXXXX)
export JAX_COMPILATION_CACHE_DIR
date
hostname
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
git rev-parse HEAD
sha256sum rincewind/*.py study/{cpu_scale.py,cpu_patch.py,pilot.py,gpu_scale.py,gpu_scale.sh} "$cpu" "$archive"
.venv/bin/python -u -m study.gpu_scale "$cpu" "$archive" \
    "output/gpu-scale-$SLURM_JOB_ID.jsonl"

#!/bin/bash
#SBATCH --job-name=rw-scale
#SBATCH --partition=genx
#SBATCH --constraint=rome&rocky9
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=output/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false JAX_NUM_CPU_DEVICES=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset XLA_FLAGS
archive=${1:?Pass the path to the 1024-cell flat wind archive}
scratch=$(mktemp -d /tmp/rw-scale.XXXXXXXX)
trap 'rm -f "$scratch/input.npz"; rmdir "$scratch"' EXIT
cp "$archive" "$scratch/input.npz"
date
hostname
lscpu | grep -E 'Model name|NUMA node[0-9]+ CPU'
grep Cpus_allowed_list /proc/self/status
git rev-parse HEAD
sha256sum rincewind/*.py study/{cpu_scale.py,cpu_scale.sh,cpu_patch.py,pilot.py} "$archive"
output/cpu/bin/python -u -m study.cpu_scale "output/cpu-scale-$SLURM_JOB_ID.jsonl" \
    --run --patch-archive "$scratch/input.npz"

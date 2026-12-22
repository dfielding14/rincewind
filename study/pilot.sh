#!/bin/bash
#SBATCH --job-name=rw-pilot
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=output/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1
# Pass an earlier job's folder as the second argument to continue it with the same code.
out="${2:-/mnt/ceph/users/$USER/rincewind/$1-$SLURM_JOB_ID}"
mkdir -p "$out"
echo "$out"
date
hostname
lscpu | grep 'Model name'
git rev-parse HEAD
[ ! -e "$out/sources.sha256" ] || sha256sum --check --quiet "$out/sources.sha256"
sha256sum rincewind/*.py study/pilot.py examples/validate.py > "$out/sources.sha256"
case "$1" in
  gpu)
    python_bin=.venv/bin/python
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
    nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw --format=csv -l 10 > "output/gpu-$SLURM_JOB_ID.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    ;;
  cpu)
    python_bin=output/cpu/bin/python
    export JAX_PLATFORMS=cpu
    ;;
  *) exit 2 ;;
esac
"$python_bin" -u -m study.pilot "$1" "$out"

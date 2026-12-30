#!/bin/bash
#SBATCH --job-name=gpu-parity-check
#SBATCH --account=oz335
#SBATCH --partition=milan-gpu
#SBATCH --exclude=gina18
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --tmp=2G
#SBATCH --output=/fred/oz335/rridden/tessreduce_gpu_bench/logs/%x_%j.out
#SBATCH --error=/fred/oz335/rridden/tessreduce_gpu_bench/logs/%x_%j.err

set -euo pipefail

if ! command -v module >/dev/null 2>&1 && [ -f /etc/profile.d/modules.sh ]; then
	source /etc/profile.d/modules.sh
fi
module load cuda/12.6.0

REPO="/fred/oz335/rridden/code/tessreduce"
PY="/home/rridden/miniconda3/bin/python3"
SCRATCH="${JOBFS:?JOBFS must be set via --tmp}"
mkdir -p "${SCRATCH}/cupy_cache" "${SCRATCH}/numba_cache" "${SCRATCH}/tmp" "/fred/oz335/rridden/tessreduce_gpu_bench/logs"

export CUPY_CACHE_DIR="${SCRATCH}/cupy_cache"
export NUMBA_CACHE_DIR="${SCRATCH}/numba_cache"
export TMPDIR="${SCRATCH}/tmp"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONPATH="${REPO}"

cd "${REPO}"
echo "HEAD=$(git rev-parse --short HEAD) HOST=$(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,utilization.gpu --format=csv
"${PY}" -u -m unittest -v tests/test_gpu_parity.py
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv

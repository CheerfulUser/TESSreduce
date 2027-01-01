#!/bin/bash
#SBATCH --job-name=multisector-prnu-pilot
#SBATCH --account=oz335
#SBATCH --partition=milan-gpu
#SBATCH --exclude=gina18
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --tmp=4G
#SBATCH --output=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%j.out
#SBATCH --error=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%j.err

set -euo pipefail
if ! command -v module >/dev/null 2>&1 && [ -f /etc/profile.d/modules.sh ]; then
	source /etc/profile.d/modules.sh
fi
module load cuda/12.6.0

export PATH="/home/rridden/miniconda3/bin:$PATH"
export PYTHONPATH="/fred/oz335/rridden/code/tessreduce"
export BENCH_IN="/fred/oz335/rridden/tessreduce_bkg_bench/inputs"
export BENCH_OUT="/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_pilot"
export TESSDATA="/fred/oz335/TESSdata"
export N_JOBS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export TMPDIR="$JOBFS"
export CUPY_CACHE_DIR="$JOBFS/cupy"
export MPLCONFIGDIR="$JOBFS/mpl"
export NUMBA_CACHE_DIR="$JOBFS/numba"
export XDG_CACHE_HOME="$JOBFS/cache"
mkdir -p "$CUPY_CACHE_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" "$BENCH_OUT"

echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID cpus=$N_JOBS commit=$(git -C /fred/oz335/rridden/code/tessreduce rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python3 -u /fred/oz335/rridden/code/tessreduce/paper_figs_v2/benchmark/ozstar_multisector_prnu_pilot.py
echo "END $(date -Is)"

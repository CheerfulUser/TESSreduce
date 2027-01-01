#!/bin/bash
#SBATCH --job-name=prnu-16ccd-build
#SBATCH --account=oz335
#SBATCH --partition=milan
#SBATCH --array=0-15
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=56G
#SBATCH --time=01:35:00
#SBATCH --tmp=8G
#SBATCH --output=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%A_%a.out
#SBATCH --error=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%A_%a.err

set -euo pipefail
export PATH="/home/rridden/miniconda3/bin:$PATH"
export PYTHONPATH="/fred/oz335/rridden/code/tessreduce"
export TESSREDUCE_PRNU_DIR="/fred/oz335/rridden/tessreduce_master_prnu"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export TMPDIR="$JOBFS"
export MPLCONFIGDIR="$JOBFS/mpl"
export NUMBA_CACHE_DIR="$JOBFS/numba"
export XDG_CACHE_HOME="$JOBFS/cache"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" /fred/oz335/rridden/tessreduce_bkg_bench/logs

echo "START $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
python3 -u /fred/oz335/rridden/code/tessreduce/paper_figs_v2/benchmark/ozstar_build_16ccd_master_prnu.py \
	--chip-index "${SLURM_ARRAY_TASK_ID}" --n-workers 32 --inner-threads 1
echo "END $(date -Is)"

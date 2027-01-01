#!/bin/bash
#SBATCH --job-name=modern-epoch-prnu-check
#SBATCH --account=oz335
#SBATCH --partition=milan
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10G
#SBATCH --time=00:15:00
#SBATCH --tmp=4G
#SBATCH --output=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%j.out
#SBATCH --error=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%j.err

set -euo pipefail
export PATH="/home/rridden/miniconda3/bin:$PATH"
export PYTHONPATH="/fred/oz335/rridden/code/tessreduce"
export BENCH_IN="/fred/oz335/rridden/tessreduce_bkg_bench/inputs"
export BENCH_OUT="/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_pilot"
export TESSDATA="/fred/oz335/TESSdata"
export N_JOBS="${SLURM_CPUS_PER_TASK:-16}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export TMPDIR="$JOBFS"
export JOBLIB_TEMP_FOLDER="$JOBFS/joblib"
export MPLCONFIGDIR="$JOBFS/mpl"
export NUMBA_CACHE_DIR="$JOBFS/numba"
export XDG_CACHE_HOME="$JOBFS/cache"
mkdir -p "$JOBLIB_TEMP_FOLDER" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" "$BENCH_OUT"

echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID cpus=$N_JOBS commit=$(git -C /fred/oz335/rridden/code/tessreduce rev-parse --short HEAD)"
python3 -u /fred/oz335/rridden/code/tessreduce/paper_figs_v2/benchmark/ozstar_modern_epoch_prnu_check.py
echo "END $(date -Is)"

#!/bin/bash
#SBATCH --job-name=prnu-16ccd-profile
#SBATCH --account=oz335
#SBATCH --partition=milan
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --tmp=6G
#SBATCH --output=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%j.out
#SBATCH --error=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%j.err

set -euo pipefail
export PATH="/home/rridden/miniconda3/bin:$PATH"
export PYTHONPATH="/fred/oz335/rridden/code/tessreduce"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export TMPDIR="$JOBFS"
export MPLCONFIGDIR="$JOBFS/mpl"
export NUMBA_CACHE_DIR="$JOBFS/numba"
export XDG_CACHE_HOME="$JOBFS/cache"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" /fred/oz335/rridden/tessreduce_bkg_bench/logs

echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
python3 -u /fred/oz335/rridden/code/tessreduce/paper_figs_v2/benchmark/ozstar_build_16ccd_master_prnu.py \
	--profile-one-sector --camera 3 --ccd 2 --n-workers 24 --inner-threads 1 \
	--master-dir /fred/oz335/rridden/tessreduce_bkg_bench/results_master_16ccd
echo "END $(date -Is)"

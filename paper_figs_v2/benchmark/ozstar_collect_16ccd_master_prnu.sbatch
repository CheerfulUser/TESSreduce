#!/bin/bash
#SBATCH --job-name=prnu-16ccd-collect
#SBATCH --account=oz335
#SBATCH --partition=milan
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --tmp=8G
#SBATCH --output=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%j.out
#SBATCH --error=/fred/oz335/rridden/tessreduce_bkg_bench/logs/%x-%j.err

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

echo "START $(date -Is) host=$(hostname) job=$SLURM_JOB_ID"
python3 -u /fred/oz335/rridden/code/tessreduce/paper_figs_v2/benchmark/ozstar_build_16ccd_master_prnu.py \
	--collect-and-benchmark
echo "END $(date -Is)"

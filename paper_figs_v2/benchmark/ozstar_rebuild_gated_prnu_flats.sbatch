#!/bin/bash
#SBATCH --job-name=tessreduce-gated-prnu-flats
#SBATCH --account=oz335
#SBATCH --partition=milan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=12G
#SBATCH --tmp=6G
#SBATCH --time=00:25:00
#SBATCH --output=/fred/oz335/rridden/tessreduce_bkg_bench/logs/gated_prnu_flats_%j.out
#SBATCH --error=/fred/oz335/rridden/tessreduce_bkg_bench/logs/gated_prnu_flats_%j.err

set -euo pipefail

export PATH="/home/rridden/miniconda3/bin:$PATH"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

JOBFS_DIR="${JOBFS:-${SLURM_TMPDIR:-/tmp}}"
export NUMBA_CACHE_DIR="${JOBFS_DIR}/numba_cache"
export MPLCONFIGDIR="${JOBFS_DIR}/mpl_cache"
mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" /fred/oz335/rridden/tessreduce_bkg_bench/logs /fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_gated

export TESSDATA="/fred/oz335/TESSdata"
export BENCH_IN="/fred/oz335/rridden/tessreduce_bkg_bench/inputs"
export BENCH_OUT="/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_gated"
export N_JOBS="${SLURM_CPUS_PER_TASK:-16}"

cd /fred/oz335/rridden/code/tessreduce
echo "Host=$(hostname) CPUs=${SLURM_CPUS_PER_TASK} GitSHA=$(git rev-parse --short HEAD) Start=$(date -Is)"
python3 -u paper_figs_v2/benchmark/ozstar_rebuild_gated_prnu_flats.py
echo "Done=$(date -Is)"

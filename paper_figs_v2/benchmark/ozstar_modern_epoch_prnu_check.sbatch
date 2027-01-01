#!/bin/bash
#SBATCH --job-name=modern-epoch-prnu-check
#SBATCH --partition=milan
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10G
#SBATCH --tmp=10G
#SBATCH --time=00:15:00
#SBATCH --export=NONE
#SBATCH --output=/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_pilot/modern-epoch-prnu-%j.out

set -euo pipefail

module purge
module load gcc/13.2.0 python/3.11.5

source /fred/oz335/rridden/venvs/tessreduce_gpu/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="${JOBFS:-/tmp}/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"

export TESSDATA="/fred/oz335/TESSdata"
export BENCH_OUT="/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_pilot"
export N_JOBS=16

cd /fred/oz335/rridden/code/tessreduce
python3 -u paper_figs_v2/benchmark/ozstar_modern_epoch_prnu_check.py

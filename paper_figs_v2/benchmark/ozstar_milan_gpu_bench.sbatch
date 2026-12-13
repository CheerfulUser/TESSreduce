#!/bin/bash
# Packed single-task GPU vs 8-core CPU benchmark on ozstar milan-gpu (A100 + AMD EPYC Milan).
# Runs CUDA parity tests, SN 2020yzo (90x90, 3,445 frames), TOI-519 (90x90, 10,654 200-s frames),
# and S27 Cam 1 CCD 2 Cut 50 (266x266 TESSELLATE production cut, 3,435 frames) sequentially from $JOBFS.
#
#SBATCH --job-name=tessreduce-gpu-bench
#SBATCH --account=oz335
#SBATCH --partition=milan-gpu
#SBATCH --exclude=gina18
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=00:35:00
#SBATCH --tmp=20G
#SBATCH --output=/fred/oz335/rridden/tessreduce_gpu_bench/logs/%x_%j.out
#SBATCH --error=/fred/oz335/rridden/tessreduce_gpu_bench/logs/%x_%j.err

set -euo pipefail

# SBATCH_EXPORT=none on ozstar: source module init explicitly if needed and load CUDA 12.6
if ! command -v module >/dev/null 2>&1 && [ -f /etc/profile.d/modules.sh ]; then
	source /etc/profile.d/modules.sh
fi
module load cuda/12.6.0

BENCH_ROOT="/fred/oz335/rridden/tessreduce_gpu_bench"
REPO="${BENCH_ROOT}/TESSreduce"
LUSTRE_INP="${BENCH_ROOT}/inputs"
OUT="${BENCH_ROOT}/results"
PY="/home/rridden/miniconda3/bin/python3"

# Keep all caches, temp files, and benchmark inputs on node-local NVMe $JOBFS (zero Lustre metadata churn)
SCRATCH="${JOBFS:-/tmp/tr_gpu_$$}"
mkdir -p "${SCRATCH}/cupy_cache" "${SCRATCH}/numba_cache" "${SCRATCH}/joblib" "${SCRATCH}/mpl" "${SCRATCH}/inputs" "${OUT}"

export CUPY_CACHE_DIR="${SCRATCH}/cupy_cache"
export NUMBA_CACHE_DIR="${SCRATCH}/numba_cache"
export JOBLIB_TEMP_FOLDER="${SCRATCH}/joblib"
export MPLCONFIGDIR="${SCRATCH}/mpl"
export MPLBACKEND="Agg"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TORCH_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO}"

echo "[$(date -Iseconds)] Host=$(hostname) JobID=${SLURM_JOB_ID:-local} JOBFS=${SCRATCH}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "[$(date -Iseconds)] Staging read-only inputs to node-local JOBFS..."
cp -r "${LUSTRE_INP}/." "${SCRATCH}/inputs/"
INP="${SCRATCH}/inputs"

cd "${REPO}"

echo "[$(date -Iseconds)] 0/3 Running unit + CUDA parity suite..."
"${PY}" -u -m pytest -q tests/test_gpu_parity.py tests/test_review_fixes.py

echo "[$(date -Iseconds)] 1/3 Benchmarking SN 2020yzo (90x90, S31, 3,445 frames) on A100 vs 8-core Milan CPU..."
"${PY}" -u paper_figs_v2/benchmark/bench_gpu_vs_cpu.py \
	--tpf "${INP}/tess-s0031-4-3_yzo_90x90.fits" \
	--label yzo_90x90_s31_a100 \
	--out "${OUT}" \
	--gaia-csv "${INP}/catalogues/gaia_yzo.csv" \
	--vec-dir "${INP}/vectors" \
	--prf-dir "${INP}/prf" \
	--cores 8

echo "[$(date -Iseconds)] 2/3 Benchmarking TOI-519 (90x90, S61, 10,654 200-s frames, Q1 vs SPOC/QLP + Q2)..."
"${PY}" -u paper_figs_v2/benchmark/bench_gpu_vs_cpu.py \
	--tpf "${INP}/tess-s0061-2-3_toi519_90x90.fits" \
	--label toi519_90x90_s61_200s \
	--out "${OUT}" \
	--gaia-csv "${INP}/catalogues/gaia_toi519.csv" \
	--stars-json "${INP}/catalogues/precision_toi519_s61.json" \
	--vec-dir "${INP}/vectors" \
	--prf-dir "${INP}/prf" \
	--cores 8

echo "[$(date -Iseconds)] 3/3 Benchmarking S27 Cam 1 CCD 2 Cut 50 (266x266 TESSELLATE production cut, 3,435 frames)..."
"${PY}" -u paper_figs_v2/benchmark/bench_gpu_vs_cpu.py \
	--tpf "${INP}/sector27_cam1_ccd2_cut50_of64.fits" \
	--label s27_cut50_266x266_tessellate \
	--out "${OUT}" \
	--gaia-csv "${INP}/catalogues/gaia_s27_cut50.csv" \
	--vec-dir "${INP}/vectors" \
	--prf-dir "${INP}/prf" \
	--cores 8 \
	--kw corr_correction=True orbit_ref=True col_offset=552 create_lc=False

echo "[$(date -Iseconds)] OZSTAR_TESSREDUCE_GPU_BENCH_DONE"

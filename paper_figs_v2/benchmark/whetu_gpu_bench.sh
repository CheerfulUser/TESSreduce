#!/usr/bin/env bash
# Environment wrapper for running TESSreduce GPU parity tests and benchmarks on whetu (A100 80 GB).
# Respects whetu shared-host limits: caps all thread pools to 1, sets nice -n 19, and configures CuPy CUDA libs.
set -euo pipefail

ENV_ROOT="/home/users/rri38/miniconda3/envs/shape"
SP="${ENV_ROOT}/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="${SP}/nvidia/cuda_nvrtc/lib:${SP}/nvidia/cuda_runtime/lib:${SP}/nvidia/cublas/lib:${SP}/nvidia/cufft/lib:${SP}/nvidia/curand/lib:${SP}/nvidia/cusparse/lib:${SP}/nvidia/cusolver/lib:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TORCH_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

exec nice -n 19 "${ENV_ROOT}/bin/python" -u "$@"

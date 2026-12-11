#!/usr/bin/env bash
# Portable environment wrapper for running TESSreduce GPU parity tests and benchmarks
# on whetu (~/miniconda3/envs/shape, A100 80 GB) or cabbages-wsl (~/micromamba/envs/shape, RTX 4070 12 GB).
set -euo pipefail

if [ -d "/home/users/rri38/miniconda3/envs/shape" ]; then
	ENV_ROOT="/home/users/rri38/miniconda3/envs/shape"
	NICE_CMD=(nice -n 19)
elif [ -d "${HOME}/micromamba/envs/shape" ]; then
	ENV_ROOT="${HOME}/micromamba/envs/shape"
	NICE_CMD=()
else
	echo "Could not locate shape conda/micromamba environment" >&2
	exit 1
fi

SP="${ENV_ROOT}/lib/python3.12/site-packages"
export CUDA_PATH="${SP}/nvidia/cuda_runtime"
WSL_LIB=""
if [ -d "/usr/lib/wsl/lib" ]; then
	WSL_LIB="/usr/lib/wsl/lib:"
	export PATH="/usr/lib/wsl/lib:${PATH}"
fi
export LD_LIBRARY_PATH="${WSL_LIB}${SP}/nvidia/cuda_nvrtc/lib:${SP}/nvidia/cuda_runtime/lib:${SP}/nvidia/cublas/lib:${SP}/nvidia/cufft/lib:${SP}/nvidia/curand/lib:${SP}/nvidia/cusparse/lib:${SP}/nvidia/cusolver/lib:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TORCH_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

exec "${NICE_CMD[@]}" "${ENV_ROOT}/bin/python" -u "$@"

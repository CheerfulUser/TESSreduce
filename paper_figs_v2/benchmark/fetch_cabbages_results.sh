#!/usr/bin/env bash
# Sync GPU benchmark JSON and CSV outputs from cabbages-wsl to local mirror.
set -euo pipefail

REMOTE_DIR="cabbages-wsl:/mnt/c/Users/rr-h/Documents/code/tess/tessellate_test/gpu_feasibility/results/"
LOCAL_DIR="/Users/rridden/Documents/work/code/tess/tessellate_test/gpu_feasibility/results/"

mkdir -p "${LOCAL_DIR}"
rsync -avz "${REMOTE_DIR}" "${LOCAL_DIR}"

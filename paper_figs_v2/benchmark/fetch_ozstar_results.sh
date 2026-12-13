#!/usr/bin/env bash
# Sync GPU benchmark JSON and CSV outputs from ozstar milan-gpu run to local mirror.
set -euo pipefail

ssh -O check ozstar.swin.edu.au

REMOTE_DIR="ozstar.swin.edu.au:/fred/oz335/rridden/tessreduce_gpu_bench/results/"
LOCAL_DIR="/Users/rridden/Documents/work/code/tess/tessellate_test/gpu_feasibility/results/ozstar_a100/"

mkdir -p "${LOCAL_DIR}"
rsync -avz "${REMOTE_DIR}" "${LOCAL_DIR}"

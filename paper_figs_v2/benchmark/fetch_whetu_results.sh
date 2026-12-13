#!/usr/bin/env bash
# Sync completed TESSreduce GPU + B-spline/strap benchmark JSON/CSV summaries from whetu into the local test mirror.
set -euo pipefail

LOCAL_DEST="${1:-/Users/rridden/Documents/work/code/tess/tessellate_test/gpu_feasibility/results}"
REMOTE_SRC="whetu:/scratch/rri38/tessreduce_bench_data/results/"

mkdir -p "${LOCAL_DEST}"
rsync -avz --include='*.json' --include='*.csv' --include='*.log' --exclude='_*_tmp_*.npy' "${REMOTE_SRC}" "${LOCAL_DEST}/"
echo "Synced whetu GPU benchmark results into ${LOCAL_DEST}"

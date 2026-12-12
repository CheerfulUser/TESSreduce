#!/usr/bin/env bash
# Wait passively until cabbages-wsl GPU is idle (< 800 MiB used and no other GPU jobs running),
# then sequentially execute Benchmark 2 (TOI-519 10,654 200-s frames) and Benchmark 3 (S27 Cut 50 266x266).
set -euo pipefail

REPO="/mnt/c/Users/rr-h/Documents/code/tess/tessreduce_gpu_study"
BASE="/mnt/c/Users/rr-h/Documents/code/tess/tessellate_test/gpu_feasibility"
INP="${BASE}/bench_inputs"
OUT="${BASE}/results"
SMI="/usr/lib/wsl/lib/nvidia-smi"

cd "${REPO}"

wait_for_idle_gpu() {
	local waited=0
	while true; do
		local mem_used
		mem_used=$("${SMI}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
		local util
		util=$("${SMI}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
		if [ "${mem_used:-9999}" -lt 1800 ] && [ "${util:-100}" -lt 15 ]; then
			# Double-check 3 seconds later so we don't jump between chained steps of another script
			sleep 3
			mem_used=$("${SMI}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
			local other_chain
			other_chain=$(ps -eo args | grep -E 'compare_tess_ffi|tess_zeropoint_ab|compare_tess_stars|inspect_tess_psf_wings' | grep -v grep | wc -l || true)
			if [ "${mem_used:-9999}" -lt 1800 ] && [ "${other_chain:-0}" -eq 0 ]; then
				echo "[$(date -Iseconds)] GPU idle (${mem_used} MiB, ${util}% util); proceeding."
				break
			fi
		fi
		if [ $((waited % 60)) -eq 0 ]; then
			echo "[$(date -Iseconds)] Waiting for active GPU job to finish (${mem_used} MiB used, ${util}% util)..."
		fi
		sleep 15
		waited=$((waited + 15))
	done
}

wait_for_idle_gpu

echo "[$(date -Iseconds)] Starting Benchmark 2: TOI-519 (90x90, S61, 10,654 200-s frames)..."
./paper_figs_v2/benchmark/whetu_gpu_bench.sh ./paper_figs_v2/benchmark/bench_gpu_vs_cpu.py \
	--tpf "${INP}/tess-s0061-2-3_toi519_90x90.fits" \
	--label toi519_90x90_s61_200s \
	--out "${OUT}" \
	--gaia-csv "${INP}/catalogues/gaia_toi519.csv" \
	--stars-json "${INP}/catalogues/precision_toi519_s61.json" \
	--vec-dir "${INP}/vectors" \
	--prf-dir "${INP}/prf" \
	--cores 8

wait_for_idle_gpu

echo "[$(date -Iseconds)] Starting Benchmark 3: S27 Cam 1 CCD 2 Cut 50 (266x266 TESSELLATE survey cut)..."
./paper_figs_v2/benchmark/whetu_gpu_bench.sh ./paper_figs_v2/benchmark/bench_gpu_vs_cpu.py \
	--tpf "${INP}/sector27_cam1_ccd2_cut50_of64.fits" \
	--label s27_cut50_266x266_tessellate \
	--out "${OUT}" \
	--gaia-csv "${INP}/catalogues/gaia_s27_cut50.csv" \
	--vec-dir "${INP}/vectors" \
	--prf-dir "${INP}/prf" \
	--cores 8 \
	--kw corr_correction=True orbit_ref=True col_offset=552 create_lc=False

echo "[$(date -Iseconds)] All cabbages-wsl GPU benchmarks completed."

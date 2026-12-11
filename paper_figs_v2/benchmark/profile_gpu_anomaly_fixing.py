"""Micro-profile sub-stages of gpu_fix_background_anomalies on a real TPF slice
to identify and eliminate remaining host/PCIe/kernel overhead.
"""
import argparse
import json
import os
import time

import cupy as cp
import cupyx.scipy.ndimage as cpx_ndi
from astropy.io import fits
import numpy as np

from tessreduce.gpu_backend import (
	_get_raw_kernels,
	_gpu_background2d_batch,
	_gpu_block_sigma,
	_gpu_shepard_idw_fill_mesh,
	_gpu_sigma_clipped_stats,
	_sep_lap_slice,
)


def sync_time(t0):
	cp.cuda.Stream.null.synchronize()
	return time.perf_counter() - t0


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tpf', required=True)
	ap.add_argument('--n-frames', type=int, default=512)
	ap.add_argument('--out', required=True)
	args = ap.parse_args()

	with fits.open(args.tpf) as hdul:
		flux = np.asarray(hdul[1].data['FLUX'][:args.n_frames], dtype=np.float64)

	flux = np.nan_to_num(flux, nan=100.0)
	B, NY, NX = flux.shape
	rng = np.random.default_rng(42)
	bkg = flux + rng.normal(0.0, 1.5, flux.shape)
	prev = bkg + rng.normal(0.0, 0.8, flux.shape)

	# Realistic 3-D per-frame source + strap mask (~35% masked with per-frame jitter)
	yy, xx = np.mgrid[:NY, :NX]
	base_src = ((xx % 13 < 4) & (yy % 13 < 4))
	strap = np.zeros((NY, NX), dtype=bool)
	strap[:, [12, 13, 44, 45]] = True
	bkgmask = np.ones((B, NY, NX), dtype=np.float64)
	for i in range(B):
		m = base_src.copy()
		m[(i * 7) % (NY - 5):(i * 7) % (NY - 5) + 5, (i * 11) % (NX - 5):(i * 11) % (NX - 5) + 5] = True
		bkgmask[i, m] = np.nan

	# Warmup
	_ = _get_raw_kernels()
	_ = _gpu_background2d_batch(cp.asarray(bkg[:4]), box_size=16, mask_gpu=cp.isnan(cp.asarray(bkgmask[:4])))
	cp.cuda.Stream.null.synchronize()

	timings = {}

	t0 = time.perf_counter()
	frame_g = cp.asarray(bkg)
	flux_g = cp.asarray(flux)
	prev_g = cp.asarray(prev)
	data_src_g = cp.isnan(cp.asarray(bkgmask))
	phot_mask_g = cp.asarray(strap)[None, :, :] | data_src_g
	timings['h2d_transfer_s'] = sync_time(t0)

	t0 = time.perf_counter()
	trend_g = _gpu_background2d_batch(
		frame_g, box_size=16, filter_size=3, sigma=3.0, maxiters=10,
		mask_gpu=phot_mask_g, exclude_percentile=50.0,
	)
	timings['bg2d_coarse_16_s'] = sync_time(t0)

	t0 = time.perf_counter()
	resid_g = frame_g - trend_g
	sig_coarse = _gpu_block_sigma(resid_g, ~phot_mask_g, 30)
	flagged_coarse = (cp.abs(resid_g) > 5.0 * sig_coarse) & (~phot_mask_g)
	timings['block_sigma_coarse_30_s'] = sync_time(t0)

	t0 = time.perf_counter()
	lap_low = cp.empty_like(frame_g)
	rk_lap = _get_raw_kernels()['laplace_reflect']
	tot = B * NY * NX
	rk_lap(((tot + 255) // 256,), (256,), (frame_g, lap_low, np.int32(B), np.int32(NY), np.int32(NX)))
	lap_abs_g = cp.abs(lap_low)
	lap_med = cp.nanmedian(lap_abs_g, axis=(1, 2), keepdims=True)
	lap_mad = cp.nanmedian(cp.abs(lap_abs_g - lap_med), axis=(1, 2), keepdims=True)
	is_sharp_g = lap_abs_g > (lap_med + 3.0 * 1.4826 * lap_mad)
	lap_abs_cpu = cp.asnumpy(lap_abs_g)
	timings['gpu_laplace_and_nanmedian_s'] = sync_time(t0)

	t0 = time.perf_counter()
	sep_masks_cpu = _sep_lap_slice(lap_abs_cpu, xx, yy, 3.0, 2.0)
	sep_mask_g = cp.asarray(sep_masks_cpu)
	timings['cpu_sep_lap_slice_serial_s'] = sync_time(t0)

	from joblib import Parallel, delayed
	with Parallel(n_jobs=8, backend='loky') as pool:
		splits = np.array_split(np.arange(B), 8)
		_ = pool(delayed(_sep_lap_slice)(lap_abs_cpu[:1], xx, yy, 3.0, 2.0) for _ in range(8))
		t0 = time.perf_counter()
		parts = pool(delayed(_sep_lap_slice)(lap_abs_cpu[sp], xx, yy, 3.0, 2.0) for sp in splits)
		sep_mask_g = cp.asarray(np.concatenate(parts, axis=0))
		timings['cpu_sep_lap_slice_8core_s'] = sync_time(t0)

	t0 = time.perf_counter()
	struct_2d_g = cp.zeros((3, 3, 3), dtype=cp.int32)
	struct_2d_g[1, 1, :] = 1
	struct_2d_g[1, :, 1] = 1
	labeled, n_comp = cpx_ndi.label(flagged_coarse, structure=struct_2d_g)
	timings['gpu_ccl_label_s'] = sync_time(t0)

	t0 = time.perf_counter()
	trend_fine = _gpu_background2d_batch(
		frame_g, box_size=4, filter_size=3, sigma=3.0, maxiters=10,
		mask_gpu=(phot_mask_g | sep_mask_g), exclude_percentile=50.0,
	)
	timings['bg2d_fine_4_s'] = sync_time(t0)

	t0 = time.perf_counter()
	sig_fine = _gpu_block_sigma(frame_g - trend_fine, ~phot_mask_g, 4)
	timings['block_sigma_fine_4_s'] = sync_time(t0)

	t0 = time.perf_counter()
	_, _, scale = _gpu_sigma_clipped_stats(cp.abs(flux_g - prev_g), sigma=3.0, maxiters=5, axis=(1, 2))
	timings['sigma_clipped_stats_2d_s'] = sync_time(t0)

	t0 = time.perf_counter()
	corr_g = _gpu_background2d_batch(
		flux_g - frame_g, box_size=20, filter_size=3, sigma=3.0, maxiters=5,
		mask_gpu=data_src_g, exclude_percentile=10.0, fill_value=0.0,
	)
	timings['bg2d_resid_20_s'] = sync_time(t0)

	out_obj = {'n_frames': B, 'shape': [NY, NX], 'timings_512_frames_s': timings,
			   'projected_3445_frames_s': {k: v * (3445.0 / B) for k, v in timings.items()}}
	os.makedirs(os.path.dirname(args.out), exist_ok=True)
	with open(args.out, 'w') as f:
		json.dump(out_obj, f, indent=2)
	print(json.dumps(out_obj, indent=2))


if __name__ == '__main__':
	main()

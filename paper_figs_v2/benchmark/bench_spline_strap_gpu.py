"""Full-sector CPU + CUDA GPU benchmark and photometric quality comparison between
`bkg_method='default'` (legacy two-pass + 1/QE(t)) and `bkg_method='spline'`
(raw-frame penalized cubic tensor B-spline + physical `tess_straps.csv` additive sky strap).

Measures on identical hardware and pinned offline inputs:
  1. CUDA/NVRTC compile warmup vs steady-state reduction runtime and per-stage breakdown
     for `default` (GPU) and `spline` (CPU and GPU), plus peak GPU memory pool (MB).
  2. Direct full-cube CPU vs GPU numerical parity of `bkg_method='spline'` (shifts, strap
     profile `eps_col`, per-frame `gamma_t`, reference image, background cube, difference
     flux cube, zero point, and target light curve).
  3. Photometric quality (`default` vs `spline`, CPU & GPU):
     - Q1: 1-h precision and 12-h slow RMS across magnitude bins (<11, 11-13, 13-15.5),
       TESS-SPOC / QLP ratios, and strap-centered star (`|x - x_strap| <= 1.5` px) slow RMS.
     - Q2: empty-sky fast (frame-to-frame) and slow (6-h running median) false flux.
     - Q5 (--run-q5): blind uncatalogued off-strap static transients (20, 80, 300, 1200 counts/s),
       on-strap static transient (150 counts/s), and moving asteroids (0.3 and 0.05 px/frame).
"""
import argparse
import contextlib
import gc
import io
import json
import os
import sys
import time
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
REPO = os.path.dirname(FIGS)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import tessreduce as tr  # noqa: E402
from bench_gpu_vs_cpu import (  # noqa: E402
	FOOT,
	MOVING_FLUX,
	PEAKS,
	RATES,
	_fixed_fit,
	_prf_at_center,
	_render_prf,
	_transient_lc,
	compare_cubes,
	empty_positions,
	ensure_gaia_csv,
	eval_q1_q2,
	make_tess,
	parse_kw,
	robust_std,
	run_timed_reduce,
	star_list,
	trim_post_reduce_ram,
)
from tessreduce.gpu_backend import gpu_available  # noqa: E402
from tessreduce.spline_background import physical_strap_columns  # noqa: E402


def warmup_spline_and_default_gpu(tpf_path, gaia_csv, vec_dir, prf_dir, extra_kw, run_default_gpu=True):
	"""Compile all CUDA/NVRTC kernels on a 36-frame slice prior to steady-state timing."""
	if not gpu_available():
		return 0.0
	import cupy as cp

	with fits.open(tpf_path, memmap=True) as hdul:
		hdr0 = hdul[0].header
		hdr1 = hdul[1].header
		wcs = WCS(hdul[2].header)
		col_d = hdul[1].data
		qual = np.asarray(col_d['QUALITY'])
		btjd = np.asarray(col_d['TIME'], dtype=float)
		good_all = np.flatnonzero((qual == 0) & np.isfinite(btjd))
		mid = len(good_all) // 2
		good = good_all[mid:mid + 36] if len(good_all) >= 72 else good_all[:36]
		flux = np.asarray(col_d['FLUX'][good], dtype=np.float64)
		eflux = np.asarray(col_d['FLUX_ERR'][good], dtype=np.float32)
		mjd = btjd[good] + 56999.5
		sector = int(hdr0.get('SECTOR') or hdr1.get('SECTOR') or 27)
		camera = int(hdr0.get('CAMERA') or hdr1.get('CAMERA') or 1)
		ccd = int(hdr0.get('CCD') or hdr1.get('CCD') or 1)
	flux[~np.isfinite(flux)] = 0.0
	ny, nx = flux.shape[1:]
	ra, dec = wcs.all_pix2world(nx / 2.0, ny / 2.0, 0)

	modes = ['spline', 'default'] if run_default_gpu else ['spline']
	t0 = time.perf_counter()
	for bm in modes:
		inst = tr.tessreduce(
			flux=flux.copy(), mjd=mjd, wcs=wcs, ra=float(ra), dec=float(dec),
			sector=sector, camera=camera, ccd=ccd, ref_ind=0,
			reduce=False, plot=False, verbose=0, calibrate=False, create_lc=False,
			vector_path=vec_dir, prf_path=prf_dir, gpu=True, bkg_method=bm,
			col_offset=extra_kw.get('col_offset', 0),
			corr_correction=extra_kw.get('corr_correction', False),
			orbit_ref=extra_kw.get('orbit_ref', False),
		)
		inst.eflux = eflux.copy()
		inst._catalogue_path = gaia_csv
		with contextlib.redirect_stdout(io.StringIO()):
			inst.reduce()
		cp.cuda.Stream.null.synchronize()
		del inst
		gc.collect()
	cp.get_default_memory_pool().free_all_blocks()
	cp.get_default_pinned_memory_pool().free_all_blocks()
	return float(time.perf_counter() - t0)


def strap_star_metrics(df_stars, strap_cols, max_dist=1.5):
	"""Summarize 1-h and 12-h slow scatter for stars near physical strap columns (`|x - c| <= max_dist`)."""
	if df_stars is None or len(df_stars) == 0 or len(strap_cols) == 0:
		return dict(n_strap_stars=0, median_1h_ppm=float('nan'), median_slow_ppm=float('nan'), stars=[])
	sc = np.asarray(strap_cols, dtype=float)
	xs = df_stars['x'].to_numpy(dtype=float)
	d_min = np.min(np.abs(xs[:, None] - sc[None, :]), axis=1)
	sel = (d_min <= max_dist) & (df_stars['mag'].to_numpy(dtype=float) < 13.5) & np.isfinite(df_stars['slow_ppm'].to_numpy(dtype=float))
	sub = df_stars.loc[sel].sort_values('mag')
	rows = [
		dict(
			name=str(r['name']),
			mag=float(r['mag']),
			x=float(r['x']),
			y=float(r['y']),
			precision_1h_ppm=float(r['precision_ppm']),
			slow_12h_ppm=float(r['slow_ppm']),
			spoc_ppm=float(r['spoc_ppm']) if np.isfinite(r['spoc_ppm']) else None,
		)
		for _, r in sub.iterrows()
	]
	return dict(
		n_strap_stars=int(len(sub)),
		median_1h_ppm=float(np.nanmedian(sub['precision_ppm'])) if len(sub) else float('nan'),
		median_slow_ppm=float(np.nanmedian(sub['slow_ppm'])) if len(sub) else float('nan'),
		stars=rows,
	)


def enrich_q1_slow(q1_dict, df_stars, strap_cols):
	"""Add detailed magnitude-binned 12-h slow RMS and strap-star summary to Q1 output."""
	out = dict(q1_dict)
	if df_stars is not None and len(df_stars) > 0:
		m = df_stars['mag'].to_numpy(dtype=float)
		sl = df_stars['slow_ppm'].to_numpy(dtype=float)
		out['median_slow_ppm_mag_lt_11'] = float(np.nanmedian(sl[m < 11.0])) if np.any((m < 11.0) & np.isfinite(sl)) else float('nan')
		out['median_slow_ppm_11_13'] = float(np.nanmedian(sl[(m >= 11.0) & (m < 13.0)])) if np.any((m >= 11.0) & (m < 13.0) & np.isfinite(sl)) else float('nan')
		out['median_slow_ppm_13_15'] = float(np.nanmedian(sl[(m >= 13.0) & (m < 15.5)])) if np.any((m >= 13.0) & (m < 15.5) & np.isfinite(sl)) else float('nan')
	out['strap_stars'] = strap_star_metrics(df_stars, strap_cols)
	return out


def run_q5_spline_injections(tpf_path, gaia_csv, vec_dir, prf_dir, cores, extra_kw,
							 clean_cpu, clean_gpu, empty_pos, strap_cols):
	"""Blind uncatalogued static (off-strap + on-strap) and moving-asteroid injection recovery on CPU and GPU."""
	shift = np.asarray(clean_cpu.shift, dtype=np.float64).copy()
	shift[~np.isfinite(shift)] = 0.0
	gaia = pd.read_csv(gaia_csv)
	gx, gy = clean_cpu.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
	gbright = gaia['Gmag'].values < 14.0

	rng = np.random.default_rng(7)
	chosen = []
	for i in rng.permutation(len(empty_pos)):
		if all(np.hypot(empty_pos[i][0] - c[0], empty_pos[i][1] - c[1]) >= 10.0 for c in chosen):
			chosen.append(empty_pos[i])
		if len(chosen) == 2 * len(PEAKS):
			break

	mjd = np.asarray(clean_cpu.mjd, dtype=np.float64)
	ny, nx = clean_cpu.ref.shape
	nfr = len(mjd)
	sources = []
	t_peaks = (mjd[0] + 6.0, mjd[0] + 18.0)
	for k, (x, y) in enumerate(chosen):
		peak = PEAKS[k % len(PEAKS)]
		tp = float(t_peaks[min(k // len(PEAKS), len(t_peaks) - 1)])
		sources.append(dict(kind='static', x=float(x), y=float(y), peak=float(peak),
							t_peak=tp, flux=_transient_lc(mjd, tp, peak)))

	# Explicit ON-STRAP 150-count transient far from bright catalogued stars
	if len(strap_cols) > 0:
		valid_sc = [int(c) for c in strap_cols if 12 < int(c) < nx - 13]
		if valid_sc:
			sc_mid = valid_sc[len(valid_sc) // 2]
			best_y = int(15 + np.argmin(np.nan_to_num(clean_cpu.ref[15:ny - 15, sc_mid], nan=1e9)))
			sources.append(dict(kind='static_on_strap', x=float(sc_mid), y=float(best_y),
								peak=150.0, t_peak=float(mjd[0] + 12.0),
								flux=_transient_lc(mjd, float(mjd[0] + 12.0), 150.0)))

	for rate in RATES:
		n = min(nfr, int(round(min(nx, ny) * 0.7 / rate)))
		i0 = (nfr - n) // 2
		xs = np.full(nfr, np.nan)
		ys = np.full(nfr, np.nan)
		xs[i0:i0 + n] = 10.0 + rate * np.arange(n) * 0.8
		ys[i0:i0 + n] = 10.0 + rate * np.arange(n) * 0.6
		f = np.where(np.isfinite(xs), MOVING_FLUX, 0.0)
		sources.append(dict(kind='moving', rate=float(rate), xs=xs, ys=ys, peak=float(MOVING_FLUX), flux=f))

	prf0 = _prf_at_center(clean_cpu)
	add = np.zeros((nfr, ny, nx), dtype=np.float64)
	half_s = 7
	for s in sources:
		for t in range(nfr):
			amp = s['flux'][t]
			if amp <= 0:
				continue
			x = (s['x'] if s['kind'] != 'moving' else s['xs'][t]) - shift[t, 1]
			y = (s['y'] if s['kind'] != 'moving' else s['ys'][t]) - shift[t, 0]
			xi, yi = int(np.round(x)), int(np.round(y))
			y0, y1 = max(0, yi - half_s), min(ny, yi + half_s + 1)
			x0, x1 = max(0, xi - half_s), min(nx, xi + half_s + 1)
			if y1 <= y0 or x1 <= x0:
				continue
			loc = _render_prf(prf0, x - x0, y - y0, (y1 - y0, x1 - x0))
			add[t, y0:y1, x0:x1] += amp * loc

	kw_sp = dict(extra_kw, bkg_method='spline')
	out_q5 = {}
	for mode_name, use_gpu, clean_obj in (('cpu', False, clean_cpu), ('gpu', True, clean_gpu)):
		bkg_clean = np.asarray(clean_obj.bkg, dtype=np.float32)
		flux_clean = np.asarray(clean_obj.flux, dtype=np.float32)
		ref_clean = np.asarray(clean_obj.ref, dtype=np.float64)

		inj = make_tess(tpf_path, gaia_csv, vec_dir, prf_dir, use_gpu=use_gpu, cores=cores, extra_kw=kw_sp, timing=False)
		inj.flux = inj.flux + add
		inj.flux_raw = inj.flux_raw + add
		t_inj, _, _, _ = run_timed_reduce(inj)

		bkg_inj = np.asarray(inj.bkg, dtype=np.float32)
		flux_inj = np.asarray(inj.flux, dtype=np.float32)
		ref_inj = np.asarray(inj.ref, dtype=np.float64)
		dref = (ref_inj - ref_clean)[None]
		dbkg = bkg_inj - bkg_clean
		del inj
		gc.collect()

		rows = []
		for s in sources:
			absorbed = np.full(nfr, np.nan)
			recovered = np.full(nfr, np.nan)
			in_ref = np.full(nfr, np.nan)
			near_star = np.zeros(nfr, dtype=bool)
			if s['kind'] != 'moving':
				xi, yi = int(round(s['x'])), int(round(s['y']))
				absorbed[:] = dbkg[:, yi - FOOT:yi + FOOT + 1, xi - FOOT:xi + FOOT + 1].sum(axis=(1, 2))
				base = _fixed_fit(flux_clean, prf0, s['x'], s['y'])
				recovered[:] = _fixed_fit(flux_inj, prf0, s['x'], s['y']) - base
				in_ref[:] = _fixed_fit(dref, prf0, s['x'], s['y'])[0]
			else:
				for t in range(nfr):
					if s['flux'][t] <= 0:
						continue
					xi, yi = int(round(s['xs'][t])), int(round(s['ys'][t]))
					if not (FOOT < xi < nx - FOOT - 1 and FOOT < yi < ny - FOOT - 1):
						continue
					absorbed[t] = dbkg[t, yi - FOOT:yi + FOOT + 1, xi - FOOT:xi + FOOT + 1].sum()
					if gbright.any():
						near_star[t] = np.min(np.hypot(gx[gbright] - s['xs'][t], gy[gbright] - s['ys'][t])) < 2.5
					st = slice(t, t + 1)
					base = _fixed_fit(flux_clean[st], prf0, s['xs'][t], s['ys'][t])[0]
					recovered[t] = _fixed_fit(flux_inj[st], prf0, s['xs'][t], s['ys'][t])[0] - base
					in_ref[t] = _fixed_fit(dref, prf0, s['xs'][t], s['ys'][t])[0]

			expected = s['flux'] - np.nan_to_num(in_ref)
			on = (s['flux'] > 0.5 * s['peak']) & np.isfinite(absorbed) & (~near_star)
			sel = on & (np.abs(expected) > 0.25 * s['peak'])
			frac_abs = absorbed[on] / s['flux'][on] if on.any() else np.array([np.nan])
			frac_rec = recovered[sel] / expected[sel] if sel.any() else np.array([np.nan])
			rows.append(dict(
				kind=s['kind'],
				peak=float(s['peak']),
				rate=float(s.get('rate', 0.0)),
				n_frames=int(on.sum()),
				absorbed_median=float(np.nanmedian(frac_abs)) if np.isfinite(frac_abs).any() else float('nan'),
				recovered_median=float(np.nanmedian(frac_rec)) if np.isfinite(frac_rec).any() else float('nan'),
				recovered_scatter=robust_std(frac_rec),
			))

		st_rows = [r for r in rows if r['kind'] == 'static']
		sp_rows = [r for r in rows if r['kind'] == 'static_on_strap']
		mv_rows = [r for r in rows if r['kind'] == 'moving']
		out_q5[mode_name] = dict(
			inject_reduce_s=float(t_inj),
			static_absorbed_median=float(np.nanmedian([r['absorbed_median'] for r in st_rows])),
			static_recovered_median=float(np.nanmedian([r['recovered_median'] for r in st_rows])),
			on_strap_absorbed_median=float(sp_rows[0]['absorbed_median']) if sp_rows else float('nan'),
			on_strap_recovered_median=float(sp_rows[0]['recovered_median']) if sp_rows else float('nan'),
			moving_absorbed_median=float(np.nanmedian([r['absorbed_median'] for r in mv_rows])),
			moving_recovered_median=float(np.nanmedian([r['recovered_median'] for r in mv_rows])),
			sources=rows,
		)
	return out_q5


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tpf', required=True)
	ap.add_argument('--label', required=True)
	ap.add_argument('--out', required=True)
	ap.add_argument('--gaia-csv', required=True)
	ap.add_argument('--stars-json', default=None)
	ap.add_argument('--vec-dir', default=None)
	ap.add_argument('--prf-dir', default=None)
	ap.add_argument('--cores', type=int, default=4)
	ap.add_argument('--eval-threads', type=int, default=4)
	ap.add_argument('--run-q5', action='store_true')
	ap.add_argument('--skip-default-gpu', action='store_true')
	ap.add_argument('--kw', nargs='*', default=())
	args = ap.parse_args()

	os.makedirs(args.out, exist_ok=True)
	base_kw = parse_kw(args.kw)
	gaia_csv = ensure_gaia_csv(args.gaia_csv, args.tpf)
	gaia_df = pd.read_csv(gaia_csv)

	t_warm = warmup_spline_and_default_gpu(
		args.tpf, gaia_csv, args.vec_dir, args.prf_dir, base_kw,
		run_default_gpu=(not args.skip_default_gpu),
	)
	print(f'[{args.label}] GPU compile warmup: {t_warm:.2f}s', flush=True)

	# 1. Optional same-GPU legacy default background baseline
	default_gpu_info = None
	stars = None
	empty_pos = None
	strap_cols = None
	if gpu_available() and not args.skip_default_gpu:
		kw_def = dict(base_kw, bkg_method='default')
		t0 = time.perf_counter()
		tess_def = make_tess(args.tpf, gaia_csv, args.vec_dir, args.prf_dir,
							 use_gpu=True, cores=args.cores, extra_kw=kw_def, timing=True)
		load_def_s = time.perf_counter() - t0
		red_def_s, stg_def, pool_def_mb, log_def = run_timed_reduce(tess_def)
		print(f'[{args.label}] DEFAULT GPU reduce: {red_def_s:.2f}s (peak pool: {pool_def_mb:.1f} MB)', flush=True)
		print(log_def, flush=True)
		col1 = int(getattr(tess_def, 'column', 0) or 0) + int(getattr(tess_def, '_col_offset', 0) or 0)
		strap_cols = physical_strap_columns(tess_def.ref.shape[1], col1, expand=1)
		trim_post_reduce_ram(tess_def)
		stars = star_list(tess_def, stars_json=args.stars_json)
		empty_pos = empty_positions(tess_def, gaia_df)
		q1_def, q2_def, df_def, _ = eval_q1_q2(tess_def, stars, empty_pos, threads=args.eval_threads)
		q1_def = enrich_q1_slow(q1_def, df_def, strap_cols)
		df_def.to_csv(os.path.join(args.out, f'{args.label}_default_gpu_stars.csv'), index=False)
		default_gpu_info = dict(
			load_s=float(load_def_s),
			reduce_gpu_s=float(red_def_s),
			gpu_peak_mempool_mb=float(pool_def_mb),
			stages_gpu=stg_def,
			q1_gpu=q1_def,
			q2_gpu=q2_def,
		)
		del tess_def
		trim_post_reduce_ram(SimpleNamespace())

	# 2. Spline + physical strap CPU reduction
	kw_sp = dict(base_kw, bkg_method='spline')
	t0 = time.perf_counter()
	tess_cpu = make_tess(args.tpf, gaia_csv, args.vec_dir, args.prf_dir,
						 use_gpu=False, cores=args.cores, extra_kw=kw_sp, timing=True)
	load_cpu_s = time.perf_counter() - t0
	red_cpu_s, stg_cpu, _, log_cpu = run_timed_reduce(tess_cpu)
	print(f'[{args.label}] SPLINE CPU ({args.cores}c) reduce: {red_cpu_s:.2f}s', flush=True)
	print(log_cpu, flush=True)

	n_frames_tot = int(len(tess_cpu.flux))
	shape_2d = list(tess_cpu.flux.shape[1:])
	col1 = int(getattr(tess_cpu, 'column', 0) or 0) + int(getattr(tess_cpu, '_col_offset', 0) or 0)
	if strap_cols is None:
		strap_cols = physical_strap_columns(shape_2d[1], col1, expand=1)
	diag_cpu = dict(getattr(tess_cpu, '_spline_bkg_diagnostics', {}))
	trim_post_reduce_ram(tess_cpu)

	if stars is None:
		stars = star_list(tess_cpu, stars_json=args.stars_json)
	if empty_pos is None:
		empty_pos = empty_positions(tess_cpu, gaia_df)

	q1_cpu, q2_cpu, df_cpu, empty_cpu = eval_q1_q2(tess_cpu, stars, empty_pos, threads=args.eval_threads)
	q1_cpu = enrich_q1_slow(q1_cpu, df_cpu, strap_cols)
	df_cpu.to_csv(os.path.join(args.out, f'{args.label}_spline_cpu_stars.csv'), index=False)

	tmp_flux_path = None
	tmp_bkg_path = None
	if not args.run_q5:
		tmp_flux_path = os.path.join(args.out, f'_{args.label}_tmp_spline_cpu_flux.npy')
		tmp_bkg_path = os.path.join(args.out, f'_{args.label}_tmp_spline_cpu_bkg.npy')
		np.save(tmp_flux_path, tess_cpu.flux)
		np.save(tmp_bkg_path, tess_cpu.bkg)
		cpu_holder = SimpleNamespace(
			shift=np.array(tess_cpu.shift, copy=True),
			ref=np.array(tess_cpu.ref, copy=True),
			zp=getattr(tess_cpu, 'zp', None),
			lc=np.array(tess_cpu.lc, copy=True) if getattr(tess_cpu, 'lc', None) is not None else None,
			flux=None,
			bkg=None,
		)
		del tess_cpu
		trim_post_reduce_ram(cpu_holder)
	else:
		cpu_holder = tess_cpu

	# 3. Spline + physical strap GPU reduction
	t0 = time.perf_counter()
	tess_gpu = make_tess(args.tpf, gaia_csv, args.vec_dir, args.prf_dir,
						 use_gpu=True, cores=args.cores, extra_kw=kw_sp, timing=True)
	load_gpu_s = time.perf_counter() - t0
	red_gpu_s, stg_gpu, pool_gpu_mb, log_gpu = run_timed_reduce(tess_gpu)
	print(f'[{args.label}] SPLINE GPU reduce: {red_gpu_s:.2f}s (speedup vs spline CPU: {red_cpu_s / red_gpu_s:.2f}x, '
		  f'peak pool: {pool_gpu_mb:.1f} MB)', flush=True)
	if default_gpu_info is not None:
		print(f'[{args.label}] SPLINE GPU vs DEFAULT GPU speedup: {default_gpu_info["reduce_gpu_s"] / red_gpu_s:.2f}x '
			  f'({default_gpu_info["reduce_gpu_s"]:.2f}s -> {red_gpu_s:.2f}s)', flush=True)
	print(log_gpu, flush=True)
	diag_gpu = dict(getattr(tess_gpu, '_spline_bkg_diagnostics', {}))
	trim_post_reduce_ram(tess_gpu)

	# 4. CPU vs GPU parity for spline + physical strap
	try:
		if tmp_flux_path is not None:
			cpu_holder.flux = np.load(tmp_flux_path, mmap_mode='r')
			cpu_holder.bkg = np.load(tmp_bkg_path, mmap_mode='r')
		parity = compare_cubes(cpu_holder, tess_gpu)
	finally:
		if tmp_flux_path is not None:
			cpu_holder.flux = None
			cpu_holder.bkg = None
			for p_tmp in (tmp_flux_path, tmp_bkg_path):
				if os.path.exists(p_tmp):
					os.remove(p_tmp)

	if 'strap_eps_col' in diag_cpu and 'strap_eps_col' in diag_gpu:
		parity['strap_eps_max_diff_ppt'] = float(1e3 * np.max(np.abs(np.asarray(diag_gpu['strap_eps_col']) - np.asarray(diag_cpu['strap_eps_col']))))
	if 'strap_gamma_t' in diag_cpu and 'strap_gamma_t' in diag_gpu:
		parity['strap_gamma_max_diff'] = float(np.max(np.abs(np.asarray(diag_gpu['strap_gamma_t']) - np.asarray(diag_cpu['strap_gamma_t']))))

	# 5. Spline GPU Q1 & Q2 quality metrics
	q1_gpu, q2_gpu, df_gpu, empty_gpu = eval_q1_q2(tess_gpu, stars, empty_pos, threads=args.eval_threads)
	q1_gpu = enrich_q1_slow(q1_gpu, df_gpu, strap_cols)
	df_gpu.to_csv(os.path.join(args.out, f'{args.label}_spline_gpu_stars.csv'), index=False)

	q5 = None
	if args.run_q5:
		print(f'[{args.label}] Running Q5 off-strap, on-strap, and moving-asteroid injection recovery...', flush=True)
		q5 = run_q5_spline_injections(
			args.tpf, gaia_csv, args.vec_dir, args.prf_dir, args.cores, base_kw,
			cpu_holder, tess_gpu, empty_pos, strap_cols
		)

	device_name = 'CPU-only'
	if gpu_available():
		import cupy as cp
		device_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode('utf-8', errors='replace')

	def _clean_diag(d):
		return {
			k: v for k, v in d.items()
			if k not in ('strap_eps_col', 'strap_gamma_t', 'sat_mask')
		}

	summary = dict(
		label=args.label,
		tpf=os.path.basename(args.tpf),
		n_frames=n_frames_tot,
		shape=shape_2d,
		cpu_cores=int(args.cores),
		gpu_device=device_name,
		kwargs=base_kw,
		timing=dict(
			gpu_warmup_compile_s=t_warm,
			load_cpu_s=float(load_cpu_s),
			load_gpu_s=float(load_gpu_s),
			spline_cpu_s=float(red_cpu_s),
			spline_gpu_s=float(red_gpu_s),
			default_gpu_s=float(default_gpu_info['reduce_gpu_s']) if default_gpu_info else None,
			speedup_spline_gpu_vs_spline_cpu=float(red_cpu_s / red_gpu_s),
			speedup_spline_gpu_vs_default_gpu=(float(default_gpu_info['reduce_gpu_s'] / red_gpu_s) if default_gpu_info else None),
			spline_gpu_peak_mempool_mb=float(pool_gpu_mb),
			default_gpu_peak_mempool_mb=(float(default_gpu_info['gpu_peak_mempool_mb']) if default_gpu_info else None),
			stages_spline_cpu=stg_cpu,
			stages_spline_gpu=stg_gpu,
			stages_default_gpu=(default_gpu_info['stages_gpu'] if default_gpu_info else None),
		),
		spline_diagnostics_cpu=_clean_diag(diag_cpu),
		spline_diagnostics_gpu=_clean_diag(diag_gpu),
		parity_spline_gpu_vs_cpu=parity,
		quality=dict(
			default_gpu=(dict(q1=default_gpu_info['q1_gpu'], q2=default_gpu_info['q2_gpu']) if default_gpu_info else None),
			spline_cpu=dict(q1=q1_cpu, q2=q2_cpu),
			spline_gpu=dict(q1=q1_gpu, q2=q2_gpu),
			q1_spline_gpu_over_cpu_median_ratio=(
				float(np.nanmedian(df_gpu.precision_ppm / df_cpu.precision_ppm))
				if len(df_cpu) and np.isfinite(df_cpu.precision_ppm).any() else float('nan')
			),
			q2_fast_spline_gpu_over_cpu_median_ratio=(
				float(np.nanmedian(empty_gpu[:, 0] / empty_cpu[:, 0]))
				if len(empty_cpu) and np.isfinite(empty_cpu[:, 0]).any() else float('nan')
			),
			q2_slow_spline_gpu_over_cpu_median_ratio=(
				float(np.nanmedian(empty_gpu[:, 1] / empty_cpu[:, 1]))
				if len(empty_cpu) and np.isfinite(empty_cpu[:, 1]).any() else float('nan')
			),
			q5_spline=q5,
		),
	)

	out_json = os.path.join(args.out, f'{args.label}_spline_strap_gpu_vs_cpu.json')
	with open(out_json, 'w') as f:
		json.dump(summary, f, indent=2)
	print(f'[{args.label}] Wrote {out_json}', flush=True)


if __name__ == '__main__':
	main()

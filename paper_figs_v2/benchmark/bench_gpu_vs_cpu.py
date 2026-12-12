"""Full-sector A100 GPU vs multi-core CPU benchmark and reduction-quality parity suite for TESSreduce.

Measures:
  1. One-time CUDA/NVRTC kernel compile warmup vs steady-state full-sector reduction walltime and per-stage breakdown
  2. Legacy per-pixel correlation_corrector vs vectorized CPU/GPU correlation_corrector walltime (when corr_correction=True)
  3. Direct full-cube numerical parity: shifts (millipixels), reference image, background cube, difference flux cube,
     field zero point (zp), bad-background mask, and target light curve
  4. Q1: 1-h binned and 12-h slow stellar photometric precision (ppm) across magnitude bins (<11, 11-13, 13-15.5),
     plus TESS-SPOC and QLP ratios when --stars-json is supplied
  5. Q2: empty-position fast (frame-to-frame) and slow (6-h running median) false flux in counts/s and mJy
  6. Q5 (--run-q5): uncatalogued static transient (peaks 20, 80, 300, 1200 counts/s) and moving asteroid
     (0.3 and 0.05 px/frame at 100 counts/s) background absorption and difference-flux recovery on both CPU and GPU

All inputs (TPF FITS, Gaia catalogue CSV, TESSVectors CSV, TESS PRF directory) are loaded from pinned local paths;
if --gaia-csv does not exist yet, it is queried once via external_load_cat and saved to --gaia-csv for provenance.
"""
import argparse
import contextlib
import gc
import io
import json
import os
import re
import sys
import time

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from joblib import Parallel, delayed
from scipy.ndimage import median_filter
from scipy.stats import pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
REPO = os.path.dirname(FIGS)
sys.path.insert(0, REPO)

import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402
from tessreduce.catalog_tools import Get_Catalogue  # noqa: E402
from tessreduce.gpu_backend import gpu_available, vectorized_correlation_cor  # noqa: E402
from tessreduce.lastpercent import _correct_pixel_correlation, _find_bkg_cor  # noqa: E402

MAG_MAX = 15.5
EDGE = 6
PEAKS = (20.0, 80.0, 300.0, 1200.0)
RATES = (0.3, 0.05)
MOVING_FLUX = 100.0
FOOT = 4


def parse_kw(items):
	kw = {}
	for a in items or ():
		k, v = a.split('=', 1)
		if v in ('True', 'False', 'None'):
			v = {'True': True, 'False': False, 'None': None}[v]
		else:
			try:
				v = int(v)
			except ValueError:
				try:
					v = float(v)
				except ValueError:
					pass
		kw[k] = v
	return kw


def robust_std(x):
	x = np.asarray(x, dtype=np.float64)
	x = x[np.isfinite(x)]
	return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float('nan')


def precision_1h_ppm(t, f):
	"""Robust scatter (ppm) of the 1-h binned light curve after dividing by a 12-h running median."""
	ok = np.isfinite(t) & np.isfinite(f)
	if ok.sum() < 100:
		return float('nan')
	med_f = np.nanmedian(f[ok])
	if not np.isfinite(med_f) or med_f <= 0:
		return float('nan')
	t_ok = t[ok]
	f_ok = f[ok] / med_f
	dt = float(np.median(np.diff(t_ok)))
	trend = median_filter(f_ok, size=max(int(round(0.5 / dt)) | 1, 3), mode='nearest')
	r = f_ok / trend
	edges = np.arange(t_ok.min(), t_ok.max() + 1.0 / 24.0, 1.0 / 24.0)
	idx = np.digitize(t_ok, edges)
	rb = np.array([np.mean(r[idx == k]) for k in np.unique(idx) if (idx == k).sum() >= 0.5 / 24.0 / dt])
	if len(rb) < 5:
		return float('nan')
	return float(1e6 * 1.4826 * np.median(np.abs(rb - np.median(rb))))


def ensure_gaia_csv(gaia_csv_path, tpf_path):
	"""Load or save Gaia catalogue CSV covering the full TPF footprint."""
	if gaia_csv_path and os.path.isfile(gaia_csv_path):
		return gaia_csv_path
	with fits.open(tpf_path, memmap=True) as hdul:
		wcs = WCS(hdul[2].header)
		sample = hdul[1].data['FLUX'][0]
		ny, nx = sample.shape
	ra_c, dec_c = wcs.all_pix2world(nx / 2.0, ny / 2.0, 0)
	df = Get_Catalogue(float(ra_c), float(dec_c), (1, int(ny), int(nx)), Catalog='gaia')
	if 'RA_ICRS' in df.columns and 'ra' not in df.columns:
		df = df.rename(columns={'RA_ICRS': 'ra', 'DE_ICRS': 'dec'})
	os.makedirs(os.path.dirname(os.path.abspath(gaia_csv_path)), exist_ok=True)
	df.to_csv(gaia_csv_path, index=False)
	return gaia_csv_path


def parse_stage_log(log_text):
	stages = {}
	for line in log_text.splitlines():
		m = re.match(r'\s*(.+?)\s+([\d.]+)s\s+\(\s*[\d.]+%\)', line)
		if m:
			stages.setdefault(m.group(1).strip(), []).append(float(m.group(2)))
	return stages


def warmup_gpu_kernels(tpf_path, gaia_csv, vec_dir, prf_dir, extra_kw):
	"""Run a tiny 12-frame slice on GPU to trigger NVRTC kernel compilation before steady-state timing."""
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
		# Pick a 36-frame quiet-background contiguous window so every low-background GPU kernel is compiled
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

	t0 = time.perf_counter()
	inst = tr.tessreduce(
		flux=flux, mjd=mjd, wcs=wcs, ra=float(ra), dec=float(dec),
		sector=sector, camera=camera, ccd=ccd, ref_ind=0,
		reduce=False, plot=False, verbose=0, calibrate=False, create_lc=False,
		vector_path=vec_dir, prf_path=prf_dir, gpu=True,
		col_offset=extra_kw.get('col_offset', 0),
		corr_correction=extra_kw.get('corr_correction', False),
		orbit_ref=extra_kw.get('orbit_ref', False),
	)
	inst.eflux = eflux
	inst._catalogue_path = gaia_csv
	with contextlib.redirect_stdout(io.StringIO()):
		inst.reduce()
	cp.cuda.Stream.null.synchronize()
	dt = time.perf_counter() - t0
	del inst
	gc.collect()
	cp.get_default_memory_pool().free_all_blocks()
	cp.get_default_pinned_memory_pool().free_all_blocks()
	return float(dt)


def make_tess(tpf_path, gaia_csv, vec_dir, prf_dir, use_gpu, cores, extra_kw, timing=True):
	kw = dict(extra_kw)
	inst = tr.tessreduce(
		tpf=tpf_path,
		plot=False,
		verbose=1 if timing else 0,
		timing=timing,
		phot_method='scene',
		quality_bitmask='default',
		vector_path=vec_dir,
		prf_path=prf_dir,
		num_cores=cores,
		parallel=(cores > 1),
		gpu=use_gpu,
		reduce=False,
		**kw,
	)
	inst._catalogue_path = gaia_csv
	return inst


def run_timed_reduce(inst):
	if getattr(inst, 'gpu', False) and gpu_available():
		import cupy as cp
		cp.get_default_memory_pool().free_all_blocks()
		cp.cuda.Stream.null.synchronize()
	buf = io.StringIO()
	t0 = time.perf_counter()
	with contextlib.redirect_stdout(buf):
		inst.reduce()
	if getattr(inst, 'gpu', False) and gpu_available():
		import cupy as cp
		cp.cuda.Stream.null.synchronize()
		peak_pool_mb = float(cp.get_default_memory_pool().total_bytes() / (1024.0 ** 2))
	else:
		peak_pool_mb = 0.0
	dt = time.perf_counter() - t0
	log = buf.getvalue()
	return float(dt), parse_stage_log(log), peak_pool_mb, log


def star_list(tess, stars_json=None, max_stars=250):
	ny, nx = tess.ref.shape
	if stars_json and os.path.isfile(stars_json):
		rows = json.load(open(stars_json))
		out = [(str(r['tic']), float(r['tmag']), float(r['x']), float(r['y']),
				float(r.get('tess_spoc', np.nan)), float(r.get('qlp', np.nan))) for r in rows]
	else:
		cat = pd.read_csv(tess._catalogue_path)
		x, y = tess.wcs.all_world2pix(cat['ra'].values, cat['dec'].values, 0)
		rpmag = cat['RPmag'].values if 'RPmag' in cat.columns else cat['Gmag'].values
		mag = rpmag + 0.3561
		order = np.argsort(np.where(np.isfinite(mag), mag, 99.0))
		out = []
		for i in order:
			m, xx, yy = float(mag[i]), float(x[i]), float(y[i])
			if np.isfinite(m) and m < MAG_MAX and EDGE < xx < nx - EDGE - 1 and EDGE < yy < ny - EDGE - 1:
				out.append((str(int(i)), m, xx, yy, float('nan'), float('nan')))
				if len(out) >= max_stars:
					break
		return out
	return [o for o in out if EDGE < o[2] < nx - EDGE - 1 and EDGE < o[3] < ny - EDGE - 1]


def eval_one_star(tess, s):
	name, mag, x, y, spoc, qlp = s
	try:
		# If orbit_ref subtracted per-orbit medians from tess.flux, restore total star flux from orbit_refs or ref
		if getattr(tess, 'orbit_ref', False) and getattr(tess, 'orbit_refs', None):
			# Build temporary non-differenced star stamp or pass diff=False when supported
			lc, _ = tess.diff_lc(diff=False, x=x, y=y, plot=False)
		else:
			lc, _ = tess.diff_lc(diff=False, x=x, y=y, plot=False)
		t_arr = np.asarray(lc[0], dtype=float)
		f_arr = np.asarray(lc[1], dtype=float)
		e_arr = np.asarray(lc[2], dtype=float)
		p = precision_1h_ppm(t_arr, f_arr)
		med_f = float(np.nanmedian(f_arr))
		med_err = float(np.nanmedian(e_arr) / med_f * 1e6) if med_f > 0 else float('nan')
		okf = np.isfinite(f_arr) & (f_arr > 0) & np.isfinite(t_arr)
		if okf.sum() > 100:
			dtf = float(np.nanmedian(np.diff(t_arr[okf])))
			slow = median_filter(f_arr[okf] / np.nanmedian(f_arr[okf]), size=max(int(round(0.5 / dtf)) | 1, 3), mode='nearest')
			slow_ppm = float(1e6 * np.std(slow))
		else:
			slow_ppm = float('nan')
	except Exception:
		p, med_err, slow_ppm = float('nan'), float('nan'), float('nan')
	return dict(name=name, mag=mag, x=x, y=y, precision_ppm=p, formal_err_ppm=med_err,
				spoc_ppm=spoc, qlp_ppm=qlp, slow_ppm=slow_ppm)


def empty_positions(tess, gaia, max_pos=160):
	ny, nx = tess.ref.shape
	gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
	g = gaia['Gmag'].values
	tx, ty = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
	step = 3 if max(nx, ny) <= 120 else 8
	for faint, r_bright in ((19.5, 3.5), (18.5, 3.5), (17.5, 3.5), (16.5, 3.5), (16.5, 3.0), (15.5, 2.5)):
		pos = []
		b_sel = g < 16
		f_sel = g < faint
		for y in range(EDGE + 2, ny - EDGE - 2, step):
			for x in range(EDGE + 2, nx - EDGE - 2, step):
				d = np.hypot(gx - x, gy - y)
				d_b = np.min(d[b_sel]) if b_sel.any() else 99.0
				d_f = np.min(d[f_sel]) if f_sel.any() else 99.0
				if d_b > r_bright and d_f > 2.0 and np.hypot(tx - x, ty - y) > 8.0:
					pos.append((x + 0.3, y - 0.2))
		if len(pos) >= 40:
			break
	if len(pos) > max_pos:
		rng = np.random.default_rng(17)
		idx = np.sort(rng.choice(len(pos), size=max_pos, replace=False))
		pos = [pos[i] for i in idx]
	return pos


def eval_one_empty(tess, xy, dt):
	try:
		f, e = tess.scene_photometry(xy[0], xy[1], diff=True, snap='fixed', neighbours=False, bkg_poly_order=1)
	except Exception:
		return float('nan'), float('nan'), float('nan')
	f = np.asarray(f, dtype=float)
	ok = np.isfinite(f)
	if ok.sum() < 20:
		return float('nan'), float('nan'), float('nan')
	slow = median_filter(f[ok], size=max(int(round(0.25 / dt)) | 1, 3), mode='nearest')
	return robust_std(f[ok]), robust_std(slow), float(np.nanmedian(e))


def trim_post_reduce_ram(inst):
	"""Release large intermediate cubes no longer needed after reduce() and return heap pages to OS."""
	inst.flux_raw = None
	inst._bkgmask = None
	inst._sharp_masks = None
	if getattr(inst, 'mask', None) is not None and np.ndim(inst.mask) == 3:
		inst.mask = np.array(inst.mask[0], copy=True)
	if getattr(inst, 'qe', None) is not None and np.ndim(inst.qe) == 3 and inst.qe.shape[1] > 1:
		row0 = np.array(inst.qe[:, :1, :], copy=True)
		inst.qe = np.broadcast_to(row0, inst.qe.shape)
	try:
		from joblib.externals.loky import get_reusable_executor
		get_reusable_executor().shutdown(wait=True)
	except Exception:
		pass
	if gpu_available():
		try:
			import cupy as cp
			cp.get_default_memory_pool().free_all_blocks()
			cp.get_default_pinned_memory_pool().free_all_blocks()
		except Exception:
			pass
	gc.collect()
	try:
		import ctypes
		ctypes.CDLL('libc.so.6').malloc_trim(0)
	except Exception:
		pass


def eval_q1_q2(tess, stars, empty_pos, threads=8):
	saved_gpu = getattr(tess, 'gpu', False)
	tess.gpu = False
	eff_threads = min(int(threads), 4) if (tess.ref.size > 20000) else int(threads)
	try:
		t0 = time.perf_counter()
		s_rows = Parallel(n_jobs=eff_threads, backend='threading')(delayed(eval_one_star)(tess, s) for s in stars)
		t_q1 = time.perf_counter() - t0
		df = pd.DataFrame(s_rows)

		dt = float(np.nanmedian(np.diff(tess.mjd)))
		t0 = time.perf_counter()
		e_res = np.array(Parallel(n_jobs=eff_threads, backend='threading')(delayed(eval_one_empty)(tess, xy, dt) for xy in empty_pos))
		t_q2 = time.perf_counter() - t0
	finally:
		tess.gpu = saved_gpu

	zp_val = float(getattr(tess, 'zp', np.nan)) if getattr(tess, 'zp', None) is not None else float('nan')
	scale = 3631e3 * (10.0 ** (-0.4 * zp_val)) if np.isfinite(zp_val) else float('nan')

	def med_col(col, sel):
		return float(np.nanmedian(df[col][sel])) if len(df) and sel.sum() else float('nan')

	q1 = dict(
		n=int(np.isfinite(df.precision_ppm).sum()) if len(df) else 0,
		time_s=float(t_q1),
		median_ppm_mag_lt_11=med_col('precision_ppm', df.mag < 11) if len(df) else float('nan'),
		median_ppm_11_13=med_col('precision_ppm', (df.mag >= 11) & (df.mag < 13)) if len(df) else float('nan'),
		median_ppm_13_15=med_col('precision_ppm', (df.mag >= 13) & (df.mag < 15.5)) if len(df) else float('nan'),
		median_slow_ppm_lt_13=med_col('slow_ppm', df.mag < 13) if len(df) else float('nan'),
		ratio_spoc=float(np.nanmedian(df.precision_ppm / df.spoc_ppm)) if len(df) and np.isfinite(df.spoc_ppm).any() else float('nan'),
		ratio_qlp=float(np.nanmedian(df.precision_ppm / df.qlp_ppm)) if len(df) and np.isfinite(df.qlp_ppm).any() else float('nan'),
	)
	q2 = dict(
		n=int(np.isfinite(e_res[:, 0]).sum()) if len(e_res) else 0,
		time_s=float(t_q2),
		fast_counts=float(np.nanmedian(e_res[:, 0])) if len(e_res) else float('nan'),
		slow_counts=float(np.nanmedian(e_res[:, 1])) if len(e_res) else float('nan'),
		fast_mjy=float(np.nanmedian(e_res[:, 0]) * scale) if len(e_res) and np.isfinite(scale) else float('nan'),
		slow_mjy=float(np.nanmedian(e_res[:, 1]) * scale) if len(e_res) and np.isfinite(scale) else float('nan'),
		formal_err_counts=float(np.nanmedian(e_res[:, 2])) if len(e_res) else float('nan'),
	)
	return q1, q2, df, e_res


def compare_cubes(tess_cpu, tess_gpu):
	"""Compute direct pixel-by-pixel and light-curve numerical differences between CPU and GPU reductions."""
	sh_c = np.asarray(tess_cpu.shift, dtype=np.float64)
	sh_g = np.asarray(tess_gpu.shift, dtype=np.float64)
	dsh = sh_g - sh_c
	ok_sh = np.all(np.isfinite(dsh), axis=1)

	dref = np.asarray(tess_gpu.ref, dtype=np.float64) - np.asarray(tess_cpu.ref, dtype=np.float64)
	ref_mad = robust_std(dref)
	ref_max = float(np.nanmax(np.abs(dref)))
	del dref

	ny, nx = tess_cpu.ref.shape
	nfr = len(tess_gpu.flux)

	# Use float32 difference cubes computed in 32-row strips so compare_cubes adds <1 GB RAM on 266x266
	dbkg = np.empty((nfr, ny, nx), dtype=np.float32)
	for r0 in range(0, ny, 32):
		r1 = min(ny, r0 + 32)
		dbkg[:, r0:r1, :] = (np.asarray(tess_gpu.bkg[:, r0:r1, :], dtype=np.float64)
							 - np.asarray(tess_cpu.bkg[:, r0:r1, :], dtype=np.float64)).astype(np.float32)
	bkg_mad = robust_std(dbkg)
	bkg_p99 = float(np.nanpercentile(np.abs(dbkg), 99))
	bkg_max = float(np.nanmax(np.abs(dbkg)))
	del dbkg

	sig_pix = np.empty((ny, nx), dtype=np.float64)
	nan_cnt_cpu = 0
	for r0 in range(0, ny, 32):
		r1 = min(ny, r0 + 32)
		strip = np.asarray(tess_cpu.flux[:, r0:r1, :], dtype=np.float64)
		nan_cnt_cpu += int(np.isnan(strip).sum())
		m_s = np.nanmedian(strip, axis=0)
		sig_pix[r0:r1, :] = 1.4826 * np.nanmedian(np.abs(strip - m_s[None, :, :]), axis=0)
	sig_safe = np.where(np.isfinite(sig_pix) & (sig_pix > 1e-6), sig_pix, np.nan).astype(np.float32)

	dflx = np.empty((nfr, ny, nx), dtype=np.float32)
	for r0 in range(0, ny, 32):
		r1 = min(ny, r0 + 32)
		dflx[:, r0:r1, :] = (np.asarray(tess_gpu.flux[:, r0:r1, :], dtype=np.float64)
							 - np.asarray(tess_cpu.flux[:, r0:r1, :], dtype=np.float64)).astype(np.float32)
	flux_mad = robust_std(dflx)
	flux_p99 = float(np.nanpercentile(np.abs(dflx), 99))
	flux_max = float(np.nanmax(np.abs(dflx)))
	dflx /= sig_safe[None, :, :]
	flux_mad_sig = robust_std(dflx)
	flux_p99_sig = float(np.nanpercentile(np.abs(dflx[np.isfinite(dflx)]), 99))
	del dflx

	parity = dict(
		shift_rms_dy_mpx=float(1e3 * np.sqrt(np.mean(dsh[ok_sh, 0] ** 2))) if ok_sh.any() else float('nan'),
		shift_rms_dx_mpx=float(1e3 * np.sqrt(np.mean(dsh[ok_sh, 1] ** 2))) if ok_sh.any() else float('nan'),
		shift_p99_abs_mpx=float(1e3 * np.nanpercentile(np.abs(dsh[ok_sh]), 99)) if ok_sh.any() else float('nan'),
		shift_max_abs_mpx=float(1e3 * np.nanmax(np.abs(dsh[ok_sh]))) if ok_sh.any() else float('nan'),
		ref_mad_counts=ref_mad,
		ref_max_abs_counts=ref_max,
		bkg_mad_counts=bkg_mad,
		bkg_p99_abs_counts=bkg_p99,
		bkg_max_abs_counts=bkg_max,
		flux_mad_counts=flux_mad,
		flux_p99_abs_counts=flux_p99,
		flux_max_abs_counts=flux_max,
		flux_mad_in_pixel_sigma=flux_mad_sig,
		flux_p99_in_pixel_sigma=flux_p99_sig,
		flux_nan_count_cpu=nan_cnt_cpu,
		flux_nan_count_gpu=int(np.isnan(tess_gpu.flux).sum()),
	)

	if getattr(tess_cpu, 'bad_bkg', None) is not None and getattr(tess_gpu, 'bad_bkg', None) is not None:
		parity['bad_bkg_agreement_frac'] = float(np.mean(np.asarray(tess_cpu.bad_bkg) == np.asarray(tess_gpu.bad_bkg)))

	zp_c = getattr(tess_cpu, 'zp', None)
	zp_g = getattr(tess_gpu, 'zp', None)
	if zp_c is not None and zp_g is not None and np.isfinite(zp_c) and np.isfinite(zp_g):
		parity['zp_cpu'] = float(zp_c)
		parity['zp_gpu'] = float(zp_g)
		parity['zp_diff_mag'] = float(zp_g - zp_c)

	lc_c = getattr(tess_cpu, 'lc', None)
	lc_g = getattr(tess_gpu, 'lc', None)
	if lc_c is not None and lc_g is not None and len(lc_c) >= 2 and len(lc_g) >= 2:
		fc = np.asarray(lc_c[1], dtype=np.float64)
		fg = np.asarray(lc_g[1], dtype=np.float64)
		ok = np.isfinite(fc) & np.isfinite(fg)
		if ok.sum() > 10:
			parity['target_lc_cpu_robust_std'] = robust_std(fc[ok])
			parity['target_lc_gpu_robust_std'] = robust_std(fg[ok])
			parity['target_lc_diff_mad_counts'] = robust_std(fg[ok] - fc[ok])
			parity['target_lc_pearson_r'] = float(pearsonr(fc[ok], fg[ok])[0])

	return parity


def _prf_at_center(tess):
	ny, nx = tess.ref.shape
	col, row = tess._ccd_col_row(nx // 2, ny // 2)
	return sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path)


def _render_prf(prf, x, y, shape):
	p = prf.locate(x, y, shape)
	s = float(np.nansum(p))
	return p / s if s > 0 else np.zeros(shape, dtype=np.float64)


def _transient_lc(t, t_peak, peak):
	f = np.zeros_like(t, dtype=np.float64)
	rise = (t > t_peak - 5.0) & (t <= t_peak)
	f[rise] = peak * ((t[rise] - (t_peak - 5.0)) / 5.0) ** 2
	dec = t > t_peak
	f[dec] = peak * np.exp(-(t[dec] - t_peak) / 10.0)
	return f


def _fixed_fit(cube, prf, x, y, size=9):
	xi, yi = int(np.round(x)), int(np.round(y))
	half = size // 2
	cent = (size - 1) / 2.0
	A, _ = sp.build_design_matrix(prf, cent, (x - xi, y - yi), [], size, poly_order=1, include_psf_derivatives=True)
	stamp = cube[:, yi - half:yi + half + 1, xi - half:xi + half + 1]
	flux, _, _ = sp.fit_scene_lightcurve(stamp, A)
	return flux


def run_q5_injection_compare(tpf_path, gaia_csv, vec_dir, prf_dir, cores, extra_kw, clean_cpu, clean_gpu, empty_pos):
	"""Inject identical static transients and moving asteroids and compare Q5 recovery on CPU vs GPU."""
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
		if len(chosen) == 3 * len(PEAKS):
			break

	mjd = np.asarray(clean_cpu.mjd, dtype=np.float64)
	ny, nx = clean_cpu.ref.shape
	nfr = len(mjd)
	sources = []
	t_peaks = (mjd[0] + 6.0, mjd[0] + 12.0, mjd[0] + 18.0)
	for k, (x, y) in enumerate(chosen):
		peak = PEAKS[k % len(PEAKS)]
		tp = float(t_peaks[min(k // len(PEAKS), len(t_peaks) - 1)])
		sources.append(dict(kind='static', x=float(x), y=float(y), peak=float(peak),
							t_peak=tp, flux=_transient_lc(mjd, tp, peak)))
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
	# Render only into an 11x11 stamp around each injected source position for fast exact PRF injection
	add = np.zeros((nfr, ny, nx), dtype=np.float64)
	half_s = 7
	stamp_w = 2 * half_s + 1
	for s in sources:
		for t in range(nfr):
			amp = s['flux'][t]
			if amp <= 0:
				continue
			x = (s['x'] if s['kind'] == 'static' else s['xs'][t]) - shift[t, 1]
			y = (s['y'] if s['kind'] == 'static' else s['ys'][t]) - shift[t, 0]
			xi, yi = int(np.round(x)), int(np.round(y))
			y0, y1 = max(0, yi - half_s), min(ny, yi + half_s + 1)
			x0, x1 = max(0, xi - half_s), min(nx, xi + half_s + 1)
			if y1 <= y0 or x1 <= x0:
				continue
			loc = _render_prf(prf0, x - x0, y - y0, (y1 - y0, x1 - x0))
			add[t, y0:y1, x0:x1] += amp * loc

	out_q5 = {}
	for mode_name, use_gpu, clean_obj in (('cpu', False, clean_cpu), ('gpu', True, clean_gpu)):
		bkg_clean = np.asarray(clean_obj.bkg, dtype=np.float32)
		flux_clean = np.asarray(clean_obj.flux, dtype=np.float32)
		ref_clean = np.asarray(clean_obj.ref, dtype=np.float64)

		inj = make_tess(tpf_path, gaia_csv, vec_dir, prf_dir, use_gpu=use_gpu, cores=cores, extra_kw=extra_kw, timing=False)
		inj.flux = inj.flux + add
		inj.flux_raw = inj.flux_raw + add
		t_inj, _, _, _ = run_timed_reduce(inj)

		bkg_inj = np.asarray(inj.bkg, dtype=np.float32)
		flux_inj = np.asarray(inj.flux, dtype=np.float32)
		ref_inj = np.asarray(inj.ref, dtype=np.float64)
		if getattr(inj, 'orbit_ref', False) and getattr(inj, 'orbit_refs', None):
			# Per-orbit reference difference per frame
			segs = inj.orbit_segments
			dref_cube = np.empty((nfr, ny, nx), dtype=np.float64)
			for seg_id in np.unique(segs):
				ms = segs == seg_id
				dref_cube[ms] = inj.orbit_refs[seg_id] - clean_obj.orbit_refs[seg_id]
		else:
			dref_cube = None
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
			if s['kind'] == 'static':
				xi, yi = int(round(s['x'])), int(round(s['y']))
				absorbed[:] = dbkg[:, yi - FOOT:yi + FOOT + 1, xi - FOOT:xi + FOOT + 1].sum(axis=(1, 2))
				base = _fixed_fit(flux_clean, prf0, s['x'], s['y'])
				recovered[:] = _fixed_fit(flux_inj, prf0, s['x'], s['y']) - base
				if dref_cube is not None:
					in_ref[:] = _fixed_fit(dref_cube, prf0, s['x'], s['y'])
				else:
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
					ref_sl = dref_cube[st] if dref_cube is not None else dref
					in_ref[t] = _fixed_fit(ref_sl, prf0, s['xs'][t], s['ys'][t])[0]

			expected = s['flux'] - np.nan_to_num(in_ref)
			on = (s['flux'] > 0.5 * s['peak']) & np.isfinite(absorbed) & (~near_star)
			sel = on & (np.abs(expected) > 0.25 * s['peak'])
			frac_abs = absorbed[on] / s['flux'][on] if on.any() else np.array([np.nan])
			frac_rec = recovered[sel] / expected[sel] if sel.any() else np.array([np.nan])
			row = dict(
				kind=s['kind'],
				peak=float(s['peak']),
				rate=float(s.get('rate', 0.0)),
				n_frames=int(on.sum()),
				absorbed_median=float(np.nanmedian(frac_abs)) if np.isfinite(frac_abs).any() else float('nan'),
				recovered_median=float(np.nanmedian(frac_rec)) if np.isfinite(frac_rec).any() else float('nan'),
				recovered_scatter=robust_std(frac_rec),
			)
			rows.append(row)

		static_rows = [r for r in rows if r['kind'] == 'static']
		mov_rows = [r for r in rows if r['kind'] == 'moving']
		out_q5[mode_name] = dict(
			inject_reduce_s=float(t_inj),
			static_absorbed_median=float(np.nanmedian([r['absorbed_median'] for r in static_rows])),
			static_recovered_median=float(np.nanmedian([r['recovered_median'] for r in static_rows])),
			moving_absorbed_median=float(np.nanmedian([r['absorbed_median'] for r in mov_rows])),
			moving_recovered_median=float(np.nanmedian([r['recovered_median'] for r in mov_rows])),
			sources=rows,
		)
	return out_q5


def benchmark_legacy_vs_vectorized_corr(tess_cpu, cores):
	"""Measure pre-vectorization joblib correlation_corrector vs vectorized CPU and GPU on the reduced cube."""
	t0 = time.perf_counter()
	_, _ = vectorized_correlation_cor(tess_cpu, limit=0.8, use_gpu=False)
	t_vec_cpu = time.perf_counter() - t0

	if gpu_available():
		import cupy as cp
		cp.cuda.Stream.null.synchronize()
		t0 = time.perf_counter()
		_, _ = vectorized_correlation_cor(tess_cpu, limit=0.8, use_gpu=True)
		cp.cuda.Stream.null.synchronize()
		t_vec_gpu = time.perf_counter() - t0
	else:
		t_vec_gpu = float('nan')

	# Time legacy _find_bkg_cor on a 1/8 spatial subset if NY*NX > 20000 to avoid wasting >60 s, or full on 90x90
	ny, nx = tess_cpu.ref.shape
	if ny * nx <= 12000:
		t0 = time.perf_counter()
		cors = _find_bkg_cor(tess_cpu, cores)
		mask2d = tess_cpu.mask[0] if tess_cpu.mask.ndim == 3 else tess_cpu.mask
		src_pix = (mask2d & 3) > 0
		y, x = np.where((cors > 0.8) & src_pix)
		fl = tess_cpu.flux.copy()
		for yi, xi in zip(y, x):
			fl[:, yi, xi] = _correct_pixel_correlation(fl[:, yi, xi], tess_cpu.bkg[:, yi, xi])
		t_legacy = time.perf_counter() - t0
		scaled = False
	else:
		# Sub-crop 94x94 (= 8836 px, 1/8 of 266x266) and scale linearly by pixel count
		sub = object.__new__(tr.tessreduce)
		sub.flux = tess_cpu.flux[:, :94, :94]
		sub.bkg = tess_cpu.bkg[:, :94, :94]
		sub.ref = tess_cpu.ref[:94, :94]
		sub.mask = tess_cpu.mask[:94, :94] if tess_cpu.mask.ndim == 2 else tess_cpu.mask[:, :94, :94]
		sub.backend = tess_cpu.backend
		sub.verbose = 0
		t0 = time.perf_counter()
		_ = _find_bkg_cor(sub, cores)
		dt_sub = time.perf_counter() - t0
		n_fin_full = int(np.isfinite(tess_cpu.ref).sum())
		n_fin_sub = max(int(np.isfinite(sub.ref).sum()), 1)
		t_legacy = dt_sub * (n_fin_full / n_fin_sub)
		scaled = True

	return dict(
		legacy_joblib_cpu_s=float(t_legacy),
		legacy_extrapolated_from_subcrop=scaled,
		vectorized_cpu_s=float(t_vec_cpu),
		vectorized_gpu_s=float(t_vec_gpu),
		speedup_vec_cpu_vs_legacy=float(t_legacy / max(t_vec_cpu, 1e-6)),
		speedup_vec_gpu_vs_legacy=float(t_legacy / max(t_vec_gpu, 1e-6)) if np.isfinite(t_vec_gpu) else float('nan'),
	)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--tpf', required=True, help='Path to TPF / astrocut FITS file')
	ap.add_argument('--label', required=True, help='Short benchmark label (e.g. yzo, toi519, s27_cut50)')
	ap.add_argument('--out', required=True, help='Output directory for JSON summary and per-star CSVs')
	ap.add_argument('--gaia-csv', required=True, help='Cached Gaia catalogue CSV path')
	ap.add_argument('--stars-json', default=None, help='Optional reference star precision JSON (e.g. TOI-519)')
	ap.add_argument('--vec-dir', default=None, help='Local TESSVectors directory')
	ap.add_argument('--prf-dir', default=None, help='Local TESS PRF directory')
	ap.add_argument('--cores', type=int, default=8, help='CPU worker cores for CPU baseline')
	ap.add_argument('--eval-threads', type=int, default=8, help='Threads for Q1/Q2 evaluation')
	ap.add_argument('--run-q5', action='store_true', help='Also run Q5 static+moving source injection test')
	ap.add_argument('--gpu-smoke-only', action='store_true', help='Time and verify full GPU reduction + peak VRAM only')
	ap.add_argument('--kw', nargs='*', default=(), help='Extra key=value kwargs for tessreduce()')
	args = ap.parse_args()

	os.makedirs(args.out, exist_ok=True)
	extra_kw = parse_kw(args.kw)
	gaia_csv = ensure_gaia_csv(args.gaia_csv, args.tpf)
	print(f'[{args.label}] gpu_available={gpu_available()}, cores={args.cores}, kw={extra_kw}', flush=True)

	# 1. Warmup GPU kernels so one-time NVRTC compile is reported separately
	t_warmup = warmup_gpu_kernels(args.tpf, gaia_csv, args.vec_dir, args.prf_dir, extra_kw)
	print(f'[{args.label}] GPU kernel compile warmup: {t_warmup:.2f}s', flush=True)

	if args.gpu_smoke_only:
		t0 = time.perf_counter()
		tess_gpu = make_tess(args.tpf, gaia_csv, args.vec_dir, args.prf_dir,
							 use_gpu=True, cores=args.cores, extra_kw=extra_kw, timing=True)
		load_gpu_s = time.perf_counter() - t0
		reduce_gpu_s, stages_gpu, peak_pool_mb, log_gpu = run_timed_reduce(tess_gpu)
		print(f'[{args.label}] GPU-only reduce: {reduce_gpu_s:.2f}s (load: {load_gpu_s:.2f}s, peak pool: {peak_pool_mb:.1f} MB)', flush=True)
		print(log_gpu, flush=True)
		trim_post_reduce_ram(tess_gpu)
		gaia_df = pd.read_csv(gaia_csv)
		stars = star_list(tess_gpu, stars_json=args.stars_json)
		empty_pos = empty_positions(tess_gpu, gaia_df)
		q1_gpu, q2_gpu, _, _ = eval_q1_q2(tess_gpu, stars, empty_pos, threads=args.eval_threads)
		print(f'[{args.label}] GPU-only Q1={q1_gpu}, Q2={q2_gpu}', flush=True)
		return

	# 2. CPU full-sector reduction
	t0 = time.perf_counter()
	tess_cpu = make_tess(args.tpf, gaia_csv, args.vec_dir, args.prf_dir,
						 use_gpu=False, cores=args.cores, extra_kw=extra_kw, timing=True)
	load_cpu_s = time.perf_counter() - t0
	reduce_cpu_s, stages_cpu, _, log_cpu = run_timed_reduce(tess_cpu)
	print(f'[{args.label}] CPU ({args.cores} cores) reduce: {reduce_cpu_s:.2f}s', flush=True)
	print(log_cpu, flush=True)

	n_frames_tot = int(len(tess_cpu.flux))
	shape_2d = list(tess_cpu.flux.shape[1:])
	trim_post_reduce_ram(tess_cpu)

	# Measure legacy vs vectorized correlation_corrector so pre-vectorization dev CPU time is also recorded
	corr_bench = benchmark_legacy_vs_vectorized_corr(tess_cpu, args.cores)
	trim_post_reduce_ram(tess_cpu)
	if extra_kw.get('corr_correction', False):
		est_dev_cpu_s = reduce_cpu_s - corr_bench['vectorized_cpu_s'] + corr_bench['legacy_joblib_cpu_s']
	else:
		est_dev_cpu_s = reduce_cpu_s

	# Evaluate CPU Q1 & Q2 before running GPU so tess_cpu RAM can be released on large 266x266 cubes
	gaia_df = pd.read_csv(gaia_csv)
	stars = star_list(tess_cpu, stars_json=args.stars_json)
	empty_pos = empty_positions(tess_cpu, gaia_df)
	print(f'[{args.label}] Evaluating CPU Q1 ({len(stars)} stars) and Q2 ({len(empty_pos)} empty positions)...', flush=True)
	q1_cpu, q2_cpu, df_cpu, empty_cpu = eval_q1_q2(tess_cpu, stars, empty_pos, threads=args.eval_threads)
	df_cpu.to_csv(os.path.join(args.out, f'{args.label}_stars_cpu.csv'), index=False)

	tmp_flux_path = None
	tmp_bkg_path = None
	if not args.run_q5:
		from types import SimpleNamespace
		tmp_flux_path = os.path.join(args.out, f'_{args.label}_tmp_cpu_flux.npy')
		tmp_bkg_path = os.path.join(args.out, f'_{args.label}_tmp_cpu_bkg.npy')
		np.save(tmp_flux_path, tess_cpu.flux)
		np.save(tmp_bkg_path, tess_cpu.bkg)
		cpu_ref_holder = SimpleNamespace(
			shift=np.array(tess_cpu.shift, copy=True),
			ref=np.array(tess_cpu.ref, copy=True),
			bad_bkg=np.array(tess_cpu.bad_bkg, copy=True) if getattr(tess_cpu, 'bad_bkg', None) is not None else None,
			zp=getattr(tess_cpu, 'zp', None),
			lc=np.array(tess_cpu.lc, copy=True) if getattr(tess_cpu, 'lc', None) is not None else None,
			flux=None,
			bkg=None,
		)
		del tess_cpu
		trim_post_reduce_ram(cpu_ref_holder)
	else:
		cpu_ref_holder = tess_cpu

	# 3. GPU full-sector reduction (runs in clean host RAM without co-resident tess_cpu cubes)
	t0 = time.perf_counter()
	tess_gpu = make_tess(args.tpf, gaia_csv, args.vec_dir, args.prf_dir,
						 use_gpu=True, cores=args.cores, extra_kw=extra_kw, timing=True)
	load_gpu_s = time.perf_counter() - t0
	reduce_gpu_s, stages_gpu, peak_pool_mb, log_gpu = run_timed_reduce(tess_gpu)
	print(f'[{args.label}] GPU reduce: {reduce_gpu_s:.2f}s (speedup vs vectorized CPU: {reduce_cpu_s / reduce_gpu_s:.2f}x, '
		  f'vs dev CPU: {est_dev_cpu_s / reduce_gpu_s:.2f}x, peak pool: {peak_pool_mb:.1f} MB)', flush=True)
	print(log_gpu, flush=True)
	trim_post_reduce_ram(tess_gpu)

	# 4. Direct numerical parity
	try:
		if tmp_flux_path is not None:
			cpu_ref_holder.flux = np.load(tmp_flux_path, mmap_mode='r')
			cpu_ref_holder.bkg = np.load(tmp_bkg_path, mmap_mode='r')
		parity = compare_cubes(cpu_ref_holder, tess_gpu)
	finally:
		if tmp_flux_path is not None:
			cpu_ref_holder.flux = None
			cpu_ref_holder.bkg = None
			for p_tmp in (tmp_flux_path, tmp_bkg_path):
				if os.path.exists(p_tmp):
					os.remove(p_tmp)
	print(f'[{args.label}] Parity: {json.dumps(parity, indent=2)}', flush=True)

	# 5. GPU Q1 & Q2 quality metrics on identical star and empty-position lists
	print(f'[{args.label}] Evaluating GPU Q1 ({len(stars)} stars) and Q2 ({len(empty_pos)} empty positions)...', flush=True)
	q1_gpu, q2_gpu, df_gpu, empty_gpu = eval_q1_q2(tess_gpu, stars, empty_pos, threads=args.eval_threads)
	df_gpu.to_csv(os.path.join(args.out, f'{args.label}_stars_gpu.csv'), index=False)

	q1_ratio = (float(np.nanmedian(df_gpu.precision_ppm / df_cpu.precision_ppm))
				if len(df_cpu) and np.isfinite(df_cpu.precision_ppm).any() else float('nan'))
	q1_max_delta_ppm = (float(np.nanmax(np.abs(df_gpu.precision_ppm - df_cpu.precision_ppm)))
						if len(df_cpu) and np.isfinite(df_cpu.precision_ppm).any() else float('nan'))
	q2_fast_ratio = (float(np.nanmedian(empty_gpu[:, 0] / empty_cpu[:, 0]))
					 if len(empty_cpu) and np.isfinite(empty_cpu[:, 0]).any() else float('nan'))
	q2_slow_ratio = (float(np.nanmedian(empty_gpu[:, 1] / empty_cpu[:, 1]))
					 if len(empty_cpu) and np.isfinite(empty_cpu[:, 1]).any() else float('nan'))

	# 6. Optional Q5 injection recovery test
	q5 = None
	if args.run_q5:
		print(f'[{args.label}] Running Q5 static + moving source injection recovery on CPU and GPU...', flush=True)
		q5 = run_q5_injection_compare(args.tpf, gaia_csv, args.vec_dir, args.prf_dir,
									  args.cores, extra_kw, tess_cpu, tess_gpu, empty_pos)

	device_name = 'CPU-only'
	if gpu_available():
		import cupy as cp
		device_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode('utf-8', errors='replace')

	summary = dict(
		label=args.label,
		tpf=os.path.basename(args.tpf),
		n_frames=n_frames_tot,
		shape=shape_2d,
		cpu_cores=int(args.cores),
		gpu_device=device_name,
		kwargs=extra_kw,
		timing=dict(
			gpu_warmup_compile_s=t_warmup,
			load_cpu_s=float(load_cpu_s),
			load_gpu_s=float(load_gpu_s),
			reduce_dev_cpu_estimated_s=float(est_dev_cpu_s),
			reduce_vectorized_cpu_s=float(reduce_cpu_s),
			reduce_gpu_steady_s=float(reduce_gpu_s),
			speedup_gpu_vs_vectorized_cpu=float(reduce_cpu_s / reduce_gpu_s),
			speedup_gpu_vs_dev_cpu=float(est_dev_cpu_s / reduce_gpu_s),
			gpu_peak_mempool_mb=peak_pool_mb,
			correlation_corrector_benchmark=corr_bench,
			stages_cpu=stages_cpu,
			stages_gpu=stages_gpu,
		),
		parity=parity,
		quality=dict(
			q1_cpu=q1_cpu,
			q1_gpu=q1_gpu,
			q1_gpu_over_cpu_median_ratio=q1_ratio,
			q1_max_abs_star_delta_ppm=q1_max_delta_ppm,
			q2_cpu=q2_cpu,
			q2_gpu=q2_gpu,
			q2_fast_gpu_over_cpu_median_ratio=q2_fast_ratio,
			q2_slow_gpu_over_cpu_median_ratio=q2_slow_ratio,
			q5=q5,
		),
	)

	out_json = os.path.join(args.out, f'{args.label}_gpu_vs_cpu.json')
	with open(out_json, 'w') as f:
		json.dump(summary, f, indent=2)
	print(f'[{args.label}] Wrote {out_json}', flush=True)


if __name__ == '__main__':
	main()

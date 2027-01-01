"""Multi-sector detector-coordinate `bkg_prnu_flat` builder and end-to-end `a52c881`
pilot benchmark on OzSTAR (`/fred/oz335/TESSdata/Sector*/Cam*/Ccd*/sector*_cube.fits`).

Implements all six Claude Fable audit requirements (`K1-K5`, `S1-S2`, `T1-T3`, `D1-D4`,
`E1-E3`, `Q1/M1`):
  - `K1/K2/K4/T3`: Step-0 bit-exact `astrocut` coordinate equivalence check on `S045 Cam3-CCD2`
    and `S051 Cam2-CCD4` against MAST TESScut reference patches (`lag (0, 0)` assertion),
    strict `1CRV4P`/`2CRV4P`/`EXPOSURE` assertions, and donor Gaia WCS centroid check.
  - `K5`: Ranks available raw-cube donor sectors (`S != S_target`) per target footprint using
    actual raw-cube `4x4` central sky swing (`p98 - p20` in `e-/s`, preserving Straylight frames).
  - `S1/S2/T1/T2`: Slices the exact `(ny, nx)` (`90 x 90`) target detector bbox for Stage-1
    `fit_spline_strap_background(..., conv_strap=True, strap_jackknife=True, stage2_refine=False)`
    with per-pixel `b_ref_2d`, projects out only the `10-px` B-spline operator (no `sigma=2.5`
    Gaussian high-pass gap), and zeroes `strap_5` per-column medians so `K1` owns column modes.
  - `D1/D2/D3`: Masks donor Gaia stars (`ccd_gaia_cat.csv` + `corrected.fits`, `w_static > 0.55`),
    extended static objects, and high-gradient shift-dipole rings, while fitting 3-parameter
    precision-weighted Tukey-IRLS `D = e * denom + a * dx + b * dy` with exact VIF precision
    `1 / inv(X^T W X)[0,0]`. Groups repeated sky pointings (`<= 4 deg`) into the same split-half.
  - `D4/E1/E3`: Pointing-disjoint split-half (`Half A` vs `Half B`) Empirical-Bayes Wiener
    shrinkage computed separately on Starlet `< 4 px` (`w_1 + w_2`) and `4-20 px` (`c_2`),
    applied at fixed blind `1.0x` gain (`zero` target-sector fitting).
  - `M1/Q1`: Evaluates `[-2..+2]^2` lag scan, leave-one-donor-out variance drop, Starlet `w_1+w_2`
    coherent sky variance, top-15 glare `MAD`/`Blk6`, strap/off-strap RMS, quiet-frame invariance,
    and end-to-end raw-cube blind `Q5_PRF` (`static`, `flare`, `mover`) on `a52c881`.

Supports `--local-selftest` on cached `t0_cache/` TPFs before cluster submission.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import glob
import json
import os
import re
import sys
import time
import warnings

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, convolve1d, gaussian_filter, shift as nd_shift, sobel

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

from tessreduce.gpu_backend import gpu_available
from tessreduce.spline_background import (
	_eval_spline_batch_cpu,
	_proj_spline_batch_cpu,
	_refine_shift_outliers_from_s1,
	_tukey_weights,
	build_separable_2d_spline,
	build_spline_static_weights,
	fit_spline_strap_background,
	physical_strap_columns,
	separable_normal_matrix,
)

from multisector_prnu_fixtures import K2_FIXTURE, TARGET_FIELDS

_USE_GPU = None


def _has_gpu():
	global _USE_GPU
	if _USE_GPU is None:
		try:
			_USE_GPU = bool(gpu_available())
		except Exception:
			_USE_GPU = False
	return _USE_GPU


# ---------------------------------------------------------------------------
# Starlet `< 4 px` vs `4-20 px` Decomposition & 10-px Spline Projector
# ---------------------------------------------------------------------------

def _b3_atrous_2d(img, step):
	taps = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
	k = np.zeros(4 * step + 1, dtype=np.float64)
	k[0::step] = taps
	tmp = convolve1d(img, k, axis=1, mode='nearest')
	return convolve1d(tmp, k, axis=0, mode='nearest')


def split_lt4_and_ge4(arr_2d):
	"""Exact additive split `arr = lt4 (w1+w2) + ge4 (c2)` where `w1+w2` has B3 white weight `~0.855`."""
	work = np.nan_to_num(arr_2d, nan=0.0)
	c1 = _b3_atrous_2d(work, 1)
	c2 = _b3_atrous_2d(c1, 2)
	return work - c2, c2


def compute_b3_split_white_weights():
	imp = np.zeros((65, 65), dtype=np.float64)
	imp[32, 32] = 1.0
	lt4, ge4 = split_lt4_and_ge4(imp)
	return float(np.sum(lt4 * lt4)), float(np.sum(ge4 * ge4))


def project_out_stage1_spline_2d(e_2d, w_2d, knot_step=10.0, lam=25.0):
	"""Subtract exact Stage-1 `(knot_step=10, lam=25)` thin-plate B-spline surface `S_w[e]` (`T1`)."""
	ny, nx = e_2d.shape
	ok = np.isfinite(e_2d) & (w_2d > 0.0)
	if int(np.sum(ok)) < 100:
		return np.where(np.isfinite(e_2d), e_2d, 0.0)
	By, Bx, P_pen = build_separable_2d_spline(ny, nx, knot_step=knot_step, lam=lam)
	wn = np.where(ok, w_2d / max(float(np.median(w_2d[ok])), 1e-12), 0.0)
	wn = np.clip(wn, 0.0, 20.0)
	H = separable_normal_matrix(By, Bx, wn, P_pen)
	rhs = _proj_spline_batch_cpu(By, Bx, (wn * np.where(ok, e_2d, 0.0))[None, :, :])[0]
	a_fit = np.linalg.solve(H, rhs)[None, :]
	s_fit = _eval_spline_batch_cpu(By, Bx, a_fit)[0]
	return np.where(np.isfinite(e_2d), e_2d - s_fit, np.nan)


def zero_strap5_column_medians(e_2d, w_2d, col0_1based):
	"""Remove per-column weighted median on `strap_5` columns so `K1` owns uniform column modes (`S1`)."""
	out = e_2d.copy()
	ny, nx = out.shape
	s5 = physical_strap_columns(nx, int(col0_1based), expand=5)
	for c in s5:
		col_v = out[:, c]
		col_w = w_2d[:, c] if w_2d is not None else np.ones(ny)
		ok = np.isfinite(col_v) & (col_w > 0.0)
		if int(np.sum(ok)) >= 6:
			# Weighted median
			vv = col_v[ok]
			ww = col_w[ok]
			order = np.argsort(vv)
			cdf = np.cumsum(ww[order]) / max(float(np.sum(ww)), 1e-12)
			med_c = float(vv[order[min(int(np.searchsorted(cdf, 0.5)), len(vv) - 1)]])
			out[:, c] = np.where(np.isfinite(col_v), col_v - med_c, np.nan)
	return out


# ---------------------------------------------------------------------------
# Strict TPF / Astrocut Cube Slicing & `K2` Verification
# ---------------------------------------------------------------------------

def _parse_pos_float(val):
	if val is None or isinstance(val, (bool, fits.card.Undefined)):
		return None
	if isinstance(val, (int, float, np.integer, np.floating)):
		fv = float(val)
		return fv if (np.isfinite(fv) and fv > 0.0) else None
	if isinstance(val, (str, bytes)):
		sv = val.decode('ascii', errors='ignore').strip() if isinstance(val, bytes) else val.strip()
		if not sv:
			return None
		try:
			fv = float(sv)
			return fv if (np.isfinite(fv) and fv > 0.0) else None
		except ValueError:
			return None
	return None


def _parse_pos_int(val):
	fv = _parse_pos_float(val)
	if fv is None:
		return None
	iv = int(round(fv))
	return iv if iv > 0 else None


def _resolve_cube_id(h0, tab2, col_names, keys, path_regex, cube_path):
	for k in keys:
		if k in h0:
			iv = _parse_pos_int(h0[k])
			if iv is not None:
				return iv
	for k in keys:
		if k in col_names:
			arr = np.asarray(tab2[k])
			for item in arr[:min(16, len(arr))]:
				iv = _parse_pos_int(item)
				if iv is not None:
					return iv
	m = re.search(path_regex, str(cube_path), flags=re.IGNORECASE)
	if m:
		return int(m.group(1))
	return 0


def _read_crv_and_texp(hdul, label=''):
	h0 = hdul[0].header
	h1 = hdul[1].header
	h2 = hdul[2].header if len(hdul) > 2 else h1
	c0_v = _parse_pos_float(h1.get('1CRV4P', h1.get('1CRV5P', h2.get('1CRV4P', h2.get('1CRV5P', None)))))
	r0_v = _parse_pos_float(h1.get('2CRV4P', h1.get('2CRV5P', h2.get('2CRV4P', h2.get('2CRV5P', None)))))
	if c0_v is None or r0_v is None:
		raise KeyError(f'K1: Missing 1CRV4P/2CRV4P in {label}')
	exp_d = _parse_pos_float(h1.get('EXPOSURE', None))
	tdel_d = _parse_pos_float(h1.get('TIMEDEL', None))
	if exp_d is not None:
		texp_s = exp_d * 86400.0
	elif tdel_d is not None:
		texp_s = tdel_d * 86400.0 * 0.80
	else:
		raise KeyError(f'T3: Missing EXPOSURE keyword in {label}')
	sec = _parse_pos_int(h0.get('SECTOR', None)) or _parse_pos_int(h1.get('SECTOR', None)) or 0
	cam = _parse_pos_int(h0.get('CAMERA', None)) or _parse_pos_int(h1.get('CAMERA', None)) or 0
	ccd = _parse_pos_int(h0.get('CCD', None)) or _parse_pos_int(h1.get('CCD', None)) or 0
	return int(round(c0_v)), int(round(r0_v)), float(texp_s), sec, cam, ccd


def cut_bbox_from_ozstar_cube(cube_path, wcs_path, col0_1based, row0_1based, ny, nx, pad, jobfs_dir=None):
	"""Slice `[row0_1based-pad .. +ny+2*pad, col0_1based-pad .. +nx+2*pad]` directly from
	`astrocut`'s transposed `cube[1].section` (`shape = (n_rows, n_cols, T, 2)`) in read-only
	memmap mode (`0` temporary FITS files, `0` WCS-fit overhead, exact 1-based FFI coordinates)."""
	req_c0 = max(1, int(col0_1based) - int(pad))
	req_r0 = max(1, int(row0_1based) - int(pad))
	req_c1 = int(col0_1based) + int(nx) + int(pad) - 1
	req_r1 = int(row0_1based) + int(ny) + int(pad) - 1

	with fits.open(cube_path, mode='denywrite', memmap=True, lazy_load_hdus=True) as cube:
		sec_data = cube[1].section
		rmax_cube, cmax_cube, n_t, n_ch = sec_data.shape
		req_c1 = min(req_c1, cmax_cube)
		req_r1 = min(req_r1, rmax_cube)
		r0_0 = req_r0 - 1
		r1_0 = req_r1
		c0_0 = req_c0 - 1
		c1_0 = req_c1
		if r1_0 <= r0_0 or c1_0 <= c0_0:
			raise RuntimeError(f'K4: Empty slice [{r0_0}:{r1_0}, {c0_0}:{c1_0}] on {cube_path} shape={sec_data.shape}')

		raw_4d = sec_data[r0_0:r1_0, c0_0:c1_0, :, :]
		flux_p = np.asarray(np.moveaxis(raw_4d[:, :, :, 0], 2, 0), dtype=np.float32)
		err_p = (
			np.asarray(np.moveaxis(raw_4d[:, :, :, 1], 2, 0), dtype=np.float32)
			if n_ch > 1 else np.ones_like(flux_p, dtype=np.float32)
		)

		h0 = cube[0].header
		tab2 = cube[2].data
		col_names = set(tab2.columns.names)
		if 'TSTART' in col_names and 'TSTOP' in col_names:
			btjd = 0.5 * (np.asarray(tab2['TSTART'], dtype=np.float64) + np.asarray(tab2['TSTOP'], dtype=np.float64))
		elif 'STARTTJD' in col_names and 'ENDTJD' in col_names:
			btjd = 0.5 * (np.asarray(tab2['STARTTJD'], dtype=np.float64) + np.asarray(tab2['ENDTJD'], dtype=np.float64))
		else:
			raise KeyError(f'K1: Missing TSTART/TSTOP in {cube_path} EXT 2')

		q_col = 'DQUALITY' if 'DQUALITY' in col_names else ('QUAL_BIT' if 'QUAL_BIT' in col_names else None)
		qual = np.asarray(tab2[q_col], dtype=np.int64) if q_col is not None else np.zeros(len(btjd), dtype=np.int64)

		texp_s = None
		for tcol in ('EXPOSURE', 'LIVETIME'):
			if tcol in col_names:
				ev = np.asarray(tab2[tcol], dtype=np.float64)
				ev = ev[np.isfinite(ev) & (ev > 0.0)]
				if ev.size > 0:
					texp_s = float(np.median(ev)) * 86400.0
					break
		if texp_s is None and ('TELAPSE' in col_names and 'DEADC' in col_names):
			ev = np.asarray(tab2['TELAPSE'], dtype=np.float64) * np.asarray(tab2['DEADC'], dtype=np.float64)
			ev = ev[np.isfinite(ev) & (ev > 0.0)]
			if ev.size > 0:
				texp_s = float(np.median(ev)) * 86400.0
		if texp_s is None:
			exp_h0 = _parse_pos_float(h0.get('EXPOSURE', None))
			if exp_h0 is not None:
				texp_s = exp_h0 * 86400.0
		if texp_s is None:
			raise KeyError(f'T3: Missing EXPOSURE in {cube_path}')

		sec = _resolve_cube_id(h0, tab2, col_names, ('SECTOR',), r'sector[_]?(\d+)', cube_path)
		cam = _resolve_cube_id(h0, tab2, col_names, ('CAMERA', 'CAMNUM'), r'cam[_]?(\d+)', cube_path)
		ccd = _resolve_cube_id(h0, tab2, col_names, ('CCD', 'CCDNUM'), r'ccd[_]?(\d+)', cube_path)
		del raw_4d, sec_data, tab2
	gc.collect()

	c0_act = req_c0
	r0_act = req_r0
	sy0 = int(row0_1based) - r0_act
	sx0 = int(col0_1based) - c0_act
	if sy0 < 0 or sx0 < 0 or (sy0 + ny) > flux_p.shape[1] or (sx0 + nx) > flux_p.shape[2]:
		raise RuntimeError(
			f"K4: Cut bbox ({c0_act}..{c0_act+flux_p.shape[2]-1}, {r0_act}..{r0_act+flux_p.shape[1]-1}) "
			f"does not enclose target ({col0_1based}..{col0_1based+nx-1}, {row0_1based}..{row0_1based+ny-1})"
		)
	assert (c0_act + sx0) == int(col0_1based) and (r0_act + sy0) == int(row0_1based)
	return dict(
		flux_pad=flux_p,
		err_pad=err_p,
		btjd=btjd,
		qual=qual,
		c0_pad=c0_act,
		r0_pad=r0_act,
		sy0=sy0,
		sx0=sx0,
		ny=ny,
		nx=nx,
		texp_s=texp_s,
		sector=sec,
		camera=cam,
		ccd=ccd,
	)


def verify_k2_coordinate_equivalence(tessdata_dir, jobfs_dir):
	"""Step 0 (`K2`): Verify OzSTAR `cube.fits` slice equals MAST TESScut `FLUX` at lag `(0, 0)`."""
	fix = K2_FIXTURE
	report = {}
	for key, ref in fix.items():
		sec, cam, ccd = int(ref['sector']), int(ref['camera']), int(ref['ccd'])
		cube_p = os.path.join(tessdata_dir, f'Sector{sec}', f'Cam{cam}', f'Ccd{ccd}', f'sector{sec}_cam{cam}_ccd{ccd}_cube.fits')
		wcs_p = os.path.join(tessdata_dir, f'Sector{sec}', f'Cam{cam}', f'Ccd{ccd}', 'wcs', 'ref', 'corrected.fits')
		if not os.path.isfile(cube_p):
			raise FileNotFoundError(f'K2: Missing expected cube {cube_p}')
		d = cut_bbox_from_ozstar_cube(
			cube_p, wcs_p, ref['col0_1based'], ref['row0_1based'], ref['ny'], ref['nx'], pad=0, jobfs_dir=jobfs_dir
		)
		idx = int(np.argmin(np.abs(d['btjd'] - float(ref['btjd']))))
		dt_sec = abs(float(d['btjd'][idx]) - float(ref['btjd'])) * 86400.0
		if dt_sec > 2.0:
			raise RuntimeError(f'K2: Frame time mismatch on {key}: dt={dt_sec:.2f}s')
		im_oz = np.asarray(d['flux_pad'][idx, d['sy0']:d['sy0'] + ref['ny'], d['sx0']:d['sx0'] + ref['nx']], dtype=np.float64)
		y0, y1 = ref['patch_y_slice']
		x0, x1 = ref['patch_x_slice']
		ref_patch = np.asarray(ref['patch_20x20'], dtype=np.float64)

		lags = {}
		for dy in (-1, 0, 1):
			for dx in (-1, 0, 1):
				sub = im_oz[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
				m = np.isfinite(sub) & np.isfinite(ref_patch)
				diff_max = float(np.max(np.abs(sub[m] - ref_patch[m])))
				r_c = float(np.corrcoef(sub[m].ravel(), ref_patch[m].ravel())[0, 1])
				lags[f'dy{dy:+d}_dx{dx:+d}'] = dict(max_abs_diff=round(diff_max, 4), r=round(r_c, 6))

		d00 = lags['dy+0_dx+0']['max_abs_diff']
		r00 = lags['dy+0_dx+0']['r']
		off_max_r = max(v['r'] for k_l, v in lags.items() if k_l != 'dy+0_dx+0')
		if d00 > 0.05 or r00 < 0.99999 or off_max_r >= r00:
			raise RuntimeError(f'K2 FAILED on {key}: lag(0,0) diff={d00}, r00={r00}, off_max_r={off_max_r}, lags={lags}')
		report[key] = dict(status='PASS', dt_sec=round(dt_sec, 4), lag_00_max_diff=d00, lag_00_r=r00, off_lag_max_r=off_max_r)
		print(f"  [K2 PASS] {key}: lag(0,0) max_abs_diff={d00:.4f} e-/s, r={r00:.6f} (max off-lag r={off_max_r:.4f})", flush=True)
	return report


# ---------------------------------------------------------------------------
# Donor Sky Probe Ranking (`K5`) & Single-Donor 3-Param PRNU Extraction
# ---------------------------------------------------------------------------

def probe_donor_sky_swing(cube_path, wcs_path, col0_1based, row0_1based, ny, nx, jobfs_dir, compute_radec=True):
	"""Fast `6 x 6` pixel raw-cube probe returning unfiltered Earthshine sky swing `p98 - p20` (`e-/s`)."""
	cp_c = int(col0_1based) + nx // 2 - 3
	rp_c = int(row0_1based) + ny // 2 - 3
	d = cut_bbox_from_ozstar_cube(cube_path, wcs_path, cp_c, rp_c, 6, 6, pad=0, jobfs_dir=jobfs_dir)
	sub = np.asarray(d['flux_pad'][:, d['sy0']:d['sy0'] + 6, d['sx0']:d['sx0'] + 6], dtype=np.float64)
	ok_f = np.isfinite(d['btjd']) & ((d['qual'] & 0b001011011111) == 0) & (np.sum(np.isfinite(sub) & (sub > 0), axis=(1, 2)) >= 20)
	texp_s = d['texp_s']
	del d
	if int(np.sum(ok_f)) < 40:
		return dict(status='too_few_frames', sky_swing=0.0)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		s1d = np.nanmedian(sub[ok_f], axis=(1, 2))
	del sub
	s1d = s1d[np.isfinite(s1d) & (s1d > 0.0) & (s1d < 7.5e4)]
	if len(s1d) < 40:
		return dict(status='no_valid_sky', sky_swing=0.0)
	p20 = float(np.percentile(s1d, 20.0))
	p98 = float(np.percentile(s1d, 98.0))
	pmax = float(np.max(s1d))
	n_elev = int(np.sum((s1d - p20) > 200.0))
	ra_c, dec_c = np.nan, np.nan
	if compute_radec and os.path.isfile(wcs_path):
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			w_ccd = WCS(fits.getheader(wcs_path, 1))
			ra_v, dec_v = w_ccd.all_pix2world(float(col0_1based - 1 + nx * 0.5), float(row0_1based - 1 + ny * 0.5), 0)
		ra_c, dec_c = float(ra_v), float(dec_v)
	return dict(
		status='ok',
		n_frames=int(len(s1d)),
		texp_s=round(texp_s, 2),
		sky_p20=round(p20, 1),
		sky_p98=round(p98, 1),
		sky_max=round(pmax, 1),
		sky_swing=round(p98 - p20, 1),
		n_elev_gt200=n_elev,
		ra_deg=round(ra_c, 4) if np.isfinite(ra_c) else np.nan,
		dec_deg=round(dec_c, 4) if np.isfinite(dec_c) else np.nan,
	)


def extract_single_donor_prnu(
	flux_pad, err_pad, btjd, qual, c0_pad, r0_pad, sy0, sx0, ny, nx, texp_s,
	col0_1based, row0_1based, gaia_df=None, wcs_sub=None, max_hi=220, n_q=60, n_jobs=4,
):
	"""Extract `(e_S, prec_S, diag)` on the exact `(ny, nx)` target bbox from one donor sector."""
	flux_box = np.asarray(flux_pad[:, sy0:sy0 + ny, sx0:sx0 + nx], dtype=np.float64)
	err_box = np.asarray(err_pad[:, sy0:sy0 + ny, sx0:sx0 + nx], dtype=np.float64)

	# Reject partial-zero cliff frames (>20% non-positive/NaN) and coarse-point/desat frames (keep Straylight 2048/4096!)
	fin_pos = np.isfinite(flux_box) & (flux_box > 0.0)
	frac_ok = np.mean(fin_pos, axis=(1, 2))
	ok_t = np.isfinite(btjd) & ((qual & 0b001011011111) == 0) & (frac_ok >= 0.80)
	idx_v = np.flatnonzero(ok_t)
	if len(idx_v) < 40:
		return None, None, dict(status='too_few_valid_frames', n_valid=int(len(idx_v)))

	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		med_v = np.nanmedian(np.where(fin_pos[idx_v], flux_box[idx_v], np.nan), axis=(1, 2))
	good = np.flatnonzero(np.isfinite(med_v) & (med_v > 20.0) & (med_v < 7.0e4))
	if len(good) < 40:
		return None, None, dict(status='no_good_sky_frames')
	ord_g = good[np.argsort(med_v[good])]
	nq_use = min(n_q, max(20, len(ord_g) // 4))
	nh_use = min(max_hi, len(ord_g) - nq_use)
	keep = np.sort(np.unique(np.r_[idx_v[ord_g[:nq_use]], idx_v[ord_g[-nh_use:]]]))

	flux_k = np.asarray(flux_box[keep], dtype=np.float64)
	flux_pad_k = np.asarray(flux_pad[keep], dtype=np.float64)
	raw_nan_k = ~np.isfinite(flux_k)
	mjd_k = btjd[keep] + 56999.5
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		eflux_2d = np.nanmedian(err_box[keep], axis=0).astype(np.float64)
		med_k = np.nanmedian(flux_k, axis=(1, 2))
	ref_k = int(np.argmin(np.where(np.isfinite(med_k), med_k, 1e18)))

	# Pass 1: Stage-1 with exact target settings (`strap_jackknife=True, stage2_refine=False`) to get B_k and shifts
	sh_zero = np.zeros((len(keep), 2), dtype=np.float64)
	_, rc_0, B_k, d_k = fit_spline_strap_background(
		np.nan_to_num(flux_k, nan=0.0), eflux_2d, sh_zero, mjd_k, ref_k,
		gaia_df, wcs_sub, int(col0_1based), None,
		center_xy=None, center_half=0, enable_hunt=True, n_jobs=n_jobs,
		raw_nan_mask=raw_nan_k, texp_seconds=float(texp_s),
		conv_strap=True, glare_flat=False, strap_jackknife=True,
		stage2_refine=False, refine_shift_outliers=False,
	)
	sigq = max(float(d_k.get('sigma_quiet_counts', 1.5)), 0.4)
	s1d = np.nanmedian(B_k, axis=(1, 2))
	q_idx = np.argsort(np.where(np.isfinite(s1d), s1d, 1e18))[:min(45, max(15, len(keep) // 4))]

	# Measure donor pointing shifts `(dy_t, dx_t)` across ALL kept frames against quiet star reference (`D1`)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		q_med_2d = np.nanmedian(flux_k[q_idx] - B_k[q_idx], axis=0)
		b_ref_2d = np.nanmedian(B_k[q_idx], axis=0)  # Per-pixel 2D (`S2`)!
	valid_f = np.isfinite(s1d)
	sh_est, _ = _refine_shift_outliers_from_s1(
		np.nan_to_num(flux_k, nan=0.0), B_k, np.nan_to_num(q_med_2d, nan=0.0),
		sh_zero.copy(), valid_f, q_idx, mjd_k,
		thr_px=-1.0, max_shift=4, min_corr_gain=-1.0, min_corr=0.08,
	)
	dy_t = sh_est[:, 0] - float(np.median(sh_est[q_idx, 0]))
	dx_t = sh_est[:, 1] - float(np.median(sh_est[q_idx, 1]))
	shift_rms = float(np.sqrt(np.mean(dy_t ** 2 + dx_t ** 2)))

	# Build strict donor sky mask (`D1 + D2`: Gaia stars + wings + extended objects + gradient dipole guard)
	on_ccd = np.isfinite(q_med_2d) & (np.nanmedian(np.nan_to_num(flux_k, nan=0.0), axis=0) > 0.0)
	s1_cols = physical_strap_columns(nx, int(col0_1based), expand=1)
	w_st, _, _, sat_m, _ = build_spline_static_weights(
		np.where(on_ccd, q_med_2d, np.nan), eflux_2d, gaia_df, wcs_sub, s1_cols,
		center_xy=None, center_half=0,
	)
	qm_clean = np.nan_to_num(q_med_2d, nan=0.0)
	qm_med = float(np.median(qm_clean[on_ccd])) if np.any(on_ccd) else 0.0
	qm_mad = max(1.4826 * float(np.median(np.abs(qm_clean[on_ccd] - qm_med))), 0.5) if np.any(on_ccd) else 1.0
	ext_obj = binary_dilation((qm_clean - qm_med) > 3.2 * qm_mad, iterations=2)

	# Padded gradient amplitude for boundary-free star-dipole guard (`D1`)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		b_pad_q = np.nanmedian(flux_pad_k[q_idx], axis=(1, 2), keepdims=True)
		q_pad = np.nanmedian(flux_pad_k[q_idx] - b_pad_q, axis=0)
	q_pad_z = np.nan_to_num(q_pad, nan=qm_med)
	gy_p = sobel(q_pad_z, axis=0) / 8.0
	gx_p = sobel(q_pad_z, axis=1) / 8.0
	grad_box = np.hypot(gy_p[sy0:sy0 + ny, sx0:sx0 + nx], gx_p[sy0:sy0 + ny, sx0:sx0 + nx])

	denom_all = np.asarray(B_k, dtype=np.float64) - b_ref_2d[None, :, :]
	denom_1d = np.nanmedian(denom_all, axis=(1, 2))
	hi_idx = np.flatnonzero(np.isfinite(denom_1d) & (denom_1d > 120.0))
	if len(hi_idx) < 12:
		return None, None, dict(status='too_few_elevated_frames', n_hi=int(len(hi_idx)))

	denom_p90 = float(np.percentile(denom_1d[hi_idx], 90.0))
	dipole_bad = (grad_box * max(shift_rms, 0.08)) > max(0.30 * 6e-4 * denom_p90, 0.6 * sigq)
	sky_donor = on_ccd & (~sat_m) & (w_st > 0.55) & (~ext_obj) & (~dipole_bad)
	if int(np.sum(sky_donor)) < 400:
		# Fallback if crowded field: relax w_st slightly while keeping core/dipole veto
		sky_donor = on_ccd & (~sat_m) & (w_st > 0.30) & (~binary_dilation((qm_clean - qm_med) > 4.0 * qm_mad, iterations=1)) & (~dipole_bad)

	# 3-parameter precision-weighted Tukey-IRLS per pixel: `D = e * denom + a * dx + b * dy` (`D1`)
	B_hi = np.asarray(B_k[hi_idx], dtype=np.float64)
	D_hi = flux_k[hi_idx] - B_hi - q_med_2d[None, :, :]
	den_hi = denom_all[hi_idx]
	dx_hi = dx_t[hi_idx]
	dy_hi = dy_t[hi_idx]
	var_hi = np.maximum(B_hi, 0.0) / max(float(texp_s), 1.0) + sigq ** 2
	ok_hi = (~raw_nan_k[hi_idx]) & np.isfinite(D_hi) & np.isfinite(den_hi) & (den_hi > 80.0) & (flux_k[hi_idx] < 7.0e4)

	corr_dx = float(np.corrcoef(den_hi.mean(axis=(1, 2)), dx_hi)[0, 1]) if np.std(dx_hi) > 1e-5 else 0.0
	corr_dy = float(np.corrcoef(den_hi.mean(axis=(1, 2)), dy_hi)[0, 1]) if np.std(dy_hi) > 1e-5 else 0.0

	e_map = np.full((ny, nx), np.nan, dtype=np.float64)
	prec_map = np.zeros((ny, nx), dtype=np.float64)
	ys_s, xs_s = np.where(sky_donor)
	use_3p = (np.std(dx_hi) > 0.015) and (np.std(dy_hi) > 0.015) and (len(hi_idx) >= 18)

	if len(ys_s) > 0:
		m_all = ok_hi[:, ys_s, xs_s].T  # (N_sky, T_hi)
		n_valid_pix = np.sum(m_all, axis=1)
		keep_p = n_valid_pix >= 12
		if np.any(keep_p):
			ys_k = ys_s[keep_p]
			xs_k = xs_s[keep_p]
			mp = m_all[keep_p]  # (N_k, T_hi)
			yv = np.where(mp, D_hi[:, ys_k, xs_k].T, 0.0)
			dv = np.where(mp, den_hi[:, ys_k, xs_k].T, 0.0)
			vv = np.where(mp, np.maximum(var_hi[:, ys_k, xs_k].T, 1e-6), 1.0)
			inv_sig = np.where(mp, 1.0 / np.sqrt(vv), 0.0)
			wb = np.where(mp, 1.0 / vv, 0.0)
			n_k, n_t_hi = yv.shape

			if use_3p:
				X = np.empty((n_k, n_t_hi, 3), dtype=np.float64)
				X[:, :, 0] = dv
				X[:, :, 1] = np.where(mp, dx_hi[None, :], 0.0)
				X[:, :, 2] = np.where(mp, dy_hi[None, :], 0.0)
				beta = np.zeros((n_k, 3), dtype=np.float64)
				cov00 = np.full(n_k, np.inf, dtype=np.float64)
				alive = np.ones(n_k, dtype=bool)
				eye_ridge = np.diag([0.0, 1e-3, 1e-3])[None, :, :]
				for _ in range(4):
					pred = np.einsum('nti,ni->nt', X, beta)
					res_z = (yv - pred) * inv_sig
					u2 = (res_z / 4.685) ** 2
					tw = np.where(mp & (u2 < 1.0), (1.0 - u2) ** 2, 0.0)
					w = wb * tw
					act_n = np.sum(w > 0.0, axis=1) >= 8
					alive &= act_n
					if not np.any(alive):
						break
					XtW = X[alive] * w[alive, :, None]
					M = np.matmul(XtW.transpose(0, 2, 1), X[alive]) + eye_ridge
					rhs = np.einsum('nti,nt->ni', XtW, yv[alive])
					try:
						Minv = np.linalg.inv(M)
						beta_a = np.einsum('nij,nj->ni', Minv, rhs)
						c00_a = Minv[:, 0, 0]
					except np.linalg.LinAlgError:
						# Per-pixel fallback only if a single matrix in the batch is singular
						al_idx = np.flatnonzero(alive)
						beta_a = np.zeros((len(al_idx), 3), dtype=np.float64)
						c00_a = np.full(len(al_idx), np.inf, dtype=np.float64)
						for ii in range(len(al_idx)):
							try:
								mi = np.linalg.inv(M[ii])
								beta_a[ii] = mi @ rhs[ii]
								c00_a[ii] = float(mi[0, 0])
							except np.linalg.LinAlgError:
								alive[al_idx[ii]] = False
					beta[alive] = beta_a
					cov00[alive] = c00_a
				good_b = alive & np.isfinite(cov00) & (cov00 > 1e-16) & (np.abs(beta[:, 0]) < 0.04)
				if np.any(good_b):
					e_map[ys_k[good_b], xs_k[good_b]] = beta[good_b, 0]
					prec_map[ys_k[good_b], xs_k[good_b]] = 1.0 / cov00[good_b]
			else:
				eh = np.zeros(n_k, dtype=np.float64)
				den_s = np.zeros(n_k, dtype=np.float64)
				alive = np.ones(n_k, dtype=bool)
				for _ in range(4):
					res_z = (yv - eh[:, None] * dv) * inv_sig
					u2 = (res_z / 4.685) ** 2
					tw = np.where(mp & (u2 < 1.0), (1.0 - u2) ** 2, 0.0)
					w = wb * tw
					den_s = np.sum(w * dv * dv, axis=1)
					alive &= (den_s > 1e-6)
					eh = np.where(alive, np.sum(w * dv * yv, axis=1) / np.maximum(den_s, 1e-12), 0.0)
				good_b = alive & (den_s > 1e-6) & (np.abs(eh) < 0.04)
				if np.any(good_b):
					e_map[ys_k[good_b], xs_k[good_b]] = eh[good_b]
					prec_map[ys_k[good_b], xs_k[good_b]] = den_s[good_b]

	if int(np.sum(prec_map > 0)) < 250:
		return None, None, dict(status='too_few_fitted_sky_pixels', n_pix=int(np.sum(prec_map > 0)))

	# Exact Stage-1 `10-px` spline projection (`T1`) + `strap_5` column-median zeroing (`S1`)
	e_proj = project_out_stage1_spline_2d(e_map, prec_map)
	e_proj = zero_strap5_column_medians(e_proj, prec_map, col0_1based)

	fin = e_proj[np.isfinite(e_proj) & (prec_map > 0)]
	mad_pct = 100.0 * 1.4826 * float(np.median(np.abs(fin - np.median(fin))))
	med_prec = float(np.median(prec_map[prec_map > 0]))
	diag = dict(
		status='ok',
		n_keep=int(len(keep)),
		n_hi=int(len(hi_idx)),
		sky_p90_denom=round(denom_p90, 1),
		n_sky_pix=int(np.sum(prec_map > 0)),
		frac_sky_pix=round(float(np.sum(prec_map > 0)) / float(ny * nx), 3),
		shift_rms_px=round(shift_rms, 3),
		corr_denom_dx=round(corr_dx, 3),
		corr_denom_dy=round(corr_dy, 3),
		mad_pct=round(float(mad_pct), 4),
		shot_err_pct=round(float(100.0 / float(np.sqrt(max(med_prec, 1.0)))), 4),
		med_prec=round(float(med_prec), 1),
	)
	return e_proj, prec_map, diag


# ---------------------------------------------------------------------------
# Pointing-Clustered Split-Half Two-Band Empirical-Bayes Master Stack (`D3, E1, E3`)
# ---------------------------------------------------------------------------

def _ang_sep_deg(ra1, dec1, ra2, dec2):
	if not (np.isfinite(ra1) and np.isfinite(dec1) and np.isfinite(ra2) and np.isfinite(dec2)):
		return 180.0
	r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
	cos_d = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
	return float(np.degrees(np.arccos(np.clip(cos_d, -1.0, 1.0))))


def _stack_sector_maps(e_list, p_list):
	"""Cross-sector outlier-resistant precision-weighted stack across donor sectors."""
	if len(e_list) == 1:
		e0 = np.where(p_list[0] > 0, e_list[0], np.nan)
		return e0, p_list[0].copy()
	E = np.asarray([np.nan_to_num(e, nan=0.0) for e in e_list], dtype=np.float64)
	P = np.asarray([np.where(np.isfinite(e) & (p > 0), p, 0.0) for e, p in zip(e_list, p_list)], dtype=np.float64)
	p_sum = np.sum(P, axis=0)
	est = np.where(p_sum > 0, np.sum(P * E, axis=0) / np.maximum(p_sum, 1e-12), np.nan)
	if len(e_list) >= 3:
		for _ in range(2):
			res = E - est[None, :, :]
			# Cross-sector consistency scale: sqrt(1/P + (0.00035)^2)
			sig_s = np.sqrt(1.0 / np.maximum(P, 1e-6) + (3.5e-4) ** 2)
			tw = np.where(P > 0, _tukey_weights(res / sig_s, c=4.685), 0.0)
			W = P * tw
			w_sum = np.sum(W, axis=0)
			est = np.where(w_sum > 0, np.sum(W * E, axis=0) / np.maximum(w_sum, 1e-12), np.nan)
			p_sum = w_sum
	return est, p_sum


def build_splithalf_eb_flat(donor_records, col0_1based):
	"""Combine `>= 2` donor sectors with pointing-grouped split-half 2-band (`<4 px`, `4-20 px`) Wiener shrinkage."""
	n_d = len(donor_records)
	ny, nx = donor_records[0]['e_map'].shape
	if n_d == 1:
		rec = donor_records[0]
		p = rec['prec_map']
		e = np.nan_to_num(rec['e_map'], nan=0.0)
		# Conservative analytical prior `sigma_s = 0.055%` when only 1 donor exists (e.g. local selftest)
		sig_s2 = (5.5e-4) ** 2
		w_eb = np.where(p > 0, sig_s2 / (sig_s2 + 1.5 / np.maximum(p, 1.0)), 0.0)
		e_eb = zero_strap5_column_medians(w_eb * e, np.where(p > 0, p, 1.0), col0_1based)
		lt4, _ = split_lt4_and_ge4(e_eb)
		lt4 = zero_strap5_column_medians(lt4, np.where(p > 0, p, 1.0), col0_1based)
		return dict(
			e_eb_2band=np.nan_to_num(e_eb, nan=0.0),
			e_eb_lt4=np.nan_to_num(lt4, nan=0.0),
			e_raw_full=np.nan_to_num(e, nan=0.0),
			prec_full=p,
			eb_diag=dict(n_donors=1, mode='single_donor_analytic_prior'),
		)

	# Group donors within 4 deg into pointing clusters (`D3`)
	clusters = []
	for idx, r in enumerate(donor_records):
		placed = False
		for cl in clusters:
			r0 = donor_records[cl[0]]
			if _ang_sep_deg(r['ra_deg'], r['dec_deg'], r0['ra_deg'], r0['dec_deg']) <= 4.0:
				cl.append(idx)
				placed = True
				break
		if not placed:
			clusters.append([idx])

	# Sort clusters by total precision descending and greedily balance Half A vs Half B
	cl_weights = [(sum(float(np.sum(donor_records[i]['prec_map'])) for i in cl), cl) for cl in clusters]
	cl_weights.sort(key=lambda t: t[0], reverse=True)
	half_A, half_B = [], []
	wA, wB = 0.0, 0.0
	for w_cl, cl in cl_weights:
		if len(half_A) == 0 or (len(half_B) > 0 and wA <= wB):
			half_A.extend(cl)
			wA += w_cl
		else:
			half_B.extend(cl)
			wB += w_cl
	if not half_B:
		# All donors shared one pointing: split indices alternating by time
		half_A = list(range(0, n_d, 2))
		half_B = list(range(1, n_d, 2))

	e_full, p_full = _stack_sector_maps([r['e_map'] for r in donor_records], [r['prec_map'] for r in donor_records])
	e_A, p_A = _stack_sector_maps([donor_records[i]['e_map'] for i in half_A], [donor_records[i]['prec_map'] for i in half_A])
	e_B, p_B = _stack_sector_maps([donor_records[i]['e_map'] for i in half_B], [donor_records[i]['prec_map'] for i in half_B])

	e_full = zero_strap5_column_medians(project_out_stage1_spline_2d(e_full, p_full), p_full, col0_1based)
	e_A = zero_strap5_column_medians(project_out_stage1_spline_2d(e_A, p_A), p_A, col0_1based)
	e_B = zero_strap5_column_medians(project_out_stage1_spline_2d(e_B, p_B), p_B, col0_1based)

	ov = np.isfinite(e_A) & np.isfinite(e_B) & (p_A > 0) & (p_B > 0)
	b3_w_lt4, b3_w_ge4 = compute_b3_split_white_weights()

	f_lt4, f_ge4 = split_lt4_and_ge4(np.where(p_full > 0, e_full, 0.0))
	a_lt4, a_ge4 = split_lt4_and_ge4(np.where(p_A > 0, e_A, 0.0))
	b_lt4, b_ge4 = split_lt4_and_ge4(np.where(p_B > 0, e_B, 0.0))

	band_diag = {}
	eb_bands = {}
	for bname, f_b, a_b, b_b, b3_w in (
		('lt4px', f_lt4, a_lt4, b_lt4, b3_w_lt4),
		('4to20px', f_ge4, a_ge4, b_ge4, b3_w_ge4),
	):
		if int(np.sum(ov)) >= 200:
			av = a_b[ov] - float(np.mean(a_b[ov]))
			bv = b_b[ov] - float(np.mean(b_b[ov]))
			p_pair = 1.0 / (1.0 / np.maximum(p_A[ov], 1e-6) + 1.0 / np.maximum(p_B[ov], 1e-6))
			w_n = p_pair / max(float(np.sum(p_pair)), 1e-12)
			cov_ab = float(np.sum(w_n * av * bv))
			den_ab = float(np.sqrt(max(np.sum(w_n * av * av) * np.sum(w_n * bv * bv), 1e-24)))
			r_ab = cov_ab / den_ab if den_ab > 0 else 0.0
			var_shot_pair = b3_w * (1.0 / np.maximum(p_A[ov], 1e-6) + 1.0 / np.maximum(p_B[ov], 1e-6))
			ratios = ((a_b[ov] - b_b[ov]) ** 2) / np.maximum(var_shot_pair, 1e-18)
			kappa = max(float(np.median(ratios)) / 0.454936, 1.0)
			sig_s2 = max(cov_ab, 0.0)
		else:
			r_ab, kappa, sig_s2 = 0.0, 1.5, 0.0

		if sig_s2 > 0.0 and r_ab > 0.08:
			var_err_full = kappa * b3_w / np.maximum(p_full, 1e-6)
			w_eb = np.where(p_full > 0, sig_s2 / (sig_s2 + var_err_full), 0.0)
		else:
			w_eb = np.zeros_like(p_full)
		eb_bands[bname] = w_eb * f_b
		band_diag[bname] = dict(
			r_splithalf=round(float(r_ab), 4),
			sig_true_pct=round(float(100.0 * float(np.sqrt(sig_s2))), 4),
			kappa_err_inflation=round(float(kappa), 3),
			median_eb_weight=round(float(np.median(w_eb[p_full > 0])) if np.any(p_full > 0) else 0.0, 4),
		)

	# Leave-one-donor-out check on highest-precision donor (`M1b` — touches ZERO target data!)
	lodo_var_drop_pct = None
	if n_d >= 3:
		best_i = int(np.argmax([float(np.median(r['prec_map'][r['prec_map'] > 0])) for r in donor_records]))
		others = [r for k, r in enumerate(donor_records) if k != best_i]
		e_oth, p_oth = _stack_sector_maps([r['e_map'] for r in others], [r['prec_map'] for r in others])
		e_oth = zero_strap5_column_medians(project_out_stage1_spline_2d(e_oth, p_oth), p_oth, col0_1based)
		lt_o, ge_o = split_lt4_and_ge4(np.where(p_oth > 0, e_oth, 0.0))
		w_l = band_diag['lt4px']['median_eb_weight']
		w_g = band_diag['4to20px']['median_eb_weight']
		pred_o = w_l * lt_o + w_g * ge_o
		e_hold = donor_records[best_i]['e_map']
		p_hold = donor_records[best_i]['prec_map']
		m_h = np.isfinite(e_hold) & (p_hold > 0) & (p_oth > 0)
		if int(np.sum(m_h)) >= 200:
			v0 = float(np.sum(p_hold[m_h] * (e_hold[m_h] ** 2)))
			v1 = float(np.sum(p_hold[m_h] * ((e_hold[m_h] - pred_o[m_h]) ** 2)))
			lodo_var_drop_pct = round(100.0 * (1.0 - v1 / max(v0, 1e-18)), 2)

	e_2b = zero_strap5_column_medians(eb_bands['lt4px'] + eb_bands['4to20px'], np.where(p_full > 0, p_full, 1.0), col0_1based)
	e_l4 = zero_strap5_column_medians(eb_bands['lt4px'], np.where(p_full > 0, p_full, 1.0), col0_1based)
	e_2b = np.clip(np.nan_to_num(e_2b, nan=0.0), -0.025, 0.025)
	e_l4 = np.clip(np.nan_to_num(e_l4, nan=0.0), -0.025, 0.025)

	return dict(
		e_eb_2band=e_2b,
		e_eb_lt4=e_l4,
		e_raw_full=np.nan_to_num(e_full, nan=0.0),
		prec_full=p_full,
		eb_diag=dict(
			n_donors=n_d,
			n_pointing_clusters=len(clusters),
			half_A_sectors=[donor_records[i]['sector'] for i in half_A],
			half_B_sectors=[donor_records[i]['sector'] for i in half_B],
			n_overlap_pix=int(np.sum(ov)),
			frac_covered_pix=round(float(np.sum(p_full > 0)) / float(ny * nx), 4),
			lodo_heldout_donor_sector=donor_records[best_i]['sector'] if n_d >= 3 else None,
			lodo_weighted_var_drop_pct=lodo_var_drop_pct,
			bands=band_diag,
		),
	)


# ---------------------------------------------------------------------------
# Target Evaluation Helpers (`M1a-M1e`, `Q1`)
# ---------------------------------------------------------------------------

def _mad_sigma(v):
	v = v[np.isfinite(v)]
	if v.size < 16:
		return np.nan
	med = float(np.median(v))
	return 1.4826 * float(np.median(np.abs(v - med)))


def _blk6_rms(im2d, mask2d):
	ny, nx = im2d.shape
	vals = []
	for y0 in range(3, ny - 5, 6):
		for x0 in range(3, nx - 5, 6):
			m = mask2d[y0:y0 + 6, x0:x0 + 6] & np.isfinite(im2d[y0:y0 + 6, x0:x0 + 6])
			if int(np.sum(m)) >= 12:
				vals.append(float(np.median(im2d[y0:y0 + 6, x0:x0 + 6][m])))
	if len(vals) < 6:
		return np.nan
	arr = np.asarray(vals) - float(np.median(vals))
	return float(np.sqrt(np.mean(arr * arr)))


def _load_suite_npz(cache_dir, key):
	fp = os.path.join(cache_dir, f'{key}.npz')
	with np.load(fp, allow_pickle=False) as z:
		n_g = len(z['gaia_ra'])
		mag = np.asarray(z['gaia_mag'], dtype=np.float64)
		gdf = pd.DataFrame({
			'ra': np.asarray(z['gaia_ra'], dtype=np.float64),
			'dec': np.asarray(z['gaia_dec'], dtype=np.float64),
			'x': np.asarray(z['gaia_x'], dtype=np.float64),
			'y': np.asarray(z['gaia_y'], dtype=np.float64),
			'mag': mag,
			'Gmag': mag,
			'RPmag': mag,
			'BPmag': mag,
			'Source': np.arange(n_g, dtype=np.int64),
		})
		w_key = 'wcs_header' if 'wcs_header' in z.files else 'wcs_header_str'
		hdr = fits.Header.fromstring(str(z[w_key].item()))
		wcs = WCS(hdr)
		f_raw = np.asarray(z['flux_raw'], dtype=np.float32)
		ef_raw = np.asarray(z['eflux'], dtype=np.float32) if ('eflux' in z.files and z['eflux'].ndim >= 2) else np.ones_like(f_raw[0], dtype=np.float32)
		on_ccd = (
			np.asarray(z['on_ccd_2d'], dtype=bool)
			if 'on_ccd_2d' in z.files
			else (np.isfinite(np.nanmedian(f_raw, axis=0)) & (np.nanmedian(np.nan_to_num(f_raw, nan=0.0), axis=0) > 0.0))
		)
		return dict(
			flux_raw=f_raw,
			eflux=ef_raw,
			shift=np.asarray(z['shift'], dtype=np.float64),
			mjd=np.asarray(z['mjd'], dtype=np.float64),
			ref_rel=int(z['ref_rel']),
			column=int(z['column']),
			texp_s=float(z['texp_s']),
			raw_nan_mask=np.asarray(z['raw_nan_mask'], dtype=bool),
			on_ccd_2d=on_ccd,
			prf_2d=np.asarray(z['prf_2d'], dtype=np.float64),
			gaia_df=gdf,
			wcs=wcs,
		)


def _run_a52c881_arm(fd, prnu_flat=None, n_jobs=8):
	dc, rc, B, diag = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		stage2_streamline=True, stage2_orbit_template=True, stage2_rolling_2d=True,
		refine_shift_outliers=True, prnu_flat=prnu_flat, use_gpu=_has_gpu(),
	)
	return np.asarray(dc, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), diag


def _lag_scan_against_target_stage1(fd, e_eb, n_jobs=8):
	"""Verify `[-2..+2]^2` lag correlation peak sits at `(0, 0)` on unshifted Stage-1 residuals (`M1a`)."""
	_, _, B_s1, d_s1 = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=False, refine_shift_outliers=False,
		use_gpu=_has_gpu(),
	)
	f_raw = np.asarray(fd['flux_raw'], dtype=np.float64)
	B_s1 = np.asarray(B_s1, dtype=np.float64)
	s1d = np.nanmedian(B_s1, axis=(1, 2))
	valid = np.flatnonzero(np.isfinite(s1d))
	ord_s = valid[np.argsort(s1d[valid])]
	q_idx = ord_s[:min(40, max(12, len(ord_s) // 4))]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		b_ref = np.nanmedian(B_s1[q_idx], axis=0)
		q_med = np.nanmedian(f_raw[q_idx] - B_s1[q_idx], axis=0)
	denom = B_s1 - b_ref[None, :, :]
	d1d = np.nanmedian(denom, axis=(1, 2))
	hi = np.flatnonzero(np.isfinite(d1d) & (d1d > 200.0))
	if len(hi) < 8:
		return dict(status='low_glare_target')

	s1_cols = physical_strap_columns(f_raw.shape[2], fd['column'], expand=1)
	ef_2d = np.nanmedian(fd['eflux'], axis=0) if fd['eflux'].ndim == 3 else fd['eflux']
	w_st, _, sig_q, sat_m, _ = build_spline_static_weights(
		np.where(fd['on_ccd_2d'], q_med, np.nan), ef_2d, fd['gaia_df'], fd['wcs'], s1_cols
	)
	sky_m = fd['on_ccd_2d'] & (~sat_m) & (w_st > 0.55)
	D_hi = f_raw[hi] - B_s1[hi] - q_med[None, :, :]
	den_hi = denom[hi]
	num = np.nansum(den_hi * D_hi, axis=0)
	den = np.nansum(den_hi * den_hi, axis=0)
	sl_t = np.where(sky_m & (den > 1e4), num / np.maximum(den, 1.0), np.nan)
	sl_t = project_out_stage1_spline_2d(sl_t, sky_m.astype(np.float64))

	ny, nx = e_eb.shape
	lags = {}
	for dy in range(-2, 3):
		for dx in range(-2, 3):
			ya0, ya1 = max(0, dy), min(ny, ny + dy)
			xa0, xa1 = max(0, dx), min(nx, nx + dx)
			yb0, yb1 = max(0, -dy), min(ny, ny - dy)
			xb0, xb1 = max(0, -dx), min(nx, nx - dx)
			a = e_eb[ya0:ya1, xa0:xa1]
			b = sl_t[yb0:yb1, xb0:xb1]
			m = np.isfinite(a) & np.isfinite(b) & (a != 0.0) & (np.abs(b) < 0.015)
			r_l = float(np.corrcoef(a[m], b[m])[0, 1]) if int(np.sum(m)) >= 150 else np.nan
			lags[f'dy{dy:+d}_dx{dx:+d}'] = round(r_l, 4) if np.isfinite(r_l) else None

	m00 = np.isfinite(sl_t) & (e_eb != 0.0) & (np.abs(sl_t) < 0.015)
	g_diag = float(np.sum(e_eb[m00] * sl_t[m00]) / max(np.sum(e_eb[m00] ** 2), 1e-18)) if int(np.sum(m00)) >= 150 else np.nan
	best_lag = max((k for k, v in lags.items() if v is not None), key=lambda k: lags[k], default=None)
	off_vals = [v for k, v in lags.items() if k != 'dy+0_dx+0' and v is not None]
	return dict(
		r_00=lags.get('dy+0_dx+0'),
		max_off_lag_r=round(float(max(off_vals)), 4) if off_vals else None,
		best_lag=best_lag,
		diag_gain_on_eb=round(g_diag, 4) if np.isfinite(g_diag) else None,
		n_sky_eval=int(np.sum(m00)),
	)


def _evaluate_arm_metrics(fd, dc, rc, B, diag):
	T, ny, nx = dc.shape
	ef_2d = np.nanmedian(fd['eflux'], axis=0) if fd['eflux'].ndim == 3 else fd['eflux']
	s1_cols = physical_strap_columns(nx, fd['column'], expand=1)
	s5_cols = physical_strap_columns(nx, fd['column'], expand=5)
	w_st, _, sig_q, sat_m, _ = build_spline_static_weights(
		np.where(fd['on_ccd_2d'], rc, np.nan), ef_2d, fd['gaia_df'], fd['wcs'], s1_cols
	)
	border = np.zeros((ny, nx), dtype=bool)
	border[:3, :] = border[-3:, :] = border[:, :3] = border[:, -3:] = True
	med_rc = float(np.nanmedian(rc[fd['on_ccd_2d'] & (~border)]))
	sky_mask = fd['on_ccd_2d'] & (~border) & (~sat_m) & (w_st > 0.55) & (np.abs(rc - med_rc) < max(4.5 * float(sig_q), 5.0))
	if int(np.sum(sky_mask)) < 250:
		sky_mask = fd['on_ccd_2d'] & (~border) & (~sat_m) & (w_st > 0.30)

	sky_1d = np.nanmedian(B, axis=(1, 2))
	valid_f = np.flatnonzero(np.isfinite(sky_1d) & (np.sum(np.isfinite(dc), axis=(1, 2)) > 400))
	ord_s = valid_f[np.argsort(sky_1d[valid_f])]
	q_frames = ord_s[:min(30, max(10, len(ord_s) // 4))]
	top15 = ord_s[-min(15, len(ord_s)):]
	hi_frames = valid_f[sky_1d[valid_f] > max(float(np.percentile(sky_1d[valid_f], 25)) * 2.0, 250.0)]
	if len(hi_frames) < 10:
		hi_frames = top15

	texp = max(float(fd['texp_s']), 1.0)
	sig_3d = np.sqrt(np.maximum(B, 0.0) / texp + float(sig_q) ** 2)
	z_cube = dc / np.maximum(sig_3d, 0.4)

	# Off-strap vs on-strap (`S1`)
	strap_2d = np.zeros((ny, nx), dtype=bool)
	if len(s1_cols):
		strap_2d[:, s1_cols] = True
	off_2d = sky_mask.copy()
	if len(s5_cols):
		off_2d[:, s5_cols] = False

	top15_mad = float(np.nanmedian([_mad_sigma(z_cube[i][sky_mask]) for i in top15]))
	top15_mad_off = float(np.nanmedian([_mad_sigma(z_cube[i][off_2d]) for i in top15]))
	top15_mad_strap = float(np.nanmedian([_mad_sigma(z_cube[i][sky_mask & strap_2d]) for i in top15])) if np.sum(sky_mask & strap_2d) >= 20 else None
	top15_blk6 = float(np.nanmedian([_blk6_rms(z_cube[i], off_2d) for i in top15]))
	quiet_mad = float(np.nanmedian([_mad_sigma(z_cube[i][sky_mask]) for i in q_frames]))
	top15_mad_e = float(np.nanmedian([_mad_sigma(dc[i][sky_mask]) for i in top15]))

	# Starlet `w_1` (`1-2 px`) + `w_2` (`2-4 px`) adjacent-frame coherent z^2 variance (`M1d`)
	hi_sorted = np.sort(hi_frames)
	coh_w1, coh_w2, n_p = 0.0, 0.0, 0
	prev_w1 = prev_w2 = None
	prev_i = -99
	for fi in hi_sorted:
		fi = int(fi)
		im = z_cube[fi]
		ok = off_2d & np.isfinite(im)
		if int(np.sum(ok)) < 150:
			prev_w1 = None
			continue
		med = float(np.median(im[ok]))
		fill = np.where(ok, np.clip(im - med, -4.5, 4.5), 0.0)
		for _ in range(2):
			fill = np.where(ok, fill, gaussian_filter(fill, sigma=2.0, mode='nearest'))
		c1 = _b3_atrous_2d(fill, 1)
		w1 = fill - c1
		w2 = c1 - _b3_atrous_2d(c1, 2)
		if prev_w1 is not None and (fi - prev_i) == 1 and abs(fd['mjd'][fi] - fd['mjd'][prev_i]) <= (0.6 / 24.0):
			coh_w1 += float(np.mean(w1[ok] * prev_w1[ok]))
			coh_w2 += float(np.mean(w2[ok] * prev_w2[ok]))
			n_p += 1
		prev_w1, prev_w2, prev_i = w1, w2, fi

	return dict(
		top15_mad_z=round(top15_mad, 4),
		top15_mad_offstrap_z=round(top15_mad_off, 4),
		top15_mad_strap_z=round(top15_mad_strap, 4) if top15_mad_strap is not None else None,
		top15_blk6_z=round(top15_blk6, 4),
		top15_mad_e_s=round(top15_mad_e, 3),
		quiet_mad_z=round(quiet_mad, 4),
		coherent_w1_1to2px_z2=round(coh_w1 / n_p, 5) if n_p >= 3 else None,
		coherent_w2_2to4px_z2=round(coh_w2 / n_p, 5) if n_p >= 3 else None,
		n_coh_pairs=n_p,
	)


def _eval_one_step4_field(args_tuple):
	plan_key, npz_key, s1_cache, ckpt_dir, e_2b, e_l4, inner_jobs = args_tuple
	ev_ckpt = os.path.join(ckpt_dir, f'{plan_key}_step4_eval.json')
	if os.path.isfile(ev_ckpt):
		with open(ev_ckpt, 'r') as feh:
			ev_saved = json.load(feh)
		print(f"  [{plan_key:10s}] Loaded Step-4 checkpoint {ev_ckpt}", flush=True)
		return plan_key, ev_saved['lag_scan'], ev_saved['a52c881_eval']

	t_f = time.perf_counter()
	fd = _load_suite_npz(s1_cache, npz_key)
	lag_rep = _lag_scan_against_target_stage1(fd, e_2b, n_jobs=inner_jobs)
	dc_0, rc_0, B_0, dg_0 = _run_a52c881_arm(fd, prnu_flat=None, n_jobs=inner_jobs)
	dc_l4, rc_l4, B_l4, dg_l4 = _run_a52c881_arm(fd, prnu_flat=e_l4, n_jobs=inner_jobs)
	dc_2b, rc_2b, B_2b, dg_2b = _run_a52c881_arm(fd, prnu_flat=e_2b, n_jobs=inner_jobs)

	m_0 = _evaluate_arm_metrics(fd, dc_0, rc_0, B_0, dg_0)
	m_l4 = _evaluate_arm_metrics(fd, dc_l4, rc_l4, B_l4, dg_l4)
	m_2b = _evaluate_arm_metrics(fd, dc_2b, rc_2b, B_2b, dg_2b)

	q5_rep = None
	if plan_key in ('s67_south', 's94_331', 's94_326', 's20_c12'):
		q5_rep = _eval_end_to_end_q5(fd, dc_0, e_2b, dc_on_0=dc_2b, n_jobs=inner_jobs)

	a52_eval = dict(
		baseline_no_flat=m_0,
		blind_eb_lt4=m_l4,
		blind_eb_2band=m_2b,
		end_to_end_q5=q5_rep,
	)
	with open(ev_ckpt, 'w') as feh:
		json.dump(dict(lag_scan=lag_rep, a52c881_eval=a52_eval), feh, indent=2)
	del fd, dc_0, rc_0, B_0, dc_l4, rc_l4, B_l4, dc_2b, rc_2b, B_2b
	gc.collect()
	print(
		f"  [{plan_key:10s}] ({time.perf_counter()-t_f:.1f}s) lag(0,0)={lag_rep.get('r_00')} (best={lag_rep.get('best_lag')}, g_diag={lag_rep.get('diag_gain_on_eb')}) | "
		f"top15 MAD {m_0['top15_mad_z']:.3f} -> lt4:{m_l4['top15_mad_z']:.3f} | 2b:{m_2b['top15_mad_z']:.3f} "
		f"(Blk6 {m_0['top15_blk6_z']:.3f} -> {m_2b['top15_blk6_z']:.3f}; "
		f"coh_w1 {m_0['coherent_w1_1to2px_z2']} -> {m_2b['coherent_w1_1to2px_z2']}; "
		f"quiet {m_0['quiet_mad_z']:.3f} -> {m_2b['quiet_mad_z']:.3f})",
		flush=True,
	)
	if q5_rep is not None:
		print(f"    [{plan_key}] Q5 end-to-end: {q5_rep}", flush=True)
	return plan_key, lag_rep, a52_eval


def _eval_end_to_end_q5(fd, dc_base, e_eb, dc_on_0=None, n_jobs=8):
	"""End-to-end raw-cube blind `Q5_PRF` (`static_post`, `flare_3f`, `mover`) flat ON vs OFF (`Q1`)."""
	T, ny, nx = fd['flux_raw'].shape
	sky_rough = np.nanmedian(np.where(fd['raw_nan_mask'], np.nan, fd['flux_raw']), axis=(1, 2))
	pk = int(np.nanargmax(np.where(np.isfinite(sky_rough), sky_rough, -1e18)))
	if dc_on_0 is None:
		dc_on_0, _, _, _ = _run_a52c881_arm(fd, prnu_flat=e_eb, n_jobs=n_jobs)

	yy, xx = np.mgrid[:ny, :nx]
	sig_psf = 1.9 / 2.3548
	sy, sx = 45.0, 45.0
	P0 = np.exp(-0.5 * ((yy - sy) ** 2 + (xx - sx) ** 2) / (sig_psf ** 2))
	P0 /= float(np.sum(P0))

	out = {}
	for scen, amp in (('static_post_200', 200.0), ('flare_3f_200', 200.0), ('mover_0p10_200', 200.0)):
		fd_inj = dict(fd)
		f_inj = fd['flux_raw'].astype(np.float64).copy()
		eval_frames = []
		if scen == 'static_post_200':
			t_start = max(int(0.45 * T), min(pk - 20, T - 10))
			frames = range(t_start, T)
		elif scen == 'flare_3f_200':
			frames = range(max(0, pk - 1), min(T, pk + 2))
		else:
			frames = range(max(0, pk - 4), min(T, pk + 4))

		p_aligned = {}
		for fi in frames:
			if fd['raw_nan_mask'][fi].all():
				continue
			dt_f = fi - pk
			cur_y = sy + (0.10 * dt_f if 'mover' in scen else 0.0)
			cur_x = sx + (0.08 * dt_f if 'mover' in scen else 0.0)
			# Place in raw detector coordinates using inverse of frame shift (`-shift[fi]`)
			raw_y = cur_y - float(fd['shift'][fi, 0])
			raw_x = cur_x - float(fd['shift'][fi, 1])
			P_raw = np.exp(-0.5 * ((yy - raw_y) ** 2 + (xx - raw_x) ** 2) / (sig_psf ** 2))
			P_raw /= max(float(np.sum(P_raw)), 1e-12)
			f_inj[fi] += amp * P_raw
			P_al = np.exp(-0.5 * ((yy - cur_y) ** 2 + (xx - cur_x) ** 2) / (sig_psf ** 2))
			P_al /= max(float(np.sum(P_al)), 1e-12)
			p_aligned[fi] = P_al
			eval_frames.append(fi)

		fd_inj['flux_raw'] = f_inj.astype(np.float32)
		dc_off_1, _, _, _ = _run_a52c881_arm(fd_inj, prnu_flat=None, n_jobs=n_jobs)
		dc_on_1, _, _, _ = _run_a52c881_arm(fd_inj, prnu_flat=e_eb, n_jobs=n_jobs)

		q_off, q_on = [], []
		for fi in eval_frames[-min(15, len(eval_frames)):]:
			Pa = p_aligned[fi]
			pn = float(np.sum(Pa * Pa))
			d_off = dc_off_1[fi] - dc_base[fi]
			d_on = dc_on_1[fi] - dc_on_0[fi]
			m = np.isfinite(d_off) & np.isfinite(d_on)
			if int(np.sum(m)) > 50:
				q_off.append(float(np.sum(Pa[m] * d_off[m])) / (amp * pn))
				q_on.append(float(np.sum(Pa[m] * d_on[m])) / (amp * pn))
		out[scen] = dict(
			q5_flat_off=round(float(np.median(q_off)), 4) if q_off else None,
			q5_flat_on=round(float(np.median(q_on)), 4) if q_on else None,
			delta_q5=round(float(np.median(q_on) - np.median(q_off)), 4) if q_off else None,
		)
	return out


# ---------------------------------------------------------------------------
# OzSTAR Multi-Sector Extraction Driver & Local Self-Test
# ---------------------------------------------------------------------------

_CHIP_CAT_WCS_CACHE = {'chip_key': None, 'sectors': {}}


def _load_donor_gaia_and_wcs(sec_dir, col0_1based, row0_1based, ny, nx, chip_key=None):
	wcs_p = os.path.join(sec_dir, 'wcs', 'ref', 'corrected.fits')
	cat_p = os.path.join(sec_dir, 'ccd_gaia_cat.csv')
	if not (os.path.isfile(wcs_p) and os.path.isfile(cat_p)):
		return None, None

	if chip_key is not None and _CHIP_CAT_WCS_CACHE['chip_key'] != chip_key:
		_CHIP_CAT_WCS_CACHE['chip_key'] = chip_key
		_CHIP_CAT_WCS_CACHE['sectors'].clear()
		gc.collect()

	cached = _CHIP_CAT_WCS_CACHE['sectors'].get(sec_dir)
	if cached is None:
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			wcs_ccd = WCS(fits.getheader(wcs_p, 1))
		wanted = {'ra', 'dec', 'RA_ICRS', 'DE_ICRS', 'Gmag', 'RPmag', 'mag'}
		df_raw = pd.read_csv(cat_p, usecols=lambda c: c in wanted)
		ra_col = 'ra' if 'ra' in df_raw.columns else 'RA_ICRS'
		dec_col = 'dec' if 'dec' in df_raw.columns else 'DE_ICRS'
		ra_arr = np.ascontiguousarray(df_raw[ra_col].to_numpy(dtype=np.float64))
		dec_arr = np.ascontiguousarray(df_raw[dec_col].to_numpy(dtype=np.float64))
		if 'mag' in df_raw.columns:
			mag_arr = np.ascontiguousarray(df_raw['mag'].to_numpy(dtype=np.float32))
		elif 'Gmag' in df_raw.columns:
			mag_arr = np.ascontiguousarray(df_raw['Gmag'].to_numpy(dtype=np.float32))
		else:
			mag_arr = np.ascontiguousarray(df_raw['RPmag'].to_numpy(dtype=np.float32) + np.float32(0.3561))
		del df_raw
		gc.collect()
		cached = (ra_arr, dec_arr, mag_arr, wcs_ccd)
		if chip_key is not None and len(_CHIP_CAT_WCS_CACHE['sectors']) < 10:
			_CHIP_CAT_WCS_CACHE['sectors'][sec_dir] = cached

	ra_arr, dec_arr, mag_arr, wcs_ccd = cached
	# Pre-filter Gaia stars within ~0.85 deg of cutout center before all_world2pix (DATA_PRODUCTS Rule 1)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		ra_c, dec_c = wcs_ccd.all_pix2world(float(col0_1based - 1 + nx * 0.5), float(row0_1based - 1 + ny * 0.5), 0)
	dra = (ra_arr - float(ra_c)) * np.cos(np.radians(float(dec_c)))
	ddec = dec_arr - float(dec_c)
	near = np.flatnonzero((dra * dra + ddec * ddec) < (0.85 ** 2))
	if near.size == 0:
		return None, None
	ra_n = ra_arr[near]
	dec_n = dec_arr[near]
	mag_n = mag_arr[near].astype(np.float64)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		x_ccd, y_ccd = wcs_ccd.all_world2pix(ra_n, dec_n, 0, quiet=True)
	x_sub = x_ccd - float(col0_1based - 1)
	y_sub = y_ccd - float(row0_1based - 1)
	in_box = np.isfinite(x_sub) & np.isfinite(y_sub) & (x_sub >= -12.0) & (x_sub <= nx + 12.0) & (y_sub >= -12.0) & (y_sub <= ny + 12.0)
	if not np.any(in_box):
		return None, None
	# Populate exact full-CCD SIP-projected subarray pixel positions `(x, y)` directly so downstream
	# `build_spline_static_weights` and `Big_sat` never evaluate SIP polynomials around a shifted CRPIX.
	df = pd.DataFrame({
		'Source': near[in_box].astype(np.int64),
		'ra': ra_n[in_box],
		'dec': dec_n[in_box],
		'Gmag': mag_n[in_box],
		'RPmag': mag_n[in_box],
		'BPmag': mag_n[in_box],
		'mag': mag_n[in_box],
		'x': x_sub[in_box],
		'y': y_sub[in_box],
	})
	wcs_sub = wcs_ccd.deepcopy()
	wcs_sub.wcs.crpix[0] -= float(col0_1based - 1)
	wcs_sub.wcs.crpix[1] -= float(row0_1based - 1)
	return df, wcs_sub


def build_target_multisector_flat_ozstar(key, finfo, tessdata_dir, jobfs_dir, max_donors=10, n_jobs=8):
	t_sec = int(finfo['sector'])
	cam = int(finfo['camera'])
	ccd = int(finfo['ccd'])
	c0 = int(finfo['col0_1based'])
	r0 = int(finfo['row0_1based'])
	ny, nx = int(finfo['ny']), int(finfo['nx'])

	# Discover all raw-cube donor sectors `S != t_sec` on `(cam, ccd)` using 4 I/O probe threads
	cube_glob = sorted(glob.glob(os.path.join(tessdata_dir, 'Sector*', f'Cam{cam}', f'Ccd{ccd}', f'sector*_cam{cam}_ccd{ccd}_cube.fits')))
	cand_specs = []
	for cp in cube_glob:
		m = re.search(r'Sector(\d+)', cp)
		if not m:
			continue
		d_sec = int(m.group(1))
		if d_sec == t_sec:
			continue
		sec_dir = os.path.dirname(cp)
		wcs_p = os.path.join(sec_dir, 'wcs', 'ref', 'corrected.fits')
		cand_specs.append((d_sec, cp, sec_dir, wcs_p))

	def _probe_one(spec):
		d_sec, cp, sec_dir, wcs_p = spec
		pr = probe_donor_sky_swing(cp, wcs_p, c0, r0, ny, nx, jobfs_dir, compute_radec=False)
		pr.update(sector=d_sec, cube_path=cp, sec_dir=sec_dir, wcs_path=wcs_p)
		return pr

	with ThreadPoolExecutor(max_workers=min(4, max(1, len(cand_specs)))) as ex:
		raw_probes = list(ex.map(_probe_one, cand_specs))

	probes = []
	for pr in raw_probes:
		if pr.get('status') == 'ok' and pr['sky_swing'] >= 140.0 and pr['n_elev_gt200'] >= 12:
			if os.path.isfile(pr['wcs_path']):
				with warnings.catch_warnings():
					warnings.simplefilter('ignore')
					w_ccd = WCS(fits.getheader(pr['wcs_path'], 1))
					ra_v, dec_v = w_ccd.all_pix2world(float(c0 - 1 + nx * 0.5), float(r0 - 1 + ny * 0.5), 0)
				pr['ra_deg'] = round(float(ra_v), 4)
				pr['dec_deg'] = round(float(dec_v), 4)
			probes.append(pr)

	probes.sort(key=lambda d: (d['sky_swing'], d['n_elev_gt200']), reverse=True)
	picked = probes[:max_donors]
	print(
		f"\n[{key}] Target S{t_sec:03d} Cam{cam}-CCD{ccd} col0={c0} row0={r0} | "
		f"{len(probes)}/{len(cube_glob)} elevated donor cubes; picked top {len(picked)}: "
		+ ', '.join(f"S{p['sector']:02d}(dSky={p['sky_swing']:.0f})" for p in picked),
		flush=True,
	)

	donor_records = []
	donor_diags = []
	for p in picked:
		d_sec = p['sector']
		cut_d = cut_bbox_from_ozstar_cube(p['cube_path'], p['wcs_path'], c0, r0, ny, nx, pad=4, jobfs_dir=jobfs_dir)
		gdf, wcs_sub = _load_donor_gaia_and_wcs(p['sec_dir'], c0, r0, ny, nx, chip_key=(cam, ccd))
		e_map, prec_map, diag = extract_single_donor_prnu(
			cut_d['flux_pad'], cut_d['err_pad'], cut_d['btjd'], cut_d['qual'],
			cut_d['c0_pad'], cut_d['r0_pad'], cut_d['sy0'], cut_d['sx0'],
			ny, nx, cut_d['texp_s'], c0, r0, gaia_df=gdf, wcs_sub=wcs_sub, n_jobs=n_jobs,
		)
		del cut_d, gdf, wcs_sub
		gc.collect()
		diag['sector'] = d_sec
		diag['probe_sky_swing'] = p['sky_swing']
		donor_diags.append(diag)
		if e_map is not None:
			donor_records.append(dict(
				sector=d_sec,
				ra_deg=p['ra_deg'],
				dec_deg=p['dec_deg'],
				e_map=e_map,
				prec_map=prec_map,
				diag=diag,
			))
			print(
				f"  + Donor S{d_sec:03d}: sky_p90={diag['sky_p90_denom']:.0f} n_hi={diag['n_hi']} "
				f"pix={diag['n_sky_pix']} ({100*diag['frac_sky_pix']:.0f}%) mad={diag['mad_pct']:.4f}% "
				f"shot_err={diag['shot_err_pct']:.4f}% sh_rms={diag['shift_rms_px']:.2f}px",
				flush=True,
			)
		else:
			print(f"  - Donor S{d_sec:03d} skipped: {diag}", flush=True)

	if not donor_records:
		return dict(
			e_eb_2band=np.zeros((ny, nx), dtype=np.float64),
			e_eb_lt4=np.zeros((ny, nx), dtype=np.float64),
			prec_full=np.zeros((ny, nx), dtype=np.float64),
			eb_diag=dict(n_donors=0, status='no_valid_donors'),
			donor_diags=donor_diags,
		)

	res = build_splithalf_eb_flat(donor_records, col0_1based=c0)
	res['donor_diags'] = donor_diags
	ebd = res['eb_diag']
	print(f"  => [{key}] Master EB stack: {ebd}", flush=True)
	return res


def run_local_selftest():
	"""Fast local validation (`< 15 s`) on cached `t0_cache/s67_south_s051_c2ccd4.fits` -> `s67_south`."""
	t0 = time.perf_counter()
	bkg_dir = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
	t0_cache = os.path.join(bkg_dir, 't0_cache')
	s1_cache = os.path.join(bkg_dir, 'suite_cache_t1')
	dfits = os.path.join(t0_cache, 's67_south_s051_c2ccd4.fits')
	with fits.open(dfits, memmap=True) as hdul:
		c0_d, r0_d, texp_s, sec_d, cam_d, ccd_d = _read_crv_and_texp(hdul, label=dfits)
		tab = hdul[1].data
		flux_p = np.asarray(tab['FLUX'], dtype=np.float32)
		err_p = np.asarray(tab['FLUX_ERR'], dtype=np.float32)
		btjd = np.asarray(tab['TIME'], dtype=np.float64)
		qual = np.asarray(tab['QUALITY'], dtype=np.int64)

	# s67_south exact 1-based origin: col0=63, row0=497, ny=90, nx=90
	c0_t, r0_t, ny, nx = 63, 497, 90, 90
	sy0, sx0 = r0_t - r0_d, c0_t - c0_d
	assert sy0 >= 0 and sx0 >= 0 and (sy0 + ny) <= flux_p.shape[1] and (sx0 + nx) <= flux_p.shape[2]

	e_map, prec_map, diag = extract_single_donor_prnu(
		flux_p, err_p, btjd, qual, c0_d, r0_d, sy0, sx0, ny, nx, texp_s,
		c0_t, r0_t, gaia_df=None, wcs_sub=None, n_jobs=4,
	)
	assert e_map is not None and diag['status'] == 'ok'
	st = build_splithalf_eb_flat([dict(sector=sec_d, ra_deg=0.0, dec_deg=0.0, e_map=e_map, prec_map=prec_map)], c0_t)
	fd = _load_suite_npz(s1_cache, 's67_south')
	lag_d = _lag_scan_against_target_stage1(fd, st['e_eb_2band'], n_jobs=4)
	print(f"[LOCAL SELFTEST] S051->S67_South single-donor: diag={diag}\n  lag_scan={lag_d} ({time.perf_counter()-t0:.1f}s)", flush=True)
	assert lag_d['best_lag'] == 'dy+0_dx+0' and lag_d['r_00'] > 0.65, f"Unexpected lag scan: {lag_d}"
	# Verify OzSTAR `cube.fits` empty-SECTOR (`SECTOR  =  / Observing sector`) header parsing & 4D section slicing
	import shutil
	mock_root = os.path.join(bkg_dir, '_mock_ozstar_selftest')
	mock_dir = os.path.join(mock_root, 'Sector45', 'Cam3', 'Ccd2')
	os.makedirs(mock_dir, exist_ok=True)
	mock_cube = os.path.join(mock_dir, 'sector45_cam3_ccd2_cube.fits')
	try:
		phdu = fits.PrimaryHDU()
		phdu.header['CAMERA'] = 3
		phdu.header['CCD'] = 2
		phdu.header.append(fits.Card.fromstring('SECTOR  =                      / Observing sector'))
		arr4d = np.ones((16, 20, 5, 2), dtype=np.float32)
		arr4d[4:10, 6:12, :, 0] = 123.5
		ihdu = fits.ImageHDU(data=arr4d)
		cols = [
			fits.Column(name='TSTART', format='D', array=np.linspace(2525.0, 2525.4, 5)),
			fits.Column(name='TSTOP', format='D', array=np.linspace(2525.005, 2525.405, 5)),
			fits.Column(name='EXPOSURE', format='D', array=np.full(5, 0.0055)),
			fits.Column(name='DQUALITY', format='J', array=np.zeros(5, dtype=np.int32)),
		]
		thdu = fits.BinTableHDU.from_columns(cols)
		fits.HDUList([phdu, ihdu, thdu]).writeto(mock_cube, overwrite=True)
		mc = cut_bbox_from_ozstar_cube(mock_cube, '', col0_1based=7, row0_1based=5, ny=6, nx=6, pad=1)
		assert mc['sector'] == 45 and mc['camera'] == 3 and mc['ccd'] == 2, f"Bad mock cube ids: {mc}"
		sub_mc = mc['flux_pad'][:, mc['sy0']:mc['sy0'] + 6, mc['sx0']:mc['sx0'] + 6]
		assert np.allclose(sub_mc, 123.5), f"Mock slice mismatch: {sub_mc.mean()}"
	finally:
		shutil.rmtree(mock_root, ignore_errors=True)

	_ = json.dumps(dict(diag=diag, eb=st['eb_diag'], lag=lag_d))
	print("[LOCAL SELFTEST PASS (mock cube Undefined-header + JSON serialization verified)]", flush=True)


def run_ozstar_pilot():
	t0 = time.perf_counter()
	tessdata = os.environ.get('TESSDATA', '/fred/oz335/TESSdata')
	bench_in = os.environ.get('BENCH_IN', '/fred/oz335/rridden/tessreduce_bkg_bench/inputs')
	bench_out = os.environ.get('BENCH_OUT', '/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_pilot')
	jobfs = os.environ.get('JOBFS', os.environ.get('TMPDIR', bench_out))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	os.makedirs(bench_out, exist_ok=True)

	print('=== STEP 0: K2 Astrocut vs MAST TESScut Bit-Exact Coordinate Equivalence ===', flush=True)
	k2_rep = verify_k2_coordinate_equivalence(tessdata, jobfs)

	# Build leave-target-sector-out multi-sector EB flats for all 9 benchmark/video fields
	# Ordered so footprints sharing `(camera, ccd)` run consecutively (`Cam3-CCD2`, `Cam1-CCD3`).
	target_keys = ['s67_south', 's94_331', 's94_326', 's43_ecl', 'sn2020fqv', 'ftl', 's20_c12', 'sn2020ghq', 'sn2020yzo']
	maps_npz = {}
	results = {'k2_verification': k2_rep, 'fields': {}}

	print('\n=== STEP 1-3: Multi-Sector Donor Extraction & Split-Half 2-Band EB Flats ===', flush=True)
	ckpt_dir = os.path.join(bench_out, 'per_field_ckpt')
	os.makedirs(ckpt_dir, exist_ok=True)
	flat_packs = {}
	for key in target_keys:
		finfo = TARGET_FIELDS[key]
		ckpt_npz = os.path.join(ckpt_dir, f'{key}_flat.npz')
		ckpt_json = os.path.join(ckpt_dir, f'{key}_meta.json')
		if os.path.isfile(ckpt_npz) and os.path.isfile(ckpt_json):
			with np.load(ckpt_npz) as zc, open(ckpt_json, 'r') as fjc:
				meta_c = json.load(fjc)
				pack = dict(
					e_eb_2band=np.asarray(zc['e_eb_2band'], dtype=np.float64),
					e_eb_lt4=np.asarray(zc['e_eb_lt4'], dtype=np.float64),
					prec_full=np.asarray(zc['prec_full'], dtype=np.float64),
					eb_diag=meta_c['eb_diag'],
					donor_diags=meta_c['donor_diags'],
				)
			print(f"\n[{key}] Loaded completed checkpoint {ckpt_npz}", flush=True)
		else:
			pack = build_target_multisector_flat_ozstar(key, finfo, tessdata, jobfs, max_donors=10, n_jobs=n_jobs)
			np.savez_compressed(
				ckpt_npz,
				e_eb_2band=pack['e_eb_2band'].astype(np.float32),
				e_eb_lt4=pack['e_eb_lt4'].astype(np.float32),
				prec_full=pack['prec_full'].astype(np.float32),
			)
			with open(ckpt_json, 'w') as fjc:
				json.dump(dict(origin=finfo, eb_diag=pack['eb_diag'], donor_diags=pack['donor_diags']), fjc, indent=2)
		flat_packs[key] = pack
		maps_npz[f'{key}_eb_2band'] = pack['e_eb_2band'].astype(np.float32)
		maps_npz[f'{key}_eb_lt4'] = pack['e_eb_lt4'].astype(np.float32)
		maps_npz[f'{key}_prec'] = pack['prec_full'].astype(np.float32)
		results['fields'][key] = dict(
			origin=finfo,
			eb_diag=pack['eb_diag'],
			donor_diags=pack['donor_diags'],
		)
		gc.collect()

	_CHIP_CAT_WCS_CACHE['sectors'].clear()
	gc.collect()

	# Evaluate end-to-end `a52c881` reductions + lag scans + Q5 on `suite_cache_t1` fields
	use_g = _has_gpu()
	field_workers = 1 if (use_g or n_jobs < 16) else min(4, n_jobs // 8)
	inner_jobs = max(1, n_jobs // field_workers)
	print(
		f'\n=== STEP 4: End-to-End a52c881 Verification & Blind Q5_PRF Suite '
		f'(use_gpu={use_g}, field_workers={field_workers}, inner_jobs={inner_jobs}) ===',
		flush=True,
	)
	s1_cache = os.path.join(bench_in, 'suite_cache_t1')
	eval_map = [
		('s67_south', 's67_south'),
		('s94_331', 's94_331'),
		('s94_326', 's94_326'),
		('s20_c12', 's20_c12'),
		('s43_ecl', 's43_ecl'),
		('sn2020yzo', 'yzo'),
	]
	step4_tasks = [
		(
			plan_key, npz_key, s1_cache, ckpt_dir,
			flat_packs[plan_key]['e_eb_2band'],
			flat_packs[plan_key]['e_eb_lt4'],
			inner_jobs,
		)
		for plan_key, npz_key in eval_map
	]
	if field_workers > 1:
		with ProcessPoolExecutor(max_workers=field_workers) as pool:
			step4_outs = list(pool.map(_eval_one_step4_field, step4_tasks))
	else:
		step4_outs = [_eval_one_step4_field(t_arg) for t_arg in step4_tasks]

	for plan_key, lag_rep, a52_eval in step4_outs:
		results['fields'][plan_key]['lag_scan'] = lag_rep
		results['fields'][plan_key]['a52c881_eval'] = a52_eval

	out_npz = os.path.join(bench_out, 'multisector_prnu_pilot_maps.npz')
	out_json = os.path.join(bench_out, 'multisector_prnu_pilot_results.json')
	results['elapsed_s'] = round(time.perf_counter() - t0, 2)
	np.savez_compressed(out_npz, **maps_npz)
	with open(out_json, 'w') as fh:
		json.dump(results, fh, indent=2)
	print(f"\nsaved_npz={out_npz}\nsaved_json={out_json}\nelapsed={results['elapsed_s']}s", flush=True)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--local-selftest', action='store_true')
	args = ap.parse_args()
	if args.local_selftest:
		run_local_selftest()
	else:
		run_ozstar_pilot()


if __name__ == '__main__':
	main()

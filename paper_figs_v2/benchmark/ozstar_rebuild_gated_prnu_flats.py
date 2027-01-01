r"""Rebuild all 9 multi-sector `< 4 px` PRNU flats on OzSTAR with full donor/pixel quality
gates (`D1-D4`, `C2-C5`), `Sector >= 90` `Cut*of64` modern-epoch verification (`G1`),
donor-only moderate- vs high-sky contrast check (`G3`), and end-to-end orthogonal
post-Stage-2 (`Architecture A_exact`) + reference-clean 3-spot `Q5` evaluation (`C9`).

Outputs (written to `BENCH_OUT`, default `/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_gated`):
  - `gated_multisector_prnu_maps.npz` (`{field}_eb_lt4`, `{field}_prec`, `{field}_n_donors`, `{field}_bad_pix`)
  - `gated_multisector_prnu_results.json`
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import glob
import json
import os
import re
import shutil
import sys
import time
import warnings

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import binary_dilation, sobel

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

from multisector_prnu_fixtures import TARGET_FIELDS
from ozstar_modern_epoch_prnu_check import compare_modern_vs_y34_flat
from ozstar_multisector_prnu_pilot import (
	_CHIP_CAT_WCS_CACHE,
	_ang_sep_deg,
	_evaluate_arm_metrics,
	_has_gpu,
	_lag_scan_against_target_stage1,
	_load_donor_gaia_and_wcs,
	_load_suite_npz,
	_read_crv_and_texp,
	_stack_sector_maps,
	compute_b3_split_white_weights,
	cut_bbox_from_ozstar_cube,
	probe_donor_sky_swing,
	project_out_stage1_spline_2d,
	split_lt4_and_ge4,
	verify_k2_coordinate_equivalence,
	zero_strap5_column_medians,
)
from tessreduce.spline_background import (
	_refine_shift_outliers_from_s1,
	build_spline_static_weights,
	cpu_refine_shifts_streaming,
	fit_spline_strap_background,
	physical_strap_columns,
	quiet_ref_indices,
)


def _nominal_cutout_wcs(ny, nx):
	w = WCS(naxis=2)
	w.wcs.crpix = [0.5 * nx + 0.5, 0.5 * ny + 0.5]
	w.wcs.cdelt = [-0.005833, 0.005833]
	w.wcs.crval = [100.0, -50.0]
	w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
	return w


def _fit_3param_tukey_slopes(D_hi, den_hi, var_hi, ok_hi, dx_hi, dy_hi, sky_donor, min_frames=12):
	"""3-parameter precision-weighted Tukey-IRLS solve `D = e * denom + a * dx + b * dy`
	returning `(e_map, prec_map)` with exact Schur-complement precision `1 / Minv[:, 0, 0]` (`D1`)."""
	ny, nx = sky_donor.shape
	e_map = np.full((ny, nx), np.nan, dtype=np.float64)
	prec_map = np.zeros((ny, nx), dtype=np.float64)
	ys_s, xs_s = np.where(sky_donor)
	if len(ys_s) == 0 or len(dx_hi) < min_frames:
		return e_map, prec_map

	m_all = ok_hi[:, ys_s, xs_s].T
	keep_p = np.sum(m_all, axis=1) >= min_frames
	if not np.any(keep_p):
		return e_map, prec_map

	ys_k = ys_s[keep_p]
	xs_k = xs_s[keep_p]
	mp = m_all[keep_p]
	yv = np.where(mp, D_hi[:, ys_k, xs_k].T, 0.0)
	dv = np.where(mp, den_hi[:, ys_k, xs_k].T, 0.0)
	vv = np.where(mp, np.maximum(var_hi[:, ys_k, xs_k].T, 1e-6), 1.0)
	inv_sig = np.where(mp, 1.0 / np.sqrt(vv), 0.0)
	wb = np.where(mp, 1.0 / vv, 0.0)
	n_k, n_t_hi = yv.shape

	X = np.empty((n_k, n_t_hi, 3), dtype=np.float64)
	X[:, :, 0] = dv
	X[:, :, 1] = np.where(mp, dx_hi[None, :], 0.0)
	X[:, :, 2] = np.where(mp, dy_hi[None, :], 0.0)
	beta = np.zeros((n_k, 3), dtype=np.float64)
	cov00 = np.full(n_k, np.inf, dtype=np.float64)
	alive = np.ones(n_k, dtype=bool)
	eye_ridge = np.diag([0.0, 1e-3, 1e-3])[None, :, :]
	min_act = max(8, min_frames - 4)

	for _ in range(4):
		pred = np.einsum('nti,ni->nt', X, beta)
		res_z = (yv - pred) * inv_sig
		u2 = (res_z / 4.685) ** 2
		tw = np.where(mp & (u2 < 1.0), (1.0 - u2) ** 2, 0.0)
		w = wb * tw
		alive &= (np.sum(w > 0.0, axis=1) >= min_act)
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
	return e_map, prec_map


def extract_single_donor_prnu_gated(
	flux_pad, err_pad, btjd, qual, c0_pad, r0_pad, sy0, sx0, ny, nx, texp_s,
	col0_1based, row0_1based, gaia_df=None, wcs_sub=None, max_hi=220, n_q=60, n_jobs=4,
	return_intermediates=False,
):
	"""Extract `(e_S, prec_S, diag)` with `D1` subpixel donor shifts, `R^2 <= 0.50` glare-shift
	collinearity gate, `frac_sky_pix >= 0.15` support gate, and 3-param Schur precision."""
	flux_box = np.asarray(flux_pad[:, sy0:sy0 + ny, sx0:sx0 + nx], dtype=np.float64)
	err_box = np.asarray(err_pad[:, sy0:sy0 + ny, sx0:sx0 + nx], dtype=np.float64)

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

	sh_zero = np.zeros((len(keep), 2), dtype=np.float64)
	_, _, B_k, d_k = fit_spline_strap_background(
		np.nan_to_num(flux_k, nan=0.0), eflux_2d, sh_zero, mjd_k, ref_k,
		gaia_df, wcs_sub, int(col0_1based), None,
		center_xy=None, center_half=0, enable_hunt=True, n_jobs=n_jobs,
		raw_nan_mask=raw_nan_k, texp_seconds=float(texp_s),
		conv_strap=True, glare_flat=False, strap_jackknife=True,
		stage2_refine=False, refine_shift_outliers=False, prnu_flat=None,
	)
	sigq = max(float(d_k.get('sigma_quiet_counts', 1.5)), 0.4)
	s1d = np.nanmedian(B_k, axis=(1, 2))
	q_idx = np.argsort(np.where(np.isfinite(s1d), s1d, 1e18))[:min(45, max(15, len(keep) // 4))]

	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		q_med_2d = np.nanmedian(flux_k[q_idx] - B_k[q_idx], axis=0)
		b_ref_2d = np.nanmedian(B_k[q_idx], axis=0)
	valid_f = np.isfinite(s1d)

	# 1. Coarse outlier shift check + true subpixel `residual_shifts` refinement (`D1`)
	sh_coarse, _ = _refine_shift_outliers_from_s1(
		np.nan_to_num(flux_k, nan=0.0), B_k, np.nan_to_num(q_med_2d, nan=0.0),
		sh_zero.copy(), valid_f, q_idx, mjd_k,
		thr_px=0.25, max_shift=4, min_corr_gain=0.04, min_corr=0.08,
	)
	wcs_use = wcs_sub if wcs_sub is not None else _nominal_cutout_wcs(ny, nx)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		ra_c, dec_c = wcs_use.all_pix2world(0.5 * nx, 0.5 * ny, 0)
	flux_sub_k = np.where(raw_nan_k, np.nan, flux_k - np.asarray(B_k, dtype=np.float64)).astype(np.float32)
	bad_f_k = ~valid_f
	sh_sub = np.asarray(
		cpu_refine_shifts_streaming(
			flux_sub_k, sh_coarse, q_idx, bad_f_k, float(ra_c), float(dec_c), wcs_use,
			min_ref=max(120.0, 12.0 * sigq), exclude_radius=0.0, max_iter=5, tol=0.0005,
			n_jobs=min(int(n_jobs or 1), 4),
		),
		dtype=np.float64,
	)
	dy_t = sh_sub[:, 0] - float(np.nanmedian(sh_sub[q_idx, 0]))
	dx_t = sh_sub[:, 1] - float(np.nanmedian(sh_sub[q_idx, 1]))
	shift_rms = float(np.sqrt(np.nanmean(dy_t ** 2 + dx_t ** 2)))
	if (not np.isfinite(shift_rms)) or shift_rms <= 1e-4:
		sh_sub = np.asarray(
			cpu_refine_shifts_streaming(
				flux_sub_k, sh_coarse, q_idx, bad_f_k, float(ra_c), float(dec_c), wcs_use,
				min_ref=max(35.0, 5.0 * sigq), exclude_radius=0.0, max_iter=5, tol=0.0005,
				n_jobs=min(int(n_jobs or 1), 4),
			),
			dtype=np.float64,
		)
		dy_t = sh_sub[:, 0] - float(np.nanmedian(sh_sub[q_idx, 0]))
		dx_t = sh_sub[:, 1] - float(np.nanmedian(sh_sub[q_idx, 1]))
		shift_rms = float(np.sqrt(np.nanmean(dy_t ** 2 + dx_t ** 2)))
	if (not np.isfinite(shift_rms)) or shift_rms <= 1e-4:
		return None, None, dict(status='shift_fit_failed', shift_rms_px=0.0)

	# 2. Strict donor sky mask (`D1 + D2`)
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
	hi_idx = np.flatnonzero(np.isfinite(denom_1d) & (denom_1d > 120.0) & np.isfinite(dx_t) & np.isfinite(dy_t))
	if len(hi_idx) < 16:
		return None, None, dict(status='too_few_elevated_frames', n_hi=int(len(hi_idx)))

	# 3. Joint multiple-R^2 glare-vs-shift collinearity gate (`D1`: reject `R^2 > 0.50`)
	B_hi = np.asarray(B_k[hi_idx], dtype=np.float64)
	D_hi = flux_k[hi_idx] - B_hi - q_med_2d[None, :, :]
	den_hi = denom_all[hi_idx]
	dx_hi = dx_t[hi_idx]
	dy_hi = dy_t[hi_idx]
	d_bar = np.nanmean(den_hi, axis=(1, 2))
	Z_sh = np.column_stack([np.ones(len(hi_idx), dtype=np.float64), dx_hi, dy_hi])
	d_hat = Z_sh @ np.linalg.lstsq(Z_sh, d_bar, rcond=None)[0]
	ss_tot = float(np.sum((d_bar - np.mean(d_bar)) ** 2))
	r2_joint = float(np.clip(1.0 - np.sum((d_bar - d_hat) ** 2) / max(ss_tot, 1e-12), 0.0, 1.0))
	corr_dx = float(np.corrcoef(d_bar, dx_hi)[0, 1]) if np.std(dx_hi) > 1e-5 else 0.0
	corr_dy = float(np.corrcoef(d_bar, dy_hi)[0, 1]) if np.std(dy_hi) > 1e-5 else 0.0
	if r2_joint > 0.50:
		return None, None, dict(
			status='collinear_glare_shift',
			r2_denom_dxdy=round(r2_joint, 4),
			corr_denom_dx=round(corr_dx, 3),
			corr_denom_dy=round(corr_dy, 3),
			shift_rms_px=round(shift_rms, 4),
		)

	denom_p90 = float(np.percentile(denom_1d[hi_idx], 90.0))
	dipole_bad = (grad_box * max(shift_rms, 0.08)) > max(0.30 * 6e-4 * denom_p90, 0.6 * sigq)
	sky_donor = on_ccd & (~sat_m) & (w_st > 0.55) & (~ext_obj) & (~dipole_bad)
	min_req_pix = max(250, int(np.ceil(0.15 * ny * nx)))
	if int(np.sum(sky_donor)) < max(400, min_req_pix):
		sky_donor = (
			on_ccd & (~sat_m) & (w_st > 0.30)
			& (~binary_dilation((qm_clean - qm_med) > 4.0 * qm_mad, iterations=1))
			& (~dipole_bad)
		)

	var_hi = np.maximum(B_hi, 0.0) / max(float(texp_s), 1.0) + sigq ** 2
	ok_hi = (~raw_nan_k[hi_idx]) & np.isfinite(D_hi) & np.isfinite(den_hi) & (den_hi > 80.0) & (flux_k[hi_idx] < 7.0e4)

	e_map, prec_map = _fit_3param_tukey_slopes(D_hi, den_hi, var_hi, ok_hi, dx_hi, dy_hi, sky_donor, min_frames=12)
	n_sky_pix = int(np.sum(prec_map > 0))
	frac_sky = float(n_sky_pix) / float(ny * nx)
	if n_sky_pix < min_req_pix or frac_sky < 0.15:
		return None, None, dict(
			status='low_sky_pixel_fraction',
			n_sky_pix=n_sky_pix,
			frac_sky_pix=round(frac_sky, 3),
			r2_denom_dxdy=round(r2_joint, 4),
		)

	e_proj = project_out_stage1_spline_2d(e_map, prec_map)
	e_proj = zero_strap5_column_medians(e_proj, prec_map, col0_1based)

	fin = e_proj[np.isfinite(e_proj) & (prec_map > 0)]
	mad_pct = 100.0 * 1.4826 * float(np.median(np.abs(fin - np.median(fin))))
	med_prec = float(np.median(prec_map[prec_map > 0]))
	n_gt3500 = int(np.sum(d_bar > 3500.0))
	n_le3500 = int(np.sum((d_bar >= 150.0) & (d_bar <= 3500.0)))
	diag = dict(
		status='ok',
		n_keep=int(len(keep)),
		n_hi=int(len(hi_idx)),
		n_hi_150_3500=n_le3500,
		n_hi_gt3500=n_gt3500,
		sky_p90_denom=round(denom_p90, 1),
		n_sky_pix=n_sky_pix,
		frac_sky_pix=round(frac_sky, 3),
		shift_rms_px=round(shift_rms, 4),
		r2_denom_dxdy=round(r2_joint, 4),
		corr_denom_dx=round(corr_dx, 3),
		corr_denom_dy=round(corr_dy, 3),
		mad_pct=round(float(mad_pct), 4),
		shot_err_pct=round(float(100.0 / float(np.sqrt(max(med_prec, 1.0)))), 4),
		med_prec=round(float(med_prec), 1),
	)
	if return_intermediates:
		diag['_intermediates'] = dict(
			D_hi=D_hi, den_hi=den_hi, var_hi=var_hi, ok_hi=ok_hi,
			dx_hi=dx_hi, dy_hi=dy_hi, d_bar=d_bar, sky_donor=sky_donor,
		)
	return e_proj, prec_map, diag


def build_splithalf_eb_flat_gated(donor_records, col0_1based):
	"""Pointing-clustered split-half `< 4 px` Empirical-Bayes master flat with `D2` pixel gates:
	  - `n_donors_pix >= min(3, n_donors)`
	  - `|pf| <= 0.5%`: keep
	  - `0.5% < |pf| <= 1.5%`: keep iff both split halves cover and agree within `3 sigma`
	  - `|pf| > 1.5%`: zero and flag in `bad_prnu_pix_2d`."""
	n_d = len(donor_records)
	ny, nx = donor_records[0]['e_map'].shape
	n_donors_pix = np.sum(
		np.stack([np.isfinite(r['e_map']) & (r['prec_map'] > 0) for r in donor_records], axis=0),
		axis=0,
	).astype(np.int16)

	if n_d == 1:
		rec = donor_records[0]
		p = rec['prec_map']
		e = np.nan_to_num(rec['e_map'], nan=0.0)
		sig_s2 = (5.5e-4) ** 2
		w_eb = np.where(p > 0, sig_s2 / (sig_s2 + 1.5 / np.maximum(p, 1.0)), 0.0)
		lt4, _ = split_lt4_and_ge4(w_eb * e)
		lt4 = project_out_stage1_spline_2d(lt4, np.where(p > 0, p, 1.0))
		lt4 = zero_strap5_column_medians(np.nan_to_num(lt4, nan=0.0), np.where(p > 0, p, 1.0), col0_1based)
		lt4 = np.nan_to_num(lt4, nan=0.0)
		bad_pix = np.abs(lt4) > 0.015
		lt4 = np.where((n_donors_pix >= 1) & (np.abs(lt4) <= 0.005), lt4, 0.0)
		return dict(
			e_eb_lt4=lt4,
			prec_full=p,
			n_donors_pix=n_donors_pix,
			bad_prnu_pix_2d=bad_pix,
			eb_diag=dict(
				n_donors=1,
				mode='single_donor_analytic_prior',
				n_bad_gt1p5pct=int(np.sum(bad_pix)),
			),
		)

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
		half_A = list(range(0, n_d, 2))
		half_B = list(range(1, n_d, 2))

	e_full, p_full = _stack_sector_maps([r['e_map'] for r in donor_records], [r['prec_map'] for r in donor_records])
	e_A, p_A = _stack_sector_maps([donor_records[i]['e_map'] for i in half_A], [donor_records[i]['prec_map'] for i in half_A])
	e_B, p_B = _stack_sector_maps([donor_records[i]['e_map'] for i in half_B], [donor_records[i]['prec_map'] for i in half_B])

	e_full = zero_strap5_column_medians(project_out_stage1_spline_2d(e_full, p_full), p_full, col0_1based)
	e_A = zero_strap5_column_medians(project_out_stage1_spline_2d(e_A, p_A), p_A, col0_1based)
	e_B = zero_strap5_column_medians(project_out_stage1_spline_2d(e_B, p_B), p_B, col0_1based)

	# Pre-zero gross >1.5% spikes before B3 Starlet filtering so hot pixels never ring into 9x9 neighbors
	bad_pre = (p_full > 0) & np.isfinite(e_full) & (np.abs(e_full) > 0.015)
	if np.any(bad_pre):
		e_full = np.where(bad_pre, 0.0, e_full)
		p_full = np.where(bad_pre, 0.0, p_full)
		e_A = np.where(bad_pre, 0.0, e_A)
		p_A = np.where(bad_pre, 0.0, p_A)
		e_B = np.where(bad_pre, 0.0, e_B)
		p_B = np.where(bad_pre, 0.0, p_B)

	ov = np.isfinite(e_A) & np.isfinite(e_B) & (p_A > 0) & (p_B > 0)
	b3_w_lt4, _ = compute_b3_split_white_weights()

	f_lt4, _ = split_lt4_and_ge4(np.where(p_full > 0, e_full, 0.0))
	a_lt4, _ = split_lt4_and_ge4(np.where(p_A > 0, e_A, 0.0))
	b_lt4, _ = split_lt4_and_ge4(np.where(p_B > 0, e_B, 0.0))

	if int(np.sum(ov)) >= 200:
		av = a_lt4[ov] - float(np.mean(a_lt4[ov]))
		bv = b_lt4[ov] - float(np.mean(b_lt4[ov]))
		p_pair = 1.0 / (1.0 / np.maximum(p_A[ov], 1e-6) + 1.0 / np.maximum(p_B[ov], 1e-6))
		w_n = p_pair / max(float(np.sum(p_pair)), 1e-12)
		cov_ab = float(np.sum(w_n * av * bv))
		den_ab = float(np.sqrt(max(np.sum(w_n * av * av) * np.sum(w_n * bv * bv), 1e-24)))
		r_ab = cov_ab / den_ab if den_ab > 0 else 0.0
		var_shot_pair = b3_w_lt4 * (1.0 / np.maximum(p_A[ov], 1e-6) + 1.0 / np.maximum(p_B[ov], 1e-6))
		ratios = ((a_lt4[ov] - b_lt4[ov]) ** 2) / np.maximum(var_shot_pair, 1e-18)
		kappa = max(float(np.median(ratios)) / 0.454936, 1.0)
		sig_s2 = max(cov_ab, 0.0)
	else:
		r_ab, kappa, sig_s2 = 0.0, 1.5, 0.0

	if sig_s2 > 0.0 and r_ab > 0.08:
		var_err_full = kappa * b3_w_lt4 / np.maximum(p_full, 1e-6)
		w_eb = np.where(p_full > 0, sig_s2 / (sig_s2 + var_err_full), 0.0)
	else:
		w_eb = np.zeros_like(p_full)

	e_l4 = w_eb * f_lt4
	w_p_ok = np.where(p_full > 0, p_full, 1.0)
	e_l4 = project_out_stage1_spline_2d(e_l4, np.ones_like(e_l4))
	e_l4 = zero_strap5_column_medians(np.nan_to_num(e_l4, nan=0.0), w_p_ok, col0_1based)
	e_l4 = np.nan_to_num(e_l4, nan=0.0)

	# D2 3-tier pixel gate (`n_donors_pix >= min(3, n_d)`, `0.5% / 1.5%` split-half `3 sigma`)
	min_don = min(3, n_d)
	abs_e = np.abs(e_l4)
	bad_gt1p5 = bad_pre | (abs_e > 0.015)
	mid_band = (abs_e > 0.005) & (abs_e <= 0.015) & (n_donors_pix >= min_don)
	sig_pair_full = np.sqrt(
		kappa * b3_w_lt4 * (1.0 / np.maximum(p_A, 1e-6) + 1.0 / np.maximum(p_B, 1e-6))
	)
	split_3sig_ok = ov & (np.abs(a_lt4 - b_lt4) <= 3.0 * sig_pair_full)
	keep_pix = (n_donors_pix >= min_don) & (~bad_gt1p5) & ((abs_e <= 0.005) | (mid_band & split_3sig_ok))
	n_mid_kept = int(np.sum(mid_band & split_3sig_ok))
	n_mid_zeroed = int(np.sum(mid_band & (~split_3sig_ok)))
	n_low_don_zeroed = int(np.sum((p_full > 0) & (n_donors_pix < min_don)))
	e_l4_gated = np.where(keep_pix, e_l4, 0.0)
	e_l4_gated = zero_strap5_column_medians(e_l4_gated, w_p_ok, col0_1based)
	e_l4_gated = np.where(keep_pix, np.nan_to_num(e_l4_gated, nan=0.0), 0.0)

	# Leave-one-donor-out `< 4 px` variance drop (`M1b`)
	lodo_lt4_drop = None
	held_sec = None
	if n_d >= 3:
		best_i = int(np.argmax([float(np.median(r['prec_map'][r['prec_map'] > 0])) for r in donor_records]))
		held_sec = donor_records[best_i]['sector']
		others = [r for k, r in enumerate(donor_records) if k != best_i]
		e_oth, p_oth = _stack_sector_maps([r['e_map'] for r in others], [r['prec_map'] for r in others])
		e_oth = zero_strap5_column_medians(project_out_stage1_spline_2d(e_oth, p_oth), p_oth, col0_1based)
		lt_o, _ = split_lt4_and_ge4(np.where(p_oth > 0, e_oth, 0.0))
		med_w_eb = float(np.median(w_eb[p_full > 0])) if np.any(p_full > 0) else 0.0
		pred_o = med_w_eb * lt_o
		e_hold_lt4, _ = split_lt4_and_ge4(np.where(donor_records[best_i]['prec_map'] > 0, donor_records[best_i]['e_map'], 0.0))
		p_hold = donor_records[best_i]['prec_map']
		m_h = np.isfinite(e_hold_lt4) & (p_hold > 0) & (p_oth > 0)
		if int(np.sum(m_h)) >= 200:
			v0 = float(np.sum(p_hold[m_h] * (e_hold_lt4[m_h] ** 2)))
			v1 = float(np.sum(p_hold[m_h] * ((e_hold_lt4[m_h] - pred_o[m_h]) ** 2)))
			lodo_lt4_drop = round(100.0 * (1.0 - v1 / max(v0, 1e-18)), 2)

	return dict(
		e_eb_lt4=e_l4_gated,
		prec_full=p_full,
		n_donors_pix=n_donors_pix,
		bad_prnu_pix_2d=bad_gt1p5,
		eb_diag=dict(
			n_donors=n_d,
			n_pointing_clusters=len(clusters),
			half_A_sectors=[donor_records[i]['sector'] for i in half_A],
			half_B_sectors=[donor_records[i]['sector'] for i in half_B],
			n_overlap_pix=int(np.sum(ov)),
			frac_ge3_donors=round(float(np.mean(n_donors_pix >= min_don)), 4),
			median_donors_per_pix=int(np.median(n_donors_pix)),
			n_low_donor_pix_zeroed=n_low_don_zeroed,
			n_mid_0p5_to_1p5_kept=n_mid_kept,
			n_mid_0p5_to_1p5_zeroed=n_mid_zeroed,
			n_bad_gt1p5pct=int(np.sum(bad_gt1p5)),
			lodo_heldout_donor_sector=held_sec,
			lodo_lt4_weighted_var_drop_pct=lodo_lt4_drop,
			lt4px_band=dict(
				r_splithalf=round(float(r_ab), 4),
				sig_true_pct=round(float(100.0 * float(np.sqrt(sig_s2))), 4),
				kappa_err_inflation=round(float(kappa), 3),
				median_eb_weight=round(float(np.median(w_eb[p_full > 0])) if np.any(p_full > 0) else 0.0, 4),
			),
		),
	)


def run_g3_donor_sky_bin_contrast(donor_info, other_donor_records, col0_1based):
	"""`G3` donor-only low-sky (`[150, 3500] e-/s`) vs high-sky (`> 3500 e-/s`) contrast check."""
	inter = donor_info.get('_intermediates')
	if inter is None or len(other_donor_records) < 2:
		return dict(status='skipped_no_high_sky_donor')
	d_bar = inter['d_bar']
	idx_lo = np.flatnonzero((d_bar >= 150.0) & (d_bar <= 3500.0))
	idx_hi = np.flatnonzero(d_bar > 3500.0)
	if len(idx_lo) < 14 or len(idx_hi) < 14:
		return dict(status='insufficient_frames_in_both_bins', n_lo=int(len(idx_lo)), n_hi=int(len(idx_hi)))

	ref_pack = build_splithalf_eb_flat_gated(other_donor_records, col0_1based=col0_1based)
	e_ref = ref_pack['e_eb_lt4']

	out_bins = {}
	for bname, sub_i in (('low_150_3500', idx_lo), ('high_gt3500', idx_hi)):
		e_b, p_b = _fit_3param_tukey_slopes(
			inter['D_hi'][sub_i], inter['den_hi'][sub_i], inter['var_hi'][sub_i],
			inter['ok_hi'][sub_i], inter['dx_hi'][sub_i], inter['dy_hi'][sub_i],
			inter['sky_donor'], min_frames=10,
		)
		e_b = zero_strap5_column_medians(project_out_stage1_spline_2d(e_b, p_b), p_b, col0_1based)
		eb_lt4, _ = split_lt4_and_ge4(np.where(p_b > 0, e_b, 0.0))
		eb_lt4 = zero_strap5_column_medians(eb_lt4, np.where(p_b > 0, p_b, 1.0), col0_1based)
		m = np.isfinite(eb_lt4) & (p_b > 0) & (e_ref != 0.0) & (np.abs(eb_lt4) < 0.015)
		if int(np.sum(m)) < 150:
			return dict(status='insufficient_overlap_pixels', bin=bname, n_pix=int(np.sum(m)))
		wp = p_b[m]
		a0, b0 = e_ref[m], eb_lt4[m]
		g_w = float(np.sum(wp * a0 * b0) / max(np.sum(wp * a0 * a0), 1e-18))
		se_g = 1.0 / float(np.sqrt(max(np.sum(wp * a0 * a0), 1e-18)))
		r_c = float(np.corrcoef(a0, b0)[0, 1])
		out_bins[bname] = dict(
			n_frames=int(len(sub_i)),
			median_sky_denom=round(float(np.median(d_bar[sub_i])), 1),
			n_pix=int(np.sum(m)),
			r_00=round(r_c, 4),
			g_vs_lodo_flat=round(g_w, 4),
			se_g=round(se_g, 4),
		)

	g_lo = out_bins['low_150_3500']['g_vs_lodo_flat']
	g_hi = out_bins['high_gt3500']['g_vs_lodo_flat']
	return dict(
		status='ok',
		donor_sector=donor_info['sector'],
		low_150_3500=out_bins['low_150_3500'],
		high_gt3500=out_bins['high_gt3500'],
		high_over_low_ratio=round(g_hi / max(g_lo, 1e-6), 4),
	)


# ---------------------------------------------------------------------------
# `G1`: `TESSELLATE direct cutter` `Cut*of64` Tile Stitching for Sectors >= 90
# ---------------------------------------------------------------------------

_FITS_BINTABLE_CODES = {
	'D': '>f8', 'E': '>f4', 'J': '>i4', 'I': '>i2', 'K': '>i8',
	'B': 'u1', 'L': 'S1',
}


def _open_cut64_headers_and_layout(fp):
	"""Read `HDU 1` & `HDU 2` headers (`< 12 KB` I/O) and return `(h1, h2, data_off, row_dt, n_rows)`
	without opening `np.memmap` (avoiding single-threaded 4 KB Lustre `mmap` page-fault stalls)."""
	with fits.open(fp, mode='denywrite', memmap=False, lazy_load_hdus=True) as hdul:
		h1 = hdul[1].header.copy()
		data_off = int(hdul[1]._data_offset)
		h2 = hdul[2].header.copy()

	n_bytes_row = int(h1['NAXIS1'])
	n_rows = int(h1['NAXIS2'])
	n_fields = int(h1['TFIELDS'])
	fields = []
	for i in range(1, n_fields + 1):
		name = str(h1[f'TTYPE{i}']).strip()
		tform = str(h1[f'TFORM{i}']).strip()
		m = re.match(r'^(\d*)([A-Z])', tform)
		if not m:
			raise RuntimeError(f'G1: Unsupported TFORM{i}={tform!r} in {fp}')
		rep = int(m.group(1)) if m.group(1) else 1
		code = m.group(2)
		if code == 'A':
			fields.append((name, f'S{max(rep, 1)}'))
		else:
			if code not in _FITS_BINTABLE_CODES:
				raise RuntimeError(f'G1: Unsupported TFORM code {code!r} in {fp}')
			bdt = _FITS_BINTABLE_CODES[code]
			tdim = h1.get(f'TDIM{i}', None)
			if tdim is not None:
				dims_c = tuple(int(v) for v in reversed(re.findall(r'\d+', str(tdim))))
				fields.append((name, bdt, dims_c))
			elif rep > 1:
				fields.append((name, bdt, (rep,)))
			else:
				fields.append((name, bdt))

	row_dt = np.dtype(fields)
	if row_dt.itemsize != n_bytes_row:
		raise RuntimeError(f'G1: BINTABLE itemsize {row_dt.itemsize} != NAXIS1 {n_bytes_row} in {fp}')
	return h1, h2, data_off, row_dt, n_rows


def _coalesce_row_spans(idx_sorted, max_gap=4, max_span=32):
	"""Group sorted 1D row indices into `(pos0, pos1, r_start, r_end)` spans for sequential `os.pread`."""
	n = len(idx_sorted)
	if n == 0:
		return []
	spans = []
	pos0 = 0
	r_start = int(idx_sorted[0])
	r_prev = r_start
	for pos in range(1, n):
		r_cur = int(idx_sorted[pos])
		if (r_cur - r_prev) <= max_gap and (r_cur + 1 - r_start) <= max_span:
			r_prev = r_cur
		else:
			spans.append((pos0, pos, r_start, r_prev + 1))
			pos0 = pos
			r_start = r_cur
			r_prev = r_cur
	spans.append((pos0, n, r_start, r_prev + 1))
	return spans


def _pread_cut64_probe(fp, data_off, row_dt, idx_sorted, py0, py1, px0, px1, max_workers=16):
	"""Multi-threaded `os.pread` of `(TIME, QUALITY, FLUX[:, py0:py1, px0:px1])` across `idx_sorted`."""
	k = len(idx_sorted)
	btjd = np.empty(k, dtype=np.float64)
	qual = np.empty(k, dtype=np.int64)
	sub = np.empty((k, py1 - py0, px1 - px0), dtype=np.float32)
	if k == 0:
		return btjd, qual, sub
	row_size = int(row_dt.itemsize)
	spans = _coalesce_row_spans(idx_sorted, max_gap=4, max_span=32)
	fd_os = os.open(fp, os.O_RDONLY)
	try:
		def _read_span(sp):
			pos0, pos1, rs, re_ = sp
			cnt = re_ - rs
			nbytes = cnt * row_size
			buf = os.pread(fd_os, nbytes, data_off + rs * row_size)
			if len(buf) != nbytes:
				raise RuntimeError(f'G1: Short pread ({len(buf)}/{nbytes}) on {fp}')
			arr = np.frombuffer(buf, dtype=row_dt, count=cnt)
			rel = idx_sorted[pos0:pos1] - rs
			btjd[pos0:pos1] = arr['TIME'][rel]
			qual[pos0:pos1] = arr['QUALITY'][rel]
			sub[pos0:pos1] = arr['FLUX'][rel, py0:py1, px0:px1]

		with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(spans)))) as ex:
			list(ex.map(_read_span, spans))
	finally:
		os.close(fd_os)
	return btjd, qual, sub


def _pread_cut64_subcube(fp, data_off, row_dt, idx_sorted, ty0, ty1, tx0, tx1, want_scalars=False, max_workers=16):
	"""Multi-threaded `os.pread` extracting `(FLUX, FLUX_ERR)` subimages (and optional scalars) at `idx_sorted`."""
	k = len(idx_sorted)
	fl_out = np.empty((k, ty1 - ty0, tx1 - tx0), dtype=np.float32)
	er_out = np.empty((k, ty1 - ty0, tx1 - tx0), dtype=np.float32)
	has_cad = 'CADENCENO' in row_dt.names
	btjd = np.empty(k, dtype=np.float64) if want_scalars else None
	qual = np.empty(k, dtype=np.int64) if want_scalars else None
	cad = np.empty(k, dtype=np.int64) if (want_scalars and has_cad) else None
	if k == 0:
		return fl_out, er_out, btjd, qual, cad
	row_size = int(row_dt.itemsize)
	spans = _coalesce_row_spans(idx_sorted, max_gap=4, max_span=32)
	fd_os = os.open(fp, os.O_RDONLY)
	try:
		def _read_span(sp):
			pos0, pos1, rs, re_ = sp
			cnt = re_ - rs
			nbytes = cnt * row_size
			buf = os.pread(fd_os, nbytes, data_off + rs * row_size)
			if len(buf) != nbytes:
				raise RuntimeError(f'G1: Short pread ({len(buf)}/{nbytes}) on {fp}')
			arr = np.frombuffer(buf, dtype=row_dt, count=cnt)
			rel = idx_sorted[pos0:pos1] - rs
			fl_out[pos0:pos1] = arr['FLUX'][rel, ty0:ty1, tx0:tx1]
			er_out[pos0:pos1] = arr['FLUX_ERR'][rel, ty0:ty1, tx0:tx1]
			if want_scalars:
				btjd[pos0:pos1] = arr['TIME'][rel]
				qual[pos0:pos1] = arr['QUALITY'][rel]
				if has_cad:
					cad[pos0:pos1] = arr['CADENCENO'][rel]

		with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(spans)))) as ex:
			list(ex.map(_read_span, spans))
	finally:
		os.close(fd_os)
	return fl_out, er_out, btjd, qual, cad


def _pread_cut64_cadenceno(fp, data_off, row_dt, idx_sorted=None, n_rows=0, max_workers=16):
	"""Fast `os.pread` of `CADENCENO` at `idx_sorted` (or all rows when `idx_sorted is None`)."""
	off_cad = int(row_dt.fields['CADENCENO'][1])
	dt_cad = row_dt.fields['CADENCENO'][0]
	item_c = int(dt_cad.itemsize)
	row_size = int(row_dt.itemsize)
	if idx_sorted is None:
		idx_sorted = np.arange(int(n_rows), dtype=np.int64)
	out = np.empty(len(idx_sorted), dtype=np.int64)
	spans = _coalesce_row_spans(idx_sorted, max_gap=8, max_span=64)
	fd_os = os.open(fp, os.O_RDONLY)
	try:
		def _read_c(sp):
			pos0, pos1, rs, re_ = sp
			if (re_ - rs) == 1:
				buf = os.pread(fd_os, item_c, data_off + rs * row_size + off_cad)
				out[pos0] = int(np.frombuffer(buf, dtype=dt_cad, count=1)[0])
			else:
				cnt = re_ - rs
				buf = os.pread(fd_os, cnt * row_size, data_off + rs * row_size)
				arr = np.frombuffer(buf, dtype=row_dt, count=cnt)
				out[pos0:pos1] = arr['CADENCENO'][idx_sorted[pos0:pos1] - rs]

		with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(spans)))) as ex:
			list(ex.map(_read_c, spans))
	finally:
		os.close(fd_os)
	return out


def _tile_bounds_from_h2(fp, crp1_full, crp2_full):
	h1, h2, data_off, row_dt, n_rows = _open_cut64_headers_and_layout(fp)
	nc_t = int(h2['NAXIS1'])
	nr_t = int(h2['NAXIS2'])
	crp1_c = float(h2['CRPIX1'])
	crp2_c = float(h2['CRPIX2'])
	wdx = float(h2.get('WCS_DX', 0.0) or 0.0)
	wdy = float(h2.get('WCS_DY', 0.0) or 0.0)
	off_x = crp1_full + wdx - crp1_c
	off_y = crp2_full + wdy - crp2_c
	if abs(off_x - round(off_x)) > 2e-3 or abs(off_y - round(off_y)) > 2e-3:
		raise RuntimeError(f'G1: Non-integer Cut64 CRPIX offset ({off_x}, {off_y}) in {fp}')
	c0_t = int(round(off_x)) + 1
	r0_t = int(round(off_y)) + 1
	return (fp, c0_t, r0_t, nc_t, nr_t, h1, data_off, row_dt, n_rows)


def load_cut64_subcube(sec_dir, col0_1based, row0_1based, ny, nx, pad=4, n_q=60, max_hi=220):
	"""Stitch exact 1-based FFI subcube `[row0-pad..row0+ny+pad-1, col0-pad..col0+nx+pad-1]`
	from `Cut*of64/sector*_cut*_of64.fits` via coalesced multi-threaded `os.pread` (`G1`)."""
	wcs_p = os.path.join(sec_dir, 'wcs', 'ref', 'corrected.fits')
	all_cuts = sorted(glob.glob(os.path.join(sec_dir, 'Cut*of64', '*_of64.fits')))
	if (not os.path.isfile(wcs_p)) or len(all_cuts) == 0:
		return None, dict(status='no_cut64_files', n_cuts=len(all_cuts))

	hdr_full = fits.getheader(wcs_p, 1)
	crp1_full = float(hdr_full['CRPIX1'])
	crp2_full = float(hdr_full['CRPIX2'])

	req_c0 = max(1, int(col0_1based) - int(pad))
	req_r0 = max(1, int(row0_1based) - int(pad))
	req_c1 = min(2136, int(col0_1based) + int(nx) + int(pad) - 1)
	req_r1 = min(2078, int(row0_1based) + int(ny) + int(pad) - 1)
	out_ny = req_r1 - req_r0 + 1
	out_nx = req_c1 - req_c0 + 1

	# Fast 8x8 tile index lookup (`col_start = 45 + 251*ix`, `row_start = 1 + 251*iy`, `k = iy*8 + ix + 1`),
	# falling back to scanning remaining files only if the 8x8 prediction misses any pixel.
	by_num = {}
	for fp in all_cuts:
		m = re.search(r'Cut(\d+)of64', fp)
		if m:
			by_num[int(m.group(1))] = fp

	cand_fps = []
	ix_lo = max(0, (req_c0 - 45 - 20) // 251)
	ix_hi = min(7, max(0, (req_c1 - 45) // 251))
	iy_lo = max(0, (req_r0 - 1 - 20) // 251)
	iy_hi = min(7, max(0, (req_r1 - 1) // 251))
	for iy in range(iy_lo, iy_hi + 1):
		for ix in range(ix_lo, ix_hi + 1):
			k_id = iy * 8 + ix + 1
			if k_id in by_num:
				cand_fps.append(by_num[k_id])
	if not cand_fps:
		cand_fps = list(all_cuts)

	checked = set()
	overlapping = []
	cov_test = np.zeros((out_ny, out_nx), dtype=bool)

	def _check_list(fps):
		for fp in fps:
			if fp in checked:
				continue
			checked.add(fp)
			rec = _tile_bounds_from_h2(fp, crp1_full, crp2_full)
			_, c0_t, r0_t, nc_t, nr_t, _, _, _, _ = rec
			c1_t = c0_t + nc_t - 1
			r1_t = r0_t + nr_t - 1
			if c1_t >= req_c0 and c0_t <= req_c1 and r1_t >= req_r0 and r0_t <= req_r1:
				overlapping.append(rec)
				ic0, ic1 = max(req_c0, c0_t), min(req_c1, c1_t)
				ir0, ir1 = max(req_r0, r0_t), min(req_r1, r1_t)
				cov_test[(ir0 - req_r0):(ir1 - req_r0 + 1), (ic0 - req_c0):(ic1 - req_c0 + 1)] = True

	_check_list(cand_fps)
	sy0_chk = int(row0_1based) - req_r0
	sx0_chk = int(col0_1based) - req_c0
	if float(np.mean(cov_test[sy0_chk:sy0_chk + ny, sx0_chk:sx0_chk + nx])) < 0.98 and len(checked) < len(all_cuts):
		_check_list(all_cuts)

	if not overlapping:
		return None, dict(status='no_overlapping_cut64_tiles')

	cc_mid = int(col0_1based) + nx // 2
	rr_mid = int(row0_1based) + ny // 2
	center_tile = overlapping[0]
	for rec in overlapping:
		_, c0_t, r0_t, nc_t, nr_t, _, _, _, _ = rec
		if c0_t <= cc_mid <= (c0_t + nc_t - 1) and r0_t <= rr_mid <= (r0_t + nr_t - 1):
			center_tile = rec
			break

	fp0, c0_0, r0_0, nc_0, nr_0, h1, doff0, rdt0, n_rows0 = center_tile
	px0 = int(np.clip(cc_mid - c0_0 - 3, 0, max(0, nc_0 - 6)))
	py0 = int(np.clip(rr_mid - r0_0 - 3, 0, max(0, nr_0 - 6)))

	exp_d = h1.get('EXPOSURE', None)
	if exp_d is not None and float(exp_d) > 0:
		texp_s = float(exp_d) * 86400.0
	elif 'INT_TIME' in h1 and 'NUM_FRM' in h1:
		texp_s = float(h1['INT_TIME']) * float(h1['NUM_FRM']) * 0.80
	else:
		texp_s = float(h1.get('TIMEDEL', 0.0023148)) * 86400.0 * 0.80

	# Coarse-to-fine parallel `os.pread` row probe (`~600` strided rows across 16 Lustre I/O threads)
	stride_p = max(1, n_rows0 // 600)
	idx_c = np.arange(0, n_rows0, stride_p, dtype=np.int64)
	btjd_c, qual_c, sub_c = _pread_cut64_probe(fp0, doff0, rdt0, idx_c, py0, py0 + 6, px0, px0 + 6)

	ok_c = np.isfinite(btjd_c) & ((qual_c & 0b001011011111) == 0) & (np.sum(np.isfinite(sub_c) & (sub_c > 0), axis=(1, 2)) >= 16)
	if int(np.sum(ok_c)) < 30:
		return None, dict(status='too_few_valid_frames', n_valid=int(np.sum(ok_c)))
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		s_c = np.nanmedian(np.where(sub_c[ok_c] > 0, sub_c[ok_c], np.nan), axis=(1, 2))
	idx_c_ok = idx_c[ok_c]
	good_c = np.flatnonzero(np.isfinite(s_c) & (s_c > 20.0) & (s_c < 7.2e4))
	if len(good_c) < 30:
		return None, dict(status='no_good_sky_frames')
	sg_c = s_c[good_c]
	p20 = float(np.percentile(sg_c, 20.0))
	p98 = float(np.percentile(sg_c, 98.0))
	pmax = float(np.max(sg_c))
	swing = p98 - p20
	n_elev_c = int(np.sum((sg_c - p20) > 160.0))
	min_elev_c = 3 if stride_p > 1 else 16
	if swing < 140.0 or n_elev_c < min_elev_c:
		return None, dict(
			status='low_earthshine_swing',
			n_coarse_frames=int(len(good_c)),
			sky_p20=round(p20, 1),
			sky_p98=round(p98, 1),
			sky_max=round(pmax, 1),
			sky_swing=round(swing, 1),
			n_coarse_elev=n_elev_c,
		)

	# Fine probe around elevated coarse windows + quiet sample (coalesced into contiguous multi-MB spans)
	if stride_p > 1:
		fine_rows = set()
		for r_i, sv_i in zip(idx_c_ok[good_c], sg_c):
			if (sv_i - p20) > 140.0:
				for k_r in range(max(0, int(r_i) - stride_p), min(n_rows0, int(r_i) + stride_p + 1), 2):
					fine_rows.add(k_r)
		q_order_c = np.argsort(np.abs(sg_c - p20))[:min(90, len(sg_c))]
		for r_i in idx_c_ok[good_c[q_order_c]]:
			fine_rows.add(int(r_i))
		idx_f = np.array(sorted(fine_rows), dtype=np.int64)
		btjd_f, qual_f, sub_f = _pread_cut64_probe(fp0, doff0, rdt0, idx_f, py0, py0 + 6, px0, px0 + 6)
		ok_f = np.isfinite(btjd_f) & ((qual_f & 0b001011011111) == 0) & (np.sum(np.isfinite(sub_f) & (sub_f > 0), axis=(1, 2)) >= 16)
		idx_v = idx_f[ok_f]
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			s1d = np.nanmedian(np.where(sub_f[ok_f] > 0, sub_f[ok_f], np.nan), axis=(1, 2))
		good = np.flatnonzero(np.isfinite(s1d) & (s1d > 20.0) & (s1d < 7.2e4))
		s_good = s1d[good]
	else:
		idx_v = idx_c_ok
		good = good_c
		s_good = sg_c

	if len(good) < 30 or int(np.sum((s_good - p20) > 140.0)) < 16:
		return None, dict(status='too_few_elevated_fine_frames', n_good=int(len(good)))

	ord_g = good[np.argsort(s_good)]
	nq_use = min(n_q, max(20, len(ord_g) // 4))
	nh_use = min(max_hi, len(ord_g) - nq_use)
	keep = np.sort(np.unique(np.r_[idx_v[ord_g[:nq_use]], idx_v[ord_g[-nh_use:]]]))

	has_cad0 = 'CADENCENO' in rdt0.names
	_, _, btjd_keep, qual_keep, cad_keep_opt = _pread_cut64_subcube(
		fp0, doff0, rdt0, keep, 0, 1, 0, 1, want_scalars=True
	)
	cad_keep = cad_keep_opt if (has_cad0 and cad_keep_opt is not None) else keep

	flux_p = np.full((len(keep), out_ny, out_nx), np.nan, dtype=np.float32)
	err_p = np.ones((len(keep), out_ny, out_nx), dtype=np.float32)
	filled = np.zeros((out_ny, out_nx), dtype=bool)
	max_overlap_diff = 0.0

	for fp, c0_t, r0_t, nc_t, nr_t, _, doff_t, rdt_t, n_rows_t in overlapping:
		ic0 = max(req_c0, c0_t)
		ic1 = min(req_c1, c0_t + nc_t - 1)
		ir0 = max(req_r0, r0_t)
		ir1 = min(req_r1, r0_t + nr_t - 1)
		tx0, tx1 = ic0 - c0_t, ic1 - c0_t + 1
		ty0, ty1 = ir0 - r0_t, ir1 - r0_t + 1
		ox0, ox1 = ic0 - req_c0, ic1 - req_c0 + 1
		oy0, oy1 = ir0 - req_r0, ir1 - req_r0 + 1

		if has_cad0 and 'CADENCENO' in rdt_t.names:
			if n_rows_t == n_rows0 and (fp == fp0 or np.array_equal(_pread_cut64_cadenceno(fp, doff_t, rdt_t, keep), cad_keep)):
				idx_t = keep
			else:
				cad_t = _pread_cut64_cadenceno(fp, doff_t, rdt_t, None, n_rows=n_rows_t)
				lut = {int(c): i for i, c in enumerate(cad_t)}
				if not all(int(c) in lut for c in cad_keep):
					raise RuntimeError(f'G1: Cadence mismatch stitching {fp}')
				idx_t = np.array([lut[int(c)] for c in cad_keep], dtype=np.int64)
		else:
			idx_t = keep

		if np.all(np.diff(idx_t) >= 0):
			fl_sub, er_sub, _, _, _ = _pread_cut64_subcube(fp, doff_t, rdt_t, idx_t, ty0, ty1, tx0, tx1)
		else:
			ord_i = np.argsort(idx_t)
			fl_s, er_s, _, _, _ = _pread_cut64_subcube(fp, doff_t, rdt_t, idx_t[ord_i], ty0, ty1, tx0, tx1)
			inv_i = np.argsort(ord_i)
			fl_sub, er_sub = fl_s[inv_i], er_s[inv_i]

		ov_strip = filled[oy0:oy1, ox0:ox1]
		if np.any(ov_strip):
			prev_v = flux_p[:, oy0:oy1, ox0:ox1][:, ov_strip]
			new_v = fl_sub[:, ov_strip]
			both_fin = np.isfinite(prev_v) & np.isfinite(new_v)
			if np.any(both_fin):
				d_ov = float(np.max(np.abs(prev_v[both_fin] - new_v[both_fin])))
				max_overlap_diff = max(max_overlap_diff, d_ov)
				if d_ov > 1e-3:
					raise RuntimeError(f'G1: Non-zero overlap discrepancy {d_ov} stitching {fp}')
		flux_p[:, oy0:oy1, ox0:ox1] = fl_sub
		err_p[:, oy0:oy1, ox0:ox1] = er_sub
		filled[oy0:oy1, ox0:ox1] = True

	sy0 = int(row0_1based) - req_r0
	sx0 = int(col0_1based) - req_c0
	cov_frac = float(np.mean(filled[sy0:sy0 + ny, sx0:sx0 + nx]))
	if cov_frac < 0.98:
		return None, dict(status='incomplete_tile_coverage', coverage_frac=round(cov_frac, 4))

	return dict(
		flux_pad=flux_p, err_pad=err_p, btjd=btjd_keep, qual=qual_keep,
		c0_pad=req_c0, r0_pad=req_r0, sy0=sy0, sx0=sx0, ny=ny, nx=nx, texp_s=texp_s,
	), dict(
		status='ok',
		n_tiles_stitched=len(overlapping),
		max_tile_overlap_diff=round(max_overlap_diff, 6),
		n_sliced=int(len(keep)),
		sky_p20=round(p20, 1),
		sky_p98=round(p98, 1),
		sky_max=round(pmax, 1),
		sky_swing=round(swing, 1),
	)


# ---------------------------------------------------------------------------
# End-to-End Upgraded `tessreduce` (`A_exact`) & Reference-Clean 3-Spot `Q5` (`C9`)
# ---------------------------------------------------------------------------

def _run_production_arm(fd, prnu_flat=None, n_jobs=8):
	dc, rc, B, diag = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		stage2_streamline=True, stage2_orbit_template=True, stage2_rolling_2d=True,
		refine_shift_outliers=True, prnu_flat=prnu_flat, prnu_gain='auto',
		use_gpu=_has_gpu(),
	)
	return np.asarray(dc, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), diag


def eval_refclean_3spot_q5(fd, dc_off_0, e_lt4, dc_on_0=None, n_jobs=8):
	"""3-spot reference-clean (`q_idx`-disjoint) `Q5_PRF` (`static_refclean_200`, `flare_3f_200`, `mover_0p10_200`, `C9`)."""
	T, ny, nx = fd['flux_raw'].shape
	q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300)
	q_set = set(int(i) for i in q_idx)
	sky_rough = np.nanmedian(np.where(fd['raw_nan_mask'], np.nan, fd['flux_raw']), axis=(1, 2))
	pk = int(np.nanargmax(np.where(np.isfinite(sky_rough), sky_rough, -1e18)))
	if dc_on_0 is None:
		dc_on_0, _, _, _ = _run_production_arm(fd, prnu_flat=e_lt4, n_jobs=n_jobs)

	yy, xx = np.mgrid[:ny, :nx]
	sig_psf = 1.9 / 2.3548
	spots = [(32.0, 32.0), (45.0, 45.0), (58.0, 58.0)]
	amp = 200.0
	out = {}

	for scen in ('static_refclean_200', 'flare_3f_200', 'mover_0p10_200'):
		f_inj = fd['flux_raw'].astype(np.float64).copy()
		if scen == 'static_refclean_200':
			t0_s = max(0, pk - 25)
			t1_s = min(T, max(pk + 25, int(0.65 * T)))
			cand_f = [fi for fi in range(t0_s, t1_s) if fi not in q_set]
			if len(cand_f) < 10:
				cand_f = [fi for fi in range(T) if fi not in q_set]
		elif scen == 'flare_3f_200':
			cand_f = [fi for fi in range(max(0, pk - 1), min(T, pk + 2)) if fi not in q_set]
		else:
			cand_f = [fi for fi in range(max(0, pk - 4), min(T, pk + 4)) if fi not in q_set]

		p_aligned = {}
		eval_frames = []
		for fi in cand_f:
			if fd['raw_nan_mask'][fi].all() or (not np.all(np.isfinite(fd['shift'][fi]))):
				continue
			dt_f = fi - pk
			p_aligned[fi] = []
			for sy, sx in spots:
				cur_y = sy + (0.10 * dt_f if 'mover' in scen else 0.0)
				cur_x = sx + (0.08 * dt_f if 'mover' in scen else 0.0)
				raw_y = cur_y - float(fd['shift'][fi, 0])
				raw_x = cur_x - float(fd['shift'][fi, 1])
				P_raw = np.exp(-0.5 * ((yy - raw_y) ** 2 + (xx - raw_x) ** 2) / (sig_psf ** 2))
				P_raw /= max(float(np.sum(P_raw)), 1e-12)
				f_inj[fi] += amp * P_raw
				P_al = np.exp(-0.5 * ((yy - cur_y) ** 2 + (xx - cur_x) ** 2) / (sig_psf ** 2))
				P_al /= max(float(np.sum(P_al)), 1e-12)
				p_aligned[fi].append(P_al)
			eval_frames.append(fi)

		fd_inj = dict(fd, flux_raw=f_inj.astype(np.float32))
		dc_off_1, _, _, _ = _run_production_arm(fd_inj, prnu_flat=None, n_jobs=n_jobs)
		dc_on_1, _, _, _ = _run_production_arm(fd_inj, prnu_flat=e_lt4, n_jobs=n_jobs)

		# Evaluate near glare peak where PRNU correction is largest
		eval_sorted = sorted(eval_frames, key=lambda i: abs(i - pk))[:min(15, len(eval_frames))]
		q_off, q_on = [], []
		for fi in eval_sorted:
			d_off = dc_off_1[fi] - dc_off_0[fi]
			d_on = dc_on_1[fi] - dc_on_0[fi]
			for Pa in p_aligned[fi]:
				mb = (Pa > 1e-4) & np.isfinite(d_off) & np.isfinite(d_on)
				if int(np.sum(mb)) >= 9:
					pn = float(np.sum(Pa[mb] ** 2))
					q_off.append(float(np.sum(Pa[mb] * d_off[mb])) / (amp * pn))
					q_on.append(float(np.sum(Pa[mb] * d_on[mb])) / (amp * pn))
		out[scen] = dict(
			n_spot_frames=len(q_off),
			q5_flat_off=round(float(np.median(q_off)), 4) if q_off else None,
			q5_flat_on=round(float(np.median(q_on)), 4) if q_on else None,
			delta_q5=round(float(np.median(q_on) - np.median(q_off)), 5) if q_off else None,
		)
	return out


def build_target_gated_flat_ozstar(key, finfo, tessdata_dir, jobfs_dir, max_donors=10, max_candidates=16, n_jobs=8, run_g3=False):
	t_sec = int(finfo['sector'])
	cam = int(finfo['camera'])
	ccd = int(finfo['ccd'])
	c0 = int(finfo['col0_1based'])
	r0 = int(finfo['row0_1based'])
	ny, nx = int(finfo['ny']), int(finfo['nx'])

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
	pool_cands = probes[:max_candidates]
	print(
		f"\n[{key}] Target S{t_sec:03d} Cam{cam}-CCD{ccd} col0={c0} row0={r0} | "
		f"{len(probes)}/{len(cube_glob)} elevated cubes; scanning up to {len(pool_cands)} for {max_donors} D1-clean donors",
		flush=True,
	)

	donor_records = []
	donor_diags = []
	best_g3_cand = None
	for p in pool_cands:
		if len(donor_records) >= max_donors:
			break
		d_sec = p['sector']
		cut_d = cut_bbox_from_ozstar_cube(p['cube_path'], p['wcs_path'], c0, r0, ny, nx, pad=4, jobfs_dir=jobfs_dir)
		gdf, wcs_sub = _load_donor_gaia_and_wcs(p['sec_dir'], c0, r0, ny, nx, chip_key=(cam, ccd))
		e_map, prec_map, diag = extract_single_donor_prnu_gated(
			cut_d['flux_pad'], cut_d['err_pad'], cut_d['btjd'], cut_d['qual'],
			cut_d['c0_pad'], cut_d['r0_pad'], cut_d['sy0'], cut_d['sx0'],
			ny, nx, cut_d['texp_s'], c0, r0, gaia_df=gdf, wcs_sub=wcs_sub, n_jobs=n_jobs,
			return_intermediates=run_g3,
		)
		del cut_d, gdf, wcs_sub
		gc.collect()
		inter = diag.pop('_intermediates', None)
		diag['sector'] = d_sec
		diag['probe_sky_swing'] = p['sky_swing']
		donor_diags.append(diag)
		if e_map is not None:
			rec = dict(
				sector=d_sec,
				ra_deg=p.get('ra_deg', np.nan),
				dec_deg=p.get('dec_deg', np.nan),
				e_map=e_map,
				prec_map=prec_map,
				diag=diag,
			)
			donor_records.append(rec)
			if run_g3 and inter is not None and diag.get('n_hi_gt3500', 0) >= 14 and diag.get('n_hi_150_3500', 0) >= 14:
				if best_g3_cand is None or diag['n_hi_gt3500'] > best_g3_cand['n_hi_gt3500']:
					best_g3_cand = dict(
						donor_idx=len(donor_records) - 1,
						sector=d_sec,
						n_hi_gt3500=diag['n_hi_gt3500'],
						_intermediates=inter,
					)
				else:
					del inter
			else:
				del inter
			print(
				f"  + PASS S{d_sec:03d}: sky_p90={diag['sky_p90_denom']:.0f} n_hi={diag['n_hi']} "
				f"pix={diag['n_sky_pix']} ({100*diag['frac_sky_pix']:.0f}%) R2={diag['r2_denom_dxdy']:.3f} "
				f"sh_rms={diag['shift_rms_px']:.3f}px mad={diag['mad_pct']:.4f}%",
				flush=True,
			)
		else:
			del inter
			print(f"  - REJECT S{d_sec:03d}: {diag}", flush=True)

	if not donor_records:
		return dict(
			e_eb_lt4=np.zeros((ny, nx), dtype=np.float64),
			prec_full=np.zeros((ny, nx), dtype=np.float64),
			n_donors_pix=np.zeros((ny, nx), dtype=np.int16),
			bad_prnu_pix_2d=np.zeros((ny, nx), dtype=bool),
			eb_diag=dict(n_donors=0, status='no_valid_donors'),
			donor_diags=donor_diags,
			g3_contrast=None,
		)

	res = build_splithalf_eb_flat_gated(donor_records, col0_1based=c0)
	res['donor_diags'] = donor_diags
	g3_rep = None
	if run_g3 and best_g3_cand is not None and len(donor_records) >= 3:
		di = best_g3_cand['donor_idx']
		others = [r for k_i, r in enumerate(donor_records) if k_i != di]
		g3_rep = run_g3_donor_sky_bin_contrast(best_g3_cand, others, col0_1based=c0)
		best_g3_cand.clear()
		print(f"  => [{key}] G3 low-vs-high sky contrast: {g3_rep}", flush=True)
	res['g3_contrast'] = g3_rep
	print(f"  => [{key}] Gated `<4 px` EB stack: {res['eb_diag']}", flush=True)
	return res


def run_g1_modern_cut64_checks(tessdata_dir, flat_packs, n_jobs=8, partial_ckpt=None):
	"""`G1`: Check modern `Sector >= 90` `Cut*of64` data on `Cam2-CCD4` (`s67_south`) and `Cam3-CCD2` (`s94_331`, `s94_326`)."""
	g1_targets = ['s67_south', 's94_331', 's94_326']
	checks = []
	done_map = {}
	if partial_ckpt and os.path.isfile(partial_ckpt):
		with open(partial_ckpt, 'r') as fp_c:
			for item in json.load(fp_c):
				done_map[(item['field'], int(item['modern_sector']))] = item
	for fkey in g1_targets:
		finfo = TARGET_FIELDS[fkey]
		t_sec = int(finfo['sector'])
		cam, ccd = int(finfo['camera']), int(finfo['ccd'])
		c0, r0 = int(finfo['col0_1based']), int(finfo['row0_1based'])
		ny, nx = int(finfo['ny']), int(finfo['nx'])
		sec_dirs = sorted(glob.glob(os.path.join(tessdata_dir, 'Sector*', f'Cam{cam}', f'Ccd{ccd}')))
		for sdir in sec_dirs:
			m = re.search(r'Sector(\d+)', sdir)
			if not m:
				continue
			s_num = int(m.group(1))
			if s_num < 90 or s_num == t_sec:
				continue
			if not glob.glob(os.path.join(sdir, 'Cut*of64', '*_of64.fits')):
				continue
			if (fkey, s_num) in done_map:
				print(f"\n[G1] Loaded partial checkpoint for {fkey} Sector {s_num}", flush=True)
				checks.append(done_map[(fkey, s_num)])
				continue
			t_g1 = time.perf_counter()
			print(f"\n[G1] Probing {fkey} on Modern Cut64 Sector {s_num} Cam{cam}-CCD{ccd} (col0={c0}, row0={r0})", flush=True)
			sub, p_info = load_cut64_subcube(sdir, c0, r0, ny, nx, pad=4)
			rec = dict(field=fkey, modern_sector=s_num, camera=cam, ccd=ccd, probe=p_info)
			if sub is None:
				print(f"  -> Skipped in {time.perf_counter()-t_g1:.1f}s ({p_info})", flush=True)
				checks.append(rec)
			else:
				gdf, wcs_sub = _load_donor_gaia_and_wcs(sdir, c0, r0, ny, nx, chip_key=(cam, ccd))
				e_mod, prec_mod, d_diag = extract_single_donor_prnu_gated(
					sub['flux_pad'], sub['err_pad'], sub['btjd'], sub['qual'],
					sub['c0_pad'], sub['r0_pad'], sub['sy0'], sub['sx0'],
					ny, nx, sub['texp_s'], c0, r0, gaia_df=gdf, wcs_sub=wcs_sub, n_jobs=min(8, n_jobs),
				)
				del sub, gdf, wcs_sub
				gc.collect()
				rec['donor_diag'] = d_diag
				if e_mod is not None:
					cmp_rep = compare_modern_vs_y34_flat(e_mod, prec_mod, flat_packs[fkey]['e_eb_lt4'], c0)
					rec['vs_gated_eb_lt4'] = cmp_rep
					print(f"  -> ({time.perf_counter()-t_g1:.1f}s) Donor diag: {d_diag}\n  -> vs Gated `<4 px` flat: {cmp_rep}", flush=True)
				else:
					print(f"  -> ({time.perf_counter()-t_g1:.1f}s) Extraction rejected/skipped: {d_diag}", flush=True)
				checks.append(rec)
			if partial_ckpt:
				with open(partial_ckpt, 'w') as fp_c:
					json.dump(checks, fp_c, indent=2)
	return checks


def _eval_one_target_field(args_tuple):
	plan_key, npz_key, s1_cache, ckpt_dir, e_l4, inner_jobs = args_tuple
	ev_ckpt = os.path.join(ckpt_dir, f'{plan_key}_gated_eval.json')
	if os.path.isfile(ev_ckpt):
		with open(ev_ckpt, 'r') as feh:
			ev_saved = json.load(feh)
		print(f"  [{plan_key:10s}] Loaded evaluation checkpoint {ev_ckpt}", flush=True)
		return plan_key, ev_saved['lag_scan'], ev_saved['a_exact_eval']

	t_f = time.perf_counter()
	fd = _load_suite_npz(s1_cache, npz_key)
	lag_rep = _lag_scan_against_target_stage1(fd, e_l4, n_jobs=inner_jobs)
	dc_0, rc_0, B_0, dg_0 = _run_production_arm(fd, prnu_flat=None, n_jobs=inner_jobs)
	dc_1, rc_1, B_1, dg_1 = _run_production_arm(fd, prnu_flat=e_l4, n_jobs=inner_jobs)

	m_0 = _evaluate_arm_metrics(fd, dc_0, rc_0, B_0, dg_0)
	m_1 = _evaluate_arm_metrics(fd, dc_1, rc_1, B_1, dg_1)

	q5_rep = None
	if plan_key in ('s67_south', 's94_331', 's94_326', 's20_c12'):
		q5_rep = eval_refclean_3spot_q5(fd, dc_0, e_l4, dc_on_0=dc_1, n_jobs=inner_jobs)

	a_eval = dict(
		prnu_flat_applied=bool(dg_1.get('prnu_flat_applied', False)),
		prnu_gain_diag=dg_1.get('prnu_gain_diag', {}),
		baseline_no_flat=m_0,
		gated_a_exact_lt4=m_1,
		refclean_3spot_q5=q5_rep,
	)
	with open(ev_ckpt, 'w') as feh:
		json.dump(dict(lag_scan=lag_rep, a_exact_eval=a_eval), feh, indent=2)
	del fd, dc_0, rc_0, B_0, dc_1, rc_1, B_1
	gc.collect()
	gd = dg_1.get('prnu_gain_diag', {})
	print(
		f"  [{plan_key:10s}] ({time.perf_counter()-t_f:.1f}s) alpha={gd.get('alpha')} (r00={gd.get('r_00')}, gam_s2={gd.get('gamma_s2_med_hi')}) | "
		f"top15 MAD {m_0['top15_mad_z']:.4f} -> {m_1['top15_mad_z']:.4f} | "
		f"strap {m_0['top15_mad_strap_z']} -> {m_1['top15_mad_strap_z']} | "
		f"Blk6 {m_0['top15_blk6_z']:.4f} -> {m_1['top15_blk6_z']:.4f} | "
		f"coh_w1 {m_0['coherent_w1_1to2px_z2']} -> {m_1['coherent_w1_1to2px_z2']}",
		flush=True,
	)
	if q5_rep is not None:
		print(f"    [{plan_key}] 3-spot refclean Q5: {q5_rep}", flush=True)
	return plan_key, lag_rep, a_eval


def run_local_selftest():
	"""Local validation (`< 20 s`) verifying `D1` subpixel shifts/R^2 gate, `D2` pixel gates,
	`G1` `Cut*of64` exact overlap stitching, and `A_exact` target reduction on `s67_south`."""
	t0 = time.perf_counter()
	bkg_dir = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
	t0_cache = os.path.join(bkg_dir, 't0_cache')
	s1_cache = os.path.join(bkg_dir, 'suite_cache_t1')
	dfits = os.path.join(t0_cache, 's67_south_s051_c2ccd4.fits')
	with fits.open(dfits, memmap=True) as hdul:
		c0_d, r0_d, texp_s, sec_d, _, _ = _read_crv_and_texp(hdul, label=dfits)
		tab = hdul[1].data
		flux_p = np.asarray(tab['FLUX'], dtype=np.float32)
		err_p = np.asarray(tab['FLUX_ERR'], dtype=np.float32)
		btjd = np.asarray(tab['TIME'], dtype=np.float64)
		qual = np.asarray(tab['QUALITY'], dtype=np.int64)

	c0_t, r0_t, ny, nx = 63, 497, 90, 90
	sy0, sx0 = r0_t - r0_d, c0_t - c0_d
	e_map, prec_map, diag = extract_single_donor_prnu_gated(
		flux_p, err_p, btjd, qual, c0_d, r0_d, sy0, sx0, ny, nx, texp_s,
		c0_t, r0_t, gaia_df=None, wcs_sub=None, n_jobs=4,
	)
	assert e_map is not None and diag['status'] == 'ok', f'Donor failed D1: {diag}'
	assert diag['shift_rms_px'] > 1e-4 and diag['r2_denom_dxdy'] <= 0.50, f'Unexpected D1 metrics: {diag}'

	# Test D2 3-donor pixel gate with injected >1.5% outlier and 0.9% split-inconsistent pixel
	e_a = e_map.copy()
	e_b = e_map.copy()
	e_c = e_map.copy()
	e_a[10, 10] = e_b[10, 10] = e_c[10, 10] = 0.040  # > 1.5% -> must zero & flag bad
	e_a[12, 12] = 0.014
	e_b[12, 12] = -0.014  # split-inconsistent -> must zero if in 0.5-1.5%
	p_pos = np.where(prec_map > 0, prec_map * 5.0, 1e6)
	st = build_splithalf_eb_flat_gated(
		[
			dict(sector=51, ra_deg=10.0, dec_deg=-60.0, e_map=e_a, prec_map=p_pos),
			dict(sector=52, ra_deg=25.0, dec_deg=-55.0, e_map=e_b, prec_map=p_pos),
			dict(sector=53, ra_deg=40.0, dec_deg=-50.0, e_map=e_c, prec_map=p_pos),
		],
		col0_1based=c0_t,
	)
	assert st['bad_prnu_pix_2d'][10, 10] and st['e_eb_lt4'][10, 10] == 0.0, 'D2 >1.5% outlier not zeroed!'

	# Test G1 mock 2-tile Cut*of64 stitching with 15-px overlap strip
	mock_sec = os.path.join(bkg_dir, '_mock_cut64_selftest')
	os.makedirs(os.path.join(mock_sec, 'wcs', 'ref'), exist_ok=True)
	os.makedirs(os.path.join(mock_sec, 'Cut1of64'), exist_ok=True)
	os.makedirs(os.path.join(mock_sec, 'Cut2of64'), exist_ok=True)
	try:
		ph_w = fits.PrimaryHDU()
		ih_w = fits.ImageHDU(data=np.zeros((4, 4), dtype=np.float32))
		ih_w.header['CRPIX1'] = 1068.98
		ih_w.header['CRPIX2'] = 1025.01
		fits.HDUList([ph_w, ih_w]).writeto(os.path.join(mock_sec, 'wcs', 'ref', 'corrected.fits'), overwrite=True)

		rng = np.random.default_rng(77)
		nt = 60
		sky_t = np.where(np.arange(nt) >= 30, 1800.0, 110.0)
		full_mock = (sky_t[:, None, None] + rng.normal(0.0, 1.0, (nt, 80, 120))).astype(np.float32)
		for tidx, c0_tile in ((1, 45), (2, 85)):
			sub_t = full_mock[:, :, (c0_tile - 45):(c0_tile - 45 + 55)]
			cols = [
				fits.Column(name='TIME', format='D', array=4300.0 + np.arange(nt) * 0.0023),
				fits.Column(name='CADENCENO', format='J', array=1000 + np.arange(nt, dtype=np.int32)),
				fits.Column(name='QUALITY', format='J', array=np.zeros(nt, dtype=np.int32)),
				fits.Column(name='FLUX', format=f'{80*55}E', dim='(55,80)', array=sub_t),
				fits.Column(name='FLUX_ERR', format=f'{80*55}E', dim='(55,80)', array=np.ones_like(sub_t)),
			]
			thdu = fits.BinTableHDU.from_columns(cols)
			thdu.header['EXPOSURE'] = 0.00183333
			ahdu = fits.ImageHDU(data=np.ones((80, 55), dtype=np.int32))
			ahdu.header['CRPIX1'] = 1068.98 + 0.004 - float(c0_tile - 1)
			ahdu.header['CRPIX2'] = 1025.01 - 0.002 - 0.0
			ahdu.header['WCS_DX'] = 0.004
			ahdu.header['WCS_DY'] = -0.002
			fits.HDUList([fits.PrimaryHDU(), thdu, ahdu]).writeto(
				os.path.join(mock_sec, f'Cut{tidx}of64', f'sector109_cam3_ccd2_cut{tidx}_of64.fits'),
				overwrite=True,
			)
		sub_st, p_st = load_cut64_subcube(mock_sec, col0_1based=70, row0_1based=10, ny=40, nx=40, pad=2, n_q=15, max_hi=25)
		assert sub_st is not None and p_st['status'] == 'ok' and p_st['n_tiles_stitched'] == 2, f'Cut64 failed: {p_st}'
		assert p_st['max_tile_overlap_diff'] == 0.0
	finally:
		shutil.rmtree(mock_sec, ignore_errors=True)

	fd = _load_suite_npz(s1_cache, 's67_south')
	dc1, _, _, dg1 = _run_production_arm(fd, prnu_flat=st['e_eb_lt4'], n_jobs=4)
	assert dg1['prnu_flat_applied'] and dg1['prnu_gain_diag']['alpha'] > 0.35, f"Bad target gain: {dg1['prnu_gain_diag']}"
	print(
		f"[LOCAL SELFTEST PASS] ({time.perf_counter()-t0:.1f}s) D1={diag} | D2={st['eb_diag']} | "
		f"A_exact gain={dg1['prnu_gain_diag']}",
		flush=True,
	)


def run_ozstar_gated_rebuild():
	t0 = time.perf_counter()
	tessdata = os.environ.get('TESSDATA', '/fred/oz335/TESSdata')
	bench_in = os.environ.get('BENCH_IN', '/fred/oz335/rridden/tessreduce_bkg_bench/inputs')
	bench_out = os.environ.get('BENCH_OUT', '/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_gated')
	jobfs = os.environ.get('JOBFS', os.environ.get('TMPDIR', bench_out))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	os.makedirs(bench_out, exist_ok=True)

	print('=== STEP 0: K2 Astrocut vs MAST TESScut Coordinate Equivalence ===', flush=True)
	k2_rep = verify_k2_coordinate_equivalence(tessdata, jobfs)

	target_keys = ['s67_south', 's94_331', 's94_326', 's43_ecl', 'sn2020fqv', 'ftl', 's20_c12', 'sn2020ghq', 'sn2020yzo']
	g3_fields = {'s67_south', 's94_331', 's43_ecl'}
	maps_npz = {}
	results = {'k2_verification': k2_rep, 'fields': {}, 'g3_donor_sky_bin_contrast': {}, 'g1_modern_cut64_checks': []}

	print('\n=== STEP 1: Gated Multi-Sector `< 4 px` Donor Extraction (`D1-D4`) & `G3` Contrast Check ===', flush=True)
	ckpt_dir = os.path.join(bench_out, 'per_field_ckpt')
	os.makedirs(ckpt_dir, exist_ok=True)
	flat_packs = {}
	for key in target_keys:
		finfo = TARGET_FIELDS[key]
		ckpt_npz = os.path.join(ckpt_dir, f'{key}_gated_flat.npz')
		ckpt_json = os.path.join(ckpt_dir, f'{key}_gated_meta.json')
		if os.path.isfile(ckpt_npz) and os.path.isfile(ckpt_json):
			with np.load(ckpt_npz) as zc, open(ckpt_json, 'r') as fjc:
				meta_c = json.load(fjc)
				pack = dict(
					e_eb_lt4=np.asarray(zc['e_eb_lt4'], dtype=np.float64),
					prec_full=np.asarray(zc['prec_full'], dtype=np.float64),
					n_donors_pix=np.asarray(zc['n_donors_pix'], dtype=np.int16),
					bad_prnu_pix_2d=np.asarray(zc['bad_prnu_pix_2d'], dtype=bool),
					eb_diag=meta_c['eb_diag'],
					donor_diags=meta_c['donor_diags'],
					g3_contrast=meta_c.get('g3_contrast'),
				)
			print(f"\n[{key}] Loaded completed gated flat checkpoint {ckpt_npz}", flush=True)
		else:
			pack = build_target_gated_flat_ozstar(
				key, finfo, tessdata, jobfs, max_donors=10, max_candidates=16,
				n_jobs=n_jobs, run_g3=(key in g3_fields),
			)
			np.savez_compressed(
				ckpt_npz,
				e_eb_lt4=pack['e_eb_lt4'].astype(np.float32),
				prec_full=pack['prec_full'].astype(np.float32),
				n_donors_pix=pack['n_donors_pix'].astype(np.int16),
				bad_prnu_pix_2d=pack['bad_prnu_pix_2d'].astype(np.uint8),
			)
			with open(ckpt_json, 'w') as fjc:
				json.dump(
					dict(
						origin=finfo,
						eb_diag=pack['eb_diag'],
						donor_diags=pack['donor_diags'],
						g3_contrast=pack['g3_contrast'],
					),
					fjc,
					indent=2,
				)
		flat_packs[key] = pack
		maps_npz[f'{key}_eb_lt4'] = pack['e_eb_lt4'].astype(np.float32)
		maps_npz[f'{key}_prec'] = pack['prec_full'].astype(np.float32)
		maps_npz[f'{key}_n_donors'] = pack['n_donors_pix'].astype(np.int16)
		maps_npz[f'{key}_bad_pix'] = pack['bad_prnu_pix_2d'].astype(np.uint8)
		results['fields'][key] = dict(
			origin=finfo,
			eb_diag=pack['eb_diag'],
			donor_diags=pack['donor_diags'],
		)
		if pack['g3_contrast'] is not None:
			results['g3_donor_sky_bin_contrast'][key] = pack['g3_contrast']
		gc.collect()

	_CHIP_CAT_WCS_CACHE['sectors'].clear()
	gc.collect()

	print('\n=== STEP 2: `G1` Modern `Sector >= 90` `Cut*of64` Checks (`Cam2-CCD4`, `Cam3-CCD2`) ===', flush=True)
	g1_ckpt = os.path.join(ckpt_dir, 'g1_modern_cut64_checks.json')
	g1_partial = os.path.join(ckpt_dir, 'g1_partial_checks.json')
	if os.path.isfile(g1_ckpt):
		with open(g1_ckpt, 'r') as f1:
			results['g1_modern_cut64_checks'] = json.load(f1)
		print(f"Loaded G1 checkpoint {g1_ckpt}", flush=True)
	else:
		g1_checks = run_g1_modern_cut64_checks(tessdata, flat_packs, n_jobs=n_jobs, partial_ckpt=g1_partial)
		results['g1_modern_cut64_checks'] = g1_checks
		with open(g1_ckpt, 'w') as f1:
			json.dump(g1_checks, f1, indent=2)
	_CHIP_CAT_WCS_CACHE['sectors'].clear()
	gc.collect()

	use_g = _has_gpu()
	field_workers = 1 if (use_g or n_jobs < 16) else min(4, n_jobs // 8)
	inner_jobs = max(1, n_jobs // field_workers)
	print(
		f'\n=== STEP 3: End-to-End `Architecture A_exact` & Reference-Clean 3-Spot `Q5` (`C9`) '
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
	step3_tasks = [
		(plan_key, npz_key, s1_cache, ckpt_dir, flat_packs[plan_key]['e_eb_lt4'], inner_jobs)
		for plan_key, npz_key in eval_map
	]
	if field_workers > 1:
		with ProcessPoolExecutor(max_workers=field_workers) as pool:
			step3_outs = list(pool.map(_eval_one_target_field, step3_tasks))
	else:
		step3_outs = [_eval_one_target_field(t_arg) for t_arg in step3_tasks]

	for plan_key, lag_rep, a_eval in step3_outs:
		results['fields'][plan_key]['lag_scan'] = lag_rep
		results['fields'][plan_key]['a_exact_eval'] = a_eval

	out_npz = os.path.join(bench_out, 'gated_multisector_prnu_maps.npz')
	out_json = os.path.join(bench_out, 'gated_multisector_prnu_results.json')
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
		run_ozstar_gated_rebuild()


if __name__ == '__main__':
	main()

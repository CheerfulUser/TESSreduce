"""Inspect the exact internal sub-step inside `match_kernels_spatial_eb` that differs
between `pf=None` (`o0`) and `pf=e_fqv` (`o1`) on `SN 2020fqv`, and decompose the `-3.0 e-/s`
early-baseline (`sky = 800–1406 e-/s`) difference on `SN 2020ftl` across Stage-1, Stage-2,
`_flux_nokernel`, and `kernel_matching`.

Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/fqv_ftl_internal_flip_trace.json`.
"""
import contextlib
import io
import json
import os
import sys
import warnings

import joblib
import numpy as np
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

import tessreduce as tr
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR
from tessreduce.delta_function_fitting import (
	_canonical_qr,
	_shifted,
	build_voronoi_star_weights,
)

PILOT_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review', 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'fqv_ftl_internal_flip_trace.json')


def _run_tr(cfg, pf=None):
	with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings(), joblib.parallel_backend('threading', n_jobs=8):
		warnings.simplefilter('ignore')
		return tr.tessreduce(
			tpf=cfg['tpf'], catalogue_path=cfg['cat'],
			vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
			bkg_method='spline', bkg_stage2_rolling_2d=True, bkg_prnu_flat=pf,
			calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
			verbose=0, backend='threading', num_cores=8,
		)


def _trace_kernel_eb(obj):
	flux_nok = np.asarray(obj._flux_nokernel, dtype=np.float64)
	ref = np.asarray(obj.ref, dtype=np.float64)
	T, ny, nx = flux_nok.shape
	mask2d = np.asarray(obj.mask, dtype=int)
	if mask2d.ndim == 3:
		mask2d = mask2d[0]
	t_arr = np.asarray(obj.mjd, dtype=np.float64)
	sky_1d = np.nanmedian(obj.bkg, axis=(1, 2))
	sky_fill = float(np.nanmedian(sky_1d))
	sky_1d = np.where(np.isfinite(sky_1d), sky_1d, sky_fill)
	xw, yw = obj.wcs.all_world2pix(obj.ra, obj.dec, 0)
	target_xy = (float(np.ravel(xw)[0]), float(np.ravel(yw)[0]))
	size = 5
	K_dim = 25
	h = 2
	c_idx = 12
	fit_pix, w_pix, med_r, sig_r = build_voronoi_star_weights(
		ref, mask2d, target_xy=target_xy, size=size, target_radius=6.0,
		min_ref=0.0, radius=None, star_cap_px=4500.0, star_budget_mult=3.5,
	)
	B_ref = _shifted(ref, size)
	pix0 = fit_pix & np.all(np.isfinite(B_ref), axis=0) & np.isfinite(ref)
	yy, xx = np.mgrid[:ny, :nx]
	xh = (xx - target_xy[0]) / (0.5 * nx)
	yh = (yy - target_xy[1]) / (0.5 * ny)
	keep_0 = [k for k in range(K_dim) if k != c_idx]
	grad_k = [
		(dy + h) * size + (dx + h)
		for dy in range(-h, h + 1)
		for dx in range(-h, h + 1)
		if ((dy + h) * size + (dx + h)) != c_idx and abs(dy) <= 1 and abs(dx) <= 1
	]
	n_k0 = len(keep_0)
	n_kg0 = len(grad_k)
	n_bg0 = 3
	p_tot0 = n_bg0 + n_k0 + 2 * n_kg0
	dropped_initial_spatial = bool(pix0.sum() < 4 * p_tot0)
	n_kg = 0 if dropped_initial_spatial else n_kg0
	n_bg = 1 if dropped_initial_spatial else 3
	p_tot = 1 + n_k0 if dropped_initial_spatial else p_tot0

	def _solve(pm, use_g):
		R0_p = ref[pm]
		dB0 = B_ref[keep_0][:, pm].T - R0_p[:, None]
		if use_g:
			dBg = B_ref[grad_k][:, pm].T - R0_p[:, None]
			A_m = np.column_stack([np.ones(int(pm.sum())), xh[pm], yh[pm], dB0, dBg * xh[pm][:, None], dBg * yh[pm][:, None]])
		else:
			A_m = np.column_stack([np.ones(int(pm.sum())), dB0])
		sw_p = np.sqrt(w_pix[pm])
		Aw_m = A_m * sw_p[:, None]
		Q_m, R_m = _canonical_qr(Aw_m)
		Y_m = flux_nok[:, pm].T
		good_f = np.all(np.isfinite(Y_m), axis=0)
		c_out = np.full((T, A_m.shape[1]), np.nan)
		c_out[good_f] = np.linalg.solve(R_m, Q_m.T @ (Y_m[:, good_f] * sw_p[:, None])).T
		return A_m, Aw_m, sw_p, Y_m, Q_m, R_m, c_out

	A, Aw, sw, Y, Q_qr, R_qr, coef = _solve(pix0, n_kg > 0)
	valid_0 = np.all(np.isfinite(coef), axis=1)
	dt_d = float(np.nanmedian(np.diff(t_arr)))
	w_var = max(int(np.round(0.35 / dt_d)) | 1, 5)
	res0 = (Y[:, valid_0] - A @ coef[valid_0].T) * sw[:, None]
	res_slow = median_filter(np.nan_to_num(res0, nan=0.0), size=(1, min(w_var, res0.shape[1]) | 1), mode='nearest')
	slow_rms = np.nanmedian(np.abs(res_slow), axis=1)
	fast_rms = np.maximum(np.nanmedian(np.abs(res0 - res_slow), axis=1), 1e-6)
	ratio_var = np.round(slow_rms / fast_rms, 9)
	med_rat = float(np.median(ratio_var))
	mad_rat = max(float(1.4826 * np.median(np.abs(ratio_var - med_rat))), 0.1)
	var_bad = ratio_var > np.round(med_rat + 5.0 * mad_rat, 9)
	pass1b_applied = bool(var_bad.any() and int((~var_bad).sum()) >= 4 * p_tot)

	pix1 = pix0.copy()
	if pass1b_applied:
		pix_idx = np.flatnonzero(pix1.ravel())
		pc = pix1.ravel().copy()
		pc[pix_idx[var_bad]] = False
		pix1 = pc.reshape(ny, nx)
		A, Aw, sw, Y, Q_qr, R_qr, coef = _solve(pix1, n_kg > 0)

	res = (Y - A @ np.nan_to_num(coef, nan=0.0).T) * sw[:, None]
	sig_f = 1.4826 * np.nanmedian(np.abs(res), axis=0)
	bad = np.abs(res) > (5.0 * sig_f[None, :])
	n_clip_frames = 0
	for fi in np.where(bad.any(axis=0) & np.all(np.isfinite(coef), axis=1))[0]:
		ok_i = np.isfinite(Y[:, fi]) & (~bad[:, fi])
		if ok_i.sum() > 3 * p_tot:
			coef[fi] = np.linalg.lstsq(Aw[ok_i], Y[ok_i, fi] * sw[ok_i], rcond=None)[0]
			n_clip_frames += 1

	c_raw_k22 = -np.sum(np.nan_to_num(coef, nan=0.0)[:, n_bg:n_bg + n_k0], axis=1) + 1.0
	valid_c = np.all(np.isfinite(coef), axis=1)
	sky_med = max(float(np.nanmedian(sky_1d[valid_c])), 10.0)
	sky_mad = max(float(1.4826 * np.nanmedian(np.abs(sky_1d[valid_c] - sky_med))), 3.0)
	sig_f_clean = np.where(valid_c & np.isfinite(sig_f) & (sig_f > 0), sig_f, np.nanmedian(sig_f[valid_c]))
	sig_f_q25 = max(float(np.nanpercentile(sig_f_clean[valid_c], 25)), 1e-4)
	rel_frame_var = np.maximum((sig_f_clean / sig_f_q25) ** 2, 1.0)
	clean_ok = valid_c & (sky_1d <= max(600.0, 6.0 * sky_med, sky_med + 10.0 * sky_mad)) & (rel_frame_var <= 6.0)
	quiet_ok = valid_c & (sky_1d <= max(450.0, 3.5 * sky_med, sky_med + 6.0 * sky_mad)) & (rel_frame_var <= 3.5)

	return dict(
		n_pix0=int(pix0.sum()),
		four_p_tot=int(4 * p_tot0),
		dropped_initial_spatial=dropped_initial_spatial,
		n_var_bad=int(var_bad.sum()),
		n_var_keep=int((~var_bad).sum()),
		pass1b_applied=pass1b_applied,
		n_pix1=int(pix1.sum()),
		med_rat=round(med_rat, 4),
		mad_rat=round(mad_rat, 4),
		n_clip_frames=int(n_clip_frames),
		sig_f_q25=round(sig_f_q25, 4),
		n_clean_ok=int(clean_ok.sum()),
		n_quiet_ok=int(quiet_ok.sum()),
		raw_k22_early_med=round(float(np.nanmedian(c_raw_k22[t_arr < 58932.0])), 5),
		raw_k22_late_med=round(float(np.nanmedian(c_raw_k22[(t_arr >= 58932.0) & (t_arr <= 58935.5)])), 5),
		final_k22_early_med=round(float(np.nanmedian(obj.delta_kernel[t_arr < 58932.0, 2, 2])), 5),
		final_k22_late_med=round(float(np.nanmedian(obj.delta_kernel[(t_arr >= 58932.0) & (t_arr <= 58935.5), 2, 2])), 5),
		pix1_mask=pix1,
		c_raw_k22=c_raw_k22,
	)


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	t_by_name = {t['name']: t for t in TARGETS}

	# 1. SN 2020fqv internal trace
	t_fqv = t_by_name['sn2020fqv']
	e_fqv = np.asarray(maps['sn2020fqv_eb_lt4'], dtype=np.float64)
	o0 = _run_tr(t_fqv, pf=None)
	o1 = _run_tr(t_fqv, pf=e_fqv)
	tr0 = _trace_kernel_eb(o0)
	tr1 = _trace_kernel_eb(o1)
	pix_xor = int(np.sum(tr0.pop('pix1_mask') ^ tr1.pop('pix1_mask')))
	dk_raw = tr1.pop('c_raw_k22') - tr0.pop('c_raw_k22')

	# 2. SN 2020ftl early-baseline decomposition (frames 40..95)
	t_ftl = t_by_name['ftl']
	e_ftl = np.asarray(maps['ftl_eb_lt4'], dtype=np.float64)
	f0 = _run_tr(t_ftl, pf=None)
	f1 = _run_tr(t_ftl, pf=e_ftl)
	tf = f0.lc[0]
	mpf = np.isfinite(tf) & (tf >= t_ftl['baseline'][0]) & (tf <= t_ftl['baseline'][1])
	sky_f = np.nanmedian(f0.bkg, axis=(1, 2))
	# Measure nokernel diff_lc on f0 vs f1
	f0_save, f1_save = f0.flux, f1.flux
	f0.flux = np.asarray(f0._flux_nokernel, dtype=np.float64)
	f1.flux = np.asarray(f1._flux_nokernel, dtype=np.float64)
	lc_f0_nk, _ = f0.diff_lc(plot=False)
	lc_f1_nk, _ = f1.diff_lc(plot=False)
	f0.flux, f1.flux = f0_save, f1_save

	xw_f, yw_f = f0.wcs.all_world2pix(f0.ra, f0.dec, 0)
	x_ftl, y_ftl = float(np.ravel(xw_f)[0]), float(np.ravel(yw_f)[0])
	ix_f, iy_f = int(round(x_ftl)), int(round(y_ftl))
	e_tar_3x3 = e_ftl[iy_f - 1:iy_f + 2, ix_f - 1:ix_f + 2]

	v0_nk = lc_f0_nk[1][mpf & np.isfinite(lc_f0_nk[1])]
	v1_nk = lc_f1_nk[1][mpf & np.isfinite(lc_f1_nk[1])]
	hi_b = mpf & (sky_f > 700.0)
	lo_b = mpf & (sky_f <= 400.0)

	rep = dict(
		sn2020fqv=dict(
			no_flat=tr0,
			with_flat=tr1,
			pix1_xor_count=pix_xor,
			raw_dk22_max_abs=round(float(np.nanmax(np.abs(dk_raw))), 5),
			raw_dk22_early_med=round(float(np.nanmedian(dk_raw[o0.mjd < 58932.0])), 5),
		),
		ftl=dict(
			target_xy=[round(float(x_ftl), 2), round(float(y_ftl), 2)],
			ref_target_3x3_sum=round(float(np.nansum(f0.ref[iy_f - 1:iy_f + 2, ix_f - 1:ix_f + 2])), 2),
			e_ftl_target_3x3_pct=np.round(100.0 * e_tar_3x3, 4).tolist(),
			e_ftl_target_3x3_sum_pct=round(float(100.0 * np.sum(e_tar_3x3)), 4),
			nokernel_no_flat=dict(
				pre_rms=round(float(np.std(v0_nk)), 4),
				pre_mad=round(float(1.4826 * np.median(np.abs(v0_nk - np.median(v0_nk)))), 4),
				hi_minus_lo_med=round(float(np.nanmedian(lc_f0_nk[1][hi_b]) - np.nanmedian(lc_f0_nk[1][lo_b])), 3),
			),
			nokernel_with_flat=dict(
				pre_rms=round(float(np.std(v1_nk)), 4),
				pre_mad=round(float(1.4826 * np.median(np.abs(v1_nk - np.median(v1_nk)))), 4),
				hi_minus_lo_med=round(float(np.nanmedian(lc_f1_nk[1][hi_b]) - np.nanmedian(lc_f1_nk[1][lo_b])), 3),
			),
			postkernel_no_flat_hi_minus_lo=round(float(np.nanmedian(f0.lc[1][hi_b]) - np.nanmedian(f0.lc[1][lo_b])), 3),
			postkernel_with_flat_hi_minus_lo=round(float(np.nanmedian(f1.lc[1][hi_b]) - np.nanmedian(f1.lc[1][lo_b])), 3),
			s2_diag_0_orb=f0._spline_bkg_diagnostics.get('stage2_diag', {}).get('orbit_svd', {}),
			s2_diag_1_orb=f1._spline_bkg_diagnostics.get('stage2_diag', {}).get('orbit_svd', {}),
		),
	)
	with open(OUT_JSON, 'w') as fh:
		json.dump(rep, fh, indent=2)
	print(json.dumps(rep, indent=2), flush=True)


if __name__ == '__main__':
	main()

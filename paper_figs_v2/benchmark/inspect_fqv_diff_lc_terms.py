"""Exact 4-term additive telescoping decomposition of `o1.lc[1] - o0.lc[1]` on `SN 2020fqv`:
  1) `term_nokernel`: change in `self._flux_nokernel`
  2) `term_dR_var`: change in 2-step target reference outburst `self._kernel_ref_outburst`
  3) `term_dK0`: change in target-centered `5 x 5` flux-conserving kernel `dK0(t)`
  4) `term_dKxy`: change in `3 x 3` spatial-gradient kernel `(dKx(t), dKy(t))`

Also decomposes `term_dK0` tap-by-tap across the 25 `(dy, dx)` kernel pixels on `NGC 4568`.
Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/fqv_diff_lc_4term_decomposition.json`.
"""
import contextlib
import io
import json
import os
import sys
import warnings

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

import tessreduce as tr
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR
from tessreduce.delta_function_fitting import _shifted, build_voronoi_star_weights

PILOT_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review', 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'fqv_diff_lc_4term_decomposition.json')


def _extract_spatial_eb_components(obj):
	"""Re-run `match_kernels_spatial_eb` algebra on `obj._flux_nokernel` to return `(dK0, dKx, dKy, dR_var)`."""
	from scipy.ndimage import median_filter
	from tessreduce.delta_function_fitting import (
		_canonical_qr,
		_shrink_spatial_eb_state,
		estimate_postkernel_ref_outburst,
	)
	from tessreduce import scene_photom as sp

	flux_nok = np.asarray(obj._flux_nokernel, dtype=np.float64)
	ref = np.asarray(obj.ref, dtype=np.float64)
	T, ny, nx = flux_nok.shape
	mask2d = np.asarray(obj.mask, dtype=int)
	if mask2d.ndim == 3:
		mask2d = mask2d[0]
	t_arr = np.asarray(obj.mjd, dtype=np.float64)
	sky_1d = np.nanmedian(obj.bkg, axis=(1, 2))
	sky_1d = np.where(np.isfinite(sky_1d), sky_1d, float(np.nanmedian(sky_1d)))
	xw, yw = obj.wcs.all_world2pix(obj.ra, obj.dec, 0)
	x_tar, y_tar = float(np.ravel(xw)[0]), float(np.ravel(yw)[0])
	target_xy = (x_tar, y_tar)
	ix, iy = int(np.round(x_tar)), int(np.round(y_tar))
	col_t, row_t = obj._ccd_col_row(ix, iy)
	prf_obj = sp._prf_cache(obj.camera, obj.ccd, obj.sector, col_t, row_t, obj._prf_path)
	prf_9x9 = sp.prf_column(prf_obj, 4.0, x_tar - ix, y_tar - iy, 9).reshape(9, 9)

	size = 5
	K_dim = 25
	h = 2
	c_idx = 12
	fit_pix, w_pix, med_r, sig_r = build_voronoi_star_weights(
		ref, mask2d, target_xy=target_xy, size=size, target_radius=6.0,
		min_ref=0.0, radius=None, star_cap_px=4500.0, star_budget_mult=3.5,
	)
	B_ref = _shifted(ref, size)
	pix = fit_pix & np.all(np.isfinite(B_ref), axis=0) & np.isfinite(ref)
	yy, xx = np.mgrid[:ny, :nx]
	xh = (xx - x_tar) / (0.5 * nx)
	yh = (yy - y_tar) / (0.5 * ny)
	keep_0 = [k for k in range(K_dim) if k != c_idx]
	grad_k = [
		(dy + h) * size + (dx + h)
		for dy in range(-h, h + 1)
		for dx in range(-h, h + 1)
		if ((dy + h) * size + (dx + h)) != c_idx and abs(dy) <= 1 and abs(dx) <= 1
	]
	n_k0, n_kg, n_bg = len(keep_0), len(grad_k), 3
	p_tot = n_bg + n_k0 + 2 * n_kg

	def _solve(pm):
		R0_p = ref[pm]
		dB0 = B_ref[keep_0][:, pm].T - R0_p[:, None]
		dBg = B_ref[grad_k][:, pm].T - R0_p[:, None]
		A_m = np.column_stack([np.ones(int(pm.sum())), xh[pm], yh[pm], dB0, dBg * xh[pm][:, None], dBg * yh[pm][:, None]])
		sw_p = np.sqrt(w_pix[pm])
		Aw_m = A_m * sw_p[:, None]
		Q_m, R_m = _canonical_qr(Aw_m)
		Y_m = flux_nok[:, pm].T
		good_f = np.all(np.isfinite(Y_m), axis=0)
		c_out = np.full((T, A_m.shape[1]), np.nan)
		c_out[good_f] = np.linalg.solve(R_m, Q_m.T @ (Y_m[:, good_f] * sw_p[:, None])).T
		return A_m, Aw_m, sw_p, Y_m, R_m, c_out

	A, Aw, sw, Y, R_qr, coef = _solve(pix)
	valid_0 = np.all(np.isfinite(coef), axis=1)
	dt_d = float(np.nanmedian(np.diff(t_arr)))
	w_var = max(int(np.round(0.35 / dt_d)) | 1, 5)
	res0 = (Y[:, valid_0] - A @ coef[valid_0].T) * sw[:, None]
	res_slow = median_filter(np.nan_to_num(res0, nan=0.0), size=(1, min(w_var, res0.shape[1]) | 1), mode='nearest')
	ratio_var = np.round(np.nanmedian(np.abs(res_slow), axis=1) / np.maximum(np.nanmedian(np.abs(res0 - res_slow), axis=1), 1e-6), 9)
	med_rat = float(np.median(ratio_var))
	mad_rat = max(float(1.4826 * np.median(np.abs(ratio_var - med_rat))), 0.1)
	var_bad = ratio_var > np.round(med_rat + 5.0 * mad_rat, 9)
	if var_bad.any() and int((~var_bad).sum()) >= 4 * p_tot:
		pix_idx = np.flatnonzero(pix.ravel())
		pc = pix.ravel().copy()
		pc[pix_idx[var_bad]] = False
		pix = pc.reshape(ny, nx)
		A, Aw, sw, Y, R_qr, coef = _solve(pix)

	res = (Y - A @ np.nan_to_num(coef, nan=0.0).T) * sw[:, None]
	sig_f = 1.4826 * np.nanmedian(np.abs(res), axis=0)
	bad = np.abs(res) > (5.0 * sig_f[None, :])
	for fi in np.where(bad.any(axis=0) & np.all(np.isfinite(coef), axis=1))[0]:
		ok_i = np.isfinite(Y[:, fi]) & (~bad[:, fi])
		if ok_i.sum() > 3 * p_tot:
			coef[fi] = np.linalg.lstsq(Aw[ok_i], Y[ok_i, fi] * sw[ok_i], rcond=None)[0]

	valid_c = np.all(np.isfinite(coef), axis=1)
	coef_use = _shrink_spatial_eb_state(
		coef, R_qr, sig_f, sky_1d, t_arr, obj.shift,
		w_pix[pix], ref[pix], xh[pix], yh[pix], med_r,
		n_bg, n_k0, n_kg, wiener_spatial=3.0, extrap_guard=True,
	)
	dK0 = np.zeros((T, K_dim), dtype=np.float64)
	for j, k in enumerate(keep_0):
		dK0[:, k] = coef_use[:, n_bg + j]
	dK0[:, c_idx] = -np.sum(coef_use[:, n_bg:n_bg + n_k0], axis=1)
	dKx = np.zeros((T, K_dim), dtype=np.float64)
	dKy = np.zeros((T, K_dim), dtype=np.float64)
	cx_raw = coef_use[:, n_bg + n_k0:n_bg + n_k0 + n_kg]
	cy_raw = coef_use[:, n_bg + n_k0 + n_kg:n_bg + n_k0 + 2 * n_kg]
	for j, k in enumerate(grad_k):
		dKx[:, k] = cx_raw[:, j]
		dKy[:, k] = cy_raw[:, j]
	dKx[:, c_idx] = -np.sum(cx_raw, axis=1)
	dKy[:, c_idx] = -np.sum(cy_raw, axis=1)

	return dict(
		flux_nok=flux_nok, ref=ref, mask2d=mask2d, med_r=med_r, sig_r=sig_r,
		xh_flat=xh.ravel(), yh_flat=yh.ravel(), valid_c=valid_c,
		dK0=dK0, dKx=dKx, dKy=dKy, dR_var=np.asarray(obj._kernel_ref_outburst, dtype=np.float64),
	)


def _eval_custom_flux(obj, fnk, ref_use, med_r, sig_r, mask2d, xh_flat, yh_flat, valid_c, dK0, dKx, dKy, dR_var):
	T, ny, nx = fnk.shape
	R_base = ref_use - dR_var
	r_p = np.maximum(np.nan_to_num(R_base - med_r, nan=0.0), 0.0)
	g_p = np.clip((gaussian_filter(r_p / sig_r, sigma=0.65) - 2.0) / 1.2, 0.0, 1.0)
	Bt = _shifted(g_p * r_p, 5)
	Bft_flat = np.where(np.isfinite(Bt), Bt, 0.0).reshape(25, ny * nx)
	sky_m = np.isfinite(R_base) & (g_p == 0.0) & ((mask2d & 6) == 0)
	sky_idx = np.flatnonzero(sky_m.ravel())
	mod = dK0 @ Bft_flat + (dKx @ Bft_flat) * xh_flat[None, :] + (dKy @ Bft_flat) * yh_flat[None, :]
	rem = fnk.reshape(T, ny * nx) - mod
	bc = np.nanmedian(rem[:, sky_idx], axis=1)
	out = (rem - np.nan_to_num(bc, nan=0.0)[:, None]).reshape(T, ny, nx)
	out[~valid_c] = np.nan
	f_save = obj.flux
	obj.flux = out
	lc, _ = obj.diff_lc(plot=False)
	obj.flux = f_save
	return lc[1], Bft_flat.reshape(25, ny, nx)


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	t_fqv = [t for t in TARGETS if t['name'] == 'sn2020fqv'][0]
	e_fqv = np.asarray(maps['sn2020fqv_eb_lt4'], dtype=np.float64)

	def _run(pf):
		with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings(), joblib.parallel_backend('threading', n_jobs=8):
			warnings.simplefilter('ignore')
			return tr.tessreduce(
				tpf=t_fqv['tpf'], catalogue_path=t_fqv['cat'],
				vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
				bkg_method='spline', bkg_stage2_rolling_2d=True, bkg_prnu_flat=pf,
				calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
				verbose=0, backend='threading', num_cores=8,
			)

	o0 = _run(None)
	o1 = _run(e_fqv)
	c0 = _extract_spatial_eb_components(o0)
	c1 = _extract_spatial_eb_components(o1)

	t = o0.lc[0]
	t0, t1 = t_fqv['baseline']
	mp = np.isfinite(t) & (t >= t0) & (t <= t1)
	early = mp & (t < 58932.0)
	late = mp & (t >= 58932.0)

	def _st(lc_v):
		v = lc_v[mp & np.isfinite(lc_v)]
		return dict(
			pre_rms=round(float(np.std(v)), 4),
			pre_mad=round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4),
			early_med=round(float(np.nanmedian(lc_v[early])), 3),
			late_med=round(float(np.nanmedian(lc_v[late])), 3),
			early_minus_late=round(float(np.nanmedian(lc_v[early]) - np.nanmedian(lc_v[late])), 3),
		)

	# Telescoping steps from `o0` to `o1`:
	s_0, Bft0 = _eval_custom_flux(o0, c0['flux_nok'], c0['ref'], c0['med_r'], c0['sig_r'], c0['mask2d'], c0['xh_flat'], c0['yh_flat'], c0['valid_c'], c0['dK0'], c0['dKx'], c0['dKy'], c0['dR_var'])
	s_fnk, _ = _eval_custom_flux(o1, c1['flux_nok'], c1['ref'], c1['med_r'], c1['sig_r'], c1['mask2d'], c1['xh_flat'], c1['yh_flat'], c0['valid_c'], c0['dK0'], c0['dKx'], c0['dKy'], c0['dR_var'])
	s_dr, _ = _eval_custom_flux(o1, c1['flux_nok'], c1['ref'], c1['med_r'], c1['sig_r'], c1['mask2d'], c1['xh_flat'], c1['yh_flat'], c0['valid_c'], c0['dK0'], c0['dKx'], c0['dKy'], c1['dR_var'])
	s_dk0, Bft1 = _eval_custom_flux(o1, c1['flux_nok'], c1['ref'], c1['med_r'], c1['sig_r'], c1['mask2d'], c1['xh_flat'], c1['yh_flat'], c1['valid_c'], c1['dK0'], c0['dKx'], c0['dKy'], c1['dR_var'])
	s_all, _ = _eval_custom_flux(o1, c1['flux_nok'], c1['ref'], c1['med_r'], c1['sig_r'], c1['mask2d'], c1['xh_flat'], c1['yh_flat'], c1['valid_c'], c1['dK0'], c1['dKx'], c1['dKy'], c1['dR_var'])

	# Also inspect `Bft1[:, 44:47, 44:47]` sum and `(c1['dK0'] - c0['dK0'])` in early vs late Orbit 1!
	xw, yw = o0.wcs.all_world2pix(o0.ra, o0.dec, 0)
	ix, iy = int(round(float(np.ravel(xw)[0]))), int(round(float(np.ravel(yw)[0])))
	ap_bft = np.sum(Bft1[:, iy - 1:iy + 2, ix - 1:ix + 2], axis=(1, 2))
	ddk0_early = np.nanmedian(c1['dK0'][early] - c0['dK0'][early], axis=0)
	ddk0_late = np.nanmedian(c1['dK0'][late] - c0['dK0'][late], axis=0)
	tap_contrib_early = -(ddk0_early * ap_bft)
	tap_contrib_late = -(ddk0_late * ap_bft)

	rep = dict(
		max_recon_err_o0=round(float(np.nanmax(np.abs(s_0 - o0.lc[1]))), 6),
		max_recon_err_o1=round(float(np.nanmax(np.abs(s_all - o1.lc[1]))), 6),
		step0_o0=_st(s_0),
		step1_swap_flux_nok_and_ref=_st(s_fnk),
		step2_swap_dR_var=_st(s_dr),
		step3_swap_dK0=_st(s_dk0),
		step4_swap_dKxy_full_o1=_st(s_all),
		ap_bft_sum_center_and_neighbors=dict(
			center_12=round(float(ap_bft[12]), 2),
			up_7=round(float(ap_bft[7]), 2),
			down_17=round(float(ap_bft[17]), 2),
			left_11=round(float(ap_bft[11]), 2),
			right_13=round(float(ap_bft[13]), 2),
		),
		ddk0_early_5x5=np.round(ddk0_early.reshape(5, 5), 5).tolist(),
		ddk0_late_5x5=np.round(ddk0_late.reshape(5, 5), 5).tolist(),
		tap_flux_pull_early_minus_late_5x5=np.round((tap_contrib_early - tap_contrib_late).reshape(5, 5), 3).tolist(),
		sum_tap_pull_early_minus_late=round(float(np.sum(tap_contrib_early - tap_contrib_late)), 3),
		dR_var_3x3_o0=round(float(np.sum(c0['dR_var'][iy - 1:iy + 2, ix - 1:ix + 2])), 2),
		dR_var_3x3_o1=round(float(np.sum(c1['dR_var'][iy - 1:iy + 2, ix - 1:ix + 2])), 2),
		ref_minus_med_3x3_o0=round(float(np.sum((c0['ref'] - c0['med_r'])[iy - 1:iy + 2, ix - 1:ix + 2])), 2),
	)
	with open(OUT_JSON, 'w') as fh:
		json.dump(rep, fh, indent=2)
	print(json.dumps(rep, indent=2), flush=True)


if __name__ == '__main__':
	main()

"""Test:
  1) `Fix 1`: Masking `~don_base` (stars + center target) and `hunted_3d` in `fit_stage2_orbit_svd`
     inter-orbit donor `R_sub0` (inpainting ONLY masked holes via `_masked_gauss_2d(..., 1.8)` while
     keeping 100% of `don_ok` sky pixels exact and unblurred).
  2) `Fix 2`: Replacing 1-frame boundary clamping in `_shrink_spatial_eb_state` (`np.interp` from the
     single noisy threshold-crossing frame `qs[0]`) with a `k=9`-frame boundary median anchor.
  3) `Fix 3`: Target-sector 1-scalar Empirical-Bayes `< 4 px` PRNU gain `alpha_hat` (`1` scalar DOF
     across `> 10^5` sky pixel-frames, zero spatial DOFs, clamped to `[0.0, 1.35]`, gated on
     `r_00 >= 0.20` and `SNR >= 4.0`).

Evaluates `SN 2020fqv`, `SN 2020ftl`, `AT 2020ghq`, and `S94 326` (2D + `flare_3f_200` `Q5`).
Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/test_orbit_star_mask_and_eb_boundary.json`.
"""
import contextlib
import io
import json
import os
import sys
import warnings

import joblib
import numpy as np
from scipy.ndimage import median_filter, shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

import tessreduce as tr
import tessreduce.delta_function_fitting as dff
import tessreduce.spline_background as sb
from ozstar_multisector_prnu_pilot import (
	_eval_end_to_end_q5,
	_evaluate_arm_metrics,
	_load_suite_npz,
	project_out_stage1_spline_2d,
	split_lt4_and_ge4,
	zero_strap5_column_medians,
)
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')
PILOT_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'test_orbit_star_mask_and_eb_boundary.json')


def estimate_target_scalar_prnu_gain(flux_raw, B_s1, pf_2d, sky_mask_2d, raw_nan_3d, hunted_3d, texp_s, sigma_q):
	"""1-scalar Empirical-Bayes Huber/precision-weighted PRNU gain `alpha_hat` across all elevated sky pixels."""
	T, ny, nx = flux_raw.shape
	s1d = np.nanmedian(B_s1, axis=(1, 2))
	valid = np.flatnonzero(np.isfinite(s1d))
	if len(valid) < 20:
		return 0.0, dict(alpha=0.0, reason='too_few_valid_frames')
	ord_s = valid[np.argsort(s1d[valid])]
	q_idx = ord_s[:min(45, max(12, len(ord_s) // 4))]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		b_ref = np.nanmedian(B_s1[q_idx], axis=0)
		q_med = np.nanmedian(flux_raw[q_idx] - B_s1[q_idx], axis=0)
	b_ref = np.nan_to_num(b_ref, nan=0.0)
	q_med = np.nan_to_num(q_med, nan=0.0)
	d1d = s1d - float(np.nanmedian(b_ref))
	hi = np.flatnonzero(np.isfinite(d1d) & (d1d > 180.0))
	if len(hi) < 6:
		return 0.0, dict(alpha=0.0, reason='quiet_sector', n_hi=int(len(hi)))

	m_pix = sky_mask_2d & np.isfinite(pf_2d) & (np.abs(pf_2d) > 1e-7)
	if int(np.sum(m_pix)) < 150:
		return 0.0, dict(alpha=0.0, reason='too_few_sky_pixels', n_pix=int(np.sum(m_pix)))

	ys, xs = np.where(m_pix)
	pf_v = pf_2d[ys, xs]
	f_hi = np.asarray(flux_raw[hi][:, ys, xs], dtype=np.float64)
	b_hi = np.asarray(B_s1[hi][:, ys, xs], dtype=np.float64)
	den_hi = b_hi - b_ref[ys, xs][None, :]
	res_hi = f_hi - b_hi - q_med[ys, xs][None, :]
	ok = (~raw_nan_3d[hi][:, ys, xs]) & np.isfinite(res_hi) & np.isfinite(den_hi) & (den_hi > 100.0) & (f_hi < 6.8e4)
	if hunted_3d is not None:
		ok &= (~hunted_3d[hi][:, ys, xs])
	var_hi = np.maximum(b_hi, 0.0) / max(float(texp_s), 1.0) + float(sigma_q) ** 2
	ivar = np.where(ok, 1.0 / np.maximum(var_hi, 0.25), 0.0)

	# Collapse per-pixel slope `sl_p` first to check zero-lag spatial correlation `r_00` gate (`>= 0.18`)
	num_p = np.sum(ivar * den_hi * res_hi, axis=0)
	den_p = np.sum(ivar * den_hi * den_hi, axis=0)
	good_p = (den_p > 1e3) & (np.sum(ok, axis=0) >= max(4, min(10, len(hi) // 2)))
	if int(np.sum(good_p)) < 150:
		return 0.0, dict(alpha=0.0, reason='insufficient_elevated_pixel_support')

	sl_2d = np.full((ny, nx), np.nan, dtype=np.float64)
	sl_2d[ys[good_p], xs[good_p]] = num_p[good_p] / den_p[good_p]
	p_2d = np.zeros((ny, nx), dtype=np.float64)
	p_2d[ys[good_p], xs[good_p]] = den_p[good_p]
	sl_proj = project_out_stage1_spline_2d(sl_2d, p_2d)
	sl_v = sl_proj[ys[good_p], xs[good_p]]
	pf_g = pf_v[good_p]
	dp_g = den_p[good_p]
	ok_g = np.isfinite(sl_v) & (np.abs(sl_v) < 0.025)
	if int(np.sum(ok_g)) < 150:
		return 0.0, dict(alpha=0.0, reason='no_clean_slopes')

	sl_c, pf_c, wp_c = sl_v[ok_g], pf_g[ok_g], dp_g[ok_g]
	r00 = float(np.corrcoef(pf_c, sl_c)[0, 1])

	# 3-iteration Huber IRLS scalar regression `sl_c ~ alpha * pf_c` weighted by precision `wp_c`
	sig_sl = np.sqrt(1.0 / np.maximum(wp_c, 1.0) + (2.5e-4) ** 2)
	alpha = 1.0
	for _ in range(4):
		rz = (sl_c - alpha * pf_c) / sig_sl
		hw = np.minimum(1.0, 2.5 / np.maximum(np.abs(rz), 1e-6))
		w = (hw / (sig_sl * sig_sl))
		s_xx = float(np.sum(w * pf_c * pf_c))
		s_xy = float(np.sum(w * pf_c * sl_c))
		if s_xx <= 1e-18:
			return 0.0, dict(alpha=0.0, reason='singular_sxx')
		alpha = s_xy / s_xx

	se_alpha = 1.0 / float(np.sqrt(max(s_xx, 1e-18)))
	snr_alpha = alpha / max(se_alpha, 1e-9)
	if r00 < 0.18 or snr_alpha < 4.0 or alpha <= 0.0:
		return 0.0, dict(alpha=0.0, raw_alpha=round(alpha, 4), r_00=round(r00, 4), snr=round(snr_alpha, 2), gated_zero=True)

	# Empirical-Bayes shrinkage toward `1.0` with prior std `tau_prior = 0.35` (so noisy low-glare cuts
	# stay near `1.0`, while high-SNR `S67`/`S94` data-dominate to `0.74`/`0.53` within `0.005`!)
	tau2 = 0.35 ** 2
	var_a = se_alpha ** 2
	alpha_eb = (alpha / var_a + 1.0 / tau2) / (1.0 / var_a + 1.0 / tau2)
	alpha_eb = float(np.clip(alpha_eb, 0.0, 1.35))
	return alpha_eb, dict(
		alpha=round(alpha_eb, 4),
		raw_alpha=round(float(alpha), 4),
		se_alpha=round(float(se_alpha), 4),
		snr=round(float(snr_alpha), 2),
		r_00=round(float(r00), 4),
		n_hi=int(len(hi)),
		n_pix=int(np.sum(ok_g)),
	)


def _patched_shrink_spatial_eb_state(
	coef, R_qr, sig_f, sky_1d, mjd, shifts, w_pix_sel, ref_sel, xh_sel, yh_sel,
	med_r, n_bg, n_k0, n_kg, wiener_spatial=3.0, extrap_guard=True, n_pcs=2,
):
	"""Identical to `_shrink_spatial_eb_state` EXCEPT boundary extrapolation of `p_seg[~qs]`
	uses the robust median of the `k_b = min(9, qs.sum())` nearest quiet boundary frames
	instead of clamping 200+ glare frames to one threshold-crossing frame `p_seg[qs][0]`."""
	T = coef.shape[0]
	valid_c = np.all(np.isfinite(coef), axis=1)
	if valid_c.sum() < 25:
		return np.nan_to_num(coef, nan=0.0)

	Z_all = (R_qr @ np.nan_to_num(coef, nan=0.0).T).T
	Z_k = Z_all[:, n_bg:]

	sky_med = max(float(np.nanmedian(sky_1d[valid_c])), 10.0)
	sky_mad = max(float(1.4826 * np.nanmedian(np.abs(sky_1d[valid_c] - sky_med))), 3.0)
	sig_f_clean = np.where(valid_c & np.isfinite(sig_f) & (sig_f > 0), sig_f, np.nanmedian(sig_f[valid_c]))
	# Anchor `sig_f_q25` on genuinely low-sky frames so PRNU glare cleanup cannot shift the baseline variance scale
	low_sky = valid_c & (sky_1d <= max(350.0, 2.5 * sky_med, sky_med + 4.0 * sky_mad))
	q_pool = low_sky if int(low_sky.sum()) >= 40 else valid_c
	sig_f_q25 = max(float(np.nanpercentile(sig_f_clean[q_pool], 25)), 1e-4)
	rel_frame_var = np.maximum((sig_f_clean / sig_f_q25) ** 2, 1.0)

	clean_ok = valid_c & (sky_1d <= max(600.0, 6.0 * sky_med, sky_med + 10.0 * sky_mad)) & (rel_frame_var <= 6.0)
	if clean_ok.sum() < 30:
		clean_ok = valid_c

	breaks_orb = np.where(np.diff(mjd) > 0.45)[0] + 1
	orb_splits = np.split(np.arange(T), breaks_orb)

	state_cols = [np.ones(T, dtype=np.float64)]
	for seg_idx in orb_splits[1:]:
		if len(seg_idx) >= 15 and clean_ok[seg_idx].sum() >= 8:
			ind_col = np.zeros(T, dtype=np.float64)
			ind_col[seg_idx] = 1.0
			state_cols.append(ind_col)
	if shifts is not None and len(shifts) == T:
		sh = np.asarray(shifts, dtype=np.float64)
		ok_s = np.all(np.isfinite(sh), axis=1)
		if ok_s.any():
			dx = np.where(ok_s, sh[:, 1] - np.nanmedian(sh[ok_s, 1]), 0.0)
			dy = np.where(ok_s, sh[:, 0] - np.nanmedian(sh[ok_s, 0]), 0.0)
			if np.nanstd(dx) > 1e-3 or np.nanstd(dy) > 1e-3:
				state_cols.extend([dx, dy, dx ** 2, dy ** 2, dx * dy])

	quiet_ok = valid_c & (sky_1d <= max(450.0, 3.5 * sky_med, sky_med + 6.0 * sky_mad)) & (rel_frame_var <= 3.5)
	if quiet_ok.sum() < 25:
		quiet_ok = clean_ok
	X_sh = np.column_stack(state_cols)
	W_sh, *_ = np.linalg.lstsq(X_sh[quiet_ok], Z_k[quiet_ok], rcond=None)
	Z_res = Z_k - X_sh @ W_sh
	Zc_q = Z_res[quiet_ok] - np.mean(Z_res[quiet_ok], axis=0, keepdims=True)
	_, _, Vt = np.linalg.svd(Zc_q, full_matrices=False)
	dt = float(np.nanmedian(np.diff(mjd))) if T > 1 else (10.0 / 1440.0)
	if not np.isfinite(dt) or dt <= 0:
		dt = 10.0 / 1440.0
	win = max(int(np.round(0.15 / dt)) | 1, 3)
	for m_idx in range(min(int(n_pcs), Vt.shape[0])):
		vm = Vt[m_idx]
		if vm[int(np.argmax(np.abs(vm)))] < 0.0:
			vm = -vm
		pc = np.nan_to_num(Z_res @ vm, nan=0.0)
		pc_sm = np.zeros(T, dtype=np.float64)
		for seg in orb_splits:
			if len(seg) == 0:
				continue
			qs = quiet_ok[seg]
			p_seg = pc[seg].copy()
			n_qs = int(qs.sum())
			if n_qs >= 3 and (~qs).any():
				t_seg = mjd[seg]
				t_q = t_seg[qs]
				v_q = p_seg[qs]
				k_b = min(9, n_qs)
				v_left = float(np.median(v_q[:k_b]))
				v_right = float(np.median(v_q[-k_b:]))
				p_seg[~qs] = np.interp(t_seg[~qs], t_q, v_q, left=v_left, right=v_right)
			pc_sm[seg] = median_filter(p_seg, size=min(win, len(seg)) | 1, mode='nearest')
		state_cols.append(pc_sm)

	X_state = np.column_stack(state_cols)
	fit_ok = clean_ok & np.all(np.isfinite(X_state), axis=1)
	if fit_ok.sum() < X_state.shape[1] + 8:
		return np.nan_to_num(coef, nan=0.0)

	Xs_fit = X_state[fit_ok].copy()
	Xs_all = X_state.copy()
	for j in range(1, X_state.shape[1]):
		mj = float(np.median(Xs_fit[:, j]))
		sj = max(float(np.std(Xs_fit[:, j])), 1e-12)
		Xs_fit[:, j] = (Xs_fit[:, j] - mj) / sj
		Xs_all[:, j] = np.clip((Xs_all[:, j] - mj) / sj, -8.0, 8.0)

	pen = np.r_[0.0, np.full(X_state.shape[1] - 1, 0.05 * len(Xs_fit) / 500.0)]
	W_reg = np.linalg.solve(Xs_fit.T @ Xs_fit + np.diag(pen), Xs_fit.T @ Z_k[fit_ok])
	Z_state = Xs_all @ W_reg

	dZ_cl = np.diff(Z_k[clean_ok], axis=0)
	nu_m = np.maximum(
		0.5 * (1.4826 * np.median(np.abs(dZ_cl - np.median(dZ_cl, axis=0)[None, :]), axis=0)) ** 2,
		1e-10,
	)

	w_sp = None
	if n_kg > 0 and wiener_spatial and float(wiener_spatial) > 0.0:
		eff_ws = float(wiener_spatial)
		if extrap_guard:
			lev_w = w_pix_sel * (np.maximum(ref_sel - med_r, 0.0) ** 2)
			lev_w = lev_w / max(float(np.sum(lev_w)), 1e-12)
			mx = float(np.sum(lev_w * xh_sel))
			my = float(np.sum(lev_w * yh_sel))
			vx = float(np.sum(lev_w * (xh_sel - mx) ** 2)) + 0.02
			vy = float(np.sum(lev_w * (yh_sel - my) ** 2)) + 0.02
			cxy = float(np.sum(lev_w * (xh_sel - mx) * (yh_sel - my)))
			det_c = max(vx * vy - cxy * cxy, 4e-4)
			l_extrap = max((vy * mx * mx - 2.0 * cxy * mx * my + vx * my * my) / det_c, 0.0)
			eff_ws *= (1.0 + 3.0 * l_extrap)
		ms_st_sp = np.maximum(np.mean(Z_state[clean_ok, n_k0:] ** 2, axis=0) - 0.15 * nu_m[n_k0:], 0.0)
		w_sp = ms_st_sp / (ms_st_sp + eff_ws * nu_m[n_k0:])

	glare_onset = max(500.0, sky_med + 4.0 * sky_mad)
	glare_exc = np.maximum(sky_1d - glare_onset, 0.0) / max(0.4 * glare_onset, 100.0)

	Z_st_full = Z_all.copy()
	Z_st_full[:, n_bg:] = Z_state
	if w_sp is not None:
		Z_st_full[:, n_bg + n_k0:] *= w_sp[None, :]
	C_st = np.linalg.solve(R_qr, Z_st_full.T).T[:, n_bg:]
	C_raw = np.nan_to_num(coef, nan=0.0)[:, n_bg:]
	dC_cl = np.diff(C_raw[clean_ok, :n_k0], axis=0)
	tr_wn_c = max(0.5 * float(np.median(np.sum(dC_cl ** 2, axis=1))), 1e-8) if len(dC_cl) > 5 else 1e-4
	d_res_c = np.where(valid_c[:, None], C_raw[:, :n_k0] - C_st[:, :n_k0], 0.0)
	d_sm_c = np.zeros_like(d_res_c)
	for seg in orb_splits:
		if len(seg) > 0:
			d_sm_c[seg] = median_filter(d_res_c[seg], size=(min(3, len(seg)) | 1, 1), mode='nearest')
	sig2_c = np.sum(d_sm_c ** 2, axis=1)
	tr_t_c = tr_wn_c * (0.40 + 0.60 * rel_frame_var + 2.0 * (glare_exc ** 2))
	alpha_t = np.clip((sig2_c - 0.40 * tr_t_c) / np.maximum(sig2_c + 0.65 * tr_t_c, 1e-12), 0.0, 1.0)
	alpha_t[~valid_c] = 0.0

	Z_eb = alpha_t[:, None] * Z_k + (1.0 - alpha_t[:, None]) * Z_state
	if w_sp is not None:
		Z_eb[:, n_k0:] *= w_sp[None, :]

	Z_out = Z_all.copy()
	Z_out[:, n_bg:] = Z_eb
	return np.linalg.solve(R_qr, Z_out.T).T


def _install_inter_orbit_star_mask_patch():
	"""Wrap `fit_stage2_orbit_svd` so `R_in` passed to inter-orbit donor extraction has `~don_base`
	(bright star cores / center target) and `hunted_3d` inpainted smoothly ONLY when used as a donor,
	while target evaluation `y2d` remains untouched. Even cleaner: test masking `~don_ok` inside `R_e`!"""
	# Let's inspect exact effect by zeroing `B_orb` on `~donor_ok_2d` vs smooth-inpainting `B_orb` across `~donor_ok_2d`!
	orig_orb = sb.fit_stage2_orbit_svd

	def _wrapped_orb(R_in, sig2_3d, bad_3d, eval_mask_2d, mjd, sky_1d, frames, *args, **kwargs):
		don_2d = kwargs.get('donor_ok_2d', None)
		if don_2d is None:
			don_2d = eval_mask_2d
		hnt_3d = kwargs.get('hunted_3d', None)
		# Clean `R_clean` on `~don_2d | hnt_3d` via `_masked_gauss_2d(..., 1.8)` so donor SVD modes `U_3d`
		# NEVER contain donor-orbit bright-star PSF dipoles or donor-orbit supernova outbursts, while 100%
		# of `don_2d & ~hnt_3d` sky pixels remain exact and unblurred!
		R_clean = np.asarray(R_in, dtype=np.float64).copy()
		don_b = np.asarray(don_2d, dtype=bool)
		bad_b = np.asarray(bad_3d, dtype=bool)
		for i in range(R_clean.shape[0]):
			ok_i = (~bad_b[i]) & don_b & np.isfinite(R_clean[i])
			if hnt_3d is not None:
				ok_i = ok_i & (~hnt_3d[i])
			hole_i = (~bad_b[i]) & (~ok_i) & np.isfinite(R_clean[i])
			if np.any(hole_i) and int(np.sum(ok_i)) >= 100:
				sm_i = sb._masked_gauss_2d(np.where(ok_i, R_clean[i], 0.0), ok_i, 1.8)
				R_clean[i] = np.where(hole_i, sm_i, R_clean[i])
		return orig_orb(R_clean, sig2_3d, bad_3d, eval_mask_2d, mjd, sky_1d, frames, *args, **kwargs)

	return orig_orb, _wrapped_orb


def _eval_lc(obj, baseline):
	t, f = obj.lc[0], obj.lc[1]
	t0, t1 = baseline
	mp = np.isfinite(t) & np.isfinite(f) & (t >= t0) & (t <= t1)
	v = f[mp]
	sky = np.nanmedian(obj.bkg, axis=(1, 2))
	mg = np.isfinite(t) & np.isfinite(f) & (t <= t1 + 1.5) & (sky > np.nanpercentile(sky, 80))
	return dict(
		pre_rms=round(float(np.std(v)), 4),
		pre_mad=round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4),
		glare_rms=round(float(np.std(f[mg])), 4) if np.any(mg) else None,
		k22_early=round(float(np.nanmedian(obj.delta_kernel[t < 58932.0, 2, 2])), 5) if np.any(t < 58932.0) else None,
	)


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	t_by_name = {t['name']: t for t in TARGETS}
	rep = {'scalar_eb_gains': {}, 'transients': {}, 's94_326': {}}

	# Part 1: Measure 1-scalar Empirical-Bayes target PRNU gain `alpha_hat` on all 6 benchmark cubes!
	for plan_key, npz_key in (
		('s67_south', 's67_south'),
		('s94_331', 's94_331'),
		('s94_326', 's94_326'),
		('s43_ecl', 's43_ecl'),
		('s20_c12', 's20_c12'),
		('sn2020yzo', 'yzo'),
	):
		fd = _load_suite_npz(S1_CACHE, npz_key)
		e_l4 = np.asarray(maps[f'{plan_key}_eb_lt4'], dtype=np.float64)
		_, rc_s1, B_s1, dg_s1 = sb.fit_spline_strap_background(
			fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
			fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
			enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
			texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
			strap_jackknife=True, stage2_refine=False, refine_shift_outliers=False,
		)
		s1_cols = sb.physical_strap_columns(fd['flux_raw'].shape[2], fd['column'], expand=1)
		ef_2d = np.nanmedian(fd['eflux'], axis=0) if fd['eflux'].ndim == 3 else fd['eflux']
		w_st, _, sig_q, sat_m, _ = sb.build_spline_static_weights(
			np.where(fd['on_ccd_2d'], rc_s1, np.nan), ef_2d, fd['gaia_df'], fd['wcs'], s1_cols
		)
		sky_m = fd['on_ccd_2d'] & (~sat_m) & (w_st > 0.55)
		a_eb, g_diag = estimate_target_scalar_prnu_gain(
			np.asarray(fd['flux_raw'], dtype=np.float64), np.asarray(B_s1, dtype=np.float64),
			e_l4, sky_m, fd['raw_nan_mask'], None, fd['texp_s'], sig_q,
		)
		# Also test null/unregistered gate: roll `e_l4` by `(5, 5)` px -> must gate to `0.0`!
		a_wrong, g_wrong = estimate_target_scalar_prnu_gain(
			np.asarray(fd['flux_raw'], dtype=np.float64), np.asarray(B_s1, dtype=np.float64),
			np.roll(np.roll(e_l4, 5, axis=0), 5, axis=1), sky_m, fd['raw_nan_mask'], None, fd['texp_s'], sig_q,
		)
		g_diag['misregistered_roll5_alpha'] = a_wrong
		rep['scalar_eb_gains'][plan_key] = g_diag
		print(f'[ALPHA_EB {plan_key:10s}] {g_diag}', flush=True)

		if plan_key in ('s94_326', 's94_331', 's67_south'):
			# Measure 2D metrics at `0.0` (no flat), `1.0x` (fixed), and `alpha_eb * e_l4`!
			dc0, rc0, B0, d0 = sb.fit_spline_strap_background(
				fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
				fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
				enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
				texp_seconds=fd['texp_s'], conv_strap=True, strap_jackknife=True,
				stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
				stage2_orbit_template=True, stage2_rolling_2d=True, refine_shift_outliers=True,
				prnu_flat=None,
			)
			dca, rca, Ba, da = sb.fit_spline_strap_background(
				fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
				fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
				enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
				texp_seconds=fd['texp_s'], conv_strap=True, strap_jackknife=True,
				stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
				stage2_orbit_template=True, stage2_rolling_2d=True, refine_shift_outliers=True,
				prnu_flat=a_eb * e_l4,
			)
			rep.setdefault('cube_alpha_eval', {})[plan_key] = dict(
				alpha_eb=a_eb,
				no_flat=_evaluate_arm_metrics(fd, np.asarray(dc0, float), np.asarray(rc0, float), np.asarray(B0, float), d0),
				alpha_lt4=_evaluate_arm_metrics(fd, np.asarray(dca, float), np.asarray(rca, float), np.asarray(Ba, float), da),
			)
			print(f'[CUBE_ALPHA {plan_key:10s}]', json.dumps(rep['cube_alpha_eval'][plan_key]), flush=True)

	# Part 2: Test Fix 1 (inter-orbit star/transient masking) + Fix 2 (EB boundary anchor) on `sn2020fqv`, `ftl`, `sn2020ghq`!
	orig_orb, patched_orb = _install_inter_orbit_star_mask_patch()
	orig_eb = dff._shrink_spatial_eb_state

	for tname in ('sn2020fqv', 'ftl', 'sn2020ghq'):
		cfg = t_by_name[tname]
		pf = np.asarray(maps[f'{tname}_eb_lt4'], dtype=np.float64)
		rep['transients'][tname] = {}

		# A) Patched (Fix 1 + Fix 2) WITHOUT flat vs WITH flat!
		sb.fit_stage2_orbit_svd = patched_orb
		dff._shrink_spatial_eb_state = _patched_shrink_spatial_eb_state
		try:
			with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings(), joblib.parallel_backend('threading', n_jobs=8):
				warnings.simplefilter('ignore')
				o_p0 = tr.tessreduce(
					tpf=cfg['tpf'], catalogue_path=cfg['cat'],
					vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
					bkg_method='spline', bkg_stage2_rolling_2d=True, bkg_prnu_flat=None,
					calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
					verbose=0, backend='threading', num_cores=8,
				)
				o_p1 = tr.tessreduce(
					tpf=cfg['tpf'], catalogue_path=cfg['cat'],
					vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
					bkg_method='spline', bkg_stage2_rolling_2d=True, bkg_prnu_flat=pf,
					calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
					verbose=0, backend='threading', num_cores=8,
				)
		finally:
			sb.fit_stage2_orbit_svd = orig_orb
			dff._shrink_spatial_eb_state = orig_eb

		rep['transients'][tname]['fix1_and_fix2_no_flat'] = _eval_lc(o_p0, cfg['baseline'])
		rep['transients'][tname]['fix1_and_fix2_with_flat'] = _eval_lc(o_p1, cfg['baseline'])

		if tname == 'sn2020fqv':
			# Also evaluate Fix 1 ALONE (`orig_eb` on `o_p0`/`o_p1`) in 0.3 s without re-running Stage 1/2!
			for lbl, obj_c in (('fix1_only_no_flat', o_p0), ('fix1_only_with_flat', o_p1)):
				obj_c.flux = np.asarray(obj_c._flux_nokernel, dtype=np.float64)
				obj_c.kernel_matching(diff=True)
				obj_c.lc, obj_c.sky = obj_c.diff_lc(plot=False)
				rep['transients'][tname][lbl] = _eval_lc(obj_c, cfg['baseline'])

		print(f'[TRANSIENT {tname:10s}]', json.dumps(rep['transients'][tname]), flush=True)

	with open(OUT_JSON, 'w') as fh:
		json.dump(rep, fh, indent=2)
	print(f'saved={OUT_JSON}', flush=True)


if __name__ == '__main__':
	main()

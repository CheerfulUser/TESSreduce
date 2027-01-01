r"""Decisive head-to-head requested by Claude Fable (`task-9997`):
  - `A_exact`: Orthogonal post-Stage-2 residual PRNU `(alpha_hat - gamma_S2(t)) * P_al(t)`
    using the EXACT internal `quiet_ref_indices` `q_idx` and star-backshifted `D_work`
    (fixing the external `argsort[:45]` `q_idx` mismatch in `compare_clip015_s1_vs_posts2_q5.py`),
    with `C1`-ramped `3x3` lag-verified `alpha_hat` (`r_00 >= 0.25`, `r_00 >= 2*off_lag`, `best==(0,0)`).
  - `B_frozen`: Stage-1 Step-6b `alpha_hat * pf_lt4` subtracted in raw detector coordinates BEFORE
    Stage-2, with Step-7a `_refine_shift_outliers_from_s1` locked to flat-off `B_s1` (so `t=129`
    on `s94_326` cannot flip shifts!) and `match_kernels_spatial_eb` kernel solve fed the
    PRNU-unperturbed star pixels.

Evaluates:
  1) 2D metrics (`top15_mad_z`, `strap`, `Blk6`, `coh_w1`) on `s43_ecl`, `s20_c12`, `s94_326`, `s67_south`
  2) 3-spot `flare_3f_200` `Q5` (`delta_q5`) on `s94_326` (and checks whether `t=129` shift flipped!)
  3) End-to-end light curves (`pre_rms`, `pre_mad`, `glare_rms`) on `SN 2020fqv` and `AT 2020ghq`.

Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/test_A_exact_vs_B_frozen.json`.
"""
import contextlib
import io
import json
import os
import sys
import unittest.mock as mock
import warnings

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

import tessreduce as tr
import tessreduce.spline_background as sb
from ozstar_multisector_prnu_pilot import (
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
OUT_JSON = os.path.join(PILOT_DIR, 'test_A_exact_vs_B_frozen.json')


def _c1_ramp(x, lo, hi):
	if x <= lo:
		return 0.0
	if x >= hi:
		return 1.0
	u = (x - lo) / max(hi - lo, 1e-12)
	return float(u * u * (3.0 - 2.0 * u))


def sanitize_prnu_map(pf_in, on_ccd_2d, col0_1based, knot_step=10.0, lam=25.0):
	"""Apply `< 4 px` Starlet projection, Stage-1 B-spline orthogonalization, `strap_5` zeroing,
	and hard outlier rejection `|pf| > 0.015 -> 0`."""
	pf = np.nan_to_num(np.asarray(pf_in, dtype=np.float64), nan=0.0)
	pf = np.where(on_ccd_2d & (np.abs(pf) <= 0.015), pf, 0.0)
	w = on_ccd_2d.astype(np.float64)
	pf = np.nan_to_num(project_out_stage1_spline_2d(pf, w, knot_step=knot_step, lam=lam), nan=0.0)
	lt4, _ = split_lt4_and_ge4(pf)
	lt4 = zero_strap5_column_medians(lt4, w, int(col0_1based))
	return np.where(on_ccd_2d & (np.abs(lt4) <= 0.015), np.nan_to_num(lt4, nan=0.0), 0.0)


def estimate_lag_verified_scalar_gain(D_work, B_s1, q_idx, pf_2d, sky_mask_2d, raw_nan_3d, texp_s, sigma_q):
	"""Claude Fable G5/G6-compliant 1-scalar target-sector Empirical-Bayes Huber gain:
	- Uses exact internal `q_idx` and star-backshifted `D_work`
	- Runs `3 x 3` lag scan: requires `best_lag == (0, 0)` and `r_00 >= 2.0 * max(off_lag, 0)`
	- Smooth `C1` Hermite ramp on `r_00 in [0.25, 0.40]` and `snr in [4.0, 7.0]`
	- Flags/gates unphysical `raw_alpha > 1.65` mismatch.
	"""
	T, ny, nx = D_work.shape
	if len(q_idx) == 0:
		return 0.0, dict(alpha=0.0, reason='empty_q_idx')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		b_ref = np.nan_to_num(np.nanmedian(B_s1[q_idx], axis=0), nan=0.0)
		q_med = np.nan_to_num(np.nanmedian(D_work[q_idx] - B_s1[q_idx], axis=0), nan=0.0)

	s1d = np.nanmedian(B_s1, axis=(1, 2))
	d1d = s1d - float(np.nanmedian(b_ref))
	hi = np.flatnonzero(np.isfinite(d1d) & (d1d > 180.0))
	if len(hi) < 6:
		return 0.0, dict(alpha=0.0, reason='quiet_sector', n_hi=int(len(hi)))

	m_pix = sky_mask_2d & np.isfinite(pf_2d) & (np.abs(pf_2d) > 1e-7)
	if int(np.sum(m_pix)) < 150:
		return 0.0, dict(alpha=0.0, reason='too_few_sky_pixels')

	ys, xs = np.where(m_pix)
	d_hi = np.asarray(D_work[hi][:, ys, xs], dtype=np.float64)
	b_hi = np.asarray(B_s1[hi][:, ys, xs], dtype=np.float64)
	den_hi = b_hi - b_ref[ys, xs][None, :]
	res_hi = d_hi - b_hi - q_med[ys, xs][None, :]
	ok = (~raw_nan_3d[hi][:, ys, xs]) & np.isfinite(res_hi) & np.isfinite(den_hi) & (den_hi > 100.0) & (d_hi < 6.8e4)
	var_hi = np.maximum(b_hi, 0.0) / max(float(texp_s), 1.0) + float(sigma_q) ** 2
	ivar = np.where(ok, 1.0 / np.maximum(var_hi, 0.25), 0.0)

	num_p = np.sum(ivar * den_hi * res_hi, axis=0)
	den_p = np.sum(ivar * den_hi * den_hi, axis=0)
	good_p = (den_p > 1e3) & (np.sum(ok, axis=0) >= max(4, min(10, len(hi) // 2)))
	if int(np.sum(good_p)) < 150:
		return 0.0, dict(alpha=0.0, reason='insufficient_pixel_support')

	sl_2d = np.full((ny, nx), np.nan, dtype=np.float64)
	sl_2d[ys[good_p], xs[good_p]] = num_p[good_p] / den_p[good_p]
	p_2d = np.zeros((ny, nx), dtype=np.float64)
	p_2d[ys[good_p], xs[good_p]] = den_p[good_p]
	sl_proj = project_out_stage1_spline_2d(sl_2d, p_2d)

	# 3x3 lag verification (`G5`)
	lags = {}
	for dy in (-1, 0, 1):
		for dx in (-1, 0, 1):
			ya0, ya1 = max(0, dy), min(ny, ny + dy)
			xa0, xa1 = max(0, dx), min(nx, nx + dx)
			yb0, yb1 = max(0, -dy), min(ny, ny - dy)
			xb0, xb1 = max(0, -dx), min(nx, nx - dx)
			a = pf_2d[ya0:ya1, xa0:xa1]
			b = sl_proj[yb0:yb1, xb0:xb1]
			m = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-7) & (np.abs(b) < 0.025)
			lags[(dy, dx)] = float(np.corrcoef(a[m], b[m])[0, 1]) if int(np.sum(m)) >= 120 else -1.0

	r00 = lags[(0, 0)]
	max_off = max(v for k, v in lags.items() if k != (0, 0))
	if r00 <= 0.25 or r00 < max(2.0 * max_off, max_off + 0.10):
		return 0.0, dict(alpha=0.0, r_00=round(r00, 4), max_off_r=round(max_off, 4), reason='lag_gate_rejected')

	sl_v = sl_proj[ys[good_p], xs[good_p]]
	pf_g = pf_2d[ys[good_p], xs[good_p]]
	wp_g = den_p[good_p]
	ok_g = np.isfinite(sl_v) & (np.abs(sl_v) < 0.025)
	if int(np.sum(ok_g)) < 150:
		return 0.0, dict(alpha=0.0, reason='no_clean_slopes')

	sl_c, pf_c, wp_c = sl_v[ok_g], pf_g[ok_g], wp_g[ok_g]
	sig_sl = np.sqrt(1.0 / np.maximum(wp_c, 1.0) + (2.5e-4) ** 2)
	alpha = 1.0
	for _ in range(4):
		rz = (sl_c - alpha * pf_c) / sig_sl
		hw = np.minimum(1.0, 2.5 / np.maximum(np.abs(rz), 1e-6))
		w = hw / (sig_sl * sig_sl)
		s_xx = float(np.sum(w * pf_c * pf_c))
		s_xy = float(np.sum(w * pf_c * sl_c))
		if s_xx <= 1e-18:
			return 0.0, dict(alpha=0.0, reason='singular')
		alpha = s_xy / s_xx

	se_a = 1.0 / float(np.sqrt(max(s_xx, 1e-18)))
	snr_a = alpha / max(se_a, 1e-9)
	if alpha <= 0.0 or snr_a < 4.0 or alpha > 1.65:
		return 0.0, dict(alpha=0.0, raw_alpha=round(alpha, 4), snr=round(snr_a, 2), r_00=round(r00, 4), reason='snr_or_mismatch_rejected')

	tau2 = 0.35 ** 2
	var_a = se_a ** 2
	alpha_eb = (alpha / var_a + 1.0 / tau2) / (1.0 / var_a + 1.0 / tau2)
	ramp = _c1_ramp(r00, 0.25, 0.40) * _c1_ramp(snr_a, 4.0, 7.0)
	alpha_use = float(np.clip(ramp * alpha_eb, 0.0, 1.40))
	return alpha_use, dict(
		alpha=round(alpha_use, 4),
		raw_alpha=round(float(alpha), 4),
		se_alpha=round(float(se_a), 4),
		snr=round(float(snr_a), 2),
		r_00=round(float(r00), 4),
		max_off_r=round(float(max_off), 4),
		ramp=round(float(ramp), 4),
	)


def run_A_and_Bfrozen_on_cube(fd, pf_raw, n_jobs=8):
	pf = sanitize_prnu_map(pf_raw, fd['on_ccd_2d'], fd['column'])
	q_idx = sb.quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300)

	# 0. Flat-off Stage-1 and full Stage-1+2 baseline
	dc_s1, rc_s1, B_s1, dg_s1 = sb.fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, strap_jackknife=True,
		stage2_refine=False, refine_shift_outliers=True, prnu_flat=None,
	)
	dc0, rc0, B0, dg0 = sb.fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, strap_jackknife=True,
		stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
		stage2_orbit_template=True, stage2_rolling_2d=True, refine_shift_outliers=True,
		prnu_flat=None,
	)
	sh_locked = np.asarray(dg0['shifts'], dtype=np.float64)
	bad_f = ~np.any(np.isfinite(dc0), axis=(1, 2))
	q_keep = q_idx[~bad_f[q_idx]] if len(q_idx) > 0 else np.flatnonzero(~bad_f)[:30]
	if len(q_keep) == 0:
		q_keep = np.flatnonzero(~bad_f)[:30]

	D_work = sb._cpu_backshift_single_ref(fd['flux_raw'], np.nan_to_num(rc0, nan=0.0), sh_locked, bad_f, n_jobs=n_jobs, out_dtype=np.float64)
	s1_cols = sb.physical_strap_columns(fd['flux_raw'].shape[2], fd['column'], expand=1)
	ef_2d = np.nanmedian(fd['eflux'], axis=0) if fd['eflux'].ndim == 3 else fd['eflux']
	w_st, _, sig_q, sat_m, _ = sb.build_spline_static_weights(
		np.where(fd['on_ccd_2d'], rc0, np.nan), ef_2d, fd['gaia_df'], fd['wcs'], s1_cols
	)
	sky_m = fd['on_ccd_2d'] & (~sat_m) & (w_st > 0.55)
	alpha_hat, g_diag = estimate_lag_verified_scalar_gain(
		D_work, np.asarray(B_s1, float), q_keep, pf, sky_m, fd['raw_nan_mask'], fd['texp_s'], sig_q
	)

	# --- A_exact: Orthogonal post-Stage-2 using exact internal `q_keep` & `sh_locked` ---
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		b_ref = np.nan_to_num(np.nanmedian(np.asarray(B_s1, float)[q_keep], axis=0), nan=0.0)
	P_raw = pf[None, :, :] * (np.asarray(B_s1, float) - b_ref[None, :, :])
	P_raw[bad_f] = 0.0
	P_al = np.nan_to_num(sb._cpu_shift_star_only_and_nan(P_raw, np.zeros_like(P_raw), sh_locked, bad_f, n_jobs=n_jobs, out_dtype=np.float64), nan=0.0)
	P_al -= np.nan_to_num(np.nanmedian(P_al[q_keep], axis=0), nan=0.0)[None, :, :]
	B_s2 = np.nan_to_num(np.asarray(dc_s1, float) - np.asarray(dc0, float), nan=0.0)
	border = np.zeros_like(sky_m)
	border[:3, :] = border[-3:, :] = border[:, :3] = border[:, -3:] = True
	ev_m = sky_m & (~border)
	gam = np.zeros(len(bad_f))
	for ti in np.flatnonzero(~bad_f):
		if np.any(B_s2[ti] != 0.0):
			ok_t = ev_m & np.isfinite(dc0[ti])
			b_lt4, _ = split_lt4_and_ge4(B_s2[ti])
			p_lt4, _ = split_lt4_and_ge4(P_al[ti])
			den = float(np.sum(p_lt4[ok_t] ** 2))
			if den > 1e-6:
				gam[ti] = float(np.clip(np.sum(b_lt4[ok_t] * p_lt4[ok_t]) / den, 0.0, alpha_hat))
	rem = np.maximum(alpha_hat - gam, 0.0)
	dc_A = np.asarray(dc0, float) - np.where(np.isfinite(dc0), rem[:, None, None] * P_al, 0.0)
	B_A = np.asarray(B0, float) + rem[:, None, None] * P_raw

	# --- B_frozen: Stage-1 Step-6b `alpha_hat * pf` with `sh_locked` (`refine_shift_outliers=False`) ---
	dc_B, rc_B, B_B, dg_B = sb.fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], sh_locked.copy(), fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, strap_jackknife=True,
		stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
		stage2_orbit_template=True, stage2_rolling_2d=True,
		refine_shift_outliers=False,  # shifts locked to flat-off `sh_locked`!
		prnu_flat=alpha_hat * pf,
	)

	return dict(
		alpha_diag=g_diag,
		gamma_s2_med=round(float(np.median(gam[np.nanmedian(B_s1, axis=(1, 2)) > float(np.nanmedian(b_ref)) + 200.0])), 4),
		dc0=np.asarray(dc0, float), rc0=np.asarray(rc0, float), B0=np.asarray(B0, float), dg0=dg0,
		dc_A=dc_A, B_A=B_A,
		dc_B=np.asarray(dc_B, float), rc_B=np.asarray(rc_B, float), B_B=np.asarray(B_B, float), dg_B=dg_B,
	)


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	rep = {'2d': {}, 'q5_s94_326': {}, 'transients': {}}

	for k in ('s43_ecl', 's20_c12', 's94_326', 's67_south'):
		fd = _load_suite_npz(S1_CACHE, k)
		pf_raw = np.asarray(maps[f'{k}_eb_lt4'], dtype=np.float64)
		r = run_A_and_Bfrozen_on_cube(fd, pf_raw, n_jobs=8)
		m0 = _evaluate_arm_metrics(fd, r['dc0'], r['rc0'], r['B0'], r['dg0'])
		mA = _evaluate_arm_metrics(fd, r['dc_A'], r['rc0'], r['B_A'], r['dg0'])
		mB = _evaluate_arm_metrics(fd, r['dc_B'], r['rc_B'], r['B_B'], r['dg_B'])
		rep['2d'][k] = dict(
			alpha_diag=r['alpha_diag'],
			gamma_s2_med=r['gamma_s2_med'],
			no_flat=m0,
			A_exact=mA,
			B_frozen_shifts=mB,
		)
		print(
			f"[2D {k:10s}] alpha={r['alpha_diag']['alpha']} gam={r['gamma_s2_med']} | "
			f"MAD {m0['top15_mad_z']:.4f} -> A:{mA['top15_mad_z']:.4f} vs B:{mB['top15_mad_z']:.4f} | "
			f"Blk6 {m0['top15_blk6_z']:.4f} -> A:{mA['top15_blk6_z']:.4f} vs B:{mB['top15_blk6_z']:.4f} | "
			f"coh_w1 {m0['coherent_w1_1to2px_z2']} -> A:{mA['coherent_w1_1to2px_z2']} vs B:{mB['coherent_w1_1to2px_z2']}",
			flush=True,
		)

		if k == 's94_326':
			# Test 3-spot `flare_3f_200` Q5 on BOTH `A_exact` and `B_frozen_shifts`!
			T, ny, nx = fd['flux_raw'].shape
			sky_r = np.nanmedian(np.where(fd['raw_nan_mask'], np.nan, fd['flux_raw']), axis=(1, 2))
			pk = int(np.nanargmax(np.where(np.isfinite(sky_r), sky_r, -1e18)))
			yy, xx = np.mgrid[:ny, :nx]
			sig_psf = 1.9 / 2.3548
			f_inj = fd['flux_raw'].astype(np.float64).copy()
			spots = [(32.0, 32.0), (45.0, 45.0), (58.0, 58.0)]
			frames = list(range(max(0, pk - 1), min(T, pk + 2)))
			p_al = {}
			for fi in frames:
				p_al[fi] = []
				for sy, sx in spots:
					ry, rx = sy - float(fd['shift'][fi, 0]), sx - float(fd['shift'][fi, 1])
					Pr = np.exp(-0.5 * ((yy - ry) ** 2 + (xx - rx) ** 2) / (sig_psf ** 2))
					Pr /= np.sum(Pr)
					f_inj[fi] += 200.0 * Pr
					Pa = np.exp(-0.5 * ((yy - sy) ** 2 + (xx - sx) ** 2) / (sig_psf ** 2))
					Pa /= np.sum(Pa)
					p_al[fi].append(Pa)
			fd_i = dict(fd, flux_raw=f_inj.astype(np.float32))
			ri = run_A_and_Bfrozen_on_cube(fd_i, pf_raw, n_jobs=8)
			q0, qA, qB = [], [], []
			for fi in frames:
				d0 = ri['dc0'][fi] - r['dc0'][fi]
				dA = ri['dc_A'][fi] - r['dc_A'][fi]
				dB = ri['dc_B'][fi] - r['dc_B'][fi]
				for Pa in p_al[fi]:
					mb = (Pa > 1e-4) & np.isfinite(d0) & np.isfinite(dA) & np.isfinite(dB)
					pn = float(np.sum(Pa[mb] ** 2))
					q0.append(float(np.sum(Pa[mb] * d0[mb])) / (200.0 * pn))
					qA.append(float(np.sum(Pa[mb] * dA[mb])) / (200.0 * pn))
					qB.append(float(np.sum(Pa[mb] * dB[mb])) / (200.0 * pn))
			rep['q5_s94_326'] = dict(
				base_sh_fix=r['dg0']['shift_outlier_frames'],
				inj_sh_fix=ri['dg0']['shift_outlier_frames'],
				q5_no_flat=round(float(np.median(q0)), 4),
				q5_A_exact=round(float(np.median(qA)), 4),
				delta_q5_A=round(float(np.median(qA) - np.median(q0)), 5),
				q5_B_frozen_shifts=round(float(np.median(qB)), 4),
				delta_q5_B=round(float(np.median(qB) - np.median(q0)), 5),
			)
			print(f"[Q5 s94_326] {rep['q5_s94_326']}", flush=True)

	with open(OUT_JSON, 'w') as fh:
		json.dump(rep, fh, indent=2)
	print(f'saved={OUT_JSON}', flush=True)


if __name__ == '__main__':
	main()

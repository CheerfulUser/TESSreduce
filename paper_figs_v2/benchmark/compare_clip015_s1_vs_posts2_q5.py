r"""Compare `np.clip(pf_lt4, -0.015, 0.015)` (`1.5%` soft clamp vs `0.5%` hard zeroing)
between:
  A) `Orthogonal Post-Stage-2` (`(alpha_hat - gamma_S2(t)) * P_al(t)`): exact `|\Delta Q5| <= 2e-4`
  B) `Stage-1 Step-6b` (`alpha_hat * pf_lt4` before Stage-2, with `_refine_shift_outliers_from_s1`
     locked to flat-off `B_s1`)
on `s43_ecl`, `s20_c12`, `s94_331`, and `s94_326` (2D + 3-spot `Q5`).
 Also checks star-backshifted `D_work` `alpha_hat` on `sn2020ghq` and `sn2020fqv`.

Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/compare_clip015_s1_vs_posts2.json`.
"""
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

import tessreduce.spline_background as sb
from ozstar_multisector_prnu_pilot import (
	_evaluate_arm_metrics,
	_load_suite_npz,
	project_out_stage1_spline_2d,
	split_lt4_and_ge4,
	zero_strap5_column_medians,
)
from test_orbit_star_mask_and_eb_boundary import estimate_target_scalar_prnu_gain

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')
PILOT_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'compare_clip015_s1_vs_posts2.json')


def prep_lt4_clip(pf_in, on_ccd_2d, col0_1based, clip_lim=0.015):
	pf = np.clip(np.nan_to_num(np.asarray(pf_in, dtype=np.float64), nan=0.0), -clip_lim, clip_lim)
	pf = np.where(on_ccd_2d, pf, 0.0)
	w = on_ccd_2d.astype(np.float64)
	pf = np.nan_to_num(project_out_stage1_spline_2d(pf, w), nan=0.0)
	lt4, _ = split_lt4_and_ge4(pf)
	lt4 = zero_strap5_column_medians(lt4, w, int(col0_1based))
	return np.where(on_ccd_2d, np.clip(np.nan_to_num(lt4, nan=0.0), -clip_lim, clip_lim), 0.0)


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	rep = {'2d_comparison': {}, 's94_326_q5_stage1_alpha': {}}

	for plan_key in ('s43_ecl', 's20_c12', 's94_331', 's94_326'):
		fd = _load_suite_npz(S1_CACHE, plan_key)
		pf_raw = np.asarray(maps[f'{plan_key}_eb_lt4'], dtype=np.float64)
		n_gt_005 = int(np.sum(np.abs(pf_raw) > 0.005))
		max_abs_pct = round(float(100.0 * np.max(np.abs(pf_raw))), 4)
		pf = prep_lt4_clip(pf_raw, fd['on_ccd_2d'], fd['column'], clip_lim=0.015)

		dc_s1, rc_s1, B_s1, dg_s1 = sb.fit_spline_strap_background(
			fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
			fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
			enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
			texp_seconds=fd['texp_s'], conv_strap=True, strap_jackknife=True,
			stage2_refine=False, refine_shift_outliers=True, prnu_flat=None,
		)
		dc0, rc0, B0, dg0 = sb.fit_spline_strap_background(
			fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
			fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
			enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
			texp_seconds=fd['texp_s'], conv_strap=True, strap_jackknife=True,
			stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
			stage2_orbit_template=True, stage2_rolling_2d=True, refine_shift_outliers=True,
			prnu_flat=None,
		)
		# Use back-shifted star-subtracted `D_work` so pointing shifts never bias `alpha_hat`!
		sh_arr = np.asarray(dg0['shifts'], dtype=np.float64)
		bad_f = ~np.any(np.isfinite(dc0), axis=(1, 2))
		D_work = sb._cpu_backshift_single_ref(fd['flux_raw'], np.nan_to_num(rc0, nan=0.0), sh_arr, bad_f, n_jobs=8, out_dtype=np.float64)

		s1_cols = sb.physical_strap_columns(fd['flux_raw'].shape[2], fd['column'], expand=1)
		ef_2d = np.nanmedian(fd['eflux'], axis=0) if fd['eflux'].ndim == 3 else fd['eflux']
		w_st, _, sig_q, sat_m, _ = sb.build_spline_static_weights(
			np.where(fd['on_ccd_2d'], rc0, np.nan), ef_2d, fd['gaia_df'], fd['wcs'], s1_cols
		)
		sky_m = fd['on_ccd_2d'] & (~sat_m) & (w_st > 0.55)
		alpha_hat, g_diag = estimate_target_scalar_prnu_gain(
			D_work, np.asarray(B_s1, float), pf, sky_m, fd['raw_nan_mask'], None, fd['texp_s'], sig_q
		)

		# Arm A: Orthogonal Post-Stage-2 with `clip_lim=0.015`
		s1d = np.nanmedian(B_s1, axis=(1, 2))
		valid = np.flatnonzero(np.isfinite(s1d) & (~bad_f))
		q_idx = valid[np.argsort(s1d[valid])[:min(45, max(12, len(valid) // 4))]]
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			b_ref = np.nan_to_num(np.nanmedian(np.asarray(B_s1, float)[q_idx], axis=0), nan=0.0)
		P_raw = pf[None, :, :] * (np.asarray(B_s1, float) - b_ref[None, :, :])
		P_raw[bad_f] = 0.0
		P_al = np.nan_to_num(sb._cpu_shift_star_only_and_nan(P_raw, np.zeros_like(P_raw), sh_arr, bad_f, n_jobs=8, out_dtype=np.float64), nan=0.0)
		P_al -= np.nan_to_num(np.nanmedian(P_al[q_idx], axis=0), nan=0.0)[None, :, :]
		B_s2 = np.nan_to_num(np.asarray(dc_s1, float) - np.asarray(dc0, float), nan=0.0)
		border = np.zeros_like(sky_m)
		border[:3, :] = border[-3:, :] = border[:, :3] = border[:, -3:] = True
		ev_m = sky_m & (~border)
		gam = np.zeros(len(s1d))
		for ti in valid:
			if np.any(B_s2[ti] != 0.0):
				ok_t = ev_m & np.isfinite(dc0[ti])
				b_lt4, _ = split_lt4_and_ge4(B_s2[ti])
				p_lt4, _ = split_lt4_and_ge4(P_al[ti])
				den = float(np.sum(p_lt4[ok_t] ** 2))
				if den > 1e-6:
					gam[ti] = float(np.clip(np.sum(b_lt4[ok_t] * p_lt4[ok_t]) / den, 0.0, alpha_hat))
		rem = np.maximum(alpha_hat - gam, 0.0)
		dc_posts2 = np.asarray(dc0, float) - np.where(np.isfinite(dc0), rem[:, None, None] * P_al, 0.0)
		B_posts2 = np.asarray(B0, float) + rem[:, None, None] * P_raw

		# Arm B: Stage-1 `alpha_hat * pf`
		dc_s1p, rc_s1p, B_s1p, dg_s1p = sb.fit_spline_strap_background(
			fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
			fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
			enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
			texp_seconds=fd['texp_s'], conv_strap=True, strap_jackknife=True,
			stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
			stage2_orbit_template=True, stage2_rolling_2d=True, refine_shift_outliers=True,
			prnu_flat=alpha_hat * pf,
		)

		m0 = _evaluate_arm_metrics(fd, np.asarray(dc0, float), np.asarray(rc0, float), np.asarray(B0, float), dg0)
		m_post = _evaluate_arm_metrics(fd, dc_posts2, np.asarray(rc0, float), B_posts2, dg0)
		m_s1p = _evaluate_arm_metrics(fd, np.asarray(dc_s1p, float), np.asarray(rc_s1p, float), np.asarray(B_s1p, float), dg_s1p)
		rep['2d_comparison'][plan_key] = dict(
			n_pix_gt_0p5pct=n_gt_005,
			max_abs_pct=max_abs_pct,
			alpha_dwork=alpha_hat,
			gamma_s2_med=round(float(np.median(gam[s1d > float(np.nanmedian(b_ref)) + 200.0])), 4),
			no_flat=m0,
			orth_posts2_clip015=m_post,
			stage1_alpha_clip015=m_s1p,
		)
		print(f'[{plan_key}] n_gt_0p5%={n_gt_005} max={max_abs_pct}% alpha={alpha_hat:.4f} | MAD: {m0["top15_mad_z"]:.4f} -> postS2:{m_post["top15_mad_z"]:.4f} vs S1:{m_s1p["top15_mad_z"]:.4f} | Blk6: {m0["top15_blk6_z"]:.4f} -> postS2:{m_post["top15_blk6_z"]:.4f} vs S1:{m_s1p["top15_blk6_z"]:.4f} | coh_w1: {m0["coherent_w1_1to2px_z2"]} -> postS2:{m_post["coherent_w1_1to2px_z2"]} vs S1:{m_s1p["coherent_w1_1to2px_z2"]}', flush=True)

		if plan_key == 's94_326':
			# Measure 3-spot `flare_3f_200` Q5 on `stage1_alpha_clip015` (where fixed 1.0x 2-band had -0.0279)!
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
			dc0_i, _, _, _ = sb.fit_spline_strap_background(
				fd_i['flux_raw'], fd_i['eflux'], fd_i['shift'].copy(), fd_i['mjd'], fd_i['ref_rel'],
				fd_i['gaia_df'], fd_i['wcs'], fd_i['column'], fd_i['prf_2d'],
				enable_hunt=True, n_jobs=8, raw_nan_mask=fd_i['raw_nan_mask'],
				texp_seconds=fd_i['texp_s'], conv_strap=True, strap_jackknife=True,
				stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
				stage2_orbit_template=True, stage2_rolling_2d=True, refine_shift_outliers=True,
				prnu_flat=None,
			)
			dc1_i, _, _, _ = sb.fit_spline_strap_background(
				fd_i['flux_raw'], fd_i['eflux'], fd_i['shift'].copy(), fd_i['mjd'], fd_i['ref_rel'],
				fd_i['gaia_df'], fd_i['wcs'], fd_i['column'], fd_i['prf_2d'],
				enable_hunt=True, n_jobs=8, raw_nan_mask=fd_i['raw_nan_mask'],
				texp_seconds=fd_i['texp_s'], conv_strap=True, strap_jackknife=True,
				stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
				stage2_orbit_template=True, stage2_rolling_2d=True, refine_shift_outliers=True,
				prnu_flat=alpha_hat * pf,
			)
			qo, q1 = [], []
			for fi in frames:
				do = np.asarray(dc0_i[fi], float) - np.asarray(dc0[fi], float)
				d1 = np.asarray(dc1_i[fi], float) - np.asarray(dc_s1p[fi], float)
				for Pa in p_al[fi]:
					mb = (Pa > 1e-4) & np.isfinite(do) & np.isfinite(d1)
					pn = float(np.sum(Pa[mb] ** 2))
					qo.append(float(np.sum(Pa[mb] * do[mb])) / (200.0 * pn))
					q1.append(float(np.sum(Pa[mb] * d1[mb])) / (200.0 * pn))
			rep['s94_326_q5_stage1_alpha'] = dict(
				q5_off=round(float(np.median(qo)), 4),
				q5_on=round(float(np.median(q1)), 4),
				delta_q5=round(float(np.median(q1) - np.median(qo)), 5),
			)
			print(f'[s94_326 Q5 Stage-1 alpha] {rep["s94_326_q5_stage1_alpha"]}', flush=True)

	with open(OUT_JSON, 'w') as fh:
		json.dump(rep, fh, indent=2)
	print(f'saved={OUT_JSON}', flush=True)


if __name__ == '__main__':
	main()

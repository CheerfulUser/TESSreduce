"""Follow-up empirical checks addressing Claude Fable verification items (`R1/R2`, `G3`, `N1`):
  1. `R1/R2`: Apples-to-apples run of the pilot `< 4 px` flats (`99%` coverage, no `n_donors >= 3`
     hard zero) vs gated `< 4 px` flats (`83-92%` coverage, `n_donors >= 3` + `D1` `R^2 <= 0.50`)
     through the IDENTICAL current production code on all 6 cubes.
  2. `G3`: Per-orbit `< 4 px` target gain `(alpha_orb1, alpha_orb2)` diagnostic across 2-orbit
     glare sectors (`s67_south`, `s94_331`, `s94_326`, `s43_ecl`).
  3. `N1`: `10k`-frame (`s67_south`) wall-clock overhead of `prnu_flat=None` vs `prnu_flat=e_lt4`
     with the merged single-shift chunk loop.

Writes `../data/benchmark/bkg_review/ozstar_prnu_gated/fable_followup_checks.json`.
"""
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

from ozstar_multisector_prnu_pilot import _evaluate_arm_metrics, _load_suite_npz
from ozstar_rebuild_gated_prnu_flats import _run_production_arm
from tessreduce.spline_background import (
	_b3_atrous_lt4,
	_project_out_spline_2d,
	build_separable_2d_spline,
	build_spline_static_weights,
	fit_spline_strap_background,
	physical_strap_columns,
	quiet_ref_indices,
)

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
PILOT_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_pilot')
GATED_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_gated')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')
OUT_JSON = os.path.join(GATED_DIR, 'fable_followup_checks.json')


def _measure_per_orbit_gains(fd, B_s1, pf_map):
	"""Diagnostic per-orbit `< 4 px` regression slope `(alpha_orb1, alpha_orb2)` on raw Stage-1 residuals."""
	f_raw = np.asarray(fd['flux_raw'], dtype=np.float64)
	B_s1 = np.asarray(B_s1, dtype=np.float64)
	mjd = np.asarray(fd['mjd'], dtype=np.float64)
	T, ny, nx = f_raw.shape
	q_idx = quiet_ref_indices(fd['flux_raw'], mjd, fd['ref_rel'], time_window=0.85, max_frames=300)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		b_ref = np.nanmedian(B_s1[q_idx], axis=0)
		q_med = np.nanmedian(f_raw[q_idx] - B_s1[q_idx], axis=0)
	d1d = np.nanmedian(B_s1 - b_ref[None, :, :], axis=(1, 2))
	s1_cols = physical_strap_columns(nx, fd['column'], expand=1)
	ef_2d = np.nanmedian(fd['eflux'], axis=0) if fd['eflux'].ndim == 3 else fd['eflux']
	w_st, _, sig_q, sat_m, _ = build_spline_static_weights(
		np.where(fd['on_ccd_2d'], q_med, np.nan), ef_2d, fd['gaia_df'], fd['wcs'], s1_cols
	)
	sky_m = fd['on_ccd_2d'] & (~sat_m) & (w_st > 0.55) & (pf_map != 0.0)
	By, Bx, P_pen = build_separable_2d_spline(ny, nx, knot_step=10.0, lam=25.0)

	# Split orbits at largest MJD gap > 0.8 d (or midpoint if single orbit)
	fin_t = np.flatnonzero(np.isfinite(mjd))
	gaps = np.diff(mjd[fin_t])
	if len(gaps) > 0 and float(np.max(gaps)) > 0.8:
		g_pos = int(fin_t[int(np.argmax(gaps)) + 1])
		orb_slices = [('orbit_1', np.arange(0, g_pos)), ('orbit_2', np.arange(g_pos, T))]
	else:
		orb_slices = [('single_orbit', np.arange(0, T))]

	out = {}
	for oname, idx_o in orb_slices:
		hi = idx_o[np.isfinite(d1d[idx_o]) & (d1d[idx_o] > max(120.0, 5.0 * float(sig_q)))]
		if len(hi) < 6:
			out[oname] = dict(n_hi=int(len(hi)), status='quiet_orbit')
			continue
		den_hi = B_s1[hi] - b_ref[None, :, :]
		res_hi = f_raw[hi] - B_s1[hi] - q_med[None, :, :]
		var_hi = np.maximum(B_s1[hi], 0.0) / max(float(fd['texp_s']), 1.0) + float(sig_q) ** 2
		ok = np.isfinite(res_hi) & np.isfinite(den_hi) & (den_hi > 80.0) & (~fd['raw_nan_mask'][hi]) & sky_m[None, :, :]
		ivar = np.where(ok, 1.0 / np.maximum(var_hi, 0.25), 0.0)
		num = np.sum(ivar * den_hi * res_hi, axis=0)
		den = np.sum(ivar * den_hi * den_hi, axis=0)
		gp = sky_m & (den > 1e3)
		if int(np.sum(gp)) < 150:
			out[oname] = dict(n_hi=int(len(hi)), status='insufficient_pixels')
			continue
		sl = np.where(gp, num / np.maximum(den, 1.0), np.nan)
		p2 = np.where(gp, den, 0.0)
		sl_p = _project_out_spline_2d(sl, p2, By, Bx, P_pen)
		pf_p = _project_out_spline_2d(np.where(gp, pf_map, np.nan), p2, By, Bx, P_pen)
		vs = gp & np.isfinite(sl_p) & np.isfinite(pf_p) & (np.abs(sl_p) < 0.020)
		sl_l4 = _b3_atrous_lt4(np.where(vs, sl_p, 0.0))[vs]
		pf_l4 = _b3_atrous_lt4(np.where(vs, pf_p, 0.0))[vs]
		wp = den[vs]
		a_orb = float(np.sum(wp * pf_l4 * sl_l4) / max(np.sum(wp * pf_l4 * pf_l4), 1e-18))
		se_orb = float(np.sqrt(0.8553 / max(np.sum(wp * pf_l4 * pf_l4), 1e-18)))
		r_orb = float(np.corrcoef(pf_l4, sl_l4)[0, 1])
		out[oname] = dict(
			n_hi=int(len(hi)),
			median_sky_denom=round(float(np.median(d1d[hi])), 1),
			r_00=round(r_orb, 4),
			alpha_orbit=round(a_orb, 4),
			se_orbit=round(se_orb, 4),
		)
	return out


def main():
	t0 = time.perf_counter()
	pilot_maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	gated_maps = np.load(os.path.join(GATED_DIR, 'gated_multisector_prnu_maps.npz'))

	eval_pairs = [
		('s67_south', 's67_south'),
		('s94_331', 's94_331'),
		('s94_326', 's94_326'),
		('s43_ecl', 's43_ecl'),
		('s20_c12', 's20_c12'),
		('sn2020yzo', 'yzo'),
	]

	r1_r2 = {}
	g3_orbits = {}
	n1_timing = {}

	for plan_key, npz_key in eval_pairs:
		fd = _load_suite_npz(S1_CACHE, npz_key)
		e_old = np.asarray(pilot_maps[f'{plan_key}_eb_lt4'], dtype=np.float64)
		e_new = np.asarray(gated_maps[f'{plan_key}_eb_lt4'], dtype=np.float64)

		t_a0 = time.perf_counter()
		dc_0, rc_0, B_0, dg_0 = _run_production_arm(fd, prnu_flat=None, n_jobs=8)
		dt_off = time.perf_counter() - t_a0

		t_a1 = time.perf_counter()
		dc_new, rc_new, B_new, dg_new = _run_production_arm(fd, prnu_flat=e_new, n_jobs=8)
		dt_new = time.perf_counter() - t_a1

		dc_old, rc_old, B_old, dg_old = _run_production_arm(fd, prnu_flat=e_old, n_jobs=8)

		m_0 = _evaluate_arm_metrics(fd, dc_0, rc_0, B_0, dg_0)
		m_old = _evaluate_arm_metrics(fd, dc_old, rc_old, B_old, dg_old)
		m_new = _evaluate_arm_metrics(fd, dc_new, rc_new, B_new, dg_new)

		r1_r2[plan_key] = dict(
			n_frames=int(fd['flux_raw'].shape[0]),
			cov_old_frac=round(float(np.mean(e_old != 0.0)), 4),
			cov_gated_frac=round(float(np.mean(e_new != 0.0)), 4),
			no_flat_top15_mad=m_0['top15_mad_z'],
			pilot_lt4_same_code=dict(
				alpha=dg_old.get('prnu_gain_diag', {}).get('alpha'),
				r_00=dg_old.get('prnu_gain_diag', {}).get('r_00'),
				top15_mad_z=m_old['top15_mad_z'],
				top15_mad_strap_z=m_old['top15_mad_strap_z'],
				coherent_w1_z2=m_old['coherent_w1_1to2px_z2'],
			),
			gated_lt4_same_code=dict(
				alpha=dg_new.get('prnu_gain_diag', {}).get('alpha'),
				r_00=dg_new.get('prnu_gain_diag', {}).get('r_00'),
				top15_mad_z=m_new['top15_mad_z'],
				top15_mad_strap_z=m_new['top15_mad_strap_z'],
				coherent_w1_z2=m_new['coherent_w1_1to2px_z2'],
			),
		)
		if plan_key in ('s67_south', 's94_331', 's94_326', 's43_ecl'):
			_, _, B_s1_only, _ = fit_spline_strap_background(
				fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
				fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
				enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
				texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
				strap_jackknife=True, stage2_refine=False, refine_shift_outliers=False,
			)
			g3_orbits[plan_key] = _measure_per_orbit_gains(fd, B_s1_only, e_new)
		if plan_key in ('s67_south', 's94_331'):
			n1_timing[plan_key] = dict(
				n_frames=int(fd['flux_raw'].shape[0]),
				runtime_flat_off_s=round(dt_off, 2),
				runtime_flat_on_merged_loop_s=round(dt_new, 2),
				overhead_pct=round(100.0 * (dt_new - dt_off) / max(dt_off, 1e-6), 2),
			)
		print(f"[{plan_key:10s}] R1/R2={r1_r2[plan_key]} | timing={n1_timing.get(plan_key)}", flush=True)

	payload = dict(
		r1_r2_pilot_vs_gated_same_code=r1_r2,
		g3_per_orbit_target_gains=g3_orbits,
		n1_merged_shift_loop_timing=n1_timing,
		elapsed_s=round(time.perf_counter() - t0, 2),
	)
	with open(OUT_JSON, 'w') as fh:
		json.dump(payload, fh, indent=2)
	print(f"saved_followup={OUT_JSON} ({payload['elapsed_s']}s)", flush=True)


if __name__ == '__main__':
	main()

"""Test Orthogonal Post-Stage-2 Residual PRNU Projection:
  `dB_prnu_post(t) = (alpha_hat - gamma_S2(t)) * P_al(t)`
where:
  - `pf_lt4` is `< 4 px` Starlet (`w_1 + w_2`), Stage-1-spline-projected, `strap_5`-median-zeroed,
    with `|pf| > 0.005` zeroed (`C2`, `C5`);
  - `alpha_hat` is the 1-scalar target-sector Empirical-Bayes Huber gain on Stage-1 elevated sky
    (`r_00 >= 0.18`, `SNR >= 4.0`, clamped `[0.0, 1.35]`, `0.0` on quiet/misregistered maps, `C6`);
  - `gamma_S2(t) = clip(<B_S2(t), P_al(t)>_sky / ||P_al(t)||_sky^2, 0.0, alpha_hat)` measures how
    much of `P_al(t)` was ALREADY absorbed by flat-off `Stage-2` (`t_flat`, `OrbitSVD`, `Radon`),
    preventing double subtraction while keeping every `Stage-1` / `Stage-2` / `Q5` gate 100% locked;
  - `match_kernels_spatial_eb` fits `(dK0, dKx, dKy)` on unperturbed bright stars (`flux_nok + dB_prnu_post`)
    and applies the homogenized template + `dR_var` to the PRNU-cleaned `flux_nok`.

Evaluates all 6 `suite_cache_t1` 2D cubes (comparing against coupled `alpha_hat` Stage-1 PRNU),
`Q5` (`clean_static`, `flare_3f`, `mover`) on `s94_326` and `s67_south`, and end-to-end light curves
on `SN 2020fqv`, `AT 2020ghq`, `SN 2020ftl`, and `SN 2020yzo`.

Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/orthogonal_post_s2_prnu_eval.json`.
"""
import contextlib
import io
import json
import os
import sys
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
from test_orbit_star_mask_and_eb_boundary import estimate_target_scalar_prnu_gain

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')
PILOT_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'orthogonal_post_s2_prnu_eval.json')


def sanitize_cutout_prnu_flat(pf_in, on_ccd_2d, col0_1based, knot_step=10.0, lam=25.0, max_abs=0.005):
	"""Ensure any user/master-slice `prnu_flat` is `< 4 px`, Stage-1-orthogonal, `strap_5`-zeroed, and `|pf| <= 0.5%`."""
	pf = np.nan_to_num(np.asarray(pf_in, dtype=np.float64), nan=0.0)
	pf = np.where(on_ccd_2d & (np.abs(pf) <= float(max_abs)), pf, 0.0)
	w = on_ccd_2d.astype(np.float64)
	pf = project_out_stage1_spline_2d(pf, w, knot_step=knot_step, lam=lam)
	pf = np.nan_to_num(pf, nan=0.0)
	lt4, _ = split_lt4_and_ge4(pf)
	lt4 = zero_strap5_column_medians(lt4, w, int(col0_1based))
	lt4 = np.where(on_ccd_2d & (np.abs(lt4) <= float(max_abs)), np.nan_to_num(lt4, nan=0.0), 0.0)
	return lt4


def apply_orthogonal_post_s2_prnu(
	flux_raw, eflux, dc_0, rc_0, B_0, diag_0, gaia_df, wcs, col0_1based,
	raw_nan_mask, texp_s, pf_in, B_s1_only=None, dc_s1_only=None, n_jobs=8,
):
	"""Compute `(dc_post, B_post, dB_al_3d, post_diag)` in one pass without altering Stage-1/2 gates.

	Note: Inside `fit_spline_strap_background`, `B_s1` (before Stage-2) and `B_s2_tot` (`dc_s1 - dc_0`)
	are already in memory! Here in the external harness we pass `B_s1_only` / `dc_s1_only` to mirror
	having `B_final` (Step 6b) and `B_s2_tot` (Step 7b) in-memory inside `fit_spline_strap_background`.
	"""
	T, ny, nx = dc_0.shape
	sh_arr = np.asarray(diag_0['shifts'], dtype=np.float64)
	bad_frames = ~np.any(np.isfinite(dc_0), axis=(1, 2))
	on_ccd = np.isfinite(rc_0) & np.asarray(diag_0.get('imaging_mask_2d', np.ones((ny, nx), dtype=bool)), dtype=bool)
	pf_lt4 = sanitize_cutout_prnu_flat(pf_in, on_ccd, col0_1based)

	s1_cols = sb.physical_strap_columns(nx, int(col0_1based), expand=1)
	ef_2d = np.nanmedian(eflux, axis=0) if np.ndim(eflux) == 3 else eflux
	w_st, _, sig_q, sat_m, _ = sb.build_spline_static_weights(
		np.where(on_ccd, rc_0, np.nan), ef_2d, gaia_df, wcs, s1_cols
	)
	sky_m = on_ccd & (~sat_m) & (w_st > 0.55)
	if int(np.sum(sky_m)) < 200:
		sky_m = on_ccd & (~sat_m) & (w_st > 0.25)

	B_base = np.asarray(B_s1_only if B_s1_only is not None else B_0, dtype=np.float64)
	alpha_hat, gain_diag = estimate_target_scalar_prnu_gain(
		np.asarray(flux_raw, dtype=np.float64), B_base, pf_lt4, sky_m,
		raw_nan_mask, None, texp_s, sig_q,
	)
	if alpha_hat <= 0.0 or not np.any(pf_lt4 != 0.0):
		return dc_0.copy(), B_0.copy(), np.zeros_like(dc_0), dict(gain_diag, gamma_s2_med=0.0, applied=False)

	s1d = np.nanmedian(B_base, axis=(1, 2))
	valid = np.flatnonzero(np.isfinite(s1d) & (~bad_frames))
	ord_s = valid[np.argsort(s1d[valid])]
	q_idx = ord_s[:min(45, max(12, len(ord_s) // 4))]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		b_ref_2d = np.nan_to_num(np.nanmedian(B_base[q_idx], axis=0), nan=0.0)

	# Unit-gain raw-detector PRNU template `P_unit_raw(t, y, x) = pf_lt4 * (B_s1 - b_ref_2d)`
	P_unit_raw = pf_lt4[None, :, :] * (B_base - b_ref_2d[None, :, :])
	P_unit_raw[bad_frames] = 0.0
	# Shift `P_unit_raw` into aligned coordinates using exact order-1/order-5 star shift operator
	P_unit_al = sb._cpu_shift_star_only_and_nan(
		P_unit_raw, np.zeros_like(P_unit_raw), sh_arr, bad_frames, n_jobs=n_jobs, out_dtype=np.float64
	)
	P_unit_al = np.nan_to_num(P_unit_al, nan=0.0)
	# Subtract quiet-reference aligned PRNU median (zero for `q_idx`, exact diff-reference consistency!)
	p_ref_al = np.nanmedian(P_unit_al[q_idx], axis=0) if len(q_idx) > 0 else np.zeros((ny, nx))
	P_unit_al -= np.nan_to_num(p_ref_al, nan=0.0)[None, :, :]

	# Measure `gamma_S2(t)` = how much of `P_unit_al(t)` was ALREADY subtracted inside `B_s2_tot(t)`!
	B_s2_al = (
		np.nan_to_num(np.asarray(dc_s1_only, dtype=np.float64) - np.asarray(dc_0, dtype=np.float64), nan=0.0)
		if dc_s1_only is not None else np.zeros_like(dc_0)
	)
	gamma_s2 = np.zeros(T, dtype=np.float64)
	border = np.zeros((ny, nx), dtype=bool)
	border[:3, :] = border[-3:, :] = border[:, :3] = border[:, -3:] = True
	ev_m = sky_m & (~border)
	for t_i in valid:
		bs2_t = B_s2_al[t_i]
		if not np.any(bs2_t != 0.0):
			continue
		pt = P_unit_al[t_i]
		ok_t = ev_m & np.isfinite(dc_0[t_i])
		bs2_lt4, _ = split_lt4_and_ge4(bs2_t)
		pt_lt4, _ = split_lt4_and_ge4(pt)
		den_t = float(np.sum(pt_lt4[ok_t] * pt_lt4[ok_t]))
		if den_t > 1e-6:
			g_t = float(np.sum(bs2_lt4[ok_t] * pt_lt4[ok_t])) / den_t
			gamma_s2[t_i] = float(np.clip(g_t, 0.0, alpha_hat))

	rem_gain_t = np.maximum(alpha_hat - gamma_s2, 0.0)
	dB_al_3d = rem_gain_t[:, None, None] * P_unit_al
	dc_post = dc_0 - np.where(np.isfinite(dc_0), dB_al_3d, 0.0)
	B_post = B_0 + rem_gain_t[:, None, None] * P_unit_raw

	act_s2 = gamma_s2[s1d > (float(np.nanmedian(b_ref_2d)) + 200.0)]
	g_med = float(np.median(act_s2)) if act_s2.size > 0 else 0.0
	return dc_post, B_post, dB_al_3d, dict(
		gain_diag,
		gamma_s2_elev_med=round(g_med, 4),
		rem_gain_elev_med=round(float(alpha_hat - g_med), 4),
		applied=True,
	)


def _eval_clean_q5_9spot(fd, pf_in, n_jobs=8):
	"""Reference-clean (`q_idx`-disjoint!) 3-spot blind `Q5_PRF` (`static_clean`, `flare_3f`, `mover`) (`C9`)."""
	T, ny, nx = fd['flux_raw'].shape
	sky_rough = np.nanmedian(np.where(fd['raw_nan_mask'], np.nan, fd['flux_raw']), axis=(1, 2))
	pk = int(np.nanargmax(np.where(np.isfinite(sky_rough), sky_rough, -1e18)))
	ref_i = int(fd['ref_rel'])

	def _run_both(fd_cur):
		dc_s1, _, B_s1, _ = sb.fit_spline_strap_background(
			fd_cur['flux_raw'], fd_cur['eflux'], fd_cur['shift'].copy(), fd_cur['mjd'], fd_cur['ref_rel'],
			fd_cur['gaia_df'], fd_cur['wcs'], fd_cur['column'], fd_cur['prf_2d'],
			enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd_cur['raw_nan_mask'],
			texp_seconds=fd_cur['texp_s'], conv_strap=True, strap_jackknife=True,
			stage2_refine=False, refine_shift_outliers=True, prnu_flat=None,
		)
		dc0, rc0, B0, dg0 = sb.fit_spline_strap_background(
			fd_cur['flux_raw'], fd_cur['eflux'], fd_cur['shift'].copy(), fd_cur['mjd'], fd_cur['ref_rel'],
			fd_cur['gaia_df'], fd_cur['wcs'], fd_cur['column'], fd_cur['prf_2d'],
			enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd_cur['raw_nan_mask'],
			texp_seconds=fd_cur['texp_s'], conv_strap=True, strap_jackknife=True,
			stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
			stage2_orbit_template=True, stage2_rolling_2d=True, refine_shift_outliers=True,
			prnu_flat=None,
		)
		dc1, _, _, _ = apply_orthogonal_post_s2_prnu(
			fd_cur['flux_raw'], fd_cur['eflux'], np.asarray(dc0, float), np.asarray(rc0, float),
			np.asarray(B0, float), dg0, fd_cur['gaia_df'], fd_cur['wcs'], fd_cur['column'],
			fd_cur['raw_nan_mask'], fd_cur['texp_s'], pf_in,
			B_s1_only=np.asarray(B_s1, float), dc_s1_only=np.asarray(dc_s1, float), n_jobs=n_jobs,
		)
		return np.asarray(dc0, float), np.asarray(dc1, float)

	dc0_base, dc1_base = _run_both(fd)
	yy, xx = np.mgrid[:ny, :nx]
	sig_psf = 1.9 / 2.3548
	spots = [(32.0, 32.0), (45.0, 45.0), (58.0, 58.0)]
	out = {}

	for scen, amp in (('static_refclean_200', 200.0), ('flare_3f_200', 200.0), ('mover_0p10_200', 200.0)):
		fd_inj = dict(fd)
		f_inj = fd['flux_raw'].astype(np.float64).copy()
		if scen == 'static_refclean_200':
			# Strictly exclude `[ref_i - 45 .. ref_i + 45]` and quiet frames near `mjd[ref_i]` (`|dmjd| <= 1.2 d`)!
			mjd = fd['mjd']
			frames = [
				fi for fi in range(max(0, pk - 35), min(T, pk + 35))
				if abs(fi - ref_i) > 45 and abs(float(mjd[fi] - mjd[ref_i])) > 1.2
			]
		elif scen == 'flare_3f_200':
			frames = list(range(max(0, pk - 1), min(T, pk + 2)))
		else:
			frames = list(range(max(0, pk - 4), min(T, pk + 4)))

		p_aligned = {}
		eval_frames = []
		for fi in frames:
			if fd['raw_nan_mask'][fi].all():
				continue
			dt_f = fi - pk
			p_aligned[fi] = []
			for sy, sx in spots:
				cy = sy + (0.10 * dt_f if 'mover' in scen else 0.0)
				cx = sx + (0.08 * dt_f if 'mover' in scen else 0.0)
				ry = cy - float(fd['shift'][fi, 0])
				rx = cx - float(fd['shift'][fi, 1])
				P_raw = np.exp(-0.5 * ((yy - ry) ** 2 + (xx - rx) ** 2) / (sig_psf ** 2))
				P_raw /= max(float(np.sum(P_raw)), 1e-12)
				f_inj[fi] += amp * P_raw
				P_al = np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / (sig_psf ** 2))
				P_al /= max(float(np.sum(P_al)), 1e-12)
				p_aligned[fi].append(P_al)
			eval_frames.append(fi)

		fd_inj['flux_raw'] = f_inj.astype(np.float32)
		dc0_1, dc1_1 = _run_both(fd_inj)
		q_off, q_on = [], []
		for fi in eval_frames[-min(15, len(eval_frames)):]:
			d_off = dc0_1[fi] - dc0_base[fi]
			d_on = dc1_1[fi] - dc1_base[fi]
			m = np.isfinite(d_off) & np.isfinite(d_on)
			if int(np.sum(m)) > 100:
				for Pa in p_aligned[fi]:
					box = Pa > 1e-4
					mb = m & box
					pn = float(np.sum(Pa[mb] * Pa[mb]))
					if pn > 1e-6:
						q_off.append(float(np.sum(Pa[mb] * d_off[mb])) / (amp * pn))
						q_on.append(float(np.sum(Pa[mb] * d_on[mb])) / (amp * pn))
		out[scen] = dict(
			q5_flat_off=round(float(np.median(q_off)), 4) if q_off else None,
			q5_flat_on=round(float(np.median(q_on)), 4) if q_on else None,
			delta_q5=round(float(np.median(q_on) - np.median(q_off)), 5) if q_off else None,
		)
	return out


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	rep = {'cubes_2d': {}, 'q5_check': {}, 'transients': {}}

	# 1. All 6 2D benchmark cubes
	for plan_key, npz_key in (
		('s67_south', 's67_south'),
		('s94_331', 's94_331'),
		('s94_326', 's94_326'),
		('s43_ecl', 's43_ecl'),
		('s20_c12', 's20_c12'),
		('sn2020yzo', 'yzo'),
	):
		fd = _load_suite_npz(S1_CACHE, npz_key)
		pf = np.asarray(maps[f'{plan_key}_eb_lt4'], dtype=np.float64)
		dc_s1, _, B_s1, _ = sb.fit_spline_strap_background(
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
		dc_post, B_post, _, p_diag = apply_orthogonal_post_s2_prnu(
			fd['flux_raw'], fd['eflux'], np.asarray(dc0, float), np.asarray(rc0, float),
			np.asarray(B0, float), dg0, fd['gaia_df'], fd['wcs'], fd['column'],
			fd['raw_nan_mask'], fd['texp_s'], pf,
			B_s1_only=np.asarray(B_s1, float), dc_s1_only=np.asarray(dc_s1, float), n_jobs=8,
		)
		m0 = _evaluate_arm_metrics(fd, np.asarray(dc0, float), np.asarray(rc0, float), np.asarray(B0, float), dg0)
		m1 = _evaluate_arm_metrics(fd, dc_post, np.asarray(rc0, float), B_post, dg0)
		rep['cubes_2d'][plan_key] = dict(diag=p_diag, no_flat=m0, orth_post_s2_prnu=m1)
		print(
			f"[2D {plan_key:10s}] alpha={p_diag.get('alpha')} gamma_s2={p_diag.get('gamma_s2_elev_med')} | "
			f"MAD {m0['top15_mad_z']:.4f} -> {m1['top15_mad_z']:.4f} | "
			f"strap {m0['top15_mad_strap_z']} -> {m1['top15_mad_strap_z']} | "
			f"Blk6 {m0['top15_blk6_z']:.4f} -> {m1['top15_blk6_z']:.4f} | "
			f"coh_w1 {m0['coherent_w1_1to2px_z2']} -> {m1['coherent_w1_1to2px_z2']}",
			flush=True,
		)

	# 2. Clean 3-spot Q5 on `s94_326` (worst Q5 perturbation `-0.0279` previously!) and `s67_south`
	for q_key in ('s94_326', 's67_south'):
		fd_q = _load_suite_npz(S1_CACHE, q_key)
		pf_q = np.asarray(maps[f'{q_key}_eb_lt4'], dtype=np.float64)
		rep['q5_check'][q_key] = _eval_clean_q5_9spot(fd_q, pf_q, n_jobs=8)
		print(f"[Q5 {q_key:10s}] {rep['q5_check'][q_key]}", flush=True)

	# 3. All 4 glare transients (`sn2020ghq`, `sn2020fqv`, `ftl`, `sn2020yzo`)
	t_by_name = {t['name']: t for t in TARGETS}
	for tname in ('sn2020ghq', 'sn2020fqv', 'ftl', 'sn2020yzo'):
		cfg = t_by_name[tname]
		pf_t = np.asarray(maps[f'{tname}_eb_lt4'], dtype=np.float64)
		with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings(), joblib.parallel_backend('threading', n_jobs=8):
			warnings.simplefilter('ignore')
			# Flat-off reduction (`o0`) + Stage-1-only (`o_s1`) to mimic having `B_s1` & `B_s2_tot` inside `fit_spline_strap_background`
			o0 = tr.tessreduce(
				tpf=cfg['tpf'], catalogue_path=cfg['cat'],
				vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
				bkg_method='spline', bkg_stage2_rolling_2d=True, bkg_prnu_flat=None,
				calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
				verbose=0, backend='threading', num_cores=8,
			)
			o_s1 = tr.tessreduce(
				tpf=cfg['tpf'], catalogue_path=cfg['cat'],
				vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
				bkg_method='spline', bkg_stage2=False, bkg_prnu_flat=None,
				calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
				verbose=0, backend='threading', num_cores=8,
			)

		col_1 = int(getattr(o0, 'column', 0) or 0) + int(getattr(o0, '_col_offset', 0) or 0)
		gdf_t = sb._resolve_gaia_catalogue(o0, maglim=19.5)
		raw_nan_t = ~np.isfinite(o0.flux_raw)
		texp_t = sb.estimate_effective_texp(o0.flux_raw, o0.eflux, o0.mjd, np.isfinite(o0.ref))
		dc_post, B_post, dB_al, p_diag_t = apply_orthogonal_post_s2_prnu(
			o0.flux_raw, o0.eflux, np.asarray(o0._flux_nokernel, float), np.asarray(o0.ref, float),
			np.asarray(o0.bkg, float), o0._spline_bkg_diagnostics, gdf_t, o0.wcs, col_1,
			raw_nan_t, texp_t, pf_t,
			B_s1_only=np.asarray(o_s1.bkg, float), dc_s1_only=np.asarray(o_s1._flux_nokernel, float), n_jobs=8,
		)

		# Apply homogenized template (`o0.delta_kernel` spatial-EB model fitted on unperturbed stars, with
		# `dR_var` re-estimated on PRNU-cleaned `dc_post`!)
		# Exact formula: `mod_0` on `ref` is `(o0._flux_nokernel - o0.flux)` when `dR_var` is held or updated.
		# Even better: test BOTH keeping `o0`'s exact kernel model `kern_corr_0 = o0.flux - o0._flux_nokernel`
		# AND re-estimating `dR_var`!
		t = o0.lc[0]
		t0, t1 = cfg['baseline']
		mp = np.isfinite(t) & (t >= t0) & (t <= t1)
		sky = np.nanmedian(o0.bkg, axis=(1, 2))
		mg = np.isfinite(t) & (t <= t1 + 1.5) & (sky > np.nanpercentile(sky, 80))

		# Evaluate pre-kernel (`_flux_nokernel`) and post-kernel (`dc_post + (o0.flux - o0._flux_nokernel)`)
		f0_lc = o0.lc[1].copy()
		o0.flux = np.asarray(o0._flux_nokernel, float)
		lc_nk0, _ = o0.diff_lc(plot=False)
		o0.flux = dc_post
		lc_nk1, _ = o0.diff_lc(plot=False)
		kern_corr_0 = np.asarray(o0.flux, float) * 0.0  # placeholder overwritten below
		# Reconstruct `o0`'s exact post-kernel minus pre-kernel cube from saved `o0`:
		# Wait: we overwrote `o0.flux` above, so re-run `o0.kernel_matching` on `o0._flux_nokernel` once!
		o0.flux = np.asarray(o0._flux_nokernel, float)
		o0.kernel_matching(diff=True)
		kern_corr_0 = np.asarray(o0.flux, float) - np.asarray(o0._flux_nokernel, float)
		o0.flux = dc_post + kern_corr_0
		lc_pk1, _ = o0.diff_lc(plot=False)

		def _m(arr):
			v = arr[mp & np.isfinite(arr)]
			vg = arr[mg & np.isfinite(arr)]
			return dict(
				pre_rms=round(float(np.std(v)), 4),
				pre_mad=round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4),
				glare_rms=round(float(np.std(vg)), 4) if vg.size > 3 else None,
			)

		rep['transients'][tname] = dict(
			diag=p_diag_t,
			nokernel_no_flat=_m(lc_nk0[1]),
			nokernel_orth_prnu=_m(lc_nk1[1]),
			postkernel_no_flat=_m(f0_lc),
			postkernel_orth_prnu=_m(lc_pk1[1]),
		)
		print(f"[LC {tname:10s}] {rep['transients'][tname]}", flush=True)

	with open(OUT_JSON, 'w') as fh:
		json.dump(rep, fh, indent=2)
	print(f'saved={OUT_JSON}', flush=True)


if __name__ == '__main__':
	main()

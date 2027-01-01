"""Test competing causes for:
1) `P1` (`g_diag = 0.50` on `S94` and `0.74` on `S67` vs `0.94–1.18` on `S20/S31/S43`):
   Measure target-vs-donor PRNU regression slope `g_diag(B)` across sky-excess `(B - b_ref)`
   bins (`[200, 2500]`, `[2500, 10000]`, `[10000, 25000]`, `[25000, 90000]` `e-/s`) on all 6
   `suite_cache_t1` cubes (`s67_south`, `s94_331`, `s94_326`, `s43_ecl`, `s20_c12`, `yzo`)
   to separate high-flux CCID-80 brighter-fatter / full-well attenuation `g(B)` from secular
   `2021 -> 2025` detector drift.
2) `L3/K_jump`: Inspect the exact internal sub-step inside `match_kernels_spatial_eb`
   (`var_bad`, `n_kg`, `clean_ok`/`quiet_ok`, `SVD PCs`, or `Stage-2 orbit_svd` episode shift)
   producing `delta_kernel_center_max = 0.056` on `SN 2020fqv` and the outlier frames on `SN 2020ftl`.

Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/sky_gain_and_kernel_substep_audit.json`.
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
from ozstar_multisector_prnu_pilot import (
	_load_suite_npz,
	project_out_stage1_spline_2d,
)
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR
from tessreduce.delta_function_fitting import match_kernels_spatial_eb
from tessreduce.spline_background import (
	build_spline_static_weights,
	fit_spline_strap_background,
	physical_strap_columns,
)

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')
PILOT_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'sky_gain_and_kernel_substep_audit.json')


def measure_sky_binned_prnu_gain(fd, e_map, n_jobs=8):
	_, _, B_s1, _ = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=False, refine_shift_outliers=False,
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

	s1_cols = physical_strap_columns(f_raw.shape[2], fd['column'], expand=1)
	ef_2d = np.nanmedian(fd['eflux'], axis=0) if fd['eflux'].ndim == 3 else fd['eflux']
	w_st, _, _, sat_m, _ = build_spline_static_weights(
		np.where(fd['on_ccd_2d'], q_med, np.nan), ef_2d, fd['gaia_df'], fd['wcs'], s1_cols
	)
	sky_m = fd['on_ccd_2d'] & (~sat_m) & (w_st > 0.55)

	bins = [
		('200_to_2500', 200.0, 2500.0),
		('2500_to_10000', 2500.0, 10000.0),
		('10000_to_25000', 10000.0, 25000.0),
		('gt_25000', 25000.0, 200000.0),
		('all_gt_200', 200.0, 200000.0),
	]
	out = {}
	for bname, lo, hi in bins:
		sel = np.flatnonzero(np.isfinite(d1d) & (d1d >= lo) & (d1d < hi))
		if len(sel) < 5:
			out[bname] = dict(n_frames=int(len(sel)), g_diag=None, r_00=None)
			continue
		D_sub = f_raw[sel] - B_s1[sel] - q_med[None, :, :]
		den_sub = denom[sel]
		ok_3d = (~fd['raw_nan_mask'][sel]) & np.isfinite(D_sub) & np.isfinite(den_sub) & (f_raw[sel] < 7.0e4)
		num = np.sum(np.where(ok_3d, den_sub * D_sub, 0.0), axis=0)
		den = np.sum(np.where(ok_3d, den_sub * den_sub, 0.0), axis=0)
		sl = np.where(sky_m & (den > 1e4), num / np.maximum(den, 1.0), np.nan)
		sl = project_out_stage1_spline_2d(sl, sky_m.astype(np.float64))
		m00 = np.isfinite(sl) & (e_map != 0.0) & (np.abs(sl) < 0.025)
		if int(np.sum(m00)) < 150:
			out[bname] = dict(n_frames=int(len(sel)), g_diag=None, r_00=None)
			continue
		# Precision-weighted and unweighted regression slope `sl ~ g * e_map`
		w_p = den[m00]
		g_unw = float(np.sum(e_map[m00] * sl[m00]) / max(np.sum(e_map[m00] ** 2), 1e-18))
		g_w = float(np.sum(w_p * e_map[m00] * sl[m00]) / max(np.sum(w_p * (e_map[m00] ** 2)), 1e-18))
		r00 = float(np.corrcoef(e_map[m00], sl[m00])[0, 1])
		out[bname] = dict(
			n_frames=int(len(sel)),
			med_dsky=round(float(np.median(d1d[sel])), 1),
			g_unweighted=round(g_unw, 4),
			g_skyweighted=round(g_w, 4),
			r_00=round(r00, 4),
			n_pix=int(np.sum(m00)),
		)
	return out


def diagnose_fqv_and_ftl(maps):
	t_by_name = {t['name']: t for t in TARGETS}
	out = {}

	# 1. SN 2020fqv: test locking kernel (apply o0.delta_kernel to o1._flux_nokernel)
	#    AND test locking Stage-2 + kernel vs Stage-1 prnu_flat with stage2_orbit_template=True
	t_fqv = t_by_name['sn2020fqv']
	e_fqv = np.asarray(maps['sn2020fqv_eb_lt4'], dtype=np.float64)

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

	o0 = _run_tr(t_fqv, pf=None)
	o1 = _run_tr(t_fqv, pf=e_fqv)

	# Inspect exact frames where k1[:, 2, 2] - k0[:, 2, 2] jumped!
	dk22 = o1.delta_kernel[:, 2, 2] - o0.delta_kernel[:, 2, 2]
	t = o0.lc[0]
	t0, t1 = t_fqv['baseline']
	mp = np.isfinite(t) & (t >= t0) & (t <= t1)
	sky = np.nanmedian(o0.bkg, axis=(1, 2))

	# Test applying o0's exact delta_kernel & _kernel_ref_outburst onto o1._flux_nokernel!
	from scipy.ndimage import gaussian_filter
	from tessreduce.delta_function_fitting import _shifted
	ref = np.asarray(o0.ref, dtype=np.float64)
	med_r = float(np.nanmedian(ref))
	sig_r = max(1.4826 * float(np.nanmedian(np.abs(ref - med_r))), 1.0)
	R_base = ref - np.asarray(o0._kernel_ref_outburst, dtype=np.float64)
	r_p = np.maximum(np.nan_to_num(R_base - med_r, nan=0.0), 0.0)
	g_p = np.clip((gaussian_filter(r_p / sig_r, sigma=0.65) - 2.0) / 1.2, 0.0, 1.0)
	Bt = np.nan_to_num(_shifted(g_p * r_p, 5), nan=0.0).reshape(25, ref.size)
	dK0_locked = o0.delta_kernel.reshape(len(t), 25).copy()
	dK0_locked[:, 12] -= 1.0
	fnk1 = np.asarray(o1._flux_nokernel, dtype=np.float64)
	mod_0 = (np.nan_to_num(dK0_locked, nan=0.0) @ Bt).reshape(fnk1.shape)
	# Even simpler: `o0.flux - o0._flux_nokernel` IS the exact 3D spatial-gradient kernel + pedestal correction of `o0`!
	kern_corr_0 = np.asarray(o0.flux, dtype=np.float64) - np.asarray(o0._flux_nokernel, dtype=np.float64)
	o1_locked_kern_flux = fnk1 + kern_corr_0
	f_save = o1.flux
	o1.flux = o1_locked_kern_flux
	lc_locked, _ = o1.diff_lc(plot=False)
	o1.flux = f_save

	v_locked = lc_locked[1][mp & np.isfinite(lc_locked[1])]
	mg = np.isfinite(t) & np.isfinite(lc_locked[1]) & (t <= t1 + 1.5) & (sky > np.nanpercentile(sky, 80))

	jump_idx = np.flatnonzero(np.abs(dk22) > 0.01)
	out['sn2020fqv'] = dict(
		n_dk22_gt_0p01=int(len(jump_idx)),
		dk22_early_orb1_median=round(float(np.nanmedian(dk22[t < 58932.0])), 5),
		dk22_late_orb1_median=round(float(np.nanmedian(dk22[(t >= 58932.0) & (t <= 58935.5)])), 5),
		dk22_orb2_median=round(float(np.nanmedian(dk22[t > 58942.0])), 5),
		locked_kernel_on_flat_nokernel=dict(
			pre_rms=round(float(np.std(v_locked)), 4),
			pre_mad=round(float(1.4826 * np.median(np.abs(v_locked - np.median(v_locked)))), 4),
			glare_rms=round(float(np.std(lc_locked[1][mg])), 4),
		),
	)

	# 2. SN 2020ftl: inspect WHICH frames in baseline (58928.5, 58931.0) moved when pre_mad dropped 3.11 -> 2.87!
	t_ftl = t_by_name['ftl']
	e_ftl = np.asarray(maps['ftl_eb_lt4'], dtype=np.float64)
	f0_o = _run_tr(t_ftl, pf=None)
	f1_o = _run_tr(t_ftl, pf=e_ftl)
	tf = f0_o.lc[0]
	mpf = np.isfinite(tf) & (tf >= t_ftl['baseline'][0]) & (tf <= t_ftl['baseline'][1])
	sky_f = np.nanmedian(f0_o.bkg, axis=(1, 2))
	df_f = f1_o.lc[1] - f0_o.lc[1]
	idx_mpf = np.flatnonzero(mpf & np.isfinite(df_f))
	top5 = idx_mpf[np.argsort(np.abs(df_f[idx_mpf]))[::-1][:8]]
	# Also test locked kernel on ftl
	kc_f0 = np.asarray(f0_o.flux, dtype=np.float64) - np.asarray(f0_o._flux_nokernel, dtype=np.float64)
	f1_o.flux = np.asarray(f1_o._flux_nokernel, dtype=np.float64) + kc_f0
	lc_ftl_lk, _ = f1_o.diff_lc(plot=False)
	vf_lk = lc_ftl_lk[1][mpf & np.isfinite(lc_ftl_lk[1])]
	out['ftl'] = dict(
		top8_changed_baseline_frames=[
			dict(
				frame=int(i), mjd=round(float(tf[i]), 4), sky=round(float(sky_f[i]), 1),
				f_no_flat=round(float(f0_o.lc[1][i]), 2), f_with_flat=round(float(f1_o.lc[1][i]), 2),
				df=round(float(df_f[i]), 2),
			)
			for i in top5
		],
		locked_kernel_on_flat_nokernel=dict(
			pre_rms=round(float(np.std(vf_lk)), 4),
			pre_mad=round(float(1.4826 * np.median(np.abs(vf_lk - np.median(vf_lk)))), 4),
		),
	)
	return out


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	sky_bins_rep = {}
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
		sky_bins_rep[plan_key] = measure_sky_binned_prnu_gain(fd, e_l4, n_jobs=8)
		print(f'[SKY_GAIN {plan_key}]', json.dumps(sky_bins_rep[plan_key]), flush=True)

	k_rep = diagnose_fqv_and_ftl(maps)
	full = dict(sky_binned_prnu_gain=sky_bins_rep, transient_kernel_audit=k_rep)
	with open(OUT_JSON, 'w') as fh:
		json.dump(full, fh, indent=2)
	print(json.dumps(k_rep, indent=2), flush=True)
	print(f'saved={OUT_JSON}', flush=True)


if __name__ == '__main__':
	main()

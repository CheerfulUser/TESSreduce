"""Fast ozstar optimization sweep for Stage-2c zero-meaned other-orbit SVD (`orb_zm_svd`).

Tests on all 4 two-orbit benchmark fields (`s43_ecl`, `s67_south`, `s94_331`, `s94_326`):
  1. Rank sweep after `2b16a01`: k = 3, 6, 9, 12 (plus `orb_zm_svd` using `rad_sky_al`
     vs `on_ccd_al` and checking `sh_arr` offset between Orbit 1 and Orbit 2!).
  2. Stage-2 ordering sweep (reusing Stage-1 `R_s1` once per field):
       - `post_k6`     : S1 -> Radon -> streamline -> zm_svd(6)
       - `pre_k6`      : S1 -> zm_svd(6) -> Radon -> streamline
       - `pre_post_k6` : S1 -> zm_svd(6) -> Radon -> streamline -> zm_svd(6)
       - `pre_post_k9` : S1 -> zm_svd(9) -> Radon -> streamline -> zm_svd(9)
       - `pre_post_k12`: S1 -> zm_svd(12) -> Radon -> streamline -> zm_svd(12)
  3. Residual-level transient safety checks (fast, direct injection into R_s1 on 3 spots):
       - `static_post_200`    (constant >13 d SN)
       - `decay_sn_0p15`      (decaying SN: 200 * 10^(-0.4 * 0.15 * dt_d))
       - `fast_rise_0p5`      (fast-rising SN: 200 * (1 + 0.5 * dt_d) clamped >= 0)
       - `static_ep_only_200` (1-episode nova)
       - `flare_3f_120`       (3-frame flare)
       - `mover_0p08`         (8-frame mover)
       - `var_period_0p25d`   (sinusoidal variable star P=0.25 d, amp=150 e-/s — tests
                               whether a rapid variable star in both orbits leaks!)
  4. Saves 300-dpi 4x5 visual comparison PNG `fig_stage2c_opt_4fields_2d.png` (showing
     `2b16a01`, `post_k6`, `pre_k6`, `pre_post_k6`, `pre_post_k9` directly!).

Env vars: BENCH_IN, BENCH_OUT, N_JOBS.
"""
import json
import os
import shutil
import sys
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from ozstar_orbit_template_suite import _ensure_bal
from ozstar_s94_arc_removal import _pick_spots
from ozstar_s94_arc_removal_v2 import _q5_canonical_any
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from ozstar_s94_orbit_and_veto_spline import _episode_sky_meta, _fit_irls_basis, _hi_elev_indices
from tessreduce.spline_background import (
	fit_spline_strap_background,
	fit_stage2_donut_streamline,
	fit_stage2_radon_curv_jackknife,
	quiet_ref_indices,
)

FIELDS = ('s43_ecl', 's67_south', 's94_331', 's94_326')


def _apply_zm_svd(R_in, B_al, sig2, mjd, on_ccd, eval_mask, elev_idx, svd_k=6,
				  min_dmjd=6.0, min_ep_frames=6, tukey_c=4.685, min_snr=4.0, min_gain=0.004,
				  ridge=1e-3, max_norm=50.0, center_mode='median', shift_arr=None):
	"""Zero-meaned other-orbit SVD operator matching production Stage-2 mask semantics."""
	R_out = R_in.copy()
	sky_med, ep_meta = _episode_sky_meta(B_al, mjd, on_ccd, elev_idx)
	ny, nx = R_in.shape[1:]
	n_act = 0
	gains, snrs = [], []
	ep_cache = {}
	for em in ep_meta:
		e = em['frames']
		if len(e) < max(min_ep_frames, svd_k + 2):
			continue
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			if center_mode == 'mean':
				ctr = np.nanmean(R_in[e], axis=0)
			else:
				ctr = np.nanmedian(R_in[e], axis=0)
		ctr = np.nan_to_num(ctr, nan=0.0)
		R_zm = R_in[e] - ctr[None, :, :]
		X = np.stack([
			np.where(on_ccd & np.isfinite(R_zm[j]), R_zm[j], 0.0).ravel()
			for j in range(len(e))
		], axis=0)
		norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
		try:
			_, s, vt = np.linalg.svd(X / norms, full_matrices=False)
		except np.linalg.LinAlgError:
			continue
		r_k = min(int(svd_k), vt.shape[0])
		# Only retain modes if matrix has real rank
		ep_cache[em['ep_id']] = dict(U=vt[:r_k].T.copy())

	# Also record Orbit-1 vs Orbit-2 pointing shift diagnostic
	shift_diff = None
	if shift_arr is not None and len(ep_meta) >= 2:
		d_list = []
		for em in ep_meta:
			cands = [d for d in ep_meta if abs(d['mjd_med'] - em['mjd_med']) >= min_dmjd and d['sign'] == em['sign']]
			if cands:
				b = min(cands, key=lambda d: abs(float(np.median(d['sky'])) - float(np.median(em['sky']))))
				dsh = np.nanmedian(shift_arr[em['frames']], axis=0) - np.nanmedian(shift_arr[b['frames']], axis=0)
				d_list.append((em['ep_id'], b['ep_id'], round(float(dsh[0]), 3), round(float(dsh[1]), 3)))
		shift_diff = d_list

	target_set = set(int(i) for i in elev_idx)
	for em in ep_meta:
		cands = [d for d in ep_meta if abs(d['mjd_med'] - em['mjd_med']) >= min_dmjd]
		if not cands:
			continue
		same_sign = [d for d in cands if d['sign'] == em['sign']]
		pool = same_sign if same_sign else cands
		valid = [d for d in pool if d['ep_id'] in ep_cache]
		if not valid:
			continue
		best_ep = min(valid, key=lambda d: abs(float(np.median(d['sky'])) - float(np.median(em['sky']))))
		U = ep_cache[best_ep['ep_id']]['U']
		for t in em['frames']:
			if int(t) not in target_set:
				continue
			sd_2d = np.sqrt(np.maximum(sig2[t], 0.25))
			ev = eval_mask & np.isfinite(R_in[t]) & np.isfinite(sd_2d)
			if int(np.sum(ev)) < 150:
				continue
			y = R_in[t][ev]
			sd = sd_2d[ev]
			scale_f = float(np.median(sd)) * np.sqrt(float(np.sum(ev)))
			T_flux = U[ev.ravel(), :] * scale_f
			beta, active, snr, gain = _fit_irls_basis(
				y, T_flux, sd, c=tukey_c, ridge=ridge,
				min_snr=min_snr, min_gain=min_gain, max_norm=max_norm,
			)
			if active:
				pred_2d = (U @ (beta * scale_f)).reshape(ny, nx)
				R_out[t] = np.where(on_ccd & np.isfinite(R_in[t]), R_in[t] - pred_2d, R_in[t])
				n_act += 1
				gains.append(gain)
				snrs.append(snr)
	return R_out, dict(n_active=n_act, n_elev=len(elev_idx), med_gain=round(float(np.median(gains)), 4) if gains else 0.0, shift_diff=shift_diff)


def _run_s1_only(fd, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=False, stage2_mode='none',
		stage2_streamline=False,
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def _run_rad_sl(R_in, sig2, bad, donor_ok, eval_ok, elev, mjd):
	"""Run exact production Stage-2 Radon + Stage-2b hollow-donut streamline on `elev`."""
	R_hi = R_in[elev].copy()
	s2_hi = sig2[elev]
	b_hi = bad[elev]
	lf = np.arange(len(elev), dtype=np.int64)
	B_rad, _ = fit_stage2_radon_curv_jackknife(R_hi, s2_hi, b_hi, donor_ok, eval_ok, lf, mjd=mjd[elev], r_h=5.0)
	B_sl, _ = fit_stage2_donut_streamline(R_hi - B_rad, s2_hi, b_hi, donor_ok, eval_ok, lf)
	R_out = R_in.copy()
	upd = (~b_hi) & np.isfinite(R_hi)
	R_hi[upd] -= (B_rad + B_sl)[upd]
	R_out[elev] = R_hi
	return R_out


def _null_check(seed=123):
	rng = np.random.default_rng(seed)
	ny, nx, T = 90, 90, 60
	on_ccd = np.ones((ny, nx), dtype=bool)
	on_ccd[:2, :] = False
	on_ccd[:, :2] = False
	R_n = rng.standard_normal((T, ny, nx)) * 5.0
	sig2 = np.full((T, ny, nx), 25.0)
	mjd = np.concatenate([np.linspace(0.0, 0.08, 30), np.linspace(13.0, 13.08, 30)])
	sky = np.concatenate([np.linspace(40000.0, 12000.0, 30), np.linspace(40000.0, 12000.0, 30)])
	B_al = sky[:, None, None] * np.ones((1, ny, nx))
	top = np.arange(T, dtype=np.int64)
	return {f'k{k}': _apply_zm_svd(R_n, B_al, sig2, mjd, on_ccd, on_ccd, top, svd_k=k)[1]['n_active'] for k in (3, 6, 9, 12)}


def _inject_aligned_prf(R_s1, prf_2d, sy, sx, amp_t, vel_yx=(0.0, 0.0), t0=0):
	"""Inject PRF directly onto aligned Stage-1 residual cube for rapid Stage-2/2c safety audit."""
	T, ny, nx = R_s1.shape
	ph, pw = prf_2d.shape
	hy, hx = ph // 2, pw // 2
	out = R_s1.copy()
	from scipy.ndimage import shift as nd_shift
	for t in range(T):
		a = float(amp_t[t])
		if a == 0.0:
			continue
		vy, vx = vel_yx
		cy = sy + vy * (t - t0)
		cx = sx + vx * (t - t0)
		iy, ix = int(round(cy)), int(round(cx))
		dy, dx = cy - iy, cx - ix
		stamp = nd_shift(prf_2d, [dy, dx], order=3, mode='constant', cval=0.0)
		s = float(np.sum(stamp))
		if s > 0:
			stamp = stamp * (a / s)
		y0, y1 = max(0, iy - hy), min(ny, iy - hy + ph)
		x0, x1 = max(0, ix - hx), min(nx, ix - hx + pw)
		if y1 > y0 and x1 > x0:
			sy0, sy1 = y0 - (iy - hy), y1 - (iy - hy)
			sx0, sx1 = x0 - (ix - hx), x1 - (ix - hx)
			out[t, y0:y1, x0:x1] += stamp[sy0:sy1, sx0:sx1]
	return out


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_stage2c_opt'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(null={}, fields={}, safety={})

	print('=== 1. White-noise NULL check (k=3,6,9,12) ===', flush=True)
	out['null'] = _null_check()
	print('  null_active =', json.dumps(out['null']), flush=True)

	print('\n=== 2. Rank & ordering sweep across 4 two-orbit fields ===', flush=True)
	fig_maps = {}
	cache_s1 = {}
	for lbl in FIELDS:
		fd = _load_npz_field(cache_dir, lbl)
		R_s1, rc, B, d = _run_s1_only(fd, n_jobs=n_jobs)
		st = _ensure_bal(_eval_state(fd, R_s1, B, rc, diag=d), B, R_s1)
		elev = _hi_elev_indices(st['B_al'], st['on_ccd'], st['top'])
		bad = (~np.isfinite(R_s1)) | (~st['on_ccd'][None, :, :])
		# Match production Radon donor/eval mask (unmasked straps when conv_strap+strap_jackknife)
		rad_ok = st['on_ccd'] & (~st['sat']) & (st['w_st'] > 0.55)
		rad_don = st['on_ccd'] & (~st['sat']) & (st['w_st'] > 0.25)
		ref_t = 130 if lbl == 's94_326' else (185 if lbl == 's94_331' else int(st['top'][0]))
		sig_r = np.sqrt(np.maximum(st['sig2'][ref_t], 0.25))

		# Baseline 2b16a01 (Radon + streamline only)
		R_2b = _run_rad_sl(R_s1, st['sig2'], bad, rad_don, rad_ok, elev, fd['mjd'])
		res = dict(b2b=R_2b)
		# Rank sweep POST 2b16a01
		for k in (3, 6, 9, 12):
			res[f'post_k{k}'], dg = _apply_zm_svd(R_2b, st['B_al'], st['sig2'], fd['mjd'], st['on_ccd'], rad_ok, elev, svd_k=k, shift_arr=fd['shift'])
			if k == 6:
				sh_diff = dg['shift_diff']
		# Pre & Pre+Post orderings!
		R_pre6_only, _ = _apply_zm_svd(R_s1, st['B_al'], st['sig2'], fd['mjd'], st['on_ccd'], rad_ok, elev, svd_k=6)
		res['pre_k6'] = _run_rad_sl(R_pre6_only, st['sig2'], bad, rad_don, rad_ok, elev, fd['mjd'])
		res['pre_post_k6'], _ = _apply_zm_svd(res['pre_k6'], st['B_al'], st['sig2'], fd['mjd'], st['on_ccd'], rad_ok, elev, svd_k=6)

		R_pre9_only, _ = _apply_zm_svd(R_s1, st['B_al'], st['sig2'], fd['mjd'], st['on_ccd'], rad_ok, elev, svd_k=9)
		res['pre_k9'] = _run_rad_sl(R_pre9_only, st['sig2'], bad, rad_don, rad_ok, elev, fd['mjd'])
		res['pre_post_k9'], _ = _apply_zm_svd(res['pre_k9'], st['B_al'], st['sig2'], fd['mjd'], st['on_ccd'], rad_ok, elev, svd_k=9)

		R_pre12_only, _ = _apply_zm_svd(R_s1, st['B_al'], st['sig2'], fd['mjd'], st['on_ccd'], rad_ok, elev, svd_k=12)
		res['pre_k12'] = _run_rad_sl(R_pre12_only, st['sig2'], bad, rad_don, rad_ok, elev, fd['mjd'])
		res['pre_post_k12'], _ = _apply_zm_svd(res['pre_k12'], st['B_al'], st['sig2'], fd['mjd'], st['on_ccd'], rad_ok, elev, svd_k=12)

		frec = dict(ref_t=ref_t, shift_diff=sh_diff)
		for key in ('b2b', 'post_k3', 'post_k6', 'post_k9', 'post_k12', 'pre_k6', 'pre_post_k6', 'pre_post_k9', 'pre_post_k12'):
			mm = _metrics(res[key], st, st['sky_al'])
			pt = _fft_peak_ratio(res[key][ref_t] / sig_r, st['sky_al'])[0]
			frec[key] = dict(m_d=mm['m_d'], z5d=mm['z5d'], psd=mm['psd'], psd_tref=round(pt, 1))
		out['fields'][lbl] = frec
		print(f"  [{lbl:9s}] sh_diff={sh_diff}", flush=True)
		for key in ('b2b', 'post_k3', 'post_k6', 'post_k9', 'post_k12', 'pre_k6', 'pre_post_k6', 'pre_post_k9', 'pre_post_k12'):
			r = frec[key]
			print(f"    {key:12s}: {r['m_d']:.2f}/{r['z5d']:.1f}/{r['psd']:.0f} (t{ref_t}={r['psd_tref']:.0f})", flush=True)

		fig_maps[lbl] = dict(
			ref_t=ref_t, on_ccd=st['on_ccd'], sig_r=sig_r,
			imgs={k: res[k][ref_t] for k in ('b2b', 'post_k6', 'pre_k6', 'pre_post_k6', 'pre_post_k9')},
			lbls={k: f"{frec[k]['m_d']:.2f}/{frec[k]['z5d']:.1f}/{frec[k]['psd']:.0f} (t={frec[k]['psd_tref']:.0f})" for k in ('b2b', 'post_k6', 'pre_k6', 'pre_post_k6', 'pre_post_k9')},
		)
		if lbl in ('s94_326', 's94_331'):
			cache_s1[lbl] = (fd, R_s1, st, elev, bad, rad_don, rad_ok, res['b2b'], res['post_k6'], res['pre_k6'], res['pre_post_k6'], res['pre_post_k9'])

	# 3. Fast Stage-2/2c transient safety audit (incl. decaying SN, fast-rising SN, periodic variable!)
	print('\n=== 3. Transient safety audit (aligned injection on S94 326 & S94 331, 3 spots x 7 scenarios) ===', flush=True)
	for lbl, ep_idx in [('s94_326', 2), ('s94_331', 3)]:
		fd, R_s1, st, elev, bad, rad_don, rad_ok, R0_2b, R0_p6, R0_pr6, R0_pp6, R0_pp9 = cache_s1[lbl]
		T = R_s1.shape[0]
		mjd = fd['mjd']
		_, ep_meta = _episode_sky_meta(st['B_al'], mjd, st['on_ccd'], elev)
		ep_ef = ep_meta[ep_idx]['frames']
		spots = _pick_spots(st['sky_al'], n_spots=3, min_sep=14.0)
		q_idx = quiet_ref_indices(fd['flux_raw'], mjd, fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], mjd, fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
		post_m = ~np.isin(np.arange(T), q_union)
		dt_d = mjd - float(mjd[int(np.flatnonzero(post_m)[0])]) if np.any(post_m) else np.zeros(T)
		st_ef = np.sort(np.intersect1d(elev, np.flatnonzero(post_m)))
		amp_st = np.where(post_m, 200.0, 0.0)
		amp_dec = np.where(post_m, 200.0 * (10.0 ** (-0.4 * 0.15 * np.maximum(dt_d, 0.0))), 0.0)
		amp_rise = np.where(post_m, 50.0 + 150.0 * np.clip(dt_d / 15.0, 0.0, 1.0), 0.0)
		amp_ep = np.where(np.isin(np.arange(T), ep_ef), 200.0, 0.0)
		pk = int(ep_ef[len(ep_ef) // 2])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)
		mov_ef = ep_ef[:min(8, len(ep_ef))]
		amp_mv = np.where(np.isin(np.arange(T), mov_ef), 200.0, 0.0)
		# Rapid periodic variable (P=0.25 d) in both orbits — honest edge test!
		amp_var = np.where(post_m, 150.0 * (1.0 + np.sin(2.0 * np.pi * dt_d / 0.25)), 0.0)

		srec = {}
		# Full 7-scenario x 3-spot fast check on Stage-2c directly (post_k6, post_k9, post_k12)
		R0_p9, _ = _apply_zm_svd(R0_2b, st['B_al'], st['sig2'], mjd, st['on_ccd'], rad_ok, elev, svd_k=9)
		R0_p12, _ = _apply_zm_svd(R0_2b, st['B_al'], st['sig2'], mjd, st['on_ccd'], rad_ok, elev, svd_k=12)
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('decay_sn_0p15', (0.0, 0.0), amp_dec, st_ef),
			('rise_sn_15d', (0.0, 0.0), amp_rise, st_ef),
			('static_ep_only_200', (0.0, 0.0), amp_ep, ep_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
			('var_P0p25d', (0.0, 0.0), amp_var, st_ef),
		]:
			keys = ['post_k6', 'post_k9', 'post_k12']
			run_pre = (lbl == 's94_326' and scen in ('static_post_200', 'decay_sn_0p15', 'mover_0p08'))
			if run_pre:
				keys += ['b2b', 'pre_k6', 'pre_post_k6']
			vals = {k: [] for k in keys}
			for sy, sx in spots:
				Ri_2b = _inject_aligned_prf(R0_2b, fd['prf_2d'], sy, sx, amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_p6, _ = _apply_zm_svd(Ri_2b, st['B_al'], st['sig2'], mjd, st['on_ccd'], rad_ok, elev, svd_k=6)
				Ri_p9, _ = _apply_zm_svd(Ri_2b, st['B_al'], st['sig2'], mjd, st['on_ccd'], rad_ok, elev, svd_k=9)
				Ri_p12, _ = _apply_zm_svd(Ri_2b, st['B_al'], st['sig2'], mjd, st['on_ccd'], rad_ok, elev, svd_k=12)
				pairs = [('post_k6', Ri_p6, R0_p6), ('post_k9', Ri_p9, R0_p9), ('post_k12', Ri_p12, R0_p12)]
				if run_pre:
					Ri_s1 = _inject_aligned_prf(R_s1, fd['prf_2d'], sy, sx, amp_t, vel_yx=vel, t0=int(ef[0]))
					Ri_2b_full = _run_rad_sl(Ri_s1, st['sig2'], bad, rad_don, rad_ok, elev, mjd)
					Ri_pr6_0, _ = _apply_zm_svd(Ri_s1, st['B_al'], st['sig2'], mjd, st['on_ccd'], rad_ok, elev, svd_k=6)
					Ri_pr6 = _run_rad_sl(Ri_pr6_0, st['sig2'], bad, rad_don, rad_ok, elev, mjd)
					Ri_pp6, _ = _apply_zm_svd(Ri_pr6, st['B_al'], st['sig2'], mjd, st['on_ccd'], rad_ok, elev, svd_k=6)
					pairs += [('b2b', Ri_2b_full, R0_2b), ('pre_k6', Ri_pr6, R0_pr6), ('pre_post_k6', Ri_pp6, R0_pp6)]
				for k, arr, ref_a in pairs:
					qp, _ = _q5_canonical_any(arr, ref_a, fd['prf_2d'], sy, sx, vel, ef, amp_t)
					vals[k].append(round(qp, 4))
			meds = {k: round(float(np.median(v)), 4) for k, v in vals.items()}
			srec[scen] = meds
			msg = ' '.join(f"{k}={meds[k]:.4f}" for k in keys)
			print(f"  [{lbl:7s} {scen:18s}] {msg}", flush=True)
		out['safety'][lbl] = srec

	# 4. 300-dpi 4x5 visual comparison (directly plotting orb_zm_svd6 / pre / pre_post!)
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.5})
	cols = [
		('b2b', r'Prod \texttt{2b16a01}'),
		('post_k6', r'Post zm-SVD-6'),
		('pre_k6', r'Pre zm-SVD-6 $\to$ R+SL'),
		('pre_post_k6', r'Pre+Post zm-SVD-6'),
		('pre_post_k9', r'Pre+Post zm-SVD-9'),
	]
	fig, axes = plt.subplots(4, 5, figsize=(13.8, 10.6), gridspec_kw={'wspace': 0.34, 'hspace': 0.38, 'top': 0.92, 'bottom': 0.05, 'left': 0.05, 'right': 0.96})
	for ri, lbl in enumerate(FIELDS):
		fm = fig_maps[lbl]
		for ci, (k, ttl) in enumerate(cols):
			ax = axes[ri, ci]
			z = np.where(fm['on_ccd'], fm['imgs'][k] / fm['sig_r'], np.nan)
			im = ax.imshow(z, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{lbl.upper()} t={fm['ref_t']}: {ttl}\n{fm['lbls'][k]}", fontsize=6.8, pad=2.5)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=7.6)
			if ri == 3:
				ax.set_xlabel('Pixel X (px)', fontsize=7.6)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.0)
			if ci == 4:
				cb.set_label(r'Residual ($\sigma$)', fontsize=6.8)
	fig.suptitle(r'Stage-2c zero-meaned other-orbit SVD rank \& ordering optimization', y=0.965, fontsize=10.0)
	p_png = os.path.join(bench_out, 'fig_stage2c_opt_4fields_2d.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	pj = os.path.join(bench_out, 'ozstar_s94_stage2c_opt.json')
	with open(pj, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"\nDONE elapsed={out['elapsed_s']}s saved={pj}\n  {p_png}", flush=True)


if __name__ == '__main__':
	main()

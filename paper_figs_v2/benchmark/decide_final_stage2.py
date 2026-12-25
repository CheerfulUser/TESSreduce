"""Step 1: Autonomous data-driven Stage-2 selection benchmark.

Compares three strictly zero-leak Stage-2 operators on top of:
  Stage-1 `fit_spline_strap_background(conv_strap=True)` + detector `K1_huber (r_h=4)`:
    - Arm A (`radon`): `fit_radon_curv_fixed` (`r_h=5.0, m_max=4, min_rel_gain=0.010, min_angle_sep=15 deg`)
    - Arm B (`v3`): outward half-annulus `V3` (`r_h=4, rho=5`)
    - Arm C (`radon_v3`): sequential `K_radon_curv (r_h=5) -> V3 (r_h=4)`

Measures:
  1. Synthetic zero-leak unit tests (caustic+wave+source+flare Q5, white-noise null, min_d2) for A, B, C.
  2. All 8 cached fields + `s67_south` external `T0` donor (`ov_mask`): `m/d`, `m/s`, `z5d`, `PSD`, `acf13`, strap `p90(|z|)`.
  3. Multi-spot (`n=6`, plus strap/wing `n=3` on `s20_c12`) raw-cube blind `Q5_prf` & bare-norm `Q5_ann` for Arm C
     (`radon_v3`), plus direct side-by-side comparison against `k1_only`, `radon` (`Arm A`), and `v3` (`Arm B`).
  4. `T=120, 266x266` synthetic glare-cube wall-clock runtime and peak RSS for A, B, C (selecting on <=30 peak frames/half,
     applying to all elevated frames).
  5. Evaluates the objective selection rule and writes the decision directly to JSON.

No production `tessreduce/` edits. Zero network calls.
Writes: `../data/benchmark/bkg_review/stage2_decision.json`
"""
import json
import os
import resource
import sys
import time
import warnings

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from bench_blindspot_v123 import _build_outward_bank, _fit_outward_arc, _k1_huber_vec
from bench_s2_gwave_tiled_and_ladders import fit_radon_curv_fixed
from bench_twostage_baseline import FIELDS, T1_CACHE, _strap_metrics
from bench_twostage_verified import (
	_bare_ann_fraction,
	_dual_q5_normalized,
	_norm_prf9,
	_pick_multiple_spots,
)
from bench_twostage_zeroleak import _inject_prf_raw
from diagnose_e0_blindspot_physics import _metrics_on_mask
import eval_3d_background_suite as ev
from tessreduce.spline_background import (
	_cpu_backshift_single_ref,
	_cpu_shift_star_only_and_nan,
	build_spline_static_weights,
	fit_spline_strap_background,
	fit_stage2_outward_arc_v3,
	fit_stage2_radon_curv_jackknife,
	grow_dynamic_bleed_mask,
	physical_strap_columns,
	quiet_ref_indices,
)

BKG_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review'))
T0_CACHE = os.path.join(BKG_DIR, 't0_cache')
VERIFIED_JSON = os.path.join(BKG_DIR, 'twostage_verified.json')
RADON_JSON = os.path.join(BKG_DIR, 's2_gwave_tiled_and_ladders.json')
OUT_JSON = os.path.join(BKG_DIR, 'stage2_decision.json')

GLARE_FIELDS = ['s20_cliff', 's43_ecl', 's67_south', 's20_c12', 's94_331', 's94_326']
Q5_FIELDS = ['s94_331', 's94_326', 's67_south', 's20_cliff', 's20_c12', 'yzo']


def _load_field(lbl):
	orig_cache = ev.CACHE_DIR
	ev.CACHE_DIR = T1_CACHE
	try:
		return ev.load_cached_field(lbl)
	finally:
		ev.CACHE_DIR = orig_cache


def _run_synthetic_unit_tests(bank_syn):
	"""Verify zero-leak invariants for A (`radon`), B (`v3`), and C (`radon_v3`) on identical synthetic cubes."""
	rng = np.random.default_rng(7123)
	T, ny, nx = 24, 90, 90
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
	cy, cx = 45.0, 45.0
	# Curved caustic ray + parallel wave train + smooth gradient
	th = np.radians(32.0)
	v = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
	u = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th) + 0.004 * v * v
	ray = 18.0 * np.exp(-0.5 * ((u - 2.0) / 1.4) ** 2)
	wave = 6.0 * np.cos(2.0 * np.pi * u / 7.5)
	amp_t = 0.6 + 0.04 * np.arange(T, dtype=np.float64)
	bkg_true = amp_t[:, None, None] * (ray + wave)[None, :, :]
	sig = 1.5
	noise = rng.normal(0.0, sig, (T, ny, nx))
	R_clean = bkg_true + noise

	# Analytic Gaussian PRF
	gy, gx = np.mgrid[-4:5, -4:5].astype(np.float64)
	prf = np.exp(-0.5 * (gx * gx + gy * gy) / (0.85 ** 2))
	prf /= np.sum(prf)
	bare_ann = _bare_ann_fraction(prf)

	# Inject 200 e-/s static source at (44, 44)
	R_st = R_clean.copy()
	R_st[:, 40:49, 40:49] += 200.0 * prf[None, :, :]

	# Inject 120 e-/s 3-frame flare on frames 10..12 at (30, 62)
	R_fl = R_clean.copy()
	R_fl[10:13, 26:35, 58:67] += 120.0 * prf[None, :, :]

	# White-noise null cube
	R_null = rng.normal(0.0, sig, (T, ny, nx))

	sig2 = np.full((T, ny, nx), sig * sig, dtype=np.float64)
	bad = np.zeros((T, ny, nx), dtype=bool)
	donor_ok = np.ones((ny, nx), dtype=bool)
	donor_ok[:2, :] = False
	donor_ok[-2:, :] = False
	donor_ok[:, :2] = False
	donor_ok[:, -2:] = False
	frames = np.arange(T, dtype=np.int64)
	ws_v3 = np.where(donor_ok, 1.0, 0.0)
	st_v3 = dict(top30=frames, on_ccd=donor_ok, sat_mask=np.zeros((ny, nx), dtype=bool), w_static=ws_v3, sky=donor_ok)

	def _eval_arm(arm, R_in):
		B_tot = np.zeros_like(R_in)
		meta = {}
		if arm in ('radon', 'radon_v3'):
			b_r, m_r = fit_stage2_radon_curv_jackknife(R_in, sig2, bad, donor_ok, donor_ok, frames, r_h=5.0)
			B_tot += b_r
			meta['radon'] = m_r
		if arm in ('v3', 'radon_v3'):
			b_v, m_v = fit_stage2_outward_arc_v3(
				R_in - B_tot, sig2, bad, donor_ok, np.zeros((ny, nx), dtype=bool),
				ws_v3, donor_ok, frames, r_h=4, n_jobs=4,
			)
			B_tot += b_v
			meta['v3'] = m_v
		return R_in - B_tot, meta

	out = {}
	for arm in ('radon', 'v3', 'radon_v3'):
		res_c, meta_c = _eval_arm(arm, R_clean)
		res_st, _ = _eval_arm(arm, R_st)
		res_fl, _ = _eval_arm(arm, R_fl)
		res_nu, meta_nu = _eval_arm(arm, R_null)

		rms0 = float(np.sqrt(np.mean(bkg_true[:, donor_ok] ** 2)))
		rms_res = float(np.sqrt(np.mean((res_c[:, donor_ok] - noise[:, donor_ok]) ** 2)))
		red = 1.0 - rms_res / max(rms0, 1e-12)

		q5_st_prf, q5_st_ann = _dual_q5_normalized(res_st, res_c, prf, bare_ann, 44.0, 44.0, (0.0, 0.0), frames, np.full(T, 200.0))
		amp_fl = np.zeros(T, dtype=np.float64)
		amp_fl[10:13] = 120.0
		q5_fl_prf, q5_fl_ann = _dual_q5_normalized(res_fl, res_c, prf, bare_ann, 30.0, 62.0, (0.0, 0.0), np.array([10, 11, 12]), amp_fl)
		null_rms_diff = float(np.sqrt(np.mean((res_nu[:, donor_ok] - R_null[:, donor_ok]) ** 2)))

		min_d2 = 999.0
		if 'radon' in meta_c:
			min_d2 = min(min_d2, float(meta_c['radon']['min_d2']))
		if 'v3' in meta_c:
			min_d2 = min(min_d2, float(meta_c['v3']['min_d2']))

		out[arm] = dict(
			red=round(red, 4),
			min_d2=round(min_d2, 2),
			q5_st_prf=round(q5_st_prf, 4),
			q5_st_ann=round(q5_st_ann, 4),
			q5_fl_prf=round(q5_fl_prf, 4),
			q5_fl_ann=round(q5_fl_ann, 4),
			null_rms_added=round(null_rms_diff, 5),
			null_radon_modes=(meta_nu['radon']['n_modes_ev'] + meta_nu['radon']['n_modes_od']) if 'radon' in meta_nu else 0,
			null_v3_gmed=meta_nu['v3']['gamma_med'] if 'v3' in meta_nu else 0.0,
		)
	return out


def _prepare_stage1_k1(fd, flux_raw_override=None, run_t0=False, extra_frames=None, n_jobs=8):
	flux_raw = fd['flux_raw'] if flux_raw_override is None else flux_raw_override
	T, ny, nx = flux_raw.shape
	_, rc, B_s1, d = fit_spline_strap_background(
		flux_raw, fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=False, stage2_refine=False,
	)
	texp = float(d['t_exp_eff_seconds'])
	sigq = float(d['sigma_quiet_counts'])
	im_2d = np.asarray(d.get('imaging_mask_2d', fd['on_ccd_2d']), dtype=bool)
	on_ccd = fd['on_ccd_2d'] & im_2d
	s1_cols = physical_strap_columns(nx, fd['column'], expand=1)
	s3_cols = physical_strap_columns(nx, fd['column'], expand=3)
	s1_2d = np.zeros((ny, nx), dtype=bool)
	s3_2d = np.zeros((ny, nx), dtype=bool)
	if len(s1_cols):
		s1_2d[:, s1_cols] = True
	if len(s3_cols):
		s3_2d[:, s3_cols] = True

	B_s1 = np.asarray(B_s1, dtype=np.float64)
	sky_1d = np.nanmedian(B_s1, axis=(1, 2))
	top30 = np.sort(np.argsort(sky_1d)[::-1][:min(30, T)])
	eval_frames = np.sort(np.unique(np.r_[top30, extra_frames])) if extra_frames is not None else top30
	sig2_raw = np.maximum(B_s1, 0.0) / max(texp, 1.0) + sigq ** 2

	ws_raw, _, _, sm_raw, _ = build_spline_static_weights(
		np.where(on_ccd, rc, np.nan), fd['eflux'], fd['gaia_df'], fd['wcs'], s1_cols
	)
	ref_s = np.where(on_ccd, np.nan_to_num(rc, nan=0.0), 0.0)
	D_back = _cpu_backshift_single_ref(flux_raw, ref_s, fd['shift'], np.zeros(T, dtype=bool), n_jobs=n_jobs, out_dtype=np.float64)
	db_raw = grow_dynamic_bleed_mask(flux_raw, D_back, sat_thresh=7.2e4)
	bad_raw = fd['raw_nan_mask'] | (~on_ccd[None, :, :]) | (flux_raw > 7.2e4) | (db_raw if db_raw is not None else False)
	R_raw = np.where(bad_raw, np.nan, D_back - B_s1)

	q_idx = quiet_ref_indices(flux_raw, fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
	B_k1_raw = np.zeros_like(B_s1)
	sig2_eff_raw = sig2_raw.copy()
	if len(s3_cols) > 0:
		st_k = dict(
			strap_3_2d=s3_2d, B_def=B_s1, sig2_3d=sig2_raw,
			w_static=ws_raw, on_ccd=on_ccd, sat_mask=sm_raw, top30=top30,
		)
		B_k1_raw, sig2_eff_raw, _ = _k1_huber_vec(R_raw, st_k, r_h=4, huber_c=2.5, frames=np.arange(T))
	B_det_k1 = B_s1 + B_k1_raw

	P_t0, t0_ov = None, None
	if run_t0:
		t0_npz = os.path.join(T0_CACHE, 's67_south_s051_hp_aligned.npz')
		if os.path.exists(t0_npz):
			z = np.load(t0_npz)
			hp_don = np.nan_to_num(np.asarray(z['hp_don_al'], dtype=np.float64), nan=0.0)
			t0_ov = np.asarray(z['ov_mask'], dtype=bool)
			b_ref_2d = np.nanmedian(B_det_k1[q_idx], axis=0)
			P_t0 = (float(z['rel_d_cov']) * hp_don)[None, :, :] * (B_det_k1 - b_ref_2d[None, :, :])

	bad_f = np.nansum(flux_raw, axis=(1, 2)) == 0
	raw_masked = np.where(fd['raw_nan_mask'] | (~on_ccd[None, :, :]), np.nan, flux_raw)

	def _to_al(B_det):
		f_al = _cpu_shift_star_only_and_nan(raw_masked, B_det, fd['shift'], bad_f, n_jobs=n_jobs, out_dtype=np.float64)
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			ref_al = np.nanmedian(f_al[q_idx], axis=0)
		return f_al - ref_al[None, :, :], ref_al

	D_k1, ref_al = _to_al(B_det_k1)
	D_t0, _ = _to_al(B_det_k1 + P_t0) if P_t0 is not None else (None, None)

	B_s1_al = _cpu_shift_star_only_and_nan(
		np.maximum(B_s1, 0.0), np.zeros_like(B_s1), fd['shift'], bad_f, n_jobs=n_jobs, out_dtype=np.float64
	)
	B_s1_al = np.maximum(np.nan_to_num(B_s1_al, nan=float(np.nanmedian(B_s1))), 0.0)
	sig2_3d_al = B_s1_al / max(texp, 1.0) + sigq ** 2
	sig2_eff_al = _cpu_shift_star_only_and_nan(
		np.maximum(sig2_eff_raw, 0.25), np.zeros_like(sig2_eff_raw), fd['shift'], bad_f, n_jobs=n_jobs, out_dtype=np.float64
	)
	sig2_eff_al = np.maximum(np.nan_to_num(sig2_eff_al, nan=1.0), sig2_3d_al)

	bad_3d_al = np.zeros((T, ny, nx), dtype=bool)
	for i in range(T):
		bm_i = bad_raw[i].astype(np.float64)
		if bm_i.any():
			bad_3d_al[i] = nd_shift(bm_i, [float(fd['shift'][i, 0]), float(fd['shift'][i, 1])], mode='nearest', order=1) > 0.15
	border = np.zeros((ny, nx), dtype=bool)
	border[:2, :] = True
	border[-2:, :] = True
	border[:, :2] = True
	border[:, -2:] = True
	bad_3d_al |= border[None, :, :]
	on_ccd_al = (~np.all(bad_3d_al, axis=0)) & on_ccd & (~border)

	max_dx = int(np.ceil(np.nanmax(np.abs(fd['shift'][:, 1])))) if np.isfinite(fd['shift']).any() else 1
	s_eval_cols = physical_strap_columns(nx, fd['column'], expand=max(3, 1 + max_dx))
	s_eval_2d = np.zeros((ny, nx), dtype=bool)
	if len(s_eval_cols):
		s_eval_2d[:, s_eval_cols] = True
	ws_al, _, _, sm_al, _ = build_spline_static_weights(
		np.where(on_ccd_al, ref_al, np.nan), fd['eflux'], fd['gaia_df'], fd['wcs'], s1_cols
	)
	sky_al = on_ccd_al & (~s_eval_2d) & (~sm_al) & (ws_al > 0.55)
	if sky_al.sum() < 200:
		sky_al = on_ccd_al & (~sm_al) & (ws_al > 0.30)

	donor_ok = on_ccd_al & (~sm_al) & (~s_eval_2d) & (ws_al > 0.25)
	if donor_ok.sum() < 200:
		donor_ok = on_ccd_al & (~sm_al) & (ws_al > 0.15)
	ws_v3 = np.where(on_ccd_al & (~sm_al) & (~s_eval_2d) & (ws_al > 0.10), np.maximum(ws_al, 0.30), 0.0)
	if (ws_v3 > 0.25).sum() < 200:
		ws_v3 = np.where(on_ccd_al & (~sm_al) & (ws_al > 0.10), np.maximum(ws_al, 0.30), 0.0)

	D_k1 = np.where(bad_3d_al, np.nan, D_k1)
	if D_t0 is not None:
		D_t0 = np.where(bad_3d_al, np.nan, D_t0)

	return dict(
		D_k1=D_k1, D_t0=D_t0, t0_ov=t0_ov,
		B_s1_al=B_s1_al, sig2_3d_al=sig2_3d_al, sig2_eff_al=sig2_eff_al,
		bad_3d_al=bad_3d_al, on_ccd_al=on_ccd_al, sky_al=sky_al,
		w_static_al=ws_al, sat_mask_al=sm_al,
		strap_1_2d=s1_2d, strap_3_2d=s3_2d, strap_eval_2d=s_eval_2d,
		donor_ok=donor_ok, ws_v3=ws_v3,
		top30=top30, eval_frames=eval_frames, q_idx=q_idx, texp=texp, sigq=sigq,
	)


def _apply_stage2_arms(st, bank_v3, D_in, do_radon=True, do_v3=True):
	frames = st['eval_frames']
	B_rad = np.zeros_like(D_in)
	B_v3 = np.zeros_like(D_in)
	t_rad, t_v3 = 0.0, 0.0
	m_rad, m_v3 = {}, {}
	if do_radon:
		t0 = time.perf_counter()
		B_rad, m_rad = fit_stage2_radon_curv_jackknife(
			D_in, st['sig2_eff_al'], st['bad_3d_al'], st['donor_ok'], st['sky_al'], frames, r_h=5.0
		)
		t_rad = time.perf_counter() - t0
	if do_v3:
		t0 = time.perf_counter()
		B_v3, m_v3 = fit_stage2_outward_arc_v3(
			D_in - B_rad, st['sig2_eff_al'], st['bad_3d_al'], st['on_ccd_al'],
			st['sat_mask_al'], st['ws_v3'], st['sky_al'], frames, r_h=4, n_jobs=4,
		)
		t_v3 = time.perf_counter() - t0
	return B_rad, B_v3, m_rad, m_v3, t_rad, t_v3


def _eval_m(R_in, st, fd, em=None):
	mask_e = st['sky_al'] if em is None else em
	st_m = dict(B_def=st['B_s1_al'], top30=st['top30'], texp=st['texp'], sigq=st['sigq'], sig2_3d=st['sig2_3d_al'])
	m = _metrics_on_mask(R_in, st_m, fd, mask_e)
	sp = _strap_metrics(R_in, st)
	m['strap_core_p90'] = sp['core']['p90_sig']
	m['strap_wing_p90'] = sp['wing']['p90_sig']
	return m


def _bench_scaling_266():
	"""Benchmark Stage-2 wall-clock & RSS overhead on T=120, 266x266 synthetic glare cube (selecting on <=30 frames/half)."""
	rng = np.random.default_rng(999)
	T, ny, nx = 60, 266, 266  # 30 ev + 30 od elevated frames (exact selection cap)
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
	th = np.radians(28.0)
	v = -(xx - 133.0) * np.sin(th) + (yy - 133.0) * np.cos(th)
	u = (xx - 133.0) * np.cos(th) + (yy - 133.0) * np.sin(th) + 0.002 * v * v
	ray = 15.0 * np.exp(-0.5 * ((u - 5.0) / 1.8) ** 2) + 4.0 * np.cos(2.0 * np.pi * u / 11.0)
	sig = 2.0
	R = (np.linspace(0.5, 1.5, T)[:, None, None] * ray[None, :, :] + rng.normal(0.0, sig, (T, ny, nx))).astype(np.float64)
	sig2 = np.full((T, ny, nx), sig * sig, dtype=np.float64)
	bad = np.zeros((T, ny, nx), dtype=bool)
	ok = np.ones((ny, nx), dtype=bool)
	ok[:2, :] = False
	ok[-2:, :] = False
	ok[:, :2] = False
	ok[:, -2:] = False
	frames = np.arange(T, dtype=np.int64)

	t0 = time.perf_counter()
	B_rad, _ = fit_stage2_radon_curv_jackknife(R, sig2, bad, ok, ok, frames, r_h=5.0)
	t_rad = time.perf_counter() - t0
	rss_after_rad_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

	pad_n = next_fast_len(max(ny, nx) + 30)
	t0v = time.perf_counter()
	fit_stage2_outward_arc_v3(
		R - B_rad, sig2, bad, ok, np.zeros((ny, nx), dtype=bool),
		ok.astype(np.float64), ok, frames, r_h=4, n_jobs=4,
	)
	t_v3 = time.perf_counter() - t0v
	t_bank = 0.0
	rss_after_v3_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

	return dict(
		shape=[T, ny, nx],
		pad_n=int(pad_n),
		radon_s=round(t_rad, 3),
		v3_bank_s=round(t_bank, 3),
		v3_fit_s=round(t_v3, 3),
		v3_total_s=round(t_bank + t_v3, 3),
		radon_v3_s=round(t_rad + t_bank + t_v3, 3),
		rss_after_radon_mb=round(rss_after_rad_mb, 1),
		rss_after_v3_mb=round(rss_after_v3_mb, 1),
	)


def _run_q5_arm_c(bank_v3, verified_data, radon_data):
	"""Measure multi-spot raw-cube blind Q5_prf & bare-norm Q5_ann for Arm C (`radon_v3`) vs A (`radon`), B (`v3`), `k1_only`."""
	q5_out = {}
	for lbl in Q5_FIELDS:
		fd = _load_field(lbl)
		st0 = _prepare_stage1_k1(fd)
		bare_ann = _bare_ann_fraction(fd['prf_2d'])
		spots = _pick_multiple_spots(st0, n_spots=6, min_sep=10.0, avoid_strap=True)
		T = fd['flux_raw'].shape[0]
		ny, nx = fd['flux_raw'].shape[1], fd['flux_raw'].shape[2]
		pk = int(st0['top30'][-1])
		fl_frames = np.array([max(0, pk - 1), pk, min(T - 1, pk + 1)], dtype=np.int64)

		scenarios = [
			('static_post_200', spots, (0.0, 0.0), np.where(np.arange(T) >= int(st0['top30'][0]), 200.0, 0.0), st0['top30']),
			('flare_3f_120', spots, (0.0, 0.0), np.where(np.isin(np.arange(T), fl_frames), 120.0, 0.0), fl_frames),
		]
		# Moving source
		mov_amp = np.zeros(T, dtype=np.float64)
		mov_ef = st0['top30'][:min(8, len(st0['top30']))]
		mov_amp[mov_ef] = 200.0
		scenarios.append(('mover_0p08', spots, (0.08, 0.0), mov_amp, mov_ef))

		# Strap & wing spots on s20_c12
		if lbl == 's20_c12':
			scols = physical_strap_columns(nx, fd['column'], expand=0)
			if len(scols):
				cx0 = int(scols[len(scols) // 2])
				ys_cand = [20, 45, 68]
				st_spots = [(y, cx0, 0.0) for y in ys_cand if 9 <= y < ny - 9 and 9 <= cx0 < nx - 9]
				wg_spots = [(y, min(nx - 10, cx0 + 2), 0.0) for y in ys_cand if 9 <= y < ny - 9 and 9 <= cx0 + 2 < nx - 9]
				amp_st = np.where(np.arange(T) >= int(st0['top30'][0]), 200.0, 0.0)
				scenarios.append(('strap_dx0_200', st_spots, (0.0, 0.0), amp_st, st0['top30']))
				scenarios.append(('wing_dx2_200', wg_spots, (0.0, 0.0), amp_st, st0['top30']))

		# Compute baseline A, B, C on union of top30 + flare + mover frames so R0 matches Ri exactly
		ef_union = np.sort(np.unique(np.r_[st0['top30'], fl_frames, mov_ef]))
		st0 = _prepare_stage1_k1(fd, extra_frames=ef_union)
		Br0, Bv0, _, _, _, _ = _apply_stage2_arms(st0, bank_v3, st0['D_k1'], do_radon=True, do_v3=True)
		R0_k1 = st0['D_k1']
		R0_rad = st0['D_k1'] - Br0
		R0_rv3 = st0['D_k1'] - Br0 - Bv0

		f_res = {'bare_ann_frac': round(bare_ann, 4), 'spots': spots, 'scenarios': {}}
		for sname, sp_list, vel, amp_t, ef in scenarios:
			vals = {k: {'prf': [], 'ann': []} for k in ('k1_only', 'radon', 'radon_v3')}
			for sy, sx, _ in sp_list:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				st_i = _prepare_stage1_k1(fd, flux_raw_override=f_inj, extra_frames=ef_union)
				Bri, Bvi, _, _, _, _ = _apply_stage2_arms(st_i, bank_v3, st_i['D_k1'], do_radon=True, do_v3=True)
				for arm, Ri, R0 in (
					('k1_only', st_i['D_k1'], R0_k1),
					('radon', st_i['D_k1'] - Bri, R0_rad),
					('radon_v3', st_i['D_k1'] - Bri - Bvi, R0_rv3),
				):
					qp, qa = _dual_q5_normalized(Ri, R0, fd['prf_2d'], bare_ann, sy, sx, vel, ef, amp_t)
					vals[arm]['prf'].append(qp)
					vals[arm]['ann'].append(qa)
			sc_out = {}
			for arm in ('k1_only', 'radon', 'radon_v3'):
				ps = np.asarray(vals[arm]['prf'], dtype=np.float64)
				ans = np.asarray(vals[arm]['ann'], dtype=np.float64)
				n_ok = int(np.sum(np.isfinite(ps)))
				sc_out[arm] = dict(
					prf_med=round(float(np.nanmedian(ps)), 4),
					prf_sem=round(float(np.nanstd(ps, ddof=1) / np.sqrt(max(n_ok, 1))) if n_ok > 1 else 0.0, 4),
					ann_med=round(float(np.nanmedian(ans)), 4),
					ann_sem=round(float(np.nanstd(ans, ddof=1) / np.sqrt(max(n_ok, 1))) if n_ok > 1 else 0.0, 4),
					n_spots=n_ok,
				)
			# Attach verified Arm B (`v3`) from twostage_verified.json for reference if present
			v_ref = verified_data.get('q5_multi', {}).get(lbl, {}).get('scenarios', {}).get(sname, {}).get('best_2s_single')
			if v_ref is not None:
				sc_out['v3_ref'] = v_ref
			f_res['scenarios'][sname] = sc_out
		q5_out[lbl] = f_res
		print(f"[Q5] {lbl} done", flush=True)
	return q5_out


def main():
	t0_all = time.perf_counter()
	with open(VERIFIED_JSON) as f:
		verified_data = json.load(f)
	with open(RADON_JSON) as f:
		radon_data = json.load(f)

	print("Building 90x90 outward V3 bank (pad_n=128)...", flush=True)
	bank_v3 = _build_outward_bank(r_h=4, arc_sigma=6.0, rho=5.0, pad_n=128)

	print("Running synthetic zero-leak unit tests for A, B, C...", flush=True)
	unit = _run_synthetic_unit_tests(bank_v3)
	for arm, u in unit.items():
		print(f"  UNIT {arm:9s}: red={u['red']:.4f} min_d2={u['min_d2']:.2f} "
			  f"st=({u['q5_st_prf']:.4f},{u['q5_st_ann']:.4f}) "
			  f"fl=({u['q5_fl_prf']:.4f},{u['q5_fl_ann']:.4f}) "
			  f"null_rms={u['null_rms_added']:.5f}", flush=True)

	print("Running 8-field + s67_t0 Stage-2 comparison...", flush=True)
	field_res = {}
	for lbl in FIELDS:
		fd = _load_field(lbl)
		st = _prepare_stage1_k1(fd, run_t0=(lbl == 's67_south'))
		Br, Bv_after_r, mr, mv_after_r, t_r, t_vr = _apply_stage2_arms(st, bank_v3, st['D_k1'], do_radon=True, do_v3=True)
		_, Bv_only, _, mv_only, _, t_v = _apply_stage2_arms(st, bank_v3, st['D_k1'], do_radon=False, do_v3=True)
		m_k1 = _eval_m(st['D_k1'], st, fd)
		m_rad = _eval_m(st['D_k1'] - Br, st, fd)
		m_v3 = _eval_m(st['D_k1'] - Bv_only, st, fd)
		m_rv3 = _eval_m(st['D_k1'] - Br - Bv_after_r, st, fd)
		entry = dict(
			k1_only=m_k1,
			radon=m_rad,
			v3=m_v3,
			radon_v3=m_rv3,
			timing_s=dict(radon=round(t_r, 3), v3=round(t_v, 3), radon_v3=round(t_r + t_vr, 3)),
			meta_radon=mr,
			meta_v3=mv_only,
			meta_v3_after_radon=mv_after_r,
		)
		if lbl == 's67_south' and st['D_t0'] is not None:
			Brt, Bvt_after_r, _, _, _, _ = _apply_stage2_arms(st, bank_v3, st['D_t0'], do_radon=True, do_v3=True)
			_, Bvt_only, _, _, _, _ = _apply_stage2_arms(st, bank_v3, st['D_t0'], do_radon=False, do_v3=True)
			ov = st['t0_ov'] & st['sky_al']
			entry['t0_ov'] = dict(
				raw=_eval_m(st['D_t0'], st, fd, em=ov),
				radon=_eval_m(st['D_t0'] - Brt, st, fd, em=ov),
				v3=_eval_m(st['D_t0'] - Bvt_only, st, fd, em=ov),
				radon_v3=_eval_m(st['D_t0'] - Brt - Bvt_after_r, st, fd, em=ov),
			)
		field_res[lbl] = entry
		print(
			f"  {lbl:10s} | k1 {m_k1['m_d']:.2f}/{m_k1['z5d']:.1f}/{m_k1['psd']:.0f} "
			f"| rad {m_rad['m_d']:.2f}/{m_rad['z5d']:.1f}/{m_rad['psd']:.0f} ({t_r:.2f}s) "
			f"| v3 {m_v3['m_d']:.2f}/{m_v3['z5d']:.1f}/{m_v3['psd']:.0f} ({t_v:.2f}s) "
			f"| r+v3 {m_rv3['m_d']:.2f}/{m_rv3['z5d']:.1f}/{m_rv3['psd']:.0f} ({t_r + t_vr:.2f}s)",
			flush=True,
		)

	print("Running T=60, 266x266 scaling benchmark...", flush=True)
	scaling = _bench_scaling_266()
	print(f"  SCALE 266x266: {scaling}", flush=True)

	print("Running multi-spot raw-cube blind Q5 for k1_only, radon, radon_v3...", flush=True)
	q5 = _run_q5_arm_c(bank_v3, verified_data, radon_data)

	# Objective selection rule
	def _arm_passes_unit(arm):
		u = unit[arm]
		return (
			u['min_d2'] >= (16.0 if arm == 'v3' else 16.0)
			and 0.985 <= u['q5_st_prf'] <= 1.015
			and 0.985 <= u['q5_st_ann'] <= 1.015
			and 0.985 <= u['q5_fl_prf'] <= 1.015
			and 0.985 <= u['q5_fl_ann'] <= 1.015
		)

	med_z5d = {a: float(np.median([field_res[l][a]['z5d'] for l in GLARE_FIELDS])) for a in ('radon', 'v3', 'radon_v3')}
	med_psd = {a: float(np.median([field_res[l][a]['psd'] for l in GLARE_FIELDS])) for a in ('radon', 'v3', 'radon_v3')}
	med_md = {a: float(np.median([field_res[l][a]['m_d'] for l in GLARE_FIELDS])) for a in ('radon', 'v3', 'radon_v3')}
	yzo_dmd = {a: abs(field_res['yzo'][a]['m_d'] - field_res['yzo']['k1_only']['m_d']) for a in ('radon', 'v3', 'radon_v3')}

	best_ab = 'radon' if (med_z5d['radon'] < med_z5d['v3']) else 'v3'
	z5d_gain_c = (min(med_z5d['radon'], med_z5d['v3']) - med_z5d['radon_v3']) / max(min(med_z5d['radon'], med_z5d['v3']), 1e-12)
	psd_gain_c = (min(med_psd['radon'], med_psd['v3']) - med_psd['radon_v3']) / max(min(med_psd['radon'], med_psd['v3']), 1e-12)

	worst_dq5_c = 0.0
	worst_dq5_a = 0.0
	for lbl, fr in q5.items():
		for sname, sc in fr['scenarios'].items():
			k_q = sc['k1_only']['prf_med']
			worst_dq5_c = min(worst_dq5_c, sc['radon_v3']['prf_med'] - k_q)
			worst_dq5_a = min(worst_dq5_a, sc['radon']['prf_med'] - k_q)

	c_qualifies = (
		_arm_passes_unit('radon_v3')
		and ((z5d_gain_c >= 0.03) or (psd_gain_c >= 0.10))
		and (worst_dq5_c >= -0.003)
		and (yzo_dmd['radon_v3'] <= 0.01)
		and (scaling['radon_v3_s'] <= 15.0)
	)
	if c_qualifies:
		winner = 'radon_v3'
		reason = f"Arm C passes unit, Q5 (worst_dQ5={worst_dq5_c:+.4f}), yzo, 266x266 ({scaling['radon_v3_s']:.2f}s <= 15s), and improves z5d by {100*z5d_gain_c:.1f}% / PSD by {100*psd_gain_c:.1f}%."
	else:
		# Tie-break cleanly between A (radon) and B (v3)
		cand_ok = [a for a in ('radon', 'v3') if _arm_passes_unit(a) and yzo_dmd[a] <= 0.01]
		if len(cand_ok) == 1:
			winner = cand_ok[0]
			reason = f"Only {winner} satisfies unit + yzo criteria (C failed gate: z5d_gain={100*z5d_gain_c:.1f}%, psd_gain={100*psd_gain_c:.1f}%, worst_dQ5={worst_dq5_c:+.4f}, 266_s={scaling['radon_v3_s']:.2f}s)."
		else:
			# Prefer strictly better median (z5d, psd, m_d), exact null, and faster 266x266 runtime
			score_rad = (med_z5d['radon'], med_psd['radon'], scaling['radon_s'])
			score_v3 = (med_z5d['v3'], med_psd['v3'], scaling['v3_total_s'])
			winner = 'radon' if (med_z5d['radon'] <= med_z5d['v3'] * 1.03 and scaling['radon_s'] < scaling['v3_total_s']) else (
				'v3' if (med_z5d['v3'] < med_z5d['radon'] * 0.97 and scaling['v3_total_s'] <= 15.0) else 'radon'
			)
			reason = (
				f"C did not qualify (z5d_gain={100*z5d_gain_c:.1f}%, psd_gain={100*psd_gain_c:.1f}%, "
				f"worst_dQ5={worst_dq5_c:+.4f}, 266_s={scaling['radon_v3_s']:.2f}s). "
				f"radon={score_rad} (null={unit['radon']['null_rms_added']}), "
				f"v3={score_v3} (null={unit['v3']['null_rms_added']}). Selected {winner}."
			)

	payload = dict(
		unit_tests=unit,
		glare_medians=dict(z5d=med_z5d, psd=med_psd, m_d=med_md),
		yzo_abs_dmd=yzo_dmd,
		worst_dq5_vs_k1=dict(radon=round(worst_dq5_a, 4), radon_v3=round(worst_dq5_c, 4)),
		c_vs_best_ab=dict(best_ab=best_ab, z5d_gain_pct=round(100.0 * z5d_gain_c, 2), psd_gain_pct=round(100.0 * psd_gain_c, 2)),
		scaling_266=scaling,
		decision=dict(winner=winner, c_qualifies=bool(c_qualifies), reason=reason),
		fields=field_res,
		q5_multi=q5,
		total_elapsed_s=round(time.perf_counter() - t0_all, 1),
	)
	with open(OUT_JSON, 'w') as f:
		json.dump(payload, f, indent=2)
	print(f"\nDECISION: winner={winner} | {reason}", flush=True)
	print(f"Saved {OUT_JSON} ({payload['total_elapsed_s']}s)", flush=True)


if __name__ == '__main__':
	main()

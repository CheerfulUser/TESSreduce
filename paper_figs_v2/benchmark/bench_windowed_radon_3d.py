"""Targeted benchmark: Windowed & 3D Temporal Curved-Radon Jackknife (`S94 331` & unmasked straps).

Tests three strictly zero-leak extensions on top of Stage-1 `spline+strap+K1_huber` (`r_h=4`):
  1. Windowed crest support (`r_h <= |v' - v| <= r_max`) via two extra vectorized `searchsorted`
     calls (zero loops, zero bin-boundary crossing, strict `min_d2 >= 25.0`).
  2. Frame-MAD-adaptive redescending Tukey donor weights (`c=5.0`, scaled to `max(sig, mad_t)`),
     preserving bright glare crests while giving exact `0` weight to compact `>5*mad_t` sources.
  3. 3D temporal-window pooling across `(t-1, t, t+1)` with weights `(w_t, 1, w_t)` BEFORE dividing
     (`|v' - v| >= 5.0` excluded across all 3 frames so static/flare/0.08-mover sources never touch target).

Evaluates ALL 8 fields on UNMASKED full on-CCD non-star sky INCLUDING strap columns
(`sky_all = on_ccd_al & (~sm_al) & (ws_al > 0.55)`). Zero network calls.
Writes:
  - `../data/benchmark/bkg_review/windowed_radon_3d_bench.json`
  - `../data/benchmark/bkg_review/checkpoints/diag_s94_331_windowed_radon.png`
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
from scipy.ndimage import shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

import eval_3d_background_suite as ev
from bench_twostage_baseline import FIELDS, FIELD_LABELS, T1_CACHE, _strap_metrics
from bench_twostage_verified import _bare_ann_fraction, _dual_q5_normalized, _pick_multiple_spots
from bench_twostage_zeroleak import _inject_prf_raw
from diagnose_e0_blindspot_physics import _metrics_on_mask
from tessreduce.spline_background import (
	_cpu_shift_star_only_and_nan,
	_huber_loss,
	_tukey_weights,
	build_spline_static_weights,
	fit_spline_strap_background,
	fit_stage2_radon_curv_jackknife,
	physical_strap_columns,
	quiet_ref_indices,
)

BKG_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review'))
CKPT_DIR = os.path.join(BKG_DIR, 'checkpoints')
OUT_JSON = os.path.join(BKG_DIR, 'windowed_radon_3d_bench.json')
OUT_PNG = os.path.join(CKPT_DIR, 'diag_s94_331_windowed_radon.png')


def apply_one_radon_windowed(
	R_f, sig_f, ok_f, donor_w_2d, theta_rad, kappa,
	r_h=5.0, r_max=np.inf, min_donors=10, tukey_c=5.0,
	temporal_w=0.0, chunk=10, frame_mjd=None,
):
	"""Zero-loop vectorized leave-|v'-v|<r_h-out windowed & optionally 3D curved-Radon predictor."""
	nt, ny, nx = R_f.shape
	N = ny * nx
	cy, cx = 0.5 * (ny - 1.0), 0.5 * (nx - 1.0)
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
	dy, dx = yy - cy, xx - cx
	ct, st = np.cos(theta_rad), np.sin(theta_rad)
	v = -dx * st + dy * ct
	u = dx * ct + dy * st + 0.5 * kappa * (v * v)

	u_min = float(np.min(u))
	u_idx_f = u - u_min
	u_lo = np.floor(u_idx_f).astype(np.int64).ravel()
	frac = u_idx_f.ravel() - u_lo
	v_f = v.ravel()
	n_bins = int(np.max(u_lo)) + 2

	v_min, v_max = float(np.min(v_f)), float(np.max(v_f))
	r_pad = float(r_h) + 1.0
	v_span = (v_max - v_min) + 2.0 * float(r_h) + 10.0

	p_idx = np.arange(N, dtype=np.int64)
	b_2n = np.concatenate([u_lo, u_lo + 1])
	c_2n = np.concatenate([1.0 - frac, frac])
	v_2n = np.concatenate([v_f, v_f])
	p_2n = np.concatenate([p_idx, p_idx])
	key = b_2n.astype(np.float64) * v_span + (v_2n - v_min + r_pad)

	order = np.argsort(key, kind='mergesort')
	key_s = key[order]
	b_s = b_2n[order]
	v_s = v_2n[order]
	c_s = c_2n[order]
	p_s = p_2n[order]

	bin_ids = np.arange(n_bins, dtype=np.int64)
	bs_idx = np.searchsorted(b_s, bin_ids, side='left')
	be_idx = np.searchsorted(b_s, bin_ids, side='right')
	pix_bs = bs_idx[b_s]
	pix_be = be_idx[b_s]

	lo_in = np.searchsorted(key_s, key_s - float(r_h), side='right')
	hi_in = np.searchsorted(key_s, key_s + float(r_h), side='left')
	if np.isfinite(r_max):
		lo_out = np.maximum(np.searchsorted(key_s, key_s - float(r_max), side='left'), pix_bs)
		hi_out = np.minimum(np.searchsorted(key_s, key_s + float(r_max), side='right'), pix_be)
	else:
		lo_out = pix_bs
		hi_out = pix_be

	inv = np.empty(2 * N, dtype=np.int64)
	inv[order] = np.arange(2 * N, dtype=np.int64)
	c0_pos, c1_pos = inv[:N], inv[N:]
	c0_w, c1_w = c_s[c0_pos], c_s[c1_pos]

	w_base = donor_w_2d.ravel()
	R_flat = np.nan_to_num(R_f.reshape(nt, N), nan=0.0)
	sig_flat = np.maximum(np.nan_to_num(sig_f.reshape(nt, N), nan=1.0), 0.25)
	ok_flat = ok_f.reshape(nt, N)

	# Target-independent frame-MAD-adaptive redescending Tukey donor weight
	mad_t = np.ones(nt, dtype=np.float64)
	for ti in range(nt):
		vals = R_flat[ti][ok_flat[ti]]
		if len(vals) >= 30:
			med = float(np.median(vals))
			mad_t[ti] = max(1.4826 * float(np.median(np.abs(vals - med))), 0.25)
	sig_d = np.maximum(sig_flat, mad_t[:, None])
	tw = _tukey_weights(R_flat / sig_d, c=float(tukey_c))
	w_all = np.where(ok_flat, w_base[None, :] * tw / (sig_flat * sig_flat), 0.0)

	min_d2 = np.inf
	has_l = lo_in > lo_out
	has_r = hi_in < hi_out
	if np.any(has_l):
		dl = v_s[has_l] - v_s[lo_in[has_l] - 1]
		min_d2 = min(min_d2, float(np.min(dl * dl)))
	if np.any(has_r):
		dh = v_s[hi_in[has_r]] - v_s[has_r]
		min_d2 = min(min_d2, float(np.min(dh * dh)))

	# Pre-determine contiguous neighbor pairs for 3D temporal pooling
	use_3d = (float(temporal_w) > 0.0) and (nt >= 3)
	if use_3d and frame_mjd is not None:
		dt = np.diff(frame_mjd)
		pos_dt = dt[np.isfinite(dt) & (dt > 0)]
		med_dt = float(np.median(pos_dt)) if len(pos_dt) else 1e9
		adj_next = np.isfinite(dt) & (dt <= 2.2 * med_dt)
	elif use_3d:
		adj_next = np.ones(max(nt - 1, 0), dtype=bool)
	else:
		adj_next = np.zeros(max(nt - 1, 0), dtype=bool)

	# Compute per-frame windowed numerator/denominator/count sums in chunks
	den_all = np.empty((nt, 2 * N), dtype=np.float32) if use_3d else None
	num_all = np.empty((nt, 2 * N), dtype=np.float32) if use_3d else None
	cnt_all = np.empty((nt, 2 * N), dtype=np.int16) if use_3d else None
	P_out = np.empty((nt, N), dtype=np.float64)
	z_col_f = np.zeros((1, 1), dtype=np.float64)
	z_col_i = np.zeros((1, 1), dtype=np.int64)
	c_step = max(int(chunk), 1)

	for s0 in range(0, nt, c_step):
		s1 = min(nt, s0 + c_step)
		cs_n = s1 - s0
		ws = w_all[s0:s1][:, p_s] * c_s[None, :]
		ns = ws * R_flat[s0:s1][:, p_s]
		cnt_s = (ws > 0.0).astype(np.int64)

		cw = np.concatenate([np.broadcast_to(z_col_f, (cs_n, 1)), np.cumsum(ws, axis=1)], axis=1)
		cn = np.concatenate([np.broadcast_to(z_col_f, (cs_n, 1)), np.cumsum(ns, axis=1)], axis=1)
		cc = np.concatenate([np.broadcast_to(z_col_i, (cs_n, 1)), np.cumsum(cnt_s, axis=1)], axis=1)

		den = (cw[:, hi_out] - cw[:, lo_out]) - (cw[:, hi_in] - cw[:, lo_in])
		num = (cn[:, hi_out] - cn[:, lo_out]) - (cn[:, hi_in] - cn[:, lo_in])
		cnt = (cc[:, hi_out] - cc[:, lo_out]) - (cc[:, hi_in] - cc[:, lo_in])

		if use_3d:
			den_all[s0:s1] = den.astype(np.float32)
			num_all[s0:s1] = num.astype(np.float32)
			cnt_all[s0:s1] = np.minimum(cnt, 32000).astype(np.int16)
		else:
			valid = (cnt >= int(min_donors)) & (den > 1e-12)
			est = np.where(valid, num / np.maximum(den, 1e-12), 0.0)
			w0 = np.where(valid[:, c0_pos], c0_w[None, :], 0.0)
			w1 = np.where(valid[:, c1_pos], c1_w[None, :], 0.0)
			wt = w0 + w1
			P_out[s0:s1] = np.where(wt > 1e-8, (w0 * est[:, c0_pos] + w1 * est[:, c1_pos]) / np.maximum(wt, 1e-8), 0.0)

	if use_3d:
		tw_v = float(temporal_w)
		for t in range(nt):
			d_t = den_all[t].astype(np.float64)
			n_t = num_all[t].astype(np.float64)
			c_t = cnt_all[t].astype(np.int64)
			if t > 0 and adj_next[t - 1]:
				d_t = d_t + tw_v * den_all[t - 1]
				n_t = n_t + tw_v * num_all[t - 1]
				c_t = c_t + cnt_all[t - 1]
			if t + 1 < nt and adj_next[t]:
				d_t = d_t + tw_v * den_all[t + 1]
				n_t = n_t + tw_v * num_all[t + 1]
				c_t = c_t + cnt_all[t + 1]
			valid = (c_t >= int(min_donors)) & (d_t > 1e-12)
			est = np.where(valid, n_t / np.maximum(d_t, 1e-12), 0.0)
			w0 = np.where(valid[c0_pos], c0_w, 0.0)
			w1 = np.where(valid[c1_pos], c1_w, 0.0)
			wt = w0 + w1
			P_out[t] = np.where(wt > 1e-8, (w0 * est[c0_pos] + w1 * est[c1_pos]) / np.maximum(wt, 1e-8), 0.0)

	return P_out.reshape(nt, ny, nx), (float(min_d2) if np.isfinite(min_d2) else 999.0)


def fit_windowed_radon_curv(
	R_in, sig2_3d, bad_3d, donor_ok_2d, eval_mask_2d, frames,
	mjd=None, r_h=5.0, r_max_grid=(18.0, 32.0, np.inf),
	temporal_w=0.0, m_max=6, huber_c=2.5, min_rel_gain=0.005,
	min_donors=10, min_angle_sep=15.0, n_coarse=24, n_sel_max=20, apply_chunk=16,
):
	"""Cross-fitted (ev/od) paired greedy windowed curved-Radon jackknife."""
	T, ny, nx = R_in.shape
	frames = np.asarray(frames, dtype=np.int64)
	nt = len(frames)
	B_out = np.zeros_like(R_in, dtype=np.float64)
	if nt < 4:
		return B_out, dict(n_modes_ev=0, n_modes_od=0, modes_ev=[], modes_od=[], min_d2=999.0)

	ev_all = frames[::2]
	od_all = frames[1::2]

	def _sort_desc(f_arr):
		sv = np.nanmedian(sig2_3d[f_arr], axis=(1, 2))
		return f_arr[np.argsort(sv)[::-1]]

	ev_sorted = _sort_desc(ev_all)
	od_sorted = _sort_desc(od_all)
	ev_sel = np.sort(ev_sorted[:int(n_sel_max)])
	od_sel = np.sort(od_sorted[:int(n_sel_max)])

	sig_all = np.sqrt(np.maximum(np.nan_to_num(sig2_3d, nan=1.0), 0.25))
	ok_all = (~bad_3d) & donor_ok_2d[None, :, :] & np.isfinite(R_in)
	donor_w = donor_ok_2d.astype(np.float64)
	kappas_mid = (-0.015, 0.0, 0.015)
	kappas_fine = (-0.020, -0.014, -0.008, -0.004, 0.0, 0.004, 0.008, 0.014, 0.020)

	def _loss(res_sub, sig_sub, ev_sub):
		m = ev_sub & np.isfinite(res_sub)
		return float(np.mean(_huber_loss(res_sub[m] / sig_sub[m], huber_c))) if int(np.sum(m)) >= 100 else np.inf

	def _fit_gamma(cur, p, sig_sub, ev_sub):
		m = ev_sub & (p != 0.0)
		if int(np.sum(m)) < 100:
			return 0.0
		yt, pt, st_e = cur[m], p[m], sig_sub[m]
		hw = np.minimum(1.0, (huber_c * st_e) / np.maximum(np.abs(yt), 1e-6)) / (st_e * st_e)
		den = float(np.sum(hw * pt * pt))
		num = float(np.sum(hw * pt * yt))
		if den <= 1e-10 or (num / np.sqrt(den)) < 4.0:
			return 0.0
		return float(np.clip(num / den, 0.0, 1.0))

	def _select(f_sel):
		cur = np.asarray(R_in[f_sel], dtype=np.float64).copy()
		sig_s, ok_s = sig_all[f_sel], ok_all[f_sel]
		mjd_s = mjd[f_sel] if mjd is not None else None
		ev_s = (~bad_3d[f_sel]) & eval_mask_2d[None, :, :] & np.isfinite(R_in[f_sel])
		cur_loss = _loss(cur, sig_s, ev_s)
		modes = []
		thetas_c = np.linspace(0.0, np.pi, int(n_coarse), endpoint=False)

		def _ang_far(deg_val):
			for md in modes:
				d = abs(deg_val - md['theta_deg']) % 180.0
				if min(d, 180.0 - d) < float(min_angle_sep):
					return False
			return True

		for _ in range(int(m_max)):
			scores = []
			for th in thetas_c:
				if not _ang_far(float(np.degrees(th))):
					continue
				p_c, _ = apply_one_radon_windowed(
					cur, sig_s, ok_s, donor_w, float(th), 0.0, r_h=r_h,
					r_max=r_max_grid[0], min_donors=min_donors, temporal_w=temporal_w, frame_mjd=mjd_s,
				)
				scores.append((_loss(cur - p_c, sig_s, ev_s), float(th)))
			scores.sort(key=lambda t: t[0])

			best_l, best_th, best_kap, best_rm, best_p = cur_loss, None, 0.0, r_max_grid[0], None
			seen = set()
			for _, th0 in scores[:2]:
				deg0 = int(round(np.degrees(th0)))
				for dd in (-6, -4, -2, 0, 2, 4, 6):
					deg = (deg0 + dd) % 180
					if deg in seen or (not _ang_far(float(deg))):
						continue
					seen.add(deg)
					th_f = float(np.radians(deg))
					for kap in kappas_mid:
						p_f, _ = apply_one_radon_windowed(
							cur, sig_s, ok_s, donor_w, th_f, float(kap), r_h=r_h,
							r_max=r_max_grid[0], min_donors=min_donors, temporal_w=temporal_w, frame_mjd=mjd_s,
						)
						l_f = _loss(cur - p_f, sig_s, ev_s)
						if l_f < best_l:
							best_l, best_th, best_kap, best_rm, best_p = l_f, th_f, float(kap), r_max_grid[0], p_f

			if best_th is not None:
				deg_b = int(round(np.degrees(best_th)))
				for dd in (-1, 0, 1):
					deg = (deg_b + dd) % 180
					if not _ang_far(float(deg)):
						continue
					th_f = float(np.radians(deg))
					for kap in kappas_fine:
						p_f, _ = apply_one_radon_windowed(
							cur, sig_s, ok_s, donor_w, th_f, float(kap), r_h=r_h,
							r_max=r_max_grid[0], min_donors=min_donors, temporal_w=temporal_w, frame_mjd=mjd_s,
						)
						l_f = _loss(cur - p_f, sig_s, ev_s)
						if l_f < best_l:
							best_l, best_th, best_kap, best_rm, best_p = l_f, th_f, float(kap), r_max_grid[0], p_f

				# Select optimal crest window support r_max on chosen (theta, kappa)
				for rm in r_max_grid[1:]:
					p_r, _ = apply_one_radon_windowed(
						cur, sig_s, ok_s, donor_w, best_th, best_kap, r_h=r_h,
						r_max=rm, min_donors=min_donors, temporal_w=temporal_w, frame_mjd=mjd_s,
					)
					l_r = _loss(cur - p_r, sig_s, ev_s)
					if l_r < best_l:
						best_l, best_rm, best_p = l_r, rm, p_r

			if best_th is None:
				break
			gam = _fit_gamma(cur, best_p, sig_s, ev_s)
			l_gam = _loss(cur - gam * best_p, sig_s, ev_s)
			rel_gain = (cur_loss - l_gam) / max(cur_loss, 1e-12)
			if gam <= 0.0 or rel_gain < float(min_rel_gain):
				break
			modes.append(dict(
				theta_deg=round(float(np.degrees(best_th)), 1),
				kappa=float(best_kap),
				r_max=(None if not np.isfinite(best_rm) else float(best_rm)),
				rel_gain=round(float(rel_gain), 4),
				sel_gam=round(gam, 3),
			))
			cur = cur - gam * best_p
			cur_loss = l_gam
		return modes

	def _paired_modes(a, b):
		def _far(m, n):
			d = abs(m['theta_deg'] - n['theta_deg']) % 180.0
			return min(d, 180.0 - d) > 6.0 or abs(m['kappa'] - n['kappa']) > 0.008
		return [m for m in a if any(not _far(m, n) for n in b)]

	def _apply(f_sorted, modes):
		if not modes:
			return [], 999.0
		na = len(f_sorted)
		gammas, md2 = [], 999.0
		for s0 in range(0, na, int(apply_chunk)):
			s1 = min(na, s0 + int(apply_chunk))
			f_sub = np.sort(f_sorted[s0:s1])  # keep temporal order inside sky-sorted chunk!
			cur = np.asarray(R_in[f_sub], dtype=np.float64).copy()
			b_acc = np.zeros_like(cur)
			sig_a, ok_a = sig_all[f_sub], ok_all[f_sub]
			mjd_a = mjd[f_sub] if mjd is not None else None
			ev_a = (~bad_3d[f_sub]) & eval_mask_2d[None, :, :] & np.isfinite(R_in[f_sub])
			g_sub = []
			for md in modes:
				rm_v = np.inf if md['r_max'] is None else float(md['r_max'])
				p_a, d2_i = apply_one_radon_windowed(
					cur, sig_a, ok_a, donor_w, float(np.radians(md['theta_deg'])), md['kappa'],
					r_h=r_h, r_max=rm_v, min_donors=min_donors, temporal_w=temporal_w, frame_mjd=mjd_a,
				)
				md2 = min(md2, d2_i)
				gam = _fit_gamma(cur, p_a, sig_a, ev_a)
				g_sub.append(round(gam, 4))
				if gam > 0.0:
					step = gam * p_a
					cur -= step
					b_acc += step
			B_out[f_sub] = b_acc
			gammas.append(g_sub)
		return gammas, md2

	modes_ev = _select(ev_sel)
	modes_od = _select(od_sel)
	modes_ev, modes_od = _paired_modes(modes_ev, modes_od), _paired_modes(modes_od, modes_ev)
	g_od_c, d2_od = _apply(od_sorted, modes_ev)
	g_ev_c, d2_ev = _apply(ev_sorted, modes_od)
	return B_out, dict(
		n_modes_ev=len(modes_ev), n_modes_od=len(modes_od),
		modes_ev=modes_ev, modes_od=modes_od,
		gammas_od_max=([max(c) for c in zip(*g_od_c)] if g_od_c else []),
		gammas_ev_max=([max(c) for c in zip(*g_ev_c)] if g_ev_c else []),
		min_d2=round(float(min(d2_od, d2_ev)), 2),
	)


def _load_field(lbl):
	orig = ev.CACHE_DIR
	ev.CACHE_DIR = T1_CACHE
	try:
		return ev.load_cached_field(lbl)
	finally:
		ev.CACHE_DIR = orig


def _prep_stage1(fd, flux_override=None):
	flux_raw = fd['flux_raw'] if flux_override is None else flux_override
	T, ny, nx = flux_raw.shape
	D_k1, rc, B_final, d = fit_spline_strap_background(
		flux_raw, fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=False,
	)
	texp = float(d['t_exp_eff_seconds'])
	sigq = float(d['sigma_quiet_counts'])
	B_raw = np.asarray(B_final, dtype=np.float64)
	sky_1d = np.nanmedian(B_raw, axis=(1, 2))
	top30 = np.sort(np.argsort(sky_1d)[::-1][:min(30, T)])

	im_2d = np.asarray(d.get('imaging_mask_2d', fd['on_ccd_2d']), dtype=bool)
	border = np.zeros((ny, nx), dtype=bool)
	border[:2, :] = True
	border[-2:, :] = True
	border[:, :2] = True
	border[:, -2:] = True
	on_ccd_al = fd['on_ccd_2d'] & im_2d & (~border) & np.isfinite(rc)

	s1_cols = physical_strap_columns(nx, fd['column'], expand=1)
	s3_cols = physical_strap_columns(nx, fd['column'], expand=3)
	s1_2d = np.zeros((ny, nx), dtype=bool)
	s3_2d = np.zeros((ny, nx), dtype=bool)
	if len(s1_cols):
		s1_2d[:, s1_cols] = True
	if len(s3_cols):
		s3_2d[:, s3_cols] = True

	ws_al, _, _, sm_al, _ = build_spline_static_weights(
		np.where(on_ccd_al, rc, np.nan), fd['eflux'], fd['gaia_df'], fd['wcs'], s1_cols
	)
	# UNMASKED full on-CCD non-star sky INCLUDING strap columns!
	sky_all = on_ccd_al & (~sm_al) & (ws_al > 0.55)
	if sky_all.sum() < 200:
		sky_all = on_ccd_al & (~sm_al) & (ws_al > 0.30)
	donor_ok = on_ccd_al & (~sm_al) & (ws_al > 0.25)

	B_top = _cpu_shift_star_only_and_nan(
		np.maximum(B_raw[top30], 0.0), np.zeros((len(top30), ny, nx)),
		fd['shift'][top30], np.zeros(len(top30), dtype=bool), n_jobs=8, out_dtype=np.float64,
	)
	B_top = np.maximum(np.nan_to_num(B_top, nan=float(np.nanmedian(B_raw[top30]))), 0.0)
	sig2_full = np.full((T, ny, nx), sigq ** 2, dtype=np.float64)
	B_full = np.zeros((T, ny, nx), dtype=np.float64)
	B_full[top30] = B_top
	sig2_full[top30] = B_top / max(texp, 1.0) + sigq ** 2
	bad_3d = (~np.isfinite(D_k1)) | border[None, :, :] | (~on_ccd_al[None, :, :])

	return dict(
		D_k1=D_k1, B_def=B_full, sig2_3d=sig2_full, sig2_3d_al=sig2_full,
		bad_3d=bad_3d, sky_all=sky_all, donor_ok=donor_ok,
		on_ccd_al=on_ccd_al, sat_mask_al=sm_al, w_static_al=ws_al,
		strap_1_2d=s1_2d, strap_3_2d=s3_2d, top30=top30, texp=texp, sigq=sigq,
		mjd=fd['mjd'],
	)


def _syn_tests():
	"""Intersecting modulated waves + 200 e-/s static + 120 e-/s 3-frame flare + white-noise null."""
	rng = np.random.default_rng(8181)
	T, ny, nx = 24, 90, 90
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
	dy, dx = yy - 45.0, xx - 45.0
	t1, t2 = np.radians(72.0), np.radians(18.0)
	v1, u1 = -dx * np.sin(t1) + dy * np.cos(t1), dx * np.cos(t1) + dy * np.sin(t1) + 0.006 * ((-dx * np.sin(t1) + dy * np.cos(t1)) ** 2)
	v2, u2 = -dx * np.sin(t2) + dy * np.cos(t2), dx * np.cos(t2) + dy * np.sin(t2)
	w1 = 9.0 * np.cos(2.0 * np.pi * u1 / 14.0) * np.exp(-0.5 * (v1 / 28.0) ** 2)
	w2 = 7.0 * np.cos(2.0 * np.pi * u2 / 14.0) * np.exp(-0.5 * (v2 / 26.0) ** 2)
	amp = 0.7 + 0.03 * np.arange(T, dtype=np.float64)
	bkg = amp[:, None, None] * (w1 + w2)[None, :, :]
	sig = 1.5
	noise = rng.normal(0.0, sig, (T, ny, nx))
	Rc = bkg + noise

	gy, gx = np.mgrid[-4:5, -4:5].astype(np.float64)
	prf = np.exp(-0.5 * (gx * gx + gy * gy) / (0.85 ** 2))
	prf /= np.sum(prf)
	bare_ann = _bare_ann_fraction(prf)

	R_st = Rc.copy()
	R_st[:, 40:49, 40:49] += 200.0 * prf[None, :, :]
	R_fl = Rc.copy()
	R_fl[10:13, 26:35, 58:67] += 120.0 * prf[None, :, :]
	R_nu = rng.normal(0.0, sig, (T, ny, nx))

	sig2 = np.full((T, ny, nx), sig * sig, dtype=np.float64)
	bad = np.zeros((T, ny, nx), dtype=bool)
	ok = np.ones((ny, nx), dtype=bool)
	ok[:2, :] = False
	ok[-2:, :] = False
	ok[:, :2] = False
	ok[:, -2:] = False
	fr = np.arange(T, dtype=np.int64)
	mjd = 60000.0 + np.arange(T, dtype=np.float64) * 0.01

	res = {}
	for name, fn in [
		('prod_fullchord', lambda R: fit_stage2_radon_curv_jackknife(R, sig2, bad, ok, ok, fr, r_h=5.0)),
		('win_radon_2d', lambda R: fit_windowed_radon_curv(R, sig2, bad, ok, ok, fr, mjd=mjd, temporal_w=0.0)),
		('win_radon_3d', lambda R: fit_windowed_radon_curv(R, sig2, bad, ok, ok, fr, mjd=mjd, temporal_w=0.5)),
	]:
		bc, mc = fn(Rc)
		bs, _ = fn(R_st)
		bf, _ = fn(R_fl)
		bn, mn = fn(R_nu)
		rms0 = float(np.sqrt(np.mean(bkg[:, ok] ** 2)))
		rms1 = float(np.sqrt(np.mean(((Rc - bc)[:, ok] - noise[:, ok]) ** 2)))
		qp_s, qa_s = _dual_q5_normalized(R_st - bs, Rc - bc, prf, bare_ann, 44.0, 44.0, (0.0, 0.0), fr, np.full(T, 200.0))
		af = np.zeros(T)
		af[10:13] = 120.0
		qp_f, qa_f = _dual_q5_normalized(R_fl - bf, Rc - bc, prf, bare_ann, 30.0, 62.0, (0.0, 0.0), np.array([10, 11, 12]), af)
		res[name] = dict(
			red=round(1.0 - rms1 / max(rms0, 1e-12), 4),
			min_d2=mc['min_d2'],
			n_modes=(mc['n_modes_ev'], mc['n_modes_od']),
			q5_st=[round(qp_s, 4), round(qa_s, 4)],
			q5_fl=[round(qp_f, 4), round(qa_f, 4)],
			null_modes=mn['n_modes_ev'] + mn['n_modes_od'],
			null_rms=round(float(np.sqrt(np.mean(bn[:, ok] ** 2))), 5),
		)
	return res


def _plot_diag(snaps):
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 9})
	rows = ['s94_331', 's94_326']
	cols = ['k1', 'prod_radon', 'win_2d', 'win_3d']
	hdrs = ['Stage-1 + K1', 'Full-chord Radon', 'Windowed Radon 2D', 'Windowed Radon 3D']
	fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.2), gridspec_kw={'wspace': 0.34, 'hspace': 0.32})
	for ri, lbl in enumerate(rows):
		sp = snaps[lbl]
		for ci, ck in enumerate(cols):
			ax = axes[ri, ci]
			im = ax.imshow(sp['imgs'][ck], origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			m = sp['metrics'][ck]
			ttl = f"{m['m_d']:.2f} / {m['z5d']:.1f} / {m['psd']:.0f}"
			if ri == 0:
				ttl = f"{hdrs[ci]}\n{ttl}"
			ax.set_title(ttl, fontsize=8.0, pad=3.0)
			if ci == 0:
				ax.set_ylabel(f"{FIELD_LABELS[lbl]}\nPixel Y (px)", fontsize=8.8)
			if ri == 1:
				ax.set_xlabel('Pixel X (px)', fontsize=8.8)
			div = make_axes_locatable(ax)
			cax = div.append_axes('right', size='5%', pad=0.04)
			cb = fig.colorbar(im, cax=cax)
			cb.ax.tick_params(labelsize=7.0)
			if ci == 3:
				cb.set_label(r'Residual ($\sigma$)', fontsize=8.0)
	fig.suptitle(r'Unmasked full-sky (incl. straps) top-30 metrics: $\mathrm{MAD}/\sigma_{\mathrm{diff}}$ / $z_{5\mathrm{d}}$ / PSD peak ratio', y=0.985, fontsize=9.2)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(OUT_PNG, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f'saved={OUT_PNG}', flush=True)


def main():
	t0 = time.perf_counter()
	print("Running synthetic intersecting modulated-wave tests...", flush=True)
	syn = _syn_tests()
	for k, v in syn.items():
		print(f"  SYN {k:15s}: {v}", flush=True)

	print("\nRunning 8-field unmasked full-sky (incl. straps) comparison...", flush=True)
	field_res = {}
	snaps = {}
	for lbl in FIELDS:
		fd = _load_field(lbl)
		st = _prep_stage1(fd)
		top = st['top30']

		t1 = time.perf_counter()
		b_fc, m_fc = fit_stage2_radon_curv_jackknife(st['D_k1'], st['sig2_3d'], st['bad_3d'], st['donor_ok'], st['sky_all'], top, r_h=5.0)
		t_fc = time.perf_counter() - t1

		t2 = time.perf_counter()
		b_w2, m_w2 = fit_windowed_radon_curv(st['D_k1'], st['sig2_3d'], st['bad_3d'], st['donor_ok'], st['sky_all'], top, mjd=st['mjd'], temporal_w=0.0)
		t_w2 = time.perf_counter() - t2

		t3 = time.perf_counter()
		b_w3, m_w3 = fit_windowed_radon_curv(st['D_k1'], st['sig2_3d'], st['bad_3d'], st['donor_ok'], st['sky_all'], top, mjd=st['mjd'], temporal_w=0.5)
		t_w3 = time.perf_counter() - t3

		met = {}
		for nm, b_arr in (('k1', 0.0), ('prod_radon', b_fc), ('win_2d', b_w2), ('win_3d', b_w3)):
			R_e = st['D_k1'] - b_arr
			m = _metrics_on_mask(R_e, st, fd, st['sky_all'])
			m['strap'] = _strap_metrics(R_e, st)
			met[nm] = m
		field_res[lbl] = dict(metrics=met, meta=dict(prod_radon=m_fc, win_2d=m_w2, win_3d=m_w3), timing_s=dict(fc=round(t_fc, 2), w2=round(t_w2, 2), w3=round(t_w3, 2)))
		print(
			f"  {lbl:10s} | k1 {met['k1']['m_d']:.2f}/{met['k1']['z5d']:.1f}/{met['k1']['psd']:.0f} "
			f"| fc {met['prod_radon']['m_d']:.2f}/{met['prod_radon']['z5d']:.1f}/{met['prod_radon']['psd']:.0f} ({t_fc:.1f}s) "
			f"| w2 {met['win_2d']['m_d']:.2f}/{met['win_2d']['z5d']:.1f}/{met['win_2d']['psd']:.0f} ({t_w2:.1f}s,m={m_w2['n_modes_ev']}) "
			f"| w3 {met['win_3d']['m_d']:.2f}/{met['win_3d']['z5d']:.1f}/{met['win_3d']['psd']:.0f} ({t_w3:.1f}s,m={m_w3['n_modes_ev']})",
			flush=True,
		)
		if lbl in ('s94_331', 's94_326'):
			pk = int(top[len(top) // 2])
			sig_pk = np.sqrt(np.maximum(st['sig2_3d'][pk], 0.25))
			snaps[lbl] = dict(
				imgs=dict(
					k1=st['D_k1'][pk] / sig_pk,
					prod_radon=(st['D_k1'] - b_fc)[pk] / sig_pk,
					win_2d=(st['D_k1'] - b_w2)[pk] / sig_pk,
					win_3d=(st['D_k1'] - b_w3)[pk] / sig_pk,
				),
				metrics=met,
			)

	print("\nRunning quick multi-spot blind Q5 on s94_331 & s94_326...", flush=True)
	q5 = {}
	for lbl in ('s94_331', 's94_326'):
		fd = _load_field(lbl)
		st0 = _prep_stage1(fd)
		T = fd['flux_raw'].shape[0]
		bare_ann = _bare_ann_fraction(fd['prf_2d'])
		q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
		post_m = ~np.isin(np.arange(T), q_union)
		st_ef = np.sort(np.intersect1d(st0['top30'], np.flatnonzero(post_m)))
		amp_st = np.where(post_m, 200.0, 0.0)
		pk = int(st_ef[len(st_ef) // 2])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)
		mv_ef = st_ef[:min(8, len(st_ef))]
		amp_mv = np.where(np.isin(np.arange(T), mv_ef), 200.0, 0.0)
		st_pick = dict(sky_al=st0['sky_all'], on_ccd_al=st0['on_ccd_al'], sat_mask_al=st0['sat_mask_al'], w_static_al=st0['w_static_al'], strap_eval_2d=st0['strap_3_2d'])
		spots = _pick_multiple_spots(st_pick, n_spots=6, min_sep=10.0, avoid_strap=True)

		fr_all = np.sort(np.unique(np.r_[st0['top30'], fl_ef, mv_ef]))
		bw2_0, _ = fit_windowed_radon_curv(st0['D_k1'], st0['sig2_3d'], st0['bad_3d'], st0['donor_ok'], st0['sky_all'], fr_all, mjd=st0['mjd'], temporal_w=0.0)
		bw3_0, _ = fit_windowed_radon_curv(st0['D_k1'], st0['sig2_3d'], st0['bad_3d'], st0['donor_ok'], st0['sky_all'], fr_all, mjd=st0['mjd'], temporal_w=0.5)
		q_f = {}
		for sname, vel, amp_t, ef in (('static_post_200', (0.0, 0.0), amp_st, st_ef), ('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef), ('mover_0p08', (0.08, 0.0), amp_mv, mv_ef)):
			vp = {k: [] for k in ('k1', 'win_2d', 'win_3d')}
			for sy, sx, _ in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				sti = _prep_stage1(fd, flux_override=f_inj)
				bw2_i, _ = fit_windowed_radon_curv(sti['D_k1'], sti['sig2_3d'], sti['bad_3d'], sti['donor_ok'], sti['sky_all'], fr_all, mjd=sti['mjd'], temporal_w=0.0)
				bw3_i, _ = fit_windowed_radon_curv(sti['D_k1'], sti['sig2_3d'], sti['bad_3d'], sti['donor_ok'], sti['sky_all'], fr_all, mjd=sti['mjd'], temporal_w=0.5)
				for arm, Ri, R0 in (('k1', sti['D_k1'], st0['D_k1']), ('win_2d', sti['D_k1'] - bw2_i, st0['D_k1'] - bw2_0), ('win_3d', sti['D_k1'] - bw3_i, st0['D_k1'] - bw3_0)):
					qp, _ = _dual_q5_normalized(Ri, R0, fd['prf_2d'], bare_ann, sy, sx, vel, ef, amp_t)
					vp[arm].append(round(qp, 4))
			q_f[sname] = {k: dict(med=round(float(np.median(v)), 4), min=round(float(np.min(v)), 4), max=round(float(np.max(v)), 4), vals=v) for k, v in vp.items()}
		q5[lbl] = q_f
		print(f"  [Q5] {lbl}: " + ", ".join(f"{sn}: w2={d['win_2d']['med']:.3f}[{d['win_2d']['min']:.3f}-{d['win_2d']['max']:.3f}] w3={d['win_3d']['med']:.3f}[{d['win_3d']['min']:.3f}-{d['win_3d']['max']:.3f}]" for sn, d in q_f.items()), flush=True)

	payload = dict(synthetic=syn, fields=field_res, q5=q5, elapsed_s=round(time.perf_counter() - t0, 1))
	with open(OUT_JSON, 'w') as f:
		json.dump(payload, f, indent=2)
	print(f"Saved {OUT_JSON} ({payload['elapsed_s']}s)", flush=True)
	_plot_diag(snaps)


if __name__ == '__main__':
	main()

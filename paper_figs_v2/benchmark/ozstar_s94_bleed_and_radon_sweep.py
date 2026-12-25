"""Test on ozstar:
  1. Order=5 bleed-isolated shift + Stage-2 Radon across all 8 benchmark fields
     (handles `grow_dynamic_bleed_mask(...) is None` cleanly).
  2. Stage-2 Radon parameter sweep on top of bleed-isolated Stage-1 residuals:
       - base      : m_max=2, kaps=(-0.012, 0, 0.012), min_angle_sep=18
       - m3        : m_max=3, same kaps/sep
       - m4        : m_max=4, same kaps/sep
       - m2_k24    : m_max=2, kaps=(-0.024, -0.012, 0, 0.012, 0.024), sep=18
       - m4_k24    : m_max=4, kaps=(-0.024, -0.012, 0, 0.012, 0.024), sep=18
       - m4_k24_s12: m_max=4, kaps=(-0.024, -0.012, 0, 0.012, 0.024), sep=12
     Saves 300-dpi 2x3 cividis PNG for S94 326 t=130 and S94 331 t=185.
  3. Blind Q5_PRF + Q5_ann (3 spots each) on S94 326 & S94 331 for best candidates
     (static_post_200, flare_3f_120, mover_0p08).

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
from scipy.ndimage import shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from ozstar_s94_modern_prnu_and_bleed_shift import _shift_bleed_isolated
from ozstar_s94_motion_poly2_prnu import _eval_state, _load_npz_field, _metrics
from tessreduce.spline_background import (
	_apply_one_radon_jackknife,
	_masked_gauss_2d,
	_radon_donor_precomp,
	_shift_one,
	_tukey_loss,
	_tukey_weights,
	build_spline_static_weights,
	fit_spline_strap_background,
	fit_stage2_radon_curv_jackknife,
	grow_dynamic_bleed_mask,
	physical_strap_columns,
	quiet_ref_indices,
)


def _run_s1(fd, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=False,
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def _apply_bleed_iso_and_s2(fd, R_s1, rc, B, d, m_max=2, kaps=(-0.012, 0.0, 0.012), min_angle_sep=18.0, use_iso=True, n_jobs=8):
	"""Run optional bleed-isolated order=5 shift + Stage-2 curved-Radon with custom (m_max, kaps, min_angle_sep)."""
	T, ny, nx = fd['flux_raw'].shape
	st = _eval_state(fd, R_s1, B, rc, diag=d)
	sat_3d = np.isfinite(fd['flux_raw']) & (fd['flux_raw'] > 7.2e4)
	bleed_raw = grow_dynamic_bleed_mask(fd['flux_raw'], fd['flux_raw'] - B, sat_thresh=7.2e4) if use_iso else None
	bleed_3d = np.asarray(bleed_raw, dtype=bool) if bleed_raw is not None else np.zeros_like(sat_3d, dtype=bool)
	n_hit = int(np.sum(sat_3d | bleed_3d)) if use_iso else 0
	if use_iso and n_hit > 0:
		R_al = _shift_bleed_isolated(fd['flux_raw'], B, fd['shift'], rc, bleed_3d, sat_3d)
	else:
		R_al = R_s1.copy()

	# Match production Stage-2 hi_frames selection
	sky_med = np.nanmedian(B, axis=(1, 2))
	q_idx = np.asarray(d.get('quiet_ref_indices', quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)), dtype=np.int64)
	valid_f = np.isfinite(sky_med) & np.any(np.isfinite(R_al), axis=(1, 2))
	sky_q = float(np.nanmedian(sky_med[q_idx])) if len(q_idx) else float(np.nanmedian(sky_med[valid_f]))
	mad_q = float(1.4826 * np.nanmedian(np.abs(sky_med[q_idx] - sky_q))) if len(q_idx) else 0.0
	sig_q = float(d.get('sigma_quiet_counts', 1.0))
	hi_thresh = max(sky_q + 5.0 * max(mad_q, sig_q), 150.0)
	hi_frames = np.flatnonzero(valid_f & (sky_med > hi_thresh))
	if len(hi_frames) < 4:
		return R_al, st, dict(n_bleed=n_hit, n_hi=int(len(hi_frames)), n_act=0)

	R_hi = R_al[hi_frames].copy()
	bad_hi = (~np.isfinite(R_hi)) | (~st['on_ccd'][None, :, :])
	don_ok = st['on_ccd'] & (~st['sat']) & (st['w_st'] > 0.25)
	if int(np.sum(don_ok)) < 200:
		don_ok = st['on_ccd'] & (~st['sat']) & (st['w_st'] > 0.15)
	sky_ok = st['sky_al']
	mjd_hi = fd['mjd'][hi_frames]
	local_f = np.arange(len(hi_frames), dtype=np.int64)

	if tuple(kaps) == (-0.012, 0.0, 0.012):
		B_rad, rad_d = fit_stage2_radon_curv_jackknife(
			R_hi, st['sig2'][hi_frames], bad_hi, don_ok, sky_ok, local_f,
			mjd=mjd_hi, r_h=5.0, m_max=int(m_max), min_angle_sep=float(min_angle_sep),
		)
	else:
		B_rad, rad_d = _fit_radon_custom_kaps(
			R_hi, st['sig2'][hi_frames], bad_hi, don_ok, sky_ok,
			mjd=mjd_hi, r_h=5.0, m_max=int(m_max), kaps_fine=tuple(kaps),
			min_angle_sep=float(min_angle_sep),
		)
	upd = (~bad_hi) & np.isfinite(R_al[hi_frames])
	rh = R_al[hi_frames]
	rh[upd] -= B_rad[upd]
	R_al[hi_frames] = rh
	return R_al, st, dict(n_bleed=n_hit, n_hi=int(len(hi_frames)), n_act=int(rad_d.get('n_active_frames', 0)), n_modes=int(rad_d.get('n_modes_total', 0)))


def _fit_radon_custom_kaps(R_f, sig2_f, bad_f, donor_ok_2d, eval_mask_2d, mjd=None,
						   r_h=5.0, r_max=18.0, m_max=4, kaps_fine=(-0.024, -0.012, 0.0, 0.012, 0.024),
						   tukey_c=4.685, min_rel_gain=0.010, min_angle_sep=18.0, n_coarse=24, neighbor_dt_days=0.15):
	"""Identical to fit_stage2_radon_curv_jackknife except customizable `kaps_fine`."""
	nt, ny, nx = R_f.shape
	B_out = np.zeros_like(R_f, dtype=np.float64)
	if nt < 2:
		return B_out, dict(n_active_frames=0, n_modes_total=0)
	sig_f = np.sqrt(np.maximum(np.nan_to_num(sig2_f, nan=1.0), 0.25))
	ok_f = (~bad_f) & donor_ok_2d[None, :, :] & np.isfinite(R_f)
	ev_f = (~bad_f) & eval_mask_2d[None, :, :] & np.isfinite(R_f)
	donor_w = donor_ok_2d.astype(np.float64)
	mjd_f = np.asarray(mjd, dtype=np.float64) if mjd is not None else None

	def _frame_sd(res_sub, sig_sub, ev_sub):
		mad_t = np.ones(res_sub.shape[0], dtype=np.float64)
		for ti in range(res_sub.shape[0]):
			vals = res_sub[ti][ev_sub[ti]]
			if len(vals) >= 30:
				med = float(np.median(vals))
				mad_t[ti] = max(1.4826 * float(np.median(np.abs(vals - med))), 0.25)
		return np.maximum(sig_sub, mad_t[:, None, None])

	sd_f = _frame_sd(R_f, sig_f, ev_f)
	ev_flat = ev_f.reshape(nt, -1)
	vecs = np.zeros((nt, ny * nx), dtype=np.float32)
	for ti in range(nt):
		if int(np.sum(ev_f[ti])) >= 50:
			zi = np.where(ev_f[ti], np.clip(np.nan_to_num(R_f[ti] / sig_f[ti], nan=0.0), -4.0, 4.0), 0.0)
			vecs[ti] = np.where(ev_f[ti], _masked_gauss_2d(zi, ev_f[ti], 1.5) - _masked_gauss_2d(zi, ev_f[ti], 6.0), 0.0).ravel().astype(np.float32)

	def _min_donors(rm):
		return 6 if (np.isfinite(rm) and float(rm) <= 14.0) else 10

	def _loss(res_sub, sd_sub, ev_sub, w_nb=None):
		if w_nb is None:
			m = ev_sub & np.isfinite(res_sub)
			return float(np.mean(_tukey_loss(res_sub[m] / sd_sub[m], c=tukey_c))) if int(np.sum(m)) >= 100 else np.inf
		num_l, den_l = 0.0, 0.0
		for k in range(res_sub.shape[0]):
			mk = ev_sub[k] & np.isfinite(res_sub[k])
			if int(np.sum(mk)) >= 50:
				wk = float(w_nb[k])
				num_l += wk * float(np.mean(_tukey_loss(res_sub[k][mk] / sd_sub[k][mk], c=tukey_c)))
				den_l += wk
		return (num_l / den_l) if den_l > 0.0 else np.inf

	def _fit_gamma(cur, p, sig_sub, sd_sub, ev_sub, w_nb=None, n_iter=3, g_init=0.8):
		m = ev_sub & np.isfinite(cur) & np.isfinite(p) & (p != 0.0)
		if int(np.sum(m)) < 100:
			return 0.0
		wt = np.ones_like(cur)
		if w_nb is not None:
			wt *= w_nb[:, None, None]
		iv = wt / np.maximum(sig_sub * sig_sub, 0.0625)
		g = float(g_init)
		num, den = 0.0, 0.0
		for _ in range(int(n_iter)):
			tw = iv[m] * _tukey_weights((cur[m] - g * p[m]) / sd_sub[m], c=tukey_c)
			den = float(np.sum(tw * p[m] * p[m]))
			num = float(np.sum(tw * p[m] * cur[m]))
			if den <= 1e-10:
				return 0.0
			g = float(np.clip(num / den, 0.0, 1.0))
		return g if (den > 1e-10 and (num / np.sqrt(den)) >= 4.0) else 0.0

	def _ang_ok(deg_val, modes):
		for md in modes:
			d = abs(deg_val - md['theta_rep']) % 180.0
			if min(d, 180.0 - d) < float(min_angle_sep):
				return False
		return True

	thetas_c = np.linspace(0.0, np.pi, int(n_coarse), endpoint=False)
	r_max_base = float(r_max)
	r_max_grid = (18.0, 32.0, np.inf)
	precomp_f = _radon_donor_precomp(R_f, sig_f, ok_f, donor_w, tukey_c=5.0)
	n_ev = np.sum(ev_f, axis=(1, 2)).astype(np.int64)
	l_base = np.array([float(np.sum(_tukey_loss((R_f[i] / sd_f[i])[ev_f[i]], c=tukey_c))) if n_ev[i] > 0 else 0.0 for i in range(nt)], dtype=np.float64)
	l_coarse = np.full((nt, int(n_coarse)), np.inf, dtype=np.float64)
	for ai, th in enumerate(thetas_c):
		p_all, _ = _apply_one_radon_jackknife(R_f, sig_f, ok_f, donor_w, float(th), 0.0, r_h=r_h, r_max=r_max_base, min_donors=_min_donors(r_max_base), tukey_c=5.0, chunk=16, _precomp=precomp_f)
		rz = (R_f - p_all) / sd_f
		l_coarse[:, ai] = np.sum(np.where(ev_f & np.isfinite(rz), _tukey_loss(rz, c=tukey_c), 0.0), axis=(1, 2))

	def _nb(i):
		if mjd_f is not None and np.isfinite(mjd_f[i]):
			nb = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < nt and j != i and np.isfinite(mjd_f[j]) and abs(mjd_f[j] - mjd_f[i]) <= float(neighbor_dt_days)]
		else:
			nb = [j for j in (i - 1, i + 1) if 0 <= j < nt and j != i]
		if not nb:
			return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
		nba = np.array(nb, dtype=np.int64)
		w = np.empty(len(nba), dtype=np.float64)
		for k, j in enumerate(nba):
			om = ev_flat[i] & ev_flat[j]
			if int(np.sum(om)) < 50:
				w[k] = 0.05
			else:
				vi, vj = vecs[i][om].astype(np.float64), vecs[j][om].astype(np.float64)
				dn = float(np.sqrt(np.sum(vi * vi) * np.sum(vj * vj)))
				w[k] = max(0.05, float(np.sum(vi * vj) / dn) if dn > 1e-12 else 0.0) ** 2
		w /= max(float(np.mean(w)), 1e-12)
		return nba, w

	def _sel(nb_idx, pre_scores, w_nb):
		cur = R_f[nb_idx].copy()
		s_n, sd_n, o_n, e_n = sig_f[nb_idx], sd_f[nb_idx], ok_f[nb_idx], ev_f[nb_idx]
		cur_loss = _loss(cur, sd_n, e_n, w_nb=w_nb)
		modes = []
		for mi in range(int(m_max)):
			pre_nb = _radon_donor_precomp(cur, s_n, o_n, donor_w, tukey_c=5.0)
			if mi == 0:
				ord_c = np.argsort(pre_scores)
				c0 = float(pre_scores[ord_c[0]])
				if not np.isfinite(c0):
					break
				seeds = [(float(np.degrees(thetas_c[int(ord_c[0])])), (-4, -2, 0, 2, 4))]
				for idx2 in ord_c[1:]:
					l2 = float(pre_scores[int(idx2)])
					if (not np.isfinite(l2)) or (l2 - c0) > 0.01 * max(c0, 1e-12):
						break
					deg2 = float(np.degrees(thetas_c[int(idx2)]))
					d12 = abs(deg2 - seeds[0][0]) % 180.0
					if min(d12, 180.0 - d12) >= 12.0:
						seeds.append((deg2, (-2, 0, 2)))
					if len(seeds) >= 3:
						break
			else:
				sc = np.full(int(n_coarse), np.inf, dtype=np.float64)
				for ai, th in enumerate(thetas_c):
					if not _ang_ok(float(np.degrees(th)), modes):
						continue
					pn, _ = _apply_one_radon_jackknife(cur, s_n, o_n, donor_w, float(th), 0.0, r_h=r_h, r_max=r_max_base, min_donors=_min_donors(r_max_base), tukey_c=5.0, chunk=16, _precomp=pre_nb)
					sc[ai] = _loss(cur - pn, sd_n, e_n, w_nb=w_nb)
				bi = int(np.argmin(sc))
				if not np.isfinite(sc[bi]):
					break
				seeds = [(float(np.degrees(thetas_c[bi])), (-4, -2, 0, 2, 4))]
			best = (cur_loss, None)
			for base_deg, offs in seeds:
				for off in offs:
					deg = (base_deg + off) % 180.0
					if not _ang_ok(deg, modes):
						continue
					th = float(np.radians(deg))
					for kap in kaps_fine:
						for rm in r_max_grid:
							pn, _ = _apply_one_radon_jackknife(cur, s_n, o_n, donor_w, th, float(kap), r_h=r_h, r_max=rm, min_donors=_min_donors(rm), tukey_c=5.0, chunk=16, _precomp=pre_nb)
							l1 = _loss(cur - pn, sd_n, e_n, w_nb=w_nb)
							if l1 < best[0]:
								best = (l1, dict(theta_rep=deg, theta=th, kappa=float(kap), r_max=float(rm)))
			if best[1] is None:
				break
			if (cur_loss - best[0]) / max(cur_loss, 1e-12) < float(min_rel_gain):
				break
			md = best[1]
			pn, _ = _apply_one_radon_jackknife(cur, s_n, o_n, donor_w, md['theta'], md['kappa'], r_h=r_h, r_max=md['r_max'], min_donors=_min_donors(md['r_max']), tukey_c=5.0, chunk=16, _precomp=pre_nb)
			gn = _fit_gamma(cur, pn, s_n, sd_n, e_n, w_nb=w_nb)
			if gn <= 0.0:
				break
			ln = _loss(cur - gn * pn, sd_n, e_n, w_nb=w_nb)
			if (cur_loss - ln) / max(cur_loss, 1e-12) < float(min_rel_gain):
				break
			md['gamma_nb'] = float(gn)
			modes.append(md)
			cur -= gn * pn
			cur_loss = ln
		return modes

	n_act, n_modes = 0, 0
	for i in range(nt):
		if int(n_ev[i]) < 100:
			continue
		nba, wnb = _nb(i)
		if len(nba) == 0:
			continue
		den_nb = float(np.sum(wnb * n_ev[nba]))
		if den_nb < 100.0:
			continue
		l0_nb = float(np.sum(wnb * l_base[nba])) / den_nb
		lb_nb = np.sum(wnb[:, None] * l_coarse[nba], axis=0) / den_nb
		if (l0_nb - float(np.min(lb_nb))) / max(l0_nb, 1e-12) < float(min_rel_gain):
			continue
		modes = _sel(nba, lb_nb, wnb)
		if not modes:
			continue
		cur_i = R_f[i:i + 1].copy()
		s_i, sd_i, o_i, e_i = sig_f[i:i + 1], sd_f[i:i + 1], ok_f[i:i + 1], ev_f[i:i + 1]
		tot_i = np.zeros_like(cur_i)
		l_ci = _loss(cur_i, sd_i, e_i)
		app = 0
		for md in modes:
			pi, _ = _apply_one_radon_jackknife(cur_i, s_i, o_i, donor_w, md['theta'], md['kappa'], r_h=r_h, r_max=md['r_max'], min_donors=_min_donors(md['r_max']), tukey_c=5.0, chunk=1)
			gi = _fit_gamma(cur_i, pi, s_i, sd_i, e_i, g_init=md['gamma_nb'])
			if gi <= 0.0:
				continue
			li = _loss(cur_i - gi * pi, sd_i, e_i)
			if (l_ci - li) / max(l_ci, 1e-12) >= 0.5 * float(min_rel_gain):
				cur_i -= gi * pi
				tot_i += gi * pi
				l_ci = li
				app += 1
		if app > 0:
			B_out[i] = tot_i[0]
			n_act += 1
			n_modes += app
	return B_out, dict(n_active_frames=int(n_act), n_modes_total=int(n_modes))


def _inject_prf_raw(flux_raw, prf_2d, sy, sx, shift_arr, amp_t, vel_yx=(0.0, 0.0), t0=0):
	T, ny, nx = flux_raw.shape
	out = flux_raw.copy()
	py, px = prf_2d.shape
	hy, hx = py // 2, px // 2
	for t in range(T):
		a = float(amp_t[t])
		if a == 0.0:
			continue
		yt = float(sy) + vel_yx[0] * (t - t0) - float(shift_arr[t, 0])
		xt = float(sx) + vel_yx[1] * (t - t0) - float(shift_arr[t, 1])
		iy, ix = int(round(yt)), int(round(xt))
		fy, fx = yt - iy, xt - ix
		p_sh = nd_shift(prf_2d, (fy, fx), order=3, mode='constant', cval=0.0)
		s_p = float(np.sum(p_sh))
		if s_p > 0.0:
			p_sh = p_sh / s_p
		y0, y1 = max(0, iy - hy), min(ny, iy - hy + py)
		x0, x1 = max(0, ix - hx), min(nx, ix - hx + px)
		if y1 > y0 and x1 > x0:
			out[t, y0:y1, x0:x1] += a * p_sh[y0 - (iy - hy):y1 - (iy - hy), x0 - (ix - hx):x1 - (ix - hx)]
	return out


def _dual_q5(R_inj, R0, prf_2d, sy, sx, vel_yx, ef, amp_t):
	py, px = prf_2d.shape
	hy, hx = py // 2, px // 2
	ny, nx = R0.shape[1:]
	yy, xx = np.mgrid[0:ny, 0:nx]
	vals_prf, vals_ann = [], []
	t0 = int(ef[0])
	# Bare annulus fraction on unit PRF
	yc, xc = hy, hx
	pyy, pxx = np.mgrid[0:py, 0:px]
	prr = np.sqrt((pyy - yc) ** 2 + (pxx - xc) ** 2)
	bare_ann = float(np.mean(prf_2d[(prr >= 4.0) & (prr <= 7.0)])) / max(float(np.sum(prf_2d * prf_2d)), 1e-12)
	for t in ef:
		a = float(amp_t[t])
		if a == 0.0:
			continue
		yt = float(sy) + vel_yx[0] * (t - t0)
		xt = float(sx) + vel_yx[1] * (t - t0)
		iy, ix = int(round(yt)), int(round(xt))
		p_sh = nd_shift(prf_2d, (yt - iy, xt - ix), order=3, mode='constant', cval=0.0)
		s_p = float(np.sum(p_sh))
		if s_p > 0.0:
			p_sh = p_sh / s_p
		full_p = np.zeros((ny, nx), dtype=np.float64)
		y0, y1 = max(0, iy - hy), min(ny, iy - hy + py)
		x0, x1 = max(0, ix - hx), min(nx, ix - hx + px)
		if y1 > y0 and x1 > x0:
			full_p[y0:y1, x0:x1] = p_sh[y0 - (iy - hy):y1 - (iy - hy), x0 - (ix - hx):x1 - (ix - hx)]
		diff = R_inj[t] - R0[t]
		m = np.isfinite(diff) & (full_p > 1e-4)
		den = float(np.sum(full_p[m] ** 2))
		if den > 1e-6:
			vals_prf.append(float(np.sum(diff[m] * full_p[m]) / den) / a)
		rr = np.sqrt((yy - yt) ** 2 + (xx - xt) ** 2)
		am = (rr >= 4.0) & (rr <= 7.0) & np.isfinite(diff)
		if int(np.sum(am)) >= 10:
			vals_ann.append(1.0 + (float(np.median(diff[am])) / a - bare_ann))
	return float(np.median(vals_prf)) if vals_prf else float('nan'), float(np.median(vals_ann)) if vals_ann else float('nan')


def _pick_spots(sky_m, n_spots=3, min_sep=14.0):
	ys, xs = np.where(sky_m)
	ny, nx = sky_m.shape
	ok = (ys >= 12) & (ys < ny - 12) & (xs >= 12) & (xs < nx - 12)
	ys, xs = ys[ok], xs[ok]
	order = np.argsort((ys - ny / 2) ** 2 + (xs - nx / 2) ** 2)
	chosen = []
	for idx in order:
		y, x = int(ys[idx]), int(xs[idx])
		if all((y - cy) ** 2 + (x - cx) ** 2 >= min_sep ** 2 for cy, cx in chosen):
			chosen.append((y, x))
			if len(chosen) >= n_spots:
				break
	return chosen


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_s94_radon_sweep'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(all_fields_bleed_iso={}, radon_sweep={}, q5={})

	# 1. Bleed-isolated shift + baseline Stage-2 Radon across all 8 fields
	print('=== 1. Bleed-isolated order=5 shift + baseline Stage-2 Radon (all 8 fields) ===', flush=True)
	s1_cache = {}
	for lbl in ('s22_shadow', 's20_cliff', 's43_ecl', 's67_south', 's20_c12', 's94_331', 's94_326', 'yzo'):
		fd = _load_npz_field(cache_dir, lbl)
		R_s1, rc, B, d = _run_s1(fd, n_jobs=n_jobs)
		R_std, st, d_std = _apply_bleed_iso_and_s2(fd, R_s1, rc, B, d, use_iso=False, n_jobs=n_jobs)
		R_iso, _, d_iso = _apply_bleed_iso_and_s2(fd, R_s1, rc, B, d, use_iso=True, n_jobs=n_jobs)
		ms, mi = _metrics(R_std, st, st['sky_al']), _metrics(R_iso, st, st['sky_al'])
		out['all_fields_bleed_iso'][lbl] = dict(std=ms, iso=mi, diag_std=d_std, diag_iso=d_iso)
		print(f"  [{lbl:10s}] n_bleed={d_iso['n_bleed']:5d} | std={ms['m_d']:.2f}/{ms['z5d']:.1f}/{ms['psd']:.0f} -> iso={mi['m_d']:.2f}/{mi['z5d']:.1f}/{mi['psd']:.0f} (act={d_iso['n_act']})", flush=True)
		if lbl in ('s94_331', 's94_326', 's67_south', 's20_c12', 'yzo'):
			s1_cache[lbl] = (fd, R_s1, rc, B, d, st, R_iso, mi)

	# 2. Radon sweep (m_max, kaps_fine, min_angle_sep) on top of bleed-isolated shift
	print('\n=== 2. Stage-2 Radon sweep (m_max, kaps_fine, min_angle_sep) ===', flush=True)
	cfgs = [
		('base_m2_k12', dict(m_max=2, kaps=(-0.012, 0.0, 0.012), min_angle_sep=18.0)),
		('m3_k12', dict(m_max=3, kaps=(-0.012, 0.0, 0.012), min_angle_sep=18.0)),
		('m4_k12', dict(m_max=4, kaps=(-0.012, 0.0, 0.012), min_angle_sep=18.0)),
		('m2_k24', dict(m_max=2, kaps=(-0.024, -0.012, 0.0, 0.012, 0.024), min_angle_sep=18.0)),
		('m4_k24', dict(m_max=4, kaps=(-0.024, -0.012, 0.0, 0.012, 0.024), min_angle_sep=18.0)),
		('m4_k24_s12', dict(m_max=4, kaps=(-0.024, -0.012, 0.0, 0.012, 0.024), min_angle_sep=12.0)),
	]
	snaps = {}
	for lbl in ('s94_326', 's94_331', 's67_south', 's20_c12', 'yzo'):
		fd, R_s1, rc, B, d, st, _, _ = s1_cache[lbl]
		frec = {}
		print(f"\n[{lbl}]", flush=True)
		for tag, kw in cfgs:
			ts = time.perf_counter()
			Rc, _, dc = _apply_bleed_iso_and_s2(fd, R_s1, rc, B, d, use_iso=True, n_jobs=n_jobs, **kw)
			mc = _metrics(Rc, st, st['sky_al'])
			mc.update(n_act=dc['n_act'], n_modes=dc.get('n_modes', 0), runtime_s=round(time.perf_counter() - ts, 1))
			frec[tag] = mc
			print(f"  {tag:12s}: {mc['m_d']:.2f}/{mc['z5d']:.1f}/{mc['psd']:.0f} (act={mc['n_act']}, modes={mc['n_modes']}) {mc['runtime_s']}s", flush=True)
			if lbl == 's94_326' and tag in ('base_m2_k12', 'm4_k24', 'm4_k24_s12'):
				snaps[('326', tag)] = (Rc[130], st['sig2'][130], st['on_ccd'], mc)
			elif lbl == 's94_331' and tag in ('base_m2_k12', 'm4_k24', 'm4_k24_s12'):
				snaps[('331', tag)] = (Rc[185], st['sig2'][185], st['on_ccd'], mc)
		out['radon_sweep'][lbl] = frec

	# 2x3 visual figure
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.0})
	fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.2), gridspec_kw={'wspace': 0.34, 'hspace': 0.36, 'top': 0.89, 'bottom': 0.07, 'left': 0.07, 'right': 0.94})
	for ri, (name, pref) in enumerate([('S94 326 t=130', '326'), ('S94 331 t=185', '331')]):
		for ci, tag in enumerate(['base_m2_k12', 'm4_k24', 'm4_k24_s12']):
			img, sg2, on_c, m = snaps[(pref, tag)]
			ax = axes[ri, ci]
			im = ax.imshow(np.where(on_c, img / np.sqrt(np.maximum(sg2, 0.25)), np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{name}: {tag}\n{m['m_d']:.2f} / {m['z5d']:.1f} / {m['psd']:.0f}", fontsize=7.9, pad=3.0)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
			if ri == 1:
				ax.set_xlabel('Pixel X (px)', fontsize=8.0)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.6)
			cb.set_label(r'Residual ($\sigma$)', fontsize=7.0)
	fig.suptitle(r'Bleed-isolated \texttt{order=5} shift + Stage-2 Radon ($m_{\max}$, $\kappa$, $\Delta\theta_{\min}$) on S94', y=0.96, fontsize=9.2)
	p_png = os.path.join(bench_out, 'diag_s94_bleed_and_radon_sweep.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"\nsaved={p_png}", flush=True)

	# 3. Blind Q5_PRF / Q5_ann on S94 326 & S94 331 (base vs m4_k24 vs m4_k24_s12)
	print('\n=== 3. Blind Q5_PRF / Q5_ann on S94 326 & S94 331 ===', flush=True)
	q_cfgs = [
		('base_m2_k12', cfgs[0][1]),
		('m4_k24', cfgs[4][1]),
		('m4_k24_s12', cfgs[5][1]),
	]
	for lbl in ('s94_326', 's94_331'):
		fd, R_s1, rc, B, d, st, _, _ = s1_cache[lbl]
		T = fd['flux_raw'].shape[0]
		spots = _pick_spots(st['sky_al'], n_spots=3, min_sep=14.0)
		q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
		post_m = ~np.isin(np.arange(T), q_union)
		st_ef = np.sort(np.intersect1d(st['top'], np.flatnonzero(post_m)))
		amp_st = np.where(post_m, 200.0, 0.0)
		pk = int(st_ef[len(st_ef) // 2])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)
		R0_map = {tag: _apply_bleed_iso_and_s2(fd, R_s1, rc, B, d, use_iso=True, n_jobs=n_jobs, **kw)[0] for tag, kw in q_cfgs}
		lrec = {}
		for scen, amp_t, ef in [('static_post_200', amp_st, st_ef), ('flare_3f_120', amp_fl, fl_ef)]:
			srec = {tag: {'prf': [], 'ann': []} for tag, _ in q_cfgs}
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, t0=int(ef[0]))
				fd_i = dict(fd, flux_raw=f_inj)
				Ri_s1, rci, Bi, di = _run_s1(fd_i, n_jobs=n_jobs)
				for tag, kw in q_cfgs:
					Ri, _, _ = _apply_bleed_iso_and_s2(fd_i, Ri_s1, rci, Bi, di, use_iso=True, n_jobs=n_jobs, **kw)
					qp, qa = _dual_q5(Ri, R0_map[tag], fd['prf_2d'], sy, sx, (0.0, 0.0), ef, amp_t)
					srec[tag]['prf'].append(round(qp, 4))
					srec[tag]['ann'].append(round(qa, 4))
			lrec[scen] = {t: dict(prf_med=round(float(np.median(v['prf'])), 4), ann_med=round(float(np.median(v['ann'])), 4), prf_vals=v['prf']) for t, v in srec.items()}
			print(f"  [{lbl} {scen:15s}] " + ' | '.join(f"{t}={lrec[scen][t]['prf_med']:.4f}(a{lrec[scen][t]['ann_med']:.3f})" for t, _ in q_cfgs), flush=True)
		out['q5'][lbl] = lrec

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_bleed_and_radon_sweep.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

"""Benchmark three zero-leak geometric solvers for the sharp curved caustic arcs
remaining in S94 326 (t=129..132) and S94 331 (t=185) on top of production 33321c6:

  1. `aniso_B`  : 8-neighbor SPD anisotropic graph-Laplacian PDE (Tukey-IRLS)
                  guided strictly by smooth Stage-1 background gradient `grad(B_s1)`
                  (100% blind to uncatalogued transients).
  2. `aniso_R`  : Same SPD anisotropic graph-Laplacian PDE guided by heavy-scale
                  structure tensor (sigma_g=1.5, sigma_t=5.0) of R (coherence-gated
                  so isotropic point sources keep lambda_perp = lambda_iso).
  3. `sl_R`     : Blind-spot (r_h=5, r_max=22 px) RK2 streamline Tukey predictor
                  along the heavy-scale structure-tensor tangent field (rejects >45 deg turn).
  4. `ring_fit` : Best-center concentric circular-arc Radon sweep over (cy, cx) to check
                  whether S94 326 / S94 331 arcs share a single optical center.

Evaluates:
  - White-noise NULL check
  - Unmasked full-sky m_d / z5d / PSD on S94 326 (top-30 + t=130), S94 331 (top-30 + t=185),
    S67 South, S20 C12, and YZO
  - Blind Q5_PRF (canonical bare PRF9) & Q5_ann on S94 326 and S94 331 (3 spots each:
    static_post_200, flare_3f_120, mover_0p08)
  - 2x4 300-dpi cividis visual comparison PNG: diag_s94_arc_removal.png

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
from scipy.ndimage import gaussian_filter, map_coordinates, shift as nd_shift
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from tessreduce.spline_background import (
	_masked_gauss_2d,
	_tukey_loss,
	_tukey_weights,
	fit_spline_strap_background,
	quiet_ref_indices,
)


def _run_prod(fd, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def _structure_tensor(img, mask, sigma_g=1.5, sigma_t=5.0, clip_val=6.0):
	"""Return unit tangent (ty, tx) and coherence C in [0, 1] from masked structure tensor."""
	m = mask & np.isfinite(img)
	sm = _masked_gauss_2d(np.clip(np.nan_to_num(img, nan=0.0), -clip_val, clip_val), m, sigma_g)
	gy, gx = np.gradient(sm)
	gy = np.where(m, gy, 0.0)
	gx = np.where(m, gx, 0.0)
	jyy = gaussian_filter(gy * gy, sigma=sigma_t, mode='nearest')
	jxx = gaussian_filter(gx * gx, sigma=sigma_t, mode='nearest')
	jyx = gaussian_filter(gy * gx, sigma=sigma_t, mode='nearest')
	tr = jyy + jxx
	diff = jyy - jxx
	rad = np.sqrt(diff * diff + 4.0 * jyx * jyx)
	l1 = 0.5 * (tr + rad)
	l2 = 0.5 * np.maximum(tr - rad, 0.0)
	coh = rad / np.maximum(tr, 1e-12)
	# Minor eigenvector (tangent along isophote): angle of major grad is 0.5*atan2(2*jyx, jxx-jyy)
	th_g = 0.5 * np.arctan2(2.0 * jyx, jxx - jyy)
	th_t = th_g + 0.5 * np.pi
	ty, tx = np.sin(th_t), np.cos(th_t)
	return ty, tx, np.clip(coh, 0.0, 1.0)


def _solve_aniso_frame(R_2d, sig_2d, sd_2d, ok_2d, ty, tx, coh,
					   lam_par=1200.0, lam_perp=2.0, lam_iso=400.0,
					   coh_pow=2.0, coh_floor=0.35, n_irls=3, tukey_c=4.0):
	"""SPD 8-neighbor anisotropic graph-Laplacian Tukey-IRLS solver on one frame."""
	ny, nx = R_2d.shape
	N = ny * nx
	ok = ok_2d & np.isfinite(R_2d) & np.isfinite(sig_2d)
	if int(np.sum(ok)) < 200:
		return np.zeros((ny, nx), dtype=np.float64)
	# Coherence-gated perpendicular smoothness (isotropic where coh < coh_floor)
	c_eff = np.clip((coh - coh_floor) / max(1.0 - coh_floor, 1e-6), 0.0, 1.0) ** coh_pow
	l_perp_map = lam_iso * (1.0 - c_eff) + lam_perp * c_eff
	l_par_map = lam_iso * (1.0 - c_eff) + lam_par * c_eff

	# Build 4 forward edges per pixel (symmetric -> full 8-neighbor undirected graph)
	rows_l, cols_l, vals_l = [], [], []
	diag_l = np.zeros(N, dtype=np.float64)
	for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
		d2 = float(dy * dy + dx * dx)
		uy, ux = dy / np.sqrt(d2), dx / np.sqrt(d2)
		y0, y1 = (0, ny - dy)
		if dx >= 0:
			x0, x1 = 0, nx - dx
		else:
			x0, x1 = -dx, nx
		py = np.arange(y0, y1)[:, None]
		px = np.arange(x0, x1)[None, :]
		qy, qx = py + dy, px + dx
		# Midpoint tangent and lambdas
		tm_y = 0.5 * (ty[py, px] + ty[qy, qx])
		tm_x = 0.5 * (tx[py, px] + tx[qy, qx])
		tn = np.sqrt(tm_y * tm_y + tm_x * tm_x)
		tm_y = np.where(tn > 1e-8, tm_y / np.maximum(tn, 1e-8), 0.0)
		tm_x = np.where(tn > 1e-8, tm_x / np.maximum(tn, 1e-8), 1.0)
		nm_y, nm_x = -tm_x, tm_y
		dot_t2 = (uy * tm_y + ux * tm_x) ** 2
		dot_n2 = (uy * nm_y + ux * nm_x) ** 2
		lp = 0.5 * (l_par_map[py, px] + l_par_map[qy, qx])
		ln = 0.5 * (l_perp_map[py, px] + l_perp_map[qy, qx])
		w_e = (lp * dot_t2 + ln * dot_n2) / d2
		ip = (py * nx + px).ravel()
		iq = (qy * nx + qx).ravel()
		wv = w_e.ravel()
		rows_l.append(ip)
		cols_l.append(iq)
		vals_l.append(-wv)
		rows_l.append(iq)
		cols_l.append(ip)
		vals_l.append(-wv)
		np.add.at(diag_l, ip, wv)
		np.add.at(diag_l, iq, wv)
	diag_idx = np.arange(N, dtype=np.int64)
	L_base = coo_matrix(
		(np.concatenate(vals_l + [diag_l + 1e-3]), (np.concatenate(rows_l + [diag_idx]), np.concatenate(cols_l + [diag_idx]))),
		shape=(N, N),
	).tocsr()

	y_flat = np.where(ok, R_2d, 0.0).ravel()
	sd_flat = np.maximum(sd_2d, 0.25).ravel()
	iv_flat = np.where(ok, 1.0 / np.maximum(sig_2d * sig_2d, 0.0625), 0.0).ravel()
	# Scale regularization relative to median inverse variance so params are SNR-invariant
	iv_med = float(np.median(iv_flat[ok.ravel()]))
	if iv_med <= 1e-12:
		return np.zeros((ny, nx), dtype=np.float64)
	L_scaled = L_base * iv_med

	c_est = np.zeros(N, dtype=np.float64)
	for it in range(int(n_irls)):
		if it == 0:
			tw = _tukey_weights(y_flat / sd_flat, c=max(tukey_c, 5.0))
		else:
			tw = _tukey_weights((y_flat - c_est) / sd_flat, c=tukey_c)
		wd = iv_flat * tw
		A = L_scaled + coo_matrix((wd, (diag_idx, diag_idx)), shape=(N, N)).tocsr()
		c_est = spsolve(A, wd * y_flat)
	return np.where(np.isfinite(c_est), c_est, 0.0).reshape(ny, nx)


def _solve_streamline_blind(R_2d, sig_2d, sd_2d, ok_2d, ty, tx, coh,
							r_h=5.0, r_max=22.0, step=1.5, min_coh=0.45,
							max_turn_deg=50.0, donor_tukey_c=5.0, min_donors=6):
	"""Blind-spot RK2 streamline predictor following structure-tensor tangent field."""
	ny, nx = R_2d.shape
	ok = ok_2d & np.isfinite(R_2d)
	r_z = np.where(ok, R_2d, 0.0)
	tw = _tukey_weights(r_z / np.maximum(sd_2d, 0.25), c=donor_tukey_c)
	w_map = np.where(ok, tw / np.maximum(sig_2d * sig_2d, 0.0625), 0.0)

	yy0, xx0 = np.mgrid[0:ny, 0:nx].astype(np.float64)
	num = np.zeros((ny, nx), dtype=np.float64)
	den = np.zeros((ny, nx), dtype=np.float64)
	cnt = np.zeros((ny, nx), dtype=np.float64)
	cos_lim = float(np.cos(np.radians(max_turn_deg)))
	n_steps = int(np.ceil(r_max / step))

	for sgn in (1.0, -1.0):
		y = yy0.copy()
		x = xx0.copy()
		py_dir = sgn * ty.copy()
		px_dir = sgn * tx.copy()
		ty0 = py_dir.copy()
		tx0 = px_dir.copy()
		alive = coh >= min_coh
		for k in range(1, n_steps + 1):
			# RK2 midpoint
			y_m = y + 0.5 * step * py_dir
			x_m = x + 0.5 * step * px_dir
			in_m = alive & (y_m >= 0.5) & (y_m <= ny - 1.5) & (x_m >= 0.5) & (x_m <= nx - 1.5)
			if not np.any(in_m):
				break
			ty_m = map_coordinates(ty, [y_m, x_m], order=1, mode='nearest')
			tx_m = map_coordinates(tx, [y_m, x_m], order=1, mode='nearest')
			dot_m = ty_m * py_dir + tx_m * px_dir
			flip = dot_m < 0.0
			ty_m = np.where(flip, -ty_m, ty_m)
			tx_m = np.where(flip, -tx_m, tx_m)
			tn = np.sqrt(ty_m * ty_m + tx_m * tx_m)
			ty_m = np.where(tn > 1e-8, ty_m / np.maximum(tn, 1e-8), py_dir)
			tx_m = np.where(tn > 1e-8, tx_m / np.maximum(tn, 1e-8), px_dir)
			# Reject excessive turning relative to start tangent (blocks circular transient rings)
			alive = in_m & ((ty_m * ty0 + tx_m * tx0) >= cos_lim)
			y = y + step * ty_m
			x = x + step * tx_m
			py_dir = ty_m
			px_dir = tx_m
			in_b = alive & (y >= 0.5) & (y <= ny - 1.5) & (x >= 0.5) & (x <= nx - 1.5)
			dist = np.sqrt((y - yy0) ** 2 + (x - xx0) ** 2)
			use = in_b & (dist >= r_h) & (dist <= r_max)
			if np.any(use):
				iy = np.rint(y).astype(np.int64)
				ix = np.rint(x).astype(np.int64)
				iy = np.clip(iy, 0, ny - 1)
				ix = np.clip(ix, 0, nx - 1)
				wu = np.where(use, w_map[iy, ix], 0.0)
				ru = np.where(use, r_z[iy, ix], 0.0)
				num += wu * ru
				den += wu
				cnt += (wu > 0.0).astype(np.float64)
	valid = (cnt >= float(min_donors)) & (den > 1e-12)
	return np.where(valid, num / np.maximum(den, 1e-12), 0.0)


def _apply_method(R_in, B_al_in, sig2_in, sky_ok, don_ok, frames, method, tukey_c=4.685, min_rel_gain=0.008):
	"""Apply one candidate arc-removal method across `frames` with Tukey-loss gating."""
	R_out = R_in.copy()
	n_act = 0
	gammas = []
	for fi in frames:
		y = R_in[fi]
		ok = don_ok & np.isfinite(y)
		ev = sky_ok & np.isfinite(y)
		if int(np.sum(ev)) < 150:
			continue
		sig = np.sqrt(np.maximum(sig2_in[fi], 0.25))
		vals = y[ev]
		mad = max(1.4826 * float(np.median(np.abs(vals - np.median(vals)))), 0.25)
		sd = np.maximum(sig, mad)

		if method == 'aniso_B':
			ty, tx, coh = _structure_tensor(B_al_in[fi], ok, sigma_g=2.0, sigma_t=4.0, clip_val=1e9)
			p = _solve_aniso_frame(y, sig, sd, ok, ty, tx, coh, lam_par=800.0, lam_perp=2.5, lam_iso=300.0, coh_floor=0.25, n_irls=3, tukey_c=4.0)
		elif method == 'aniso_R':
			ty, tx, coh = _structure_tensor(y / sig, ok, sigma_g=1.5, sigma_t=5.0, clip_val=6.0)
			p = _solve_aniso_frame(y, sig, sd, ok, ty, tx, coh, lam_par=1200.0, lam_perp=2.0, lam_iso=500.0, coh_floor=0.35, n_irls=3, tukey_c=4.0)
		elif method == 'aniso_R_tight':
			ty, tx, coh = _structure_tensor(y / sig, ok, sigma_g=1.2, sigma_t=3.5, clip_val=6.0)
			p = _solve_aniso_frame(y, sig, sd, ok, ty, tx, coh, lam_par=600.0, lam_perp=1.2, lam_iso=300.0, coh_floor=0.30, n_irls=3, tukey_c=4.0)
		elif method == 'sl_R':
			ty, tx, coh = _structure_tensor(y / sig, ok, sigma_g=1.5, sigma_t=5.0, clip_val=6.0)
			p = _solve_streamline_blind(y, sig, sd, ok, ty, tx, coh, r_h=5.0, r_max=22.0, min_coh=0.45, max_turn_deg=50.0)
		else:
			raise ValueError(method)

		# 3-iter IRLS gamma on residuals, gated by Tukey loss improvement
		ye, pe, se, sde = y[ev], p[ev], sig[ev], sd[ev]
		l0 = float(np.mean(_tukey_loss(ye / sde, c=tukey_c)))
		g = 0.8
		num, den = 0.0, 0.0
		iv = 1.0 / np.maximum(se * se, 0.0625)
		for _ in range(3):
			tw = iv * _tukey_weights((ye - g * pe) / sde, c=tukey_c)
			den = float(np.sum(tw * pe * pe))
			num = float(np.sum(tw * pe * ye))
			if den <= 1e-10:
				g = 0.0
				break
			g = float(np.clip(num / den, 0.0, 1.0))
		if g > 0.0 and den > 1e-10 and (num / np.sqrt(den)) >= 4.0:
			l1 = float(np.mean(_tukey_loss((ye - g * pe) / sde, c=tukey_c)))
			if (l0 - l1) / max(l0, 1e-12) >= float(min_rel_gain):
				R_out[fi] = np.where(np.isfinite(y), y - g * p, np.nan)
				n_act += 1
				gammas.append(g)
	return R_out, dict(n_act=int(n_act), med_g=round(float(np.median(gammas)), 3) if gammas else 0.0)


def _norm_prf9(p):
	p = np.asarray(p, dtype=np.float64)
	s = float(np.sum(p))
	return p / s if s > 0.0 else p


def _q5_canonical(R_inj, R_base, prf_2d, sy, sx, vel, ef, amp_t, tar_ap=3.0, sky_in=5.0, sky_out=9.0):
	ny, nx = R_inj.shape[1:]
	ry, rx = np.ogrid[:ny, :nx]
	p = _norm_prf9(prf_2d)
	ph, pw = p.shape[0] // 2, p.shape[1] // 2
	img = np.zeros((25, 25), dtype=np.float64)
	img[8:17, 8:17] = p
	by, bx = np.ogrid[:25, :25]
	br2 = (by - 12) ** 2 + (bx - 12) ** 2
	bare_ann = float(np.mean(img[(br2 >= sky_in ** 2) & (br2 <= sky_out ** 2)])) / max(float(np.sum(p * p)), 1e-12)
	prfs, anns = [], []
	for t in ef:
		den = float(amp_t[t])
		if den <= 1.0:
			continue
		yt = sy + vel[0] * (t - int(ef[0]))
		xt = sx + vel[1] * (t - int(ef[0]))
		diff = R_inj[t] - R_base[t]
		iy, ix = int(round(yt)), int(round(xt))
		y0, y1 = max(0, iy - ph), min(ny, iy + ph + 1)
		x0, x1 = max(0, ix - pw), min(nx, ix + pw + 1)
		py0, py1 = y0 - (iy - ph), y1 - (iy - ph)
		px0, px1 = x0 - (ix - pw), x1 - (ix - pw)
		if y1 > y0 and x1 > x0:
			dp = diff[y0:y1, x0:x1]
			pp = p[py0:py1, px0:px1]
			m = np.isfinite(dp)
			p2 = float(np.sum(pp[m] * pp[m]))
			if p2 > 1e-6:
				prfs.append(float(np.sum(dp[m] * pp[m]) / p2) / den)
		rr2 = (ry - yt) ** 2 + (rx - xt) ** 2
		am = (rr2 >= sky_in ** 2) & (rr2 <= sky_out ** 2) & np.isfinite(diff)
		if int(np.sum(am)) >= 12:
			anns.append(1.0 + (float(np.median(diff[am])) / den - bare_ann))
	return float(np.median(prfs)) if prfs else float('nan'), float(np.median(anns)) if anns else float('nan')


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
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_s94_arc_removal'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	methods = ['aniso_B', 'aniso_R', 'aniso_R_tight', 'sl_R']
	out = dict(null_checks={}, fields={}, q5={}, ring_centers={})

	# 1. White-noise NULL check
	print('=== 1. White-noise NULL checks ===', flush=True)
	rng = np.random.default_rng(7777)
	Rn = rng.normal(0.0, 1.0, size=(8, 90, 90))
	Bn = np.zeros_like(Rn)
	s2n = np.ones_like(Rn)
	mk = np.ones((90, 90), dtype=bool)
	for mth in methods:
		Ro, do = _apply_method(Rn, Bn, s2n, mk, mk, np.arange(8), mth)
		mx = float(np.max(np.abs(Ro - Rn)))
		out['null_checks'][mth] = dict(max_abs=round(mx, 6), n_act=do['n_act'])
		print(f"  NULL {mth:14s}: max_abs={mx:.6f} act={do['n_act']}", flush=True)

	# 2. Real fields on top of production 33321c6
	print('\n=== 2. Real fields on top of production 33321c6 ===', flush=True)
	prod_cache = {}
	snaps = {}
	for lbl in ('s94_326', 's94_331', 's67_south', 's20_c12', 'yzo'):
		fd = _load_npz_field(cache_dir, lbl)
		R_p, rc, B, d = _run_prod(fd, n_jobs=n_jobs)
		st = _eval_state(fd, R_p, B, rc, diag=d)
		don_ok = st['on_ccd'] & (~st['sat']) & (st['w_st'] > 0.25)
		sky_ok = st['sky_al']
		frames = sorted(set(st['top'].tolist()) | ({130} if lbl == 's94_326' else ({185} if lbl == 's94_331' else set())))
		m0 = _metrics(R_p, st, sky_ok)
		frec = dict(prod_33321c6=m0)
		ex0 = ''
		if lbl == 's94_326':
			ex0 = f" t130={_fft_peak_ratio(R_p[130] / np.sqrt(st['sig2'][130]), sky_ok)[0]:.1f}"
			snaps[('326', 'prod')] = (R_p[130], st['sig2'][130], st['on_ccd'], m0, _fft_peak_ratio(R_p[130] / np.sqrt(st['sig2'][130]), sky_ok)[0])
		elif lbl == 's94_331':
			ex0 = f" t185={_fft_peak_ratio(R_p[185] / np.sqrt(st['sig2'][185]), sky_ok)[0]:.1f}"
			snaps[('331', 'prod')] = (R_p[185], st['sig2'][185], st['on_ccd'], m0, _fft_peak_ratio(R_p[185] / np.sqrt(st['sig2'][185]), sky_ok)[0])
		print(f"\n[{lbl:9s}] prod_33321c6={m0['m_d']:.2f}/{m0['z5d']:.1f}/{m0['psd']:.0f}{ex0}", flush=True)
		for mth in methods:
			ts = time.perf_counter()
			Rm, dm = _apply_method(R_p, st['B_al'], st['sig2'], sky_ok, don_ok, frames, mth)
			mm = _metrics(Rm, st, sky_ok)
			mm.update(n_act=dm['n_act'], med_g=dm['med_g'], runtime_s=round(time.perf_counter() - ts, 1))
			ex = ''
			if lbl == 's94_326':
				pt = _fft_peak_ratio(Rm[130] / np.sqrt(st['sig2'][130]), sky_ok)[0]
				mm['psd_t130'] = round(pt, 1)
				ex = f" t130={pt:.1f}"
				if mth in ('aniso_B', 'aniso_R', 'sl_R'):
					snaps[('326', mth)] = (Rm[130], st['sig2'][130], st['on_ccd'], mm, pt)
			elif lbl == 's94_331':
				pt = _fft_peak_ratio(Rm[185] / np.sqrt(st['sig2'][185]), sky_ok)[0]
				mm['psd_t185'] = round(pt, 1)
				ex = f" t185={pt:.1f}"
				if mth in ('aniso_B', 'aniso_R', 'sl_R'):
					snaps[('331', mth)] = (Rm[185], st['sig2'][185], st['on_ccd'], mm, pt)
			frec[mth] = mm
			print(f"  {mth:14s}: {mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (act={mm['n_act']}/{len(frames)}, g={mm['med_g']}){ex} {mm['runtime_s']}s", flush=True)
		out['fields'][lbl] = frec
		if lbl in ('s94_326', 's94_331'):
			prod_cache[lbl] = (fd, R_p, st, don_ok, sky_ok, frames)

	# 3. 2x4 visual PNG
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.8})
	fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), gridspec_kw={'wspace': 0.30, 'hspace': 0.36, 'top': 0.89, 'bottom': 0.07, 'left': 0.045, 'right': 0.955})
	cols = [('prod', r'\texttt{33321c6}'), ('aniso_B', r'\texttt{aniso\_B}'), ('aniso_R', r'\texttt{aniso\_R}'), ('sl_R', r'\texttt{sl\_R}')]
	for ri, (name, pref, tlbl) in enumerate([('S94 326 t=130', '326', 't130'), ('S94 331 t=185', '331', 't185')]):
		for ci, (key, tag) in enumerate(cols):
			img, sg2, on_c, mm, ptf = snaps[(pref, key)]
			ax = axes[ri, ci]
			im = ax.imshow(np.where(on_c, img / np.sqrt(np.maximum(sg2, 0.25)), np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{name}: {tag}\n{mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} ({tlbl}={ptf:.0f})", fontsize=7.6, pad=3.0)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
			if ri == 1:
				ax.set_xlabel('Pixel X (px)', fontsize=8.0)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.4)
			cb.set_label(r'Residual ($\sigma$)', fontsize=6.8)
	fig.suptitle(r'Curved-arc removal on top of \texttt{33321c6}: anisotropic graph-Laplacian PDE \& blind-spot streamline', y=0.96, fontsize=9.2)
	p_png = os.path.join(bench_out, 'diag_s94_arc_removal.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"\nsaved={p_png}", flush=True)

	# 4. Blind canonical Q5_PRF / Q5_ann on S94 326 & S94 331 (3 spots, static/flare/mover)
	print('\n=== 3. Blind canonical Q5_PRF / Q5_ann (S94 326 & S94 331) ===', flush=True)
	for lbl in ('s94_326', 's94_331'):
		fd, R0_p, st, don_ok, sky_ok, frames = prod_cache[lbl]
		T = fd['flux_raw'].shape[0]
		spots = _pick_spots(sky_ok, n_spots=3, min_sep=14.0)
		q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
		post_m = ~np.isin(np.arange(T), q_union)
		st_ef = np.sort(np.intersect1d(st['top'], np.flatnonzero(post_m)))
		amp_st = np.where(post_m, 200.0, 0.0)
		pk = int(st_ef[len(st_ef) // 2])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)
		# 8-frame mover slice inside st_ef
		mov_ef = st_ef[:min(8, len(st_ef))]
		amp_mv = np.where(np.isin(np.arange(T), mov_ef), 200.0, 0.0)
		R0_map = {'prod': R0_p}
		for mth in methods:
			R0_map[mth], _ = _apply_method(R0_p, st['B_al'], st['sig2'], sky_ok, don_ok, frames, mth)
		lrec = {}
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
		]:
			srec = {k: {'prf': [], 'ann': []} for k in ['prod'] + methods}
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_p, _, Bi, _ = _run_prod(dict(fd, flux_raw=f_inj), n_jobs=n_jobs)
				Bi_al = np.empty_like(Bi)
				for fi_b in frames:
					Bi_al[fi_b] = np.maximum(nd_shift(np.maximum(np.nan_to_num(Bi[fi_b], nan=0.0), 0.0), [float(fd['shift'][fi_b, 0]), float(fd['shift'][fi_b, 1])], mode='nearest', order=1), 0.0)
				qp0, qa0 = _q5_canonical(Ri_p, R0_map['prod'], fd['prf_2d'], sy, sx, vel, ef, amp_t)
				srec['prod']['prf'].append(round(qp0, 4))
				srec['prod']['ann'].append(round(qa0, 4))
				for mth in methods:
					Rim, _ = _apply_method(Ri_p, Bi_al, st['sig2'], sky_ok, don_ok, frames, mth)
					qp, qa = _q5_canonical(Rim, R0_map[mth], fd['prf_2d'], sy, sx, vel, ef, amp_t)
					srec[mth]['prf'].append(round(qp, 4))
					srec[mth]['ann'].append(round(qa, 4))
			lrec[scen] = {k: dict(prf_med=round(float(np.median(v['prf'])), 4), ann_med=round(float(np.median(v['ann'])), 4), prf_vals=v['prf']) for k, v in srec.items()}
			print(f"  [{lbl:7s} {scen:15s}] " + ' | '.join(f"{k}={lrec[scen][k]['prf_med']:.4f}(a{lrec[scen][k]['ann_med']:.3f})" for k in ['prod'] + methods), flush=True)
		out['q5'][lbl] = lrec

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_arc_removal.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

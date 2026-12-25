"""V2 curved-arc removal benchmark fixing the zero-centered Tukey donor bug that
masked out +/-20-sigma arcs AND the 45-deg graph-Laplacian discretization leak:

  1. `sl_med_1` : Blind-spot (r_h=5, r_max=22 px) RK2 streamline *median + centered-Tukey*
                  (zero-centered Tukey removed -> captures +/-20-sigma arcs cleanly).
  2. `sl_med_2` : 2-pass `sl_med` (recomputes structure tensor after pass 1 to catch
                  crossing/secondary curved arcs).
  3. `dpar_pde` : Continuous bilinear-interpolated tangent 2nd-difference operator
                  D_par = c(p + s*t) - 2*c(p) + c(p - s*t) (zero 45-deg leakage!) with
                  Huber/unclipped iter-0 init + residual-centered Tukey-IRLS.
  4. `dpar_t`   : Tighter `dpar_pde` (s=2.0, lam_par=30, lam_perp=0.1, sigma_t=3.5).

Evaluates white-noise NULL, 5 real fields (s94_326, s94_331, s67_south, s20_c12, yzo),
canonical blind Q5_PRF / Q5_ann (dynamic PRF size, handles 11x11!), and 2x4 300-dpi PNG.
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
from scipy.ndimage import map_coordinates, shift as nd_shift
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from ozstar_s94_arc_removal import _pick_spots, _run_prod, _structure_tensor
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from tessreduce.spline_background import _tukey_loss, _tukey_weights, quiet_ref_indices


def _norm_prf(p):
	p = np.asarray(p, dtype=np.float64)
	s = float(np.sum(p))
	return p / s if s > 0.0 else p


def _q5_canonical_any(R_inj, R_base, prf_2d, sy, sx, vel, ef, amp_t, sky_in=5.0, sky_out=9.0):
	"""Canonical Q5_PRF and bare-annulus-normalized Q5_ann supporting any odd PRF shape."""
	ny, nx = R_inj.shape[1:]
	ry, rx = np.ogrid[:ny, :nx]
	p = _norm_prf(prf_2d)
	pny, pnx = p.shape
	ph, pw = pny // 2, pnx // 2
	sz = max(25, pny + 14, pnx + 14)
	if sz % 2 == 0:
		sz += 1
	cy, cx = sz // 2, sz // 2
	img = np.zeros((sz, sz), dtype=np.float64)
	img[cy - ph:cy - ph + pny, cx - pw:cx - pw + pnx] = p
	by, bx = np.ogrid[:sz, :sz]
	br2 = (by - cy) ** 2 + (bx - cx) ** 2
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
		y0, y1 = max(0, iy - ph), min(ny, iy - ph + pny)
		x0, x1 = max(0, ix - pw), min(nx, ix - pw + pnx)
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


def _solve_streamline_median(R_2d, sig_2d, sd_2d, ok_2d, ty, tx, coh,
							 r_h=5.0, r_max=22.0, step=1.25, min_coh=0.30,
							 max_turn_deg=60.0, min_donors=6, tukey_c=4.685):
	"""Blind-spot RK2 streamline predictor using donor median + centered Tukey polish
	(handles +/-20-sigma arcs without zero-centered Tukey masking them out)."""
	ny, nx = R_2d.shape
	ok = ok_2d & np.isfinite(R_2d)
	r_z = np.where(ok, R_2d, np.nan)
	yy0, xx0 = np.mgrid[0:ny, 0:nx].astype(np.float64)
	cos_lim = float(np.cos(np.radians(max_turn_deg)))
	n_steps = int(np.ceil(r_max / step))
	samples = []
	for sgn in (1.0, -1.0):
		y, x = yy0.copy(), xx0.copy()
		py_d, px_d = sgn * ty.copy(), sgn * tx.copy()
		ty0, tx0 = py_d.copy(), px_d.copy()
		alive = coh >= min_coh
		for _ in range(n_steps):
			ym = y + 0.5 * step * py_d
			xm = x + 0.5 * step * px_d
			in_m = alive & (ym >= 0.5) & (ym <= ny - 1.5) & (xm >= 0.5) & (xm <= nx - 1.5)
			if not np.any(in_m):
				break
			tym = map_coordinates(ty, [ym, xm], order=1, mode='nearest')
			txm = map_coordinates(tx, [ym, xm], order=1, mode='nearest')
			flp = (tym * py_d + txm * px_d) < 0.0
			tym = np.where(flp, -tym, tym)
			txm = np.where(flp, -txm, txm)
			tn = np.sqrt(tym * tym + txm * txm)
			tym = np.where(tn > 1e-8, tym / np.maximum(tn, 1e-8), py_d)
			txm = np.where(tn > 1e-8, txm / np.maximum(tn, 1e-8), px_d)
			alive = in_m & ((tym * ty0 + txm * tx0) >= cos_lim)
			y = y + step * tym
			x = x + step * txm
			py_d, px_d = tym, txm
			in_b = alive & (y >= 0.5) & (y <= ny - 1.5) & (x >= 0.5) & (x <= nx - 1.5)
			dist = np.sqrt((y - yy0) ** 2 + (x - xx0) ** 2)
			use = in_b & (dist >= r_h) & (dist <= r_max)
			if np.any(use):
				iy = np.clip(np.rint(y).astype(np.int64), 0, ny - 1)
				ix = np.clip(np.rint(x).astype(np.int64), 0, nx - 1)
				samples.append(np.where(use, r_z[iy, ix], np.nan))
	if not samples:
		return np.zeros((ny, nx), dtype=np.float64)
	S = np.stack(samples, axis=0)  # (K, ny, nx)
	fin = np.isfinite(S)
	cnt = np.sum(fin, axis=0)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		med = np.nanmedian(S, axis=0)
	# One centered-Tukey polish pass (rejects stars/cosmic rays/bleeds, keeps +/-20 sigma arcs!)
	sd_b = np.maximum(sd_2d, 0.25)[None, :, :]
	tw = _tukey_weights(np.where(fin, (S - med[None, :, :]) / sd_b, 0.0), c=tukey_c)
	tw = np.where(fin, tw, 0.0)
	den = np.sum(tw, axis=0)
	num = np.sum(tw * np.where(fin, S, 0.0), axis=0)
	pred = np.where((cnt >= min_donors) & (den > 1e-12), num / np.maximum(den, 1e-12), 0.0)
	return np.where(np.isfinite(pred), pred, 0.0)


def _bilinear_weights(yf, xf, ny, nx):
	"""Return 4 corner indices & weights for bilinear interpolation inside [0, ny-1]x[0, nx-1]."""
	y0 = np.clip(np.floor(yf).astype(np.int64), 0, ny - 2)
	x0 = np.clip(np.floor(xf).astype(np.int64), 0, nx - 2)
	fy = np.clip(yf - y0, 0.0, 1.0)
	fx = np.clip(xf - x0, 0.0, 1.0)
	return (
		(y0 * nx + x0, (1.0 - fy) * (1.0 - fx)),
		(y0 * nx + (x0 + 1), (1.0 - fy) * fx),
		((y0 + 1) * nx + x0, fy * (1.0 - fx)),
		((y0 + 1) * nx + (x0 + 1), fy * fx),
	)


def _solve_dpar_pde(R_2d, sig_2d, sd_2d, ok_2d, ty, tx, coh,
					step_s=2.0, lam_par=100.0, lam_perp=0.2,
					coh_floor=0.25, n_irls=4, tukey_c=4.0):
	"""Continuous-direction anisotropic PDE with ZERO 45-deg graph discretization error:
	  min  sum w_i (y_i - c_i)^2 + lam_par * sum_i coh_i (c(p+s*t)-2c(p)+c(p-s*t))^2
	       + lam_perp * ||grad c||^2
	Iter 0 uses unclipped iv weights (so +/-20-sigma arcs initialize properly!); iters 1..3
	apply residual-centered Tukey IRLS (rejecting compact uncatalogued point sources!).
	"""
	ny, nx = R_2d.shape
	N = ny * nx
	ok = ok_2d & np.isfinite(R_2d) & np.isfinite(sig_2d)
	if int(np.sum(ok)) < 200:
		return np.zeros((ny, nx), dtype=np.float64)
	yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
	yp, xp = yy + step_s * ty, xx + step_s * tx
	ym, xm = yy - step_s * ty, xx - step_s * tx
	inb = (yp >= 0.0) & (yp <= ny - 1.0) & (xp >= 0.0) & (xp <= nx - 1.0) & \
		  (ym >= 0.0) & (ym <= ny - 1.0) & (xm >= 0.0) & (xm <= nx - 1.0)
	c_w = np.clip((coh - coh_floor) / max(1.0 - coh_floor, 1e-6), 0.0, 1.0)
	# Keep strong tangent lock even where coh is moderate; apply light lam_par everywhere
	row_w = np.where(inb, np.sqrt(lam_par * (0.25 + 0.75 * c_w)), 0.0).ravel()
	valid_r = np.flatnonzero(row_w > 1e-6)
	m_r = len(valid_r)
	rr_idx = np.arange(m_r, dtype=np.int64)
	rw = row_w[valid_r]
	# Also enforce 1st-order tangent smoothness D1 = c(p+s*t) - c(p) weighted gently to kill Nyquist parity
	r_list, c_list, v_list = [], [], []
	p_cen = valid_r
	r_list.append(rr_idx)
	c_list.append(p_cen)
	v_list.append(-2.0 * rw)
	for (yf_s, xf_s) in ((yp, xp), (ym, xm)):
		ys_v = yf_s.ravel()[valid_r]
		xs_v = xf_s.ravel()[valid_r]
		for col_i, wt_i in _bilinear_weights(ys_v, xs_v, ny, nx):
			r_list.append(rr_idx)
			c_list.append(col_i)
			v_list.append(rw * wt_i)
	D_par = coo_matrix((np.concatenate(v_list), (np.concatenate(r_list), np.concatenate(c_list))), shape=(m_r, N)).tocsr()
	# Light 1st-order tangent penalty (prevents even-odd decoupling along step_s=2!)
	r1_l, c1_l, v1_l = [rr_idx], [p_cen], [-0.5 * rw]
	ys_p, xs_p = yp.ravel()[valid_r], xp.ravel()[valid_r]
	for col_i, wt_i in _bilinear_weights(ys_p, xs_p, ny, nx):
		r1_l.append(rr_idx)
		c1_l.append(col_i)
		v1_l.append(0.5 * rw * wt_i)
	D_par1 = coo_matrix((np.concatenate(v1_l), (np.concatenate(r1_l), np.concatenate(c1_l))), shape=(m_r, N)).tocsr()

	# Weak isotropic 4-neighbor Laplacian to stabilize unconstrained pixels
	lr, lc, lv = [], [], []
	dl = np.zeros(N, dtype=np.float64)
	for dy, dx in ((0, 1), (1, 0)):
		py = np.arange(0, ny - dy)[:, None]
		px = np.arange(0, nx - dx)[None, :]
		ip = (py * nx + px).ravel()
		iq = ((py + dy) * nx + (px + dx)).ravel()
		wv = np.full(len(ip), lam_perp, dtype=np.float64)
		lr.extend([ip, iq])
		lc.extend([iq, ip])
		lv.extend([-wv, -wv])
		np.add.at(dl, ip, wv)
		np.add.at(dl, iq, wv)
	di = np.arange(N, dtype=np.int64)
	# Increase ridge where coherence is LOW (protects isotropic circular point sources!)
	iso_boost = (1.0 - c_w.ravel()) ** 2 * max(lam_par * 0.5, 10.0)
	L_iso = coo_matrix((np.concatenate(lv + [dl + iso_boost + 1e-3]), (np.concatenate(lr + [di]), np.concatenate(lc + [di]))), shape=(N, N)).tocsr()
	Reg = (D_par.T @ D_par) + (D_par1.T @ D_par1) + L_iso

	y_f = np.where(ok, R_2d, 0.0).ravel()
	sd_f = np.maximum(sd_2d, 0.25).ravel()
	iv_f = np.where(ok, 1.0 / np.maximum(sig_2d * sig_2d, 0.0625), 0.0).ravel()
	iv_med = float(np.median(iv_f[ok.ravel()]))
	if iv_med <= 1e-12:
		return np.zeros((ny, nx), dtype=np.float64)
	Reg_s = Reg * iv_med

	c_est = np.zeros(N, dtype=np.float64)
	for it in range(int(n_irls)):
		if it == 0:
			# Clip only absurd >100-sigma stars/bleeds on iter 0 so +/-20-sigma arcs initialize fully!
			tw = _tukey_weights(y_f / sd_f, c=60.0)
		else:
			tw = _tukey_weights((y_f - c_est) / sd_f, c=tukey_c)
		wd = iv_f * tw
		A = Reg_s + coo_matrix((wd, (di, di)), shape=(N, N)).tocsr()
		c_est = spsolve(A, wd * y_f)
	return np.where(np.isfinite(c_est), c_est, 0.0).reshape(ny, nx)


def _irls_gamma_gate(y, p, sig, sd, ev, tukey_c=4.685, min_rel_gain=0.008):
	ye, pe, se, sde = y[ev], p[ev], sig[ev], sd[ev]
	if len(ye) < 100:
		return 0.0
	l0 = float(np.mean(_tukey_loss(ye / sde, c=tukey_c)))
	g = 0.8
	num, den = 0.0, 0.0
	iv = 1.0 / np.maximum(se * se, 0.0625)
	for _ in range(3):
		tw = iv * _tukey_weights((ye - g * pe) / sde, c=tukey_c)
		den = float(np.sum(tw * pe * pe))
		num = float(np.sum(tw * pe * ye))
		if den <= 1e-10:
			return 0.0
		g = float(np.clip(num / den, 0.0, 1.0))
	if g > 0.0 and den > 1e-10 and (num / np.sqrt(den)) >= 4.0:
		l1 = float(np.mean(_tukey_loss((ye - g * pe) / sde, c=tukey_c)))
		if (l0 - l1) / max(l0, 1e-12) >= float(min_rel_gain):
			return g
	return 0.0


def _apply_v2(R_in, sig2_in, sky_ok, don_ok, frames, method):
	R_out = R_in.copy()
	n_act = 0
	gammas = []
	for fi in frames:
		y = R_in[fi].copy()
		ok = don_ok & np.isfinite(y)
		ev = sky_ok & np.isfinite(y)
		if int(np.sum(ev)) < 150:
			continue
		sig = np.sqrt(np.maximum(sig2_in[fi], 0.25))
		vals = y[ev]
		mad = max(1.4826 * float(np.median(np.abs(vals - np.median(vals)))), 0.25)
		sd = np.maximum(sig, mad)

		if method == 'sl_med_1':
			ty, tx, coh = _structure_tensor(y / sig, ok, sigma_g=1.5, sigma_t=4.5, clip_val=25.0)
			p = _solve_streamline_median(y, sig, sd, ok, ty, tx, coh, r_h=5.0, r_max=22.0, min_coh=0.30, max_turn_deg=60.0)
			g = _irls_gamma_gate(y, p, sig, sd, ev)
			if g > 0.0:
				R_out[fi] = np.where(np.isfinite(y), y - g * p, np.nan)
				n_act += 1
				gammas.append(g)
		elif method == 'sl_med_2':
			cur = y.copy()
			app = False
			for _ in range(2):
				vals_c = cur[ev]
				mad_c = max(1.4826 * float(np.median(np.abs(vals_c - np.median(vals_c)))), 0.25)
				sd_c = np.maximum(sig, mad_c)
				ty, tx, coh = _structure_tensor(cur / sig, ok, sigma_g=1.5, sigma_t=4.5, clip_val=25.0)
				p = _solve_streamline_median(cur, sig, sd_c, ok, ty, tx, coh, r_h=5.0, r_max=22.0, min_coh=0.30, max_turn_deg=60.0)
				g = _irls_gamma_gate(cur, p, sig, sd_c, ev)
				if g <= 0.0:
					break
				cur = np.where(np.isfinite(cur), cur - g * p, np.nan)
				gammas.append(g)
				app = True
			if app:
				R_out[fi] = cur
				n_act += 1
		elif method == 'dpar_pde':
			ty, tx, coh = _structure_tensor(y / sig, ok, sigma_g=1.5, sigma_t=4.5, clip_val=25.0)
			p = _solve_dpar_pde(y, sig, sd, ok, ty, tx, coh, step_s=2.0, lam_par=100.0, lam_perp=0.2, coh_floor=0.25, n_irls=4, tukey_c=4.0)
			g = _irls_gamma_gate(y, p, sig, sd, ev)
			if g > 0.0:
				R_out[fi] = np.where(np.isfinite(y), y - g * p, np.nan)
				n_act += 1
				gammas.append(g)
		elif method == 'dpar_t':
			ty, tx, coh = _structure_tensor(y / sig, ok, sigma_g=1.2, sigma_t=3.5, clip_val=25.0)
			p = _solve_dpar_pde(y, sig, sd, ok, ty, tx, coh, step_s=2.0, lam_par=30.0, lam_perp=0.1, coh_floor=0.20, n_irls=4, tukey_c=4.0)
			g = _irls_gamma_gate(y, p, sig, sd, ev)
			if g > 0.0:
				R_out[fi] = np.where(np.isfinite(y), y - g * p, np.nan)
				n_act += 1
				gammas.append(g)
		else:
			raise ValueError(method)
	return R_out, dict(n_act=int(n_act), med_g=round(float(np.median(gammas)), 3) if gammas else 0.0)


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_s94_arc_removal_v2'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	methods = ['sl_med_1', 'sl_med_2', 'dpar_pde', 'dpar_t']
	out = dict(null_checks={}, fields={}, q5={})

	print('=== 1. White-noise NULL checks ===', flush=True)
	rng = np.random.default_rng(7777)
	Rn = rng.normal(0.0, 1.0, size=(8, 90, 90))
	s2n = np.ones_like(Rn)
	mk = np.ones((90, 90), dtype=bool)
	for mth in methods:
		Ro, do = _apply_v2(Rn, s2n, mk, mk, np.arange(8), mth)
		mx = float(np.max(np.abs(Ro - Rn)))
		out['null_checks'][mth] = dict(max_abs=round(mx, 6), n_act=do['n_act'])
		print(f"  NULL {mth:10s}: max_abs={mx:.6f} act={do['n_act']}", flush=True)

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
			pt0 = _fft_peak_ratio(R_p[130] / np.sqrt(st['sig2'][130]), sky_ok)[0]
			ex0 = f" t130={pt0:.1f}"
			snaps[('326', 'prod')] = (R_p[130], st['sig2'][130], st['on_ccd'], m0, pt0)
		elif lbl == 's94_331':
			pt0 = _fft_peak_ratio(R_p[185] / np.sqrt(st['sig2'][185]), sky_ok)[0]
			ex0 = f" t185={pt0:.1f}"
			snaps[('331', 'prod')] = (R_p[185], st['sig2'][185], st['on_ccd'], m0, pt0)
		print(f"\n[{lbl:9s}] prod_33321c6={m0['m_d']:.2f}/{m0['z5d']:.1f}/{m0['psd']:.0f}{ex0}", flush=True)
		for mth in methods:
			ts = time.perf_counter()
			Rm, dm = _apply_v2(R_p, st['sig2'], sky_ok, don_ok, frames, mth)
			mm = _metrics(Rm, st, sky_ok)
			mm.update(n_act=dm['n_act'], med_g=dm['med_g'], runtime_s=round(time.perf_counter() - ts, 1))
			ex = ''
			if lbl == 's94_326':
				pt = _fft_peak_ratio(Rm[130] / np.sqrt(st['sig2'][130]), sky_ok)[0]
				mm['psd_t130'] = round(pt, 1)
				ex = f" t130={pt:.1f}"
				if mth in ('sl_med_2', 'dpar_pde', 'dpar_t'):
					snaps[('326', mth)] = (Rm[130], st['sig2'][130], st['on_ccd'], mm, pt)
			elif lbl == 's94_331':
				pt = _fft_peak_ratio(Rm[185] / np.sqrt(st['sig2'][185]), sky_ok)[0]
				mm['psd_t185'] = round(pt, 1)
				ex = f" t185={pt:.1f}"
				if mth in ('sl_med_2', 'dpar_pde', 'dpar_t'):
					snaps[('331', mth)] = (Rm[185], st['sig2'][185], st['on_ccd'], mm, pt)
			frec[mth] = mm
			print(f"  {mth:10s}: {mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (act={mm['n_act']}/{len(frames)}, g={mm['med_g']}){ex} {mm['runtime_s']}s", flush=True)
		out['fields'][lbl] = frec
		if lbl in ('s94_326', 's94_331'):
			prod_cache[lbl] = (fd, R_p, st, don_ok, sky_ok, frames)

	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.8})
	fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), gridspec_kw={'wspace': 0.30, 'hspace': 0.36, 'top': 0.89, 'bottom': 0.07, 'left': 0.045, 'right': 0.955})
	cols = [('prod', r'\texttt{33321c6}'), ('sl_med_2', r'\texttt{sl\_med\_2}'), ('dpar_pde', r'\texttt{dpar\_pde}'), ('dpar_t', r'\texttt{dpar\_t}')]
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
	fig.suptitle(r'S94 curved-arc removal V2: median streamline \& continuous bilinear $D_\parallel$ PDE', y=0.96, fontsize=9.2)
	p_png = os.path.join(bench_out, 'diag_s94_arc_removal_v2.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"\nsaved={p_png}", flush=True)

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
		mov_ef = st_ef[:min(8, len(st_ef))]
		amp_mv = np.where(np.isin(np.arange(T), mov_ef), 200.0, 0.0)
		R0_map = {'prod': R0_p}
		for mth in methods:
			R0_map[mth], _ = _apply_v2(R0_p, st['sig2'], sky_ok, don_ok, frames, mth)
		lrec = {}
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
		]:
			srec = {k: {'prf': [], 'ann': []} for k in ['prod'] + methods}
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_p, _, _, _ = _run_prod(dict(fd, flux_raw=f_inj), n_jobs=n_jobs)
				qp0, qa0 = _q5_canonical_any(Ri_p, R0_map['prod'], fd['prf_2d'], sy, sx, vel, ef, amp_t)
				srec['prod']['prf'].append(round(qp0, 4))
				srec['prod']['ann'].append(round(qa0, 4))
				for mth in methods:
					Rim, _ = _apply_v2(Ri_p, st['sig2'], sky_ok, don_ok, frames, mth)
					qp, qa = _q5_canonical_any(Rim, R0_map[mth], fd['prf_2d'], sy, sx, vel, ef, amp_t)
					srec[mth]['prf'].append(round(qp, 4))
					srec[mth]['ann'].append(round(qa, 4))
			lrec[scen] = {k: dict(prf_med=round(float(np.median(v['prf'])), 4), ann_med=round(float(np.median(v['ann'])), 4), prf_vals=v['prf']) for k, v in srec.items()}
			print(f"  [{lbl:7s} {scen:15s}] " + ' | '.join(f"{k}={lrec[scen][k]['prf_med']:.4f}(a{lrec[scen][k]['ann_med']:.3f})" for k in ['prod'] + methods), flush=True)
		out['q5'][lbl] = lrec

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_arc_removal_v2.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

"""Fast V3 streamline curved-arc removal sweep on top of production 33321c6.
Drops dead `dpar_pde` (white-noise active + Q5 leak) and pushes `sl_med`
(`S94 326 t130 PSD: 633 -> 282`, `NULL=0`, `Q5_delta=+0.0002` in 2.7 s!):

  1. `sl_base`     : V2 baseline (sigma_g=1.5, sigma_t=4.5, r_h=5, r_max=22, 1 pass, median+Tukey)
  2. `sl_t2p5`     : Tighter structure tensor (sigma_g=1.0, sigma_t=2.5, r_h=5, r_max=18, 2 passes)
  3. `sl_t2p5_3p`  : Same tighter tensor, 3 passes + smaller min_rel_gain=0.004
  4. `sl_lin_3p`   : `sl_t2p5_3p` + ridge-damped 1D linear fit c0+c1*s along streamline arc
  5. `sl_nb_t_3p`  : Same `sl_t2p5_3p`, tangent field `t_hat` guided by leave-t-out neighbor
                     frames (t-1, t+1) where available (noise-reduced + flare-immune!)
  6. `sl_bl_3p`    : `sl_t2p5_3p` with continuous bilinear arc sampling (strict r_h>=5 all 4 corners)

Tests:
  - White-noise NULL check (must be exact 0.0)
  - Unmasked full-sky m_d / z5d / PSD on S94 326 (top-30 + t=130), S94 331 (top-30 + t=185),
    S67 South, S20 C12, YZO
  - Canonical blind Q5_PRF & Q5_ann on S94 326 & S94 331 (static_post_200, flare_3f_120, mover_0p08,
    3 spots each, plus delta vs prod_33321c6)
  - 2x4 300-dpi cividis visual comparison PNG: diag_s94_streamline_v3.png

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
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from ozstar_s94_arc_removal import _pick_spots, _run_prod, _structure_tensor
from ozstar_s94_arc_removal_v2 import _irls_gamma_gate, _q5_canonical_any
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from tessreduce.spline_background import _tukey_weights, quiet_ref_indices


def _sample_streamline(R_2d, ok_2d, ty, tx, coh,
					   r_h=5.0, r_max=18.0, step=1.0, min_coh=0.25,
					   max_turn_deg=70.0, bilinear=False):
	"""Return (S, dist_signed) arrays of shape (K, ny, nx) along RK2 streamline strictly r >= r_h."""
	ny, nx = R_2d.shape
	ok = ok_2d & np.isfinite(R_2d)
	r_z = np.where(ok, R_2d, np.nan)
	r_fill = np.where(ok, R_2d, 0.0)
	ok_f = ok.astype(np.float64)
	yy0, xx0 = np.mgrid[0:ny, 0:nx].astype(np.float64)
	cos_lim = float(np.cos(np.radians(max_turn_deg)))
	n_steps = int(np.ceil(r_max / step))
	s_vals, s_pos = [], []
	for sgn in (1.0, -1.0):
		y, x = yy0.copy(), xx0.copy()
		py_d, px_d = sgn * ty.copy(), sgn * tx.copy()
		ty0, tx0 = py_d.copy(), px_d.copy()
		alive = coh >= min_coh
		arc_len = 0.0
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
			arc_len += step
			in_b = alive & (y >= 0.5) & (y <= ny - 1.5) & (x >= 0.5) & (x <= nx - 1.5)
			dist = np.sqrt((y - yy0) ** 2 + (x - xx0) ** 2)
			use = in_b & (dist >= r_h) & (dist <= r_max)
			if np.any(use):
				if bilinear:
					# Strict blind spot: require all 4 corner pixels >= r_h - 0.01 away and valid
					y0 = np.clip(np.floor(y).astype(np.int64), 0, ny - 2)
					x0 = np.clip(np.floor(x).astype(np.int64), 0, nx - 2)
					fy = np.clip(y - y0, 0.0, 1.0)
					fx = np.clip(x - x0, 0.0, 1.0)
					dmin = np.minimum(
						np.minimum((y0 - yy0) ** 2 + (x0 - xx0) ** 2, (y0 - yy0) ** 2 + (x0 + 1 - xx0) ** 2),
						np.minimum((y0 + 1 - yy0) ** 2 + (x0 - xx0) ** 2, (y0 + 1 - yy0) ** 2 + (x0 + 1 - xx0) ** 2),
					)
					w00, w01 = (1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx
					w10, w11 = fy * (1.0 - fx), fy * fx
					w_sum = w00 * ok_f[y0, x0] + w01 * ok_f[y0, x0 + 1] + w10 * ok_f[y0 + 1, x0] + w11 * ok_f[y0 + 1, x0 + 1]
					r_sum = w00 * r_fill[y0, x0] + w01 * r_fill[y0, x0 + 1] + w10 * r_fill[y0 + 1, x0] + w11 * r_fill[y0 + 1, x0 + 1]
					ok_b = use & (dmin >= (r_h - 0.01) ** 2) & (w_sum >= 0.7)
					val = np.where(ok_b, r_sum / np.maximum(w_sum, 1e-8), np.nan)
				else:
					iy = np.clip(np.rint(y).astype(np.int64), 0, ny - 1)
					ix = np.clip(np.rint(x).astype(np.int64), 0, nx - 1)
					val = np.where(use, r_z[iy, ix], np.nan)
				s_vals.append(val)
				s_pos.append(sgn * arc_len)
	if not s_vals:
		return None, None
	return np.stack(s_vals, axis=0), np.array(s_pos, dtype=np.float64)


def _predict_sl(R_2d, sd_2d, ok_2d, ty, tx, coh,
				r_h=5.0, r_max=18.0, step=1.0, min_coh=0.25,
				max_turn_deg=70.0, min_donors=6, tukey_c=4.685,
				bilinear=False, linear_slope=False, slope_ridge=2.0, s_scale=12.0):
	ny, nx = R_2d.shape
	S, s_pos = _sample_streamline(R_2d, ok_2d, ty, tx, coh, r_h=r_h, r_max=r_max, step=step, min_coh=min_coh, max_turn_deg=max_turn_deg, bilinear=bilinear)
	if S is None:
		return np.zeros((ny, nx), dtype=np.float64)
	fin = np.isfinite(S)
	cnt = np.sum(fin, axis=0)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		med = np.nanmedian(S, axis=0)
	sd_b = np.maximum(sd_2d, 0.25)[None, :, :]
	tw = np.where(fin, _tukey_weights(np.where(fin, (S - med[None, :, :]) / sd_b, 0.0), c=tukey_c), 0.0)
	# Weight closer donors along the curve smoothly (Gaussian exp(-0.5*(s/s_scale)^2))
	ws = np.exp(-0.5 * (s_pos / float(s_scale)) ** 2)[:, None, None]
	w = tw * ws
	sz = np.where(fin, S, 0.0)
	if not linear_slope:
		den = np.sum(w, axis=0)
		num = np.sum(w * sz, axis=0)
		pred = np.where((cnt >= min_donors) & (den > 1e-12), num / np.maximum(den, 1e-12), 0.0)
		return np.where(np.isfinite(pred), pred, 0.0)
	# Ridge-damped 1D linear fit c0 + c1 * (s / r_max) along streamline arc (intercept c0 at s=0)
	sn = (s_pos / float(r_max))[:, None, None]
	a00 = np.sum(w, axis=0)
	a01 = np.sum(w * sn, axis=0)
	a11 = np.sum(w * sn * sn, axis=0) + float(slope_ridge)
	b0 = np.sum(w * sz, axis=0)
	b1 = np.sum(w * sn * sz, axis=0)
	det = a00 * a11 - a01 * a01
	c0 = np.where((cnt >= min_donors) & (det > 1e-10) & (a00 > 1e-10), (a11 * b0 - a01 * b1) / np.maximum(det, 1e-12), 0.0)
	# Guard against wild linear extrapolation when one side is empty
	med_ok = np.where(np.isfinite(med), med, 0.0)
	mad_s = np.maximum(1.4826 * np.nanmedian(np.abs(np.where(fin, S - med_ok[None, :, :], np.nan)), axis=0), sd_2d)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		c0 = np.where(np.isfinite(c0) & (np.abs(c0 - med_ok) <= 2.5 * np.nan_to_num(mad_s, nan=1e6)), c0, med_ok)
	return np.where((cnt >= min_donors) & np.isfinite(c0), c0, 0.0)


def _guide_tangent(R_arr, sig_arr, ok_2d, idx, mjd_arr, sigma_g, sigma_t, use_neighbors=False, dt_max=0.05):
	"""Compute (ty, tx, coh) either from frame `idx` or from leave-t-out neighbor frames."""
	if use_neighbors and len(R_arr) >= 2:
		nb = []
		for j in (idx - 1, idx + 1):
			if 0 <= j < len(R_arr):
				if mjd_arr is None or (np.isfinite(mjd_arr[j]) and np.isfinite(mjd_arr[idx]) and abs(mjd_arr[j] - mjd_arr[idx]) <= dt_max):
					nb.append(j)
		if nb:
			with warnings.catch_warnings():
				warnings.simplefilter('ignore', RuntimeWarning)
				z_nb = np.nanmedian(np.stack([R_arr[j] / np.maximum(sig_arr[j], 0.25) for j in nb], axis=0), axis=0)
			# Blend/use strictly neighbors where finite
			return _structure_tensor(z_nb, ok_2d & np.isfinite(z_nb), sigma_g=sigma_g, sigma_t=sigma_t, clip_val=25.0)
	z_i = R_arr[idx] / np.maximum(sig_arr[idx], 0.25)
	return _structure_tensor(z_i, ok_2d & np.isfinite(z_i), sigma_g=sigma_g, sigma_t=sigma_t, clip_val=25.0)


def _apply_v3(R_in, sig2_in, mjd_in, sky_ok, don_ok, frames, cfg):
	"""Apply iterative streamline arc-removal cfg across `frames` (exact 0.0 on white noise)."""
	R_out = R_in.copy()
	sig_all = np.sqrt(np.maximum(np.nan_to_num(sig2_in, nan=1.0), 0.25))
	n_act = 0
	gammas = []
	f_list = list(frames)
	# Work on a mutable copy of the cube so neighbor guidance updates cleanly after each pass
	work = R_in.copy()
	n_passes = int(cfg.get('n_passes', 1))
	use_nb = bool(cfg.get('use_neighbors', False))
	min_rg = float(cfg.get('min_rel_gain', 0.008))
	touched = set()
	for _ in range(n_passes):
		nxt = work.copy()
		any_pass = False
		for fi in f_list:
			y = work[fi]
			ok = don_ok & np.isfinite(y)
			ev = sky_ok & np.isfinite(y)
			if int(np.sum(ev)) < 150:
				continue
			sig = sig_all[fi]
			vals = y[ev]
			mad = max(1.4826 * float(np.median(np.abs(vals - np.median(vals)))), 0.25)
			sd = np.maximum(sig, mad)
			ty, tx, coh = _guide_tangent(
				work, sig_all, ok, fi, mjd_in,
				sigma_g=cfg['sigma_g'], sigma_t=cfg['sigma_t'],
				use_neighbors=use_nb,
			)
			p = _predict_sl(
				y, sd, ok, ty, tx, coh,
				r_h=cfg.get('r_h', 5.0), r_max=cfg['r_max'], step=cfg.get('step', 1.0),
				min_coh=cfg['min_coh'], max_turn_deg=cfg['max_turn_deg'],
				bilinear=cfg.get('bilinear', False),
				linear_slope=cfg.get('linear_slope', False),
				slope_ridge=cfg.get('slope_ridge', 2.0),
				s_scale=cfg.get('s_scale', 14.0),
			)
			g = _irls_gamma_gate(y, p, sig, sd, ev, min_rel_gain=min_rg)
			if g > 0.0:
				nxt[fi] = np.where(np.isfinite(y), y - g * p, np.nan)
				touched.add(int(fi))
				gammas.append(g)
				any_pass = True
		work = nxt
		if not any_pass:
			break
	for fi in touched:
		R_out[fi] = work[fi]
	return R_out, dict(n_act=len(touched), med_g=round(float(np.median(gammas)), 3) if gammas else 0.0)


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_s94_streamline_v3'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)

	cfgs = [
		('sl_base', dict(sigma_g=1.5, sigma_t=4.5, r_h=5.0, r_max=22.0, step=1.25, min_coh=0.30, max_turn_deg=60.0, n_passes=1, min_rel_gain=0.008)),
		('sl_t2p5', dict(sigma_g=1.0, sigma_t=2.5, r_h=5.0, r_max=18.0, step=1.0, min_coh=0.25, max_turn_deg=70.0, n_passes=2, min_rel_gain=0.008)),
		('sl_t2p5_3p', dict(sigma_g=1.0, sigma_t=2.5, r_h=5.0, r_max=18.0, step=1.0, min_coh=0.25, max_turn_deg=70.0, n_passes=3, min_rel_gain=0.004)),
		('sl_lin_3p', dict(sigma_g=1.0, sigma_t=2.5, r_h=5.0, r_max=18.0, step=1.0, min_coh=0.25, max_turn_deg=70.0, n_passes=3, min_rel_gain=0.004, linear_slope=True, slope_ridge=1.5, s_scale=12.0)),
		('sl_nb_t_3p', dict(sigma_g=1.0, sigma_t=2.5, r_h=5.0, r_max=18.0, step=1.0, min_coh=0.25, max_turn_deg=70.0, n_passes=3, min_rel_gain=0.004, use_neighbors=True)),
		('sl_bl_3p', dict(sigma_g=1.0, sigma_t=2.5, r_h=5.0, r_max=18.0, step=1.0, min_coh=0.25, max_turn_deg=70.0, n_passes=3, min_rel_gain=0.004, bilinear=True)),
	]
	out = dict(null_checks={}, fields={}, q5={})

	print('=== 1. White-noise NULL checks ===', flush=True)
	rng = np.random.default_rng(7777)
	Rn = rng.normal(0.0, 1.0, size=(8, 90, 90))
	s2n = np.ones_like(Rn)
	mjn = np.linspace(0.0, 0.02, 8)
	mk = np.ones((90, 90), dtype=bool)
	for tag, kw in cfgs:
		Ro, do = _apply_v3(Rn, s2n, mjn, mk, mk, np.arange(8), kw)
		mx = float(np.max(np.abs(Ro - Rn)))
		out['null_checks'][tag] = dict(max_abs=round(mx, 6), n_act=do['n_act'])
		print(f"  NULL {tag:11s}: max_abs={mx:.6f} act={do['n_act']}", flush=True)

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
		for tag, kw in cfgs:
			ts = time.perf_counter()
			Rm, dm = _apply_v3(R_p, st['sig2'], fd['mjd'], sky_ok, don_ok, frames, kw)
			mm = _metrics(Rm, st, sky_ok)
			mm.update(n_act=dm['n_act'], med_g=dm['med_g'], runtime_s=round(time.perf_counter() - ts, 1))
			ex = ''
			if lbl == 's94_326':
				pt = _fft_peak_ratio(Rm[130] / np.sqrt(st['sig2'][130]), sky_ok)[0]
				mm['psd_t130'] = round(pt, 1)
				ex = f" t130={pt:.1f}"
				if tag in ('sl_t2p5_3p', 'sl_lin_3p', 'sl_nb_t_3p'):
					snaps[('326', tag)] = (Rm[130], st['sig2'][130], st['on_ccd'], mm, pt)
			elif lbl == 's94_331':
				pt = _fft_peak_ratio(Rm[185] / np.sqrt(st['sig2'][185]), sky_ok)[0]
				mm['psd_t185'] = round(pt, 1)
				ex = f" t185={pt:.1f}"
				if tag in ('sl_t2p5_3p', 'sl_lin_3p', 'sl_nb_t_3p'):
					snaps[('331', tag)] = (Rm[185], st['sig2'][185], st['on_ccd'], mm, pt)
			frec[tag] = mm
			print(f"  {tag:11s}: {mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (act={mm['n_act']}/{len(frames)}, g={mm['med_g']}){ex} {mm['runtime_s']}s", flush=True)
		out['fields'][lbl] = frec
		if lbl in ('s94_326', 's94_331'):
			prod_cache[lbl] = (fd, R_p, st, don_ok, sky_ok, frames)

	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.8})
	fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), gridspec_kw={'wspace': 0.30, 'hspace': 0.36, 'top': 0.89, 'bottom': 0.07, 'left': 0.045, 'right': 0.955})
	cols = [('prod', r'\texttt{33321c6}'), ('sl_t2p5_3p', r'\texttt{sl\_t2p5\_3p}'), ('sl_lin_3p', r'\texttt{sl\_lin\_3p}'), ('sl_nb_t_3p', r'\texttt{sl\_nb\_t\_3p}')]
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
	fig.suptitle(r'S94 curved-arc removal V3: iterative blind-spot RK2 streamline sweep', y=0.96, fontsize=9.2)
	p_png = os.path.join(bench_out, 'diag_s94_streamline_v3.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"\nsaved={p_png}", flush=True)

	print('\n=== 3. Blind canonical Q5_PRF / Q5_ann (S94 326 & S94 331) ===', flush=True)
	q_cfgs = [(t, k) for t, k in cfgs if t in ('sl_base', 'sl_t2p5_3p', 'sl_lin_3p', 'sl_nb_t_3p', 'sl_bl_3p')]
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
		for tag, kw in q_cfgs:
			R0_map[tag], _ = _apply_v3(R0_p, st['sig2'], fd['mjd'], sky_ok, don_ok, frames, kw)
		lrec = {}
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
		]:
			srec = {k: {'prf': [], 'ann': []} for k in ['prod'] + [t for t, _ in q_cfgs]}
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_p, _, _, _ = _run_prod(dict(fd, flux_raw=f_inj), n_jobs=n_jobs)
				qp0, qa0 = _q5_canonical_any(Ri_p, R0_map['prod'], fd['prf_2d'], sy, sx, vel, ef, amp_t)
				srec['prod']['prf'].append(round(qp0, 4))
				srec['prod']['ann'].append(round(qa0, 4))
				for tag, kw in q_cfgs:
					Rim, _ = _apply_v3(Ri_p, st['sig2'], fd['mjd'], sky_ok, don_ok, frames, kw)
					qp, qa = _q5_canonical_any(Rim, R0_map[tag], fd['prf_2d'], sy, sx, vel, ef, amp_t)
					srec[tag]['prf'].append(round(qp, 4))
					srec[tag]['ann'].append(round(qa, 4))
			lrec[scen] = {k: dict(prf_med=round(float(np.median(v['prf'])), 4), ann_med=round(float(np.median(v['ann'])), 4), prf_vals=v['prf']) for k, v in srec.items()}
			p_med = lrec[scen]['prod']['prf_med']
			line = ' | '.join(f"{k}={lrec[scen][k]['prf_med']:.4f}({lrec[scen][k]['prf_med'] - p_med:+.4f},a{lrec[scen][k]['ann_med']:.3f})" for k in ['prod'] + [t for t, _ in q_cfgs])
			print(f"  [{lbl:7s} {scen:15s}] {line}", flush=True)
		out['q5'][lbl] = lrec

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_streamline_v3.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

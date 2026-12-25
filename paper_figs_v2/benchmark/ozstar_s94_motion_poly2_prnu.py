"""Self-contained ozstar diagnostic for S94 326 / S94 331 residual structure:
  1. Consecutive-frame motion filmstrip + blind velocity-shifted temporal prediction
     + vertical comb forensics at (x=14..28, y=74..89) on S94 331.
  2. Blind-spot poly1/poly2 gate & geometry diagnostic (explains why act=0 fired).
  3. Modern 200-s Cam3/Ccd2 PRNU donor check directly off read-only /fred/oz335/TESSdata
     Sector109, Sector110, Sector111 (zero MAST downloads).

Read-only on /fred/oz335/TESSdata and tessreduce/.
Env vars:
  BENCH_IN   : dir holding suite_cache_t1/*.npz and s94_331_s045_s051_skyw_hp.npz
  BENCH_OUT  : output dir for JSON and 300-dpi PNGs
  TESSDATA   : default /fred/oz335/TESSdata
  N_JOBS     : default 8
"""
import glob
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
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, shift as nd_shift
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
if REPO not in sys.path:
	sys.path.insert(0, REPO)

from tessreduce.spline_background import (
	_tukey_loss,
	_tukey_weights,
	build_spline_static_weights,
	fit_spline_strap_background,
	physical_strap_columns,
)


def _load_npz_field(cache_dir, lbl):
	path = os.path.join(cache_dir, f'{lbl}.npz')
	with np.load(path, allow_pickle=False) as z:
		wcs = WCS(fits.Header.fromstring(str(z['wcs_header'].item())))
		gaia_df = pd.DataFrame({
			'ra': z['gaia_ra'],
			'dec': z['gaia_dec'],
			'x': z['gaia_x'],
			'y': z['gaia_y'],
			'mag': z['gaia_mag'],
		})
		texp_val = float(z['texp_s'])
		return dict(
			label=lbl,
			flux_raw=np.array(z['flux_raw'], dtype=np.float64),
			eflux=np.array(z['eflux'], dtype=np.float64) if z['eflux'].ndim == 3 else None,
			shift=np.array(z['shift'], dtype=np.float64),
			mjd=np.array(z['mjd'], dtype=np.float64),
			raw_nan_mask=np.array(z['raw_nan_mask'], dtype=bool),
			ref_rel=int(z['ref_rel']),
			column=int(z['column']),
			texp_s=texp_val if np.isfinite(texp_val) else None,
			prf_2d=np.array(z['prf_2d'], dtype=np.float64),
			wcs=wcs,
			gaia_df=gaia_df,
		)


def _eval_state(fd, R, B, ref_clean, diag=None, n_top=30):
	"""Compute unmasked on-CCD sky mask (including straps) and photon variance cube."""
	T, ny, nx = fd['flux_raw'].shape
	d = diag or {}
	texp = float(d.get('t_exp_eff_seconds', fd['texp_s'] if fd['texp_s'] is not None else 200.0))
	sigq = float(d.get('sigma_quiet_counts', 1.0))
	im_2d = np.asarray(d.get('imaging_mask_2d', np.ones((ny, nx), dtype=bool)), dtype=bool)
	on_ccd = np.isfinite(np.nanmedian(fd['flux_raw'], axis=0)) & im_2d
	border = np.zeros((ny, nx), dtype=bool)
	border[:2, :] = True
	border[-2:, :] = True
	border[:, :2] = True
	border[:, -2:] = True
	on_ccd_al = on_ccd & (~border) & np.isfinite(ref_clean)
	s1_c = physical_strap_columns(nx, fd['column'], expand=1)
	w_st, _, _, sat_m, _ = build_spline_static_weights(
		np.where(on_ccd_al, ref_clean, np.nan), fd['eflux'], fd['gaia_df'], fd['wcs'], s1_c,
	)
	sky_al = on_ccd_al & (~sat_m) & (w_st > 0.55)
	if int(np.sum(sky_al)) < 200:
		sky_al = on_ccd_al & (~sat_m) & (w_st > 0.30)
	sh = np.asarray(fd['shift'], dtype=np.float64)
	B_al = np.empty((T, ny, nx), dtype=np.float64)
	for i in range(T):
		bt = np.maximum(np.nan_to_num(B[i], nan=0.0), 0.0)
		B_al[i] = np.maximum(nd_shift(bt, [float(sh[i, 0]), float(sh[i, 1])], mode='nearest', order=1), 0.0)
	sig2 = np.maximum(B_al / max(texp, 1.0) + sigq ** 2, 0.25)
	sky_1d = np.nanmedian(B, axis=(1, 2))
	top = np.sort(np.argsort(np.nan_to_num(sky_1d, nan=-1e9))[::-1][:min(n_top, T)])
	return dict(on_ccd=on_ccd_al, sat=sat_m, w_st=w_st, sky_al=sky_al, B_al=B_al, sig2=sig2, sky_1d=sky_1d, top=top)


def _fft_peak_ratio(z2d, mask):
	"""Max 2D FFT power ratio relative to azimuthal median (excludes DC & Nyquist)."""
	zz = np.where(mask & np.isfinite(z2d), z2d, 0.0)
	ny, nx = zz.shape
	p = np.abs(np.fft.fftshift(np.fft.fft2(zz))) ** 2
	yy, xx = np.mgrid[0:ny, 0:nx]
	rr = np.sqrt((yy - ny // 2) ** 2 + (xx - nx // 2) ** 2)
	ok = (rr >= 3.0) & (rr <= min(ny, nx) * 0.48)
	med = float(np.median(p[ok])) if np.any(ok) else 1.0
	if med <= 1e-12:
		return 0.0, 0.0
	return float(np.max(p[ok]) / med), float(np.percentile(p[ok], 99.5) / med)


def _metrics(R, st, mask):
	top = st['top']
	sig = np.sqrt(np.maximum(st['sig2'][top], 0.25))
	z = R[top] / sig
	vals = z[:, mask]
	vals = vals[np.isfinite(vals)]
	m_d = float(1.4826 * np.median(np.abs(vals - np.median(vals)))) if len(vals) else float('nan')
	z5 = float(np.mean(np.abs(vals) > 5.0) * 100.0) if len(vals) else float('nan')
	psds = [_fft_peak_ratio(z[k], mask)[0] for k in range(len(top))]
	return dict(m_d=round(m_d, 3), z5d=round(z5, 2), psd=round(float(np.median(psds)), 1))


def _hp_2d(img, mask, sigma=2.5):
	"""Masked Gaussian high-pass filter."""
	m = mask & np.isfinite(img)
	num = gaussian_filter(np.where(m, img, 0.0), sigma=sigma, mode='nearest')
	den = gaussian_filter(m.astype(np.float64), sigma=sigma, mode='nearest')
	lo = np.where(den > 0.1, num / np.maximum(den, 1e-8), np.nan)
	return np.where(m & np.isfinite(lo), img - lo, np.nan)


def _robust_gain(x, y, clip_v=0.005):
	"""Clipped OLS slope y = g*x and Pearson correlation on finite pixels."""
	m = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < clip_v) & (np.abs(y) < clip_v)
	n = int(np.sum(m))
	if n < 200:
		return 0.0, 0.0, n
	xm, ym = x[m] - np.median(x[m]), y[m] - np.median(y[m])
	vx = float(np.sum(xm * xm))
	vy = float(np.sum(ym * ym))
	if vx <= 1e-18 or vy <= 1e-18:
		return 0.0, 0.0, n
	g = float(np.sum(xm * ym) / vx)
	r = float(np.sum(xm * ym) / np.sqrt(vx * vy))
	return g, r, n


def _run_spline(fd, n_jobs=8, prnu_flat=None):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		prnu_flat=prnu_flat,
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def _prnu_clean_cube(fd, R_sp, B_sp, st, n_jobs=8):
	top = st['top']
	mjd = fd['mjd']
	mid = 0.5 * (float(mjd[top[0]]) + float(mjd[top[-1]]))
	ep1 = top[mjd[top] < mid]
	ep2 = top[mjd[top] >= mid]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		s1 = np.nanmedian(R_sp[ep1], axis=0) / np.maximum(np.nanmedian(B_sp[ep1], axis=0), 50.0)
		s2 = np.nanmedian(R_sp[ep2], axis=0) / np.maximum(np.nanmedian(B_sp[ep2], axis=0), 50.0)
	hp1 = _hp_2d(s1, st['sky_al'], sigma=2.5)
	hp2 = _hp_2d(s2, st['sky_al'], sigma=2.5)
	pf1 = np.where(np.isfinite(hp1) & (np.abs(hp1) < 0.005), hp1, 0.0)
	pf2 = np.where(np.isfinite(hp2) & (np.abs(hp2) < 0.005), hp2, 0.0)
	R1, _, _, _ = _run_spline(fd, n_jobs=n_jobs, prnu_flat=pf1)
	R2, _, _, _ = _run_spline(fd, n_jobs=n_jobs, prnu_flat=pf2)
	R_cl = R_sp.copy()
	R_cl[ep2] = R1[ep2]
	R_cl[ep1] = R2[ep1]
	return R_cl, hp1, hp2


def _shift_corr_best(a, b, mask, max_shift=20):
	aa = np.where(mask & np.isfinite(a), a, 0.0)
	bb = np.where(mask & np.isfinite(b), b, 0.0)
	ny, nx = aa.shape
	py, px = ny + 2 * max_shift, nx + 2 * max_shift
	cc = np.fft.irfft2(np.fft.rfft2(bb, s=(py, px)) * np.conj(np.fft.rfft2(aa, s=(py, px))), s=(py, px))
	sub = np.roll(np.roll(cc, max_shift, axis=0), max_shift, axis=1)[:2 * max_shift + 1, :2 * max_shift + 1]
	na, nb = float(np.sqrt(np.sum(aa * aa))), float(np.sqrt(np.sum(bb * bb)))
	if na < 1e-8 or nb < 1e-8:
		return 0, 0, 0.0
	cn = sub / (na * nb)
	idx = np.unravel_index(int(np.argmax(cn)), cn.shape)
	return int(idx[0] - max_shift), int(idx[1] - max_shift), float(cn[idx])


def _build_poly_kernels(r_h=5.0, r_max=14.0, sigma_r=8.0, deg=2):
	rad = int(np.ceil(r_max))
	yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float64)
	rr = np.sqrt(yy * yy + xx * xx)
	ann = (rr >= float(r_h)) & (rr <= float(r_max))
	w_ann = np.where(ann, np.exp(-0.5 * (rr / float(sigma_r)) ** 2), 0.0)
	yn, xn = yy / float(r_max), xx / float(r_max)
	if deg == 1:
		phis = [np.ones_like(yn), yn, xn]
	else:
		phis = [np.ones_like(yn), yn, xn, yn * yn, yn * xn, xn * xn]
	return w_ann, phis, ann.astype(np.float64)


def _predict_poly_frame(R_2d, sig_2d, sd_2d, ok_2d, w_ann, phis, ann_mask,
						ridge=5e-3, min_donors=30, donor_tukey_c=5.0):
	ny, nx = R_2d.shape
	p = len(phis)
	ok = ok_2d & np.isfinite(R_2d)
	r_clean = np.where(ok, R_2d, 0.0)
	tw = _tukey_weights(r_clean / np.maximum(sd_2d, 0.25), c=donor_tukey_c)
	w = np.where(ok, tw / np.maximum(sig_2d * sig_2d, 0.0625), 0.0)
	w_med = float(np.median(w[ok])) if int(np.sum(ok)) >= 30 else 1.0
	if w_med <= 1e-12:
		return np.zeros((ny, nx), dtype=np.float64)
	wn = w / w_med
	wy = wn * r_clean
	cnt = fftconvolve((w > 0.0).astype(np.float64), ann_mask, mode='same')
	G = np.empty((ny, nx, p, p), dtype=np.float64)
	h = np.empty((ny, nx, p), dtype=np.float64)
	for a in range(p):
		h[:, :, a] = fftconvolve(wy, w_ann * phis[a], mode='same')
		for b in range(a, p):
			gab = fftconvolve(wn, w_ann * phis[a] * phis[b], mode='same')
			G[:, :, a, b] = gab
			if a != b:
				G[:, :, b, a] = gab
	for a in range(p):
		G[:, :, a, a] += ridge * (0.01 if a == 0 else 1.0)
	try:
		pred = np.linalg.solve(G, h[..., None])[..., 0][:, :, 0]
	except np.linalg.LinAlgError:
		pred = np.zeros((ny, nx), dtype=np.float64)
		for y in range(ny):
			for x in range(nx):
				try:
					pred[y, x] = np.linalg.solve(G[y, x], h[y, x])[0]
				except np.linalg.LinAlgError:
					pred[y, x] = 0.0
	valid = (cnt >= float(min_donors)) & np.isfinite(pred) & (G[:, :, 0, 0] > 0.5)
	return np.where(valid, pred, 0.0)


def _diag_poly_gains(R, st, don_w, sky_w, fr, kw, tukey_c=4.685):
	"""Return summary of raw relative Tukey-loss gains (no gate!) and corr(R, pred)."""
	w_ann, phis, ann_mask = _build_poly_kernels(kw['r_h'], kw['r_max'], kw['sigma_r'], kw['deg'])
	sig_f = np.sqrt(np.maximum(st['sig2'][fr], 0.25))
	gains, g05s, corrs, psds_b, psds_a = [], [], [], [], []
	for k, fi in enumerate(fr):
		ok = don_w & np.isfinite(R[fi])
		ev = sky_w & np.isfinite(R[fi])
		vals = R[fi][ev]
		if len(vals) < 100:
			continue
		mad = max(1.4826 * float(np.median(np.abs(vals - np.median(vals)))), 0.25)
		sd = np.maximum(sig_f[k], mad)
		pi = _predict_poly_frame(R[fi], sig_f[k], sd, ok, w_ann, phis, ann_mask, ridge=kw['ridge'])
		y_e, p_e, sd_e = R[fi][ev], pi[ev], sd[ev]
		l0 = float(np.mean(_tukey_loss(y_e / sd_e, c=tukey_c)))
		l1 = float(np.mean(_tukey_loss((y_e - p_e) / sd_e, c=tukey_c)))
		l05 = float(np.mean(_tukey_loss((y_e - 0.5 * p_e) / sd_e, c=tukey_c)))
		gains.append((l0 - l1) / max(l0, 1e-12))
		g05s.append((l0 - l05) / max(l0, 1e-12))
		vy, vp = float(np.var(y_e)), float(np.var(p_e))
		corrs.append(float(np.corrcoef(y_e, p_e)[0, 1]) if (vy > 1e-10 and vp > 1e-10) else 0.0)
		psds_b.append(_fft_peak_ratio(R[fi] / sig_f[k], sky_w)[0])
		psds_a.append(_fft_peak_ratio((R[fi] - 0.5 * pi) / sig_f[k], sky_w)[0])
	return dict(
		rel_g1_med=round(float(np.median(gains)), 4),
		rel_g1_max=round(float(np.max(gains)), 4),
		rel_g05_med=round(float(np.median(g05s)), 4),
		rel_g05_max=round(float(np.max(g05s)), 4),
		corr_med=round(float(np.median(corrs)), 4),
		corr_max=round(float(np.max(corrs)), 4),
		psd_med_before=round(float(np.median(psds_b)), 1),
		psd_med_after_0p5=round(float(np.median(psds_a)), 1),
	)


def _extract_tessdata_donor(tessdata, sector, col0, row0, ny=90, nx=90, n_top=50):
	"""Read-only search of Sector<N>/Cam3/Ccd2/Cut*of64 for exact (col0, row0) slice (handles partial overlap)."""
	base = os.path.join(tessdata, f'Sector{int(sector)}', 'Cam3', 'Ccd2')
	if not os.path.isdir(base):
		return None, dict(sector=sector, status='missing_dir')
	c_hi, r_hi = col0 + nx, row0 + ny
	best_ov = (0, None)
	n_checked = 0
	for fp in sorted(glob.glob(os.path.join(base, 'Cut*of64', f'sector{int(sector)}_cam3_ccd2_cut*_of64.fits'))):
		n_checked += 1
		try:
			with fits.open(fp, memmap=True, mode='readonly') as hdul:
				h1 = hdul[1].header
				h2 = hdul[2].header if len(hdul) > 2 else h1
				c1 = h2.get('1CRV4P', h1.get('1CRV4P', h2.get('1CRV5P', h1.get('1CRV5P', None))))
				r1 = h2.get('2CRV4P', h1.get('2CRV4P', h2.get('2CRV5P', h1.get('2CRV5P', None))))
				n1 = int(h1.get('NAXIS1', h2.get('NAXIS1', 0)))
				n2 = int(h1.get('NAXIS2', h2.get('NAXIS2', 0)))
				if n1 == 0 or n2 == 0:
					n2, n1 = int(hdul[1].data.shape[-2]), int(hdul[1].data.shape[-1])
		except Exception:
			continue
		if c1 is None or r1 is None:
			continue
		c1, r1 = int(c1), int(r1)
		# Note: FITS NAXIS1/2 can be table columns on TPF-style extensions; clamp via _Background.npy shape
		cdir = os.path.dirname(fp)
		stem = os.path.basename(fp)[:-5]
		bg_p = os.path.join(cdir, f'{stem}_Background.npy')
		rf_p = os.path.join(cdir, f'{stem}_ReducedFlux.npy')
		if not (os.path.isfile(rf_p) and os.path.isfile(bg_p)):
			continue
		try:
			bg_mm = np.load(bg_p, mmap_mode='r')
			if bg_mm.ndim != 3:
				continue
			_, bny, bnx = bg_mm.shape
		except Exception:
			continue
		oc0, oc1 = max(col0, c1), min(c_hi, c1 + bnx)
		or0, or1 = max(row0, r1), min(r_hi, r1 + bny)
		if oc1 > oc0 and or1 > or0:
			area = (oc1 - oc0) * (or1 - or0)
			if area > best_ov[0]:
				best_ov = (area, (fp, cdir, stem, c1, r1, oc0, oc1, or0, or1))
	if best_ov[1] is None or best_ov[0] < 900:
		return None, dict(sector=sector, status='coord_not_covered', n_checked=n_checked, best_area=best_ov[0])
	fp, cdir, stem, c1, r1, oc0, oc1, or0, or1 = best_ov[1]
	rf_p = os.path.join(cdir, f'{stem}_ReducedFlux.npy')
	bg_p = os.path.join(cdir, f'{stem}_Background.npy')
	sx0, sx1 = oc0 - c1, oc1 - c1
	sy0, sy1 = or0 - r1, or1 - r1
	tx0, tx1 = oc0 - col0, oc1 - col0
	ty0, ty1 = or0 - row0, or1 - row0
	rf_mm = np.load(rf_p, mmap_mode='r')
	bg_mm = np.load(bg_p, mmap_mode='r')
	bg_sub = np.asarray(bg_mm[:, sy0:sy1, sx0:sx1], dtype=np.float64)
	sky_1d = np.nanmedian(bg_sub[:, ::4, ::4], axis=(1, 2))
	ok_t = np.isfinite(sky_1d) & (sky_1d > 100.0)
	if int(np.sum(ok_t)) < 15:
		return None, dict(sector=sector, cut=os.path.basename(cdir), status='too_few_bright_frames', n_ok=int(np.sum(ok_t)))
	idx_all = np.flatnonzero(ok_t)
	order = idx_all[np.argsort(sky_1d[idx_all])[::-1][:min(n_top, len(idx_all))]]
	rf_top = np.asarray(rf_mm[order, sy0:sy1, sx0:sx1], dtype=np.float64)
	bg_top = bg_sub[order]
	valid = np.isfinite(rf_top) & np.isfinite(bg_top) & (bg_top > 100.0)
	frac = np.where(valid, rf_top / np.maximum(bg_top, 100.0), np.nan)
	sky_hi = float(np.nanmedian(sky_1d[order]))
	sky_max = float(np.nanmax(sky_1d[order]))
	hp_frames = np.full_like(rf_top, np.nan)
	for k in range(len(order)):
		mk = valid[k] & (np.abs(frac[k]) < 0.02)
		if int(np.sum(mk)) < 400:
			continue
		hp_frames[k] = _hp_2d(rf_top[k], mk, sigma=2.5)
	m_r = valid & np.isfinite(hp_frames)
	hp_z = np.where(m_r, hp_frames, 0.0)
	bg_z = np.where(m_r, bg_top, 0.0)
	den = np.sum(bg_z * bg_z, axis=0)
	num = np.sum(bg_z * hp_z, axis=0)
	e_sub = np.where(den > 0.0, num / np.maximum(den, 1e-12), np.nan)
	for _ in range(3):
		res = hp_z - e_sub[None, :, :] * bg_z
		mad = max(1.4826 * float(np.nanmedian(np.abs(res[m_r]))), 0.5) if np.any(m_r) else 1.0
		tw = _tukey_weights(res / mad, c=4.685)
		w_i = np.where(m_r, tw * bg_z * bg_z, 0.0)
		den = np.sum(w_i, axis=0)
		num = np.sum(np.where(m_r, tw * bg_z * hp_z, 0.0), axis=0)
		e_sub = np.where(den > 0.0, num / np.maximum(den, 1e-12), np.nan)
	e_map = np.full((ny, nx), np.nan, dtype=np.float64)
	e_map[ty0:ty1, tx0:tx1] = e_sub
	e_ok = e_sub[np.isfinite(e_sub) & (np.abs(e_sub) < 0.005)]
	hp_mad_pct = float(1.4826 * np.median(np.abs(e_ok - np.median(e_ok))) * 100.0) if len(e_ok) > 100 else float('nan')
	meta = dict(
		sector=int(sector), cut=os.path.basename(cdir), status='ok', n_checked=n_checked,
		c1=c1, r1=r1, ov_shape=[int(ty1 - ty0), int(tx1 - tx0)],
		n_frames_total=int(len(sky_1d)), n_top=int(len(order)),
		sky_top_med=round(sky_hi, 1), sky_max=round(sky_max, 1),
		hp_mad_pct=round(hp_mad_pct, 4), n_valid_px=int(len(e_ok)),
	)
	return e_map, meta


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_s94_diag'))
	tessdata = os.environ.get('TESSDATA', '/fred/oz335/TESSdata')
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(motion_and_comb={}, poly_diag={}, modern_200s_prnu={})

	# --- 1. Motion filmstrip + vertical comb forensics ---
	print('=== 1. Consecutive-frame motion + vertical comb forensics ===', flush=True)
	s94_cache = {}
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.6})
	fig, axes = plt.subplots(2, 5, figsize=(13.2, 5.2), gridspec_kw={'wspace': 0.28, 'hspace': 0.34, 'top': 0.87, 'bottom': 0.08, 'left': 0.045, 'right': 0.955})
	for ri, (lbl, t_list) in enumerate([('s94_326', [128, 129, 130, 131, 132]), ('s94_331', [183, 184, 185, 186, 187])]):
		fd = _load_npz_field(cache_dir, lbl)
		R_sp, rc_sp, B_sp, d_sp = _run_spline(fd, n_jobs=n_jobs)
		st = _eval_state(fd, R_sp, B_sp, rc_sp, diag=d_sp)
		R_cl, hp1, hp2 = _prnu_clean_cube(fd, R_sp, B_sp, st, n_jobs=n_jobs)
		s94_cache[lbl] = (fd, R_sp, B_sp, R_cl, st, hp1, hp2)
		sky_m = st['sky_al']
		sig3 = np.sqrt(np.maximum(st['sig2'], 0.25))
		mjd = fd['mjd']
		moves = []
		for a, b in zip(t_list[:-1], t_list[1:]):
			dt_m = (float(mjd[b]) - float(mjd[a])) * 1440.0
			za = np.clip(R_cl[a] / sig3[a], -8.0, 8.0)
			zb = np.clip(R_cl[b] / sig3[b], -8.0, 8.0)
			dy, dx, cb = _shift_corr_best(za, zb, sky_m, max_shift=20)
			mv = sky_m & np.isfinite(za) & np.isfinite(zb)
			r0 = float(np.corrcoef(za[mv], zb[mv])[0, 1]) if int(np.sum(mv)) > 50 else 0.0
			moves.append(dict(pair=f'{a}->{b}', dt_min=round(dt_m, 2), r_zero=round(r0, 4), dy=dy, dx=dx, r_shift=round(cb, 4)))
			print(f"  [{lbl}] {a}->{b} (dt={dt_m:.2f}m): r(0,0)={r0:.4f} | best ({dy:+d},{dx:+d}) r={cb:.4f}", flush=True)
		tc = t_list[2]
		zc = R_cl[tc] / sig3[tc]
		zp = np.where(np.isfinite(R_cl[tc - 1]), R_cl[tc - 1] / sig3[tc - 1], 0.0)
		zn = np.where(np.isfinite(R_cl[tc + 1]), R_cl[tc + 1] / sig3[tc + 1], 0.0)
		zp_s = nd_shift(zp, (moves[1]['dy'], moves[1]['dx']), order=1, mode='nearest')
		zn_s = nd_shift(zn, (-moves[2]['dy'], -moves[2]['dx']), order=1, mode='nearest')
		psd_raw, _ = _fft_peak_ratio(zc, sky_m)
		psd_unsh, _ = _fft_peak_ratio(zc - 0.5 * (zp + zn), sky_m)
		psd_sh, _ = _fft_peak_ratio(zc - 0.5 * (zp_s + zn_s), sky_m)
		mad_raw = float(1.4826 * np.nanmedian(np.abs(zc[sky_m])))
		mad_unsh = float(1.4826 * np.nanmedian(np.abs((zc - 0.5 * (zp + zn))[sky_m])))
		mad_sh = float(1.4826 * np.nanmedian(np.abs((zc - 0.5 * (zp_s + zn_s))[sky_m])))
		print(f"  [{lbl} t={tc}] PSD: raw={psd_raw:.1f} unsh={psd_unsh:.1f} shift={psd_sh:.1f} | MAD_z: raw={mad_raw:.2f} unsh={mad_unsh:.2f} shift={mad_sh:.2f}", flush=True)
		rec = dict(t_list=t_list, moves=moves, tc=tc, psd_raw=round(psd_raw, 1), psd_unsh=round(psd_unsh, 1), psd_sh=round(psd_sh, 1), mad_raw=round(mad_raw, 3), mad_unsh=round(mad_unsh, 3), mad_sh=round(mad_sh, 3))
		if lbl == 's94_331':
			ys, xs = slice(75, 88), slice(14, 29)
			col_prof = np.nanmedian(R_sp[st['top'], ys, xs], axis=(0, 1))
			cfrac = np.nanmedian(R_sp[st['top'], ys, xs] / np.maximum(B_sp[st['top'], ys, xs], 50.0), axis=0)
			h1, h2 = hp1[ys, xs], hp2[ys, xs]
			cm = np.isfinite(h1) & np.isfinite(h2)
			rc = float(np.corrcoef(h1[cm], h2[cm])[0, 1]) if int(np.sum(cm)) > 20 else 0.0
			hi = np.argsort(st['sky_1d'])[::-1][:15]
			lo = np.argsort(st['sky_1d'])[:15]
			hi_p2p = float(np.nanpercentile(R_sp[hi, ys, xs], 95) - np.nanpercentile(R_sp[hi, ys, xs], 5))
			lo_p2p = float(np.nanpercentile(R_sp[lo, ys, xs], 95) - np.nanpercentile(R_sp[lo, ys, xs], 5))
			hi_sky = float(np.nanmedian(st['sky_1d'][hi]))
			lo_sky = float(np.nanmedian(st['sky_1d'][lo]))
			comb = dict(
				ep1_ep2_r=round(rc, 4),
				frac_min_pct=round(float(100.0 * np.nanmin(cfrac)), 3),
				frac_max_pct=round(float(100.0 * np.nanmax(cfrac)), 3),
				hi_sky=round(hi_sky, 1), hi_p2p_e=round(hi_p2p, 1), hi_p2p_pct=round(100.0 * hi_p2p / max(hi_sky, 1.0), 3),
				lo_sky=round(lo_sky, 1), lo_p2p_e=round(lo_p2p, 1), lo_p2p_pct=round(100.0 * lo_p2p / max(lo_sky, 1.0), 3),
				col_med_e=[round(float(v), 1) for v in col_prof],
				ref_min_max=[round(float(np.nanmin(fd['flux_raw'][fd['ref_rel'], ys, xs])), 1), round(float(np.nanmax(fd['flux_raw'][fd['ref_rel'], ys, xs])), 1)],
			)
			print(f"  [s94_331 comb] ep1<>ep2 r={rc:.4f} frac=[{comb['frac_min_pct']}%,{comb['frac_max_pct']}%] hi({hi_sky:.0f})={hi_p2p:.1f}e/s({comb['hi_p2p_pct']}%) lo({lo_sky:.0f})={lo_p2p:.1f}e/s({comb['lo_p2p_pct']}%)", flush=True)
			rec['comb'] = comb
		out['motion_and_comb'][lbl] = rec
		for ci, ti in enumerate(t_list):
			ax = axes[ri, ci]
			z = np.where(st['on_ccd'], R_cl[ti] / sig3[ti], np.nan)
			im = ax.imshow(z, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			dm = (float(mjd[ti]) - float(mjd[t_list[0]])) * 1440.0
			ax.set_title(f"{lbl.upper()} t={ti} (+{dm:.1f}m)", fontsize=7.6, pad=2.5)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=7.8)
			if ri == 1:
				ax.set_xlabel('Pixel X (px)', fontsize=7.8)
			if ci == 4:
				div = make_axes_locatable(ax)
				cax = div.append_axes('right', size='6%', pad=0.04)
				cb = fig.colorbar(im, cax=cax)
				cb.ax.tick_params(labelsize=6.4)
				cb.set_label(r'Residual ($\sigma$)', fontsize=6.8)
	fig.suptitle(r'PRNU-cleaned consecutive-frame motion filmstrip: S94 326 ($t=128$--$132$) \& S94 331 ($t=183$--$187$)', y=0.955, fontsize=9.0)
	p_film = os.path.join(bench_out, 'diag_s94_filmstrip_motion.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_film, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"  saved={p_film}", flush=True)

	# --- 2. Diagnose poly1/poly2 act=0 ---
	print('\n=== 2. Blind-spot poly1/poly2 gate & geometry diagnostic ===', flush=True)
	cfgs = [
		('poly2_r5_14', dict(r_h=5.0, r_max=14.0, sigma_r=8.0, deg=2, ridge=5e-3)),
		('poly2_r5_14_lowr', dict(r_h=5.0, r_max=14.0, sigma_r=8.0, deg=2, ridge=1e-4)),
		('poly1_r5_12', dict(r_h=5.0, r_max=12.0, sigma_r=7.0, deg=1, ridge=1e-3)),
		('poly2_r4_12', dict(r_h=4.0, r_max=12.0, sigma_r=7.0, deg=2, ridge=1e-3)),
	]
	for lbl in ('s94_326', 's94_331', 's94_326_prnu', 's94_331_prnu', 's67_south', 's20_c12', 'yzo'):
		if lbl.endswith('_prnu'):
			base = lbl[:-5]
			fd, _, _, R_use, st, _, _ = s94_cache[base]
		elif lbl in s94_cache:
			fd, R_use, _, _, st, _, _ = s94_cache[lbl]
		else:
			fd = _load_npz_field(cache_dir, lbl)
			R_use, rc, B, d_u = _run_spline(fd, n_jobs=n_jobs)
			st = _eval_state(fd, R_use, B, rc, diag=d_u)
		don_w = st['on_ccd'] & (~st['sat']) & (st['w_st'] > 0.25)
		sky_w = st['sky_al']
		fr = st['top']
		rec = {}
		print(f"\n[{lbl}]", flush=True)
		for tag, kw in cfgs:
			dg = _diag_poly_gains(R_use, st, don_w, sky_w, fr, kw)
			rec[tag] = dg
			print(f"  {tag:16s}: g1(med/max)={dg['rel_g1_med']:+.4f}/{dg['rel_g1_max']:+.4f} g05={dg['rel_g05_med']:+.4f}/{dg['rel_g05_max']:+.4f} corr={dg['corr_med']:+.3f}/{dg['corr_max']:+.3f} PSD {dg['psd_med_before']}->{dg['psd_med_after_0p5']}", flush=True)
		out['poly_diag'][lbl] = rec

	# --- 3. Modern 200-s Cam3/Ccd2 PRNU donor check off /fred/oz335/TESSdata ---
	print('\n=== 3. Modern 200-s Cam3/Ccd2 PRNU donor check (Sector109-111) ===', flush=True)
	z_old_p = os.path.join(bench_in, 's94_331_s045_s051_skyw_hp.npz')
	e45 = e51 = None
	if os.path.isfile(z_old_p):
		with np.load(z_old_p) as zo:
			e45 = np.array(zo['e45'], dtype=np.float64)
			e51 = np.array(zo['e51'], dtype=np.float64)
	fd31, R31, B31, _, st31, _, _ = s94_cache['s94_331']
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		t31_sl = np.nanmedian(R31[st31['top']] / np.maximum(B31[st31['top']], 50.0), axis=0)
	t31_hp = _hp_2d(t31_sl, st31['sky_al'], sigma=2.5)
	mb31 = _metrics(R31, st31, st31['sky_al'])
	best = None
	for sec in (109, 110, 111):
		e_sec, meta = _extract_tessdata_donor(tessdata, sec, col0=276, row0=875, ny=90, nx=90, n_top=50)
		print(f"  S{sec} (s94_331): {meta}", flush=True)
		if e_sec is None:
			out['modern_200s_prnu'][f'S{sec}'] = meta
			continue
		g, r, n = _robust_gain(e_sec, t31_hp, clip_v=0.005)
		meta.update(r_vs_s94_331=round(r, 4), gain_vs_s94_331=round(g, 4), n_overlap=n)
		if e45 is not None:
			g45, r45, _ = _robust_gain(e45, e_sec, clip_v=0.005)
			g51, r51, _ = _robust_gain(e51, e_sec, clip_v=0.005)
			meta.update(r_vs_s045=round(r45, 4), slope_over_s045=round(g45, 4), r_vs_s051=round(r51, 4), slope_over_s051=round(g51, 4))
		print(f"    -> vs S94_331: r={r:.4f} gain={g:.4f} | vs S045: r={meta.get('r_vs_s045')} slope={meta.get('slope_over_s045')} | vs S051: r={meta.get('r_vs_s051')} slope={meta.get('slope_over_s051')}", flush=True)
		out['modern_200s_prnu'][f'S{sec}'] = meta
		if best is None or r > best[0]:
			best = (r, g, sec, e_sec, meta)

	# Run production spline on S94 331 with best modern 200-s flat
	if best is not None and best[0] > 0.15:
		r_b, g_b, sec_b, e_b, m_b = best
		pf_g = np.where(np.isfinite(e_b) & (np.abs(e_b) < 0.005), np.clip(g_b, 0.0, 1.5) * e_b, 0.0)
		pf_1 = np.where(np.isfinite(e_b) & (np.abs(e_b) < 0.005), e_b, 0.0)
		R_g, _, _, _ = _run_spline(fd31, n_jobs=n_jobs, prnu_flat=pf_g)
		R_1, _, _, _ = _run_spline(fd31, n_jobs=n_jobs, prnu_flat=pf_1)
		mg = _metrics(R_g, st31, st31['sky_al'])
		m1 = _metrics(R_1, st31, st31['sky_al'])
		print(f"  [S94_331 + S{sec_b}] base={mb31} | g={g_b:.2f}:{mg} | g=1.0:{m1}", flush=True)
		out['modern_200s_prnu']['best_apply_s94_331'] = dict(sector=sec_b, base=mb31, gain_scaled=mg, unit_gain=m1)
		pk = int(st31['top'][len(st31['top']) // 2])
		sig_pk = np.sqrt(np.maximum(st31['sig2'][pk], 0.25))
		fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35), gridspec_kw={'wspace': 0.34, 'top': 0.80, 'bottom': 0.14, 'left': 0.065, 'right': 0.945})
		for ci, (Rc, ttl) in enumerate([
			(R31, r'\texttt{7e9876b} (no $T_0$)' + f"\n{mb31['m_d']:.2f} / {mb31['z5d']:.1f} / {mb31['psd']:.0f}"),
			(R_g, rf'+\,S{sec_b} ($r={r_b:.2f}, g={g_b:.2f}$)' + f"\n{mg['m_d']:.2f} / {mg['z5d']:.1f} / {mg['psd']:.0f}"),
			(R_1, rf'+\,S{sec_b} ($g=1.0$)' + f"\n{m1['m_d']:.2f} / {m1['z5d']:.1f} / {m1['psd']:.0f}"),
		]):
			ax = axes[ci]
			z = np.where(st31['on_ccd'], Rc[pk] / sig_pk, np.nan)
			im = ax.imshow(z, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(ttl, fontsize=8.0, pad=3.5)
			ax.set_xlabel('Pixel X (px)', fontsize=8.2)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=8.2)
			div = make_axes_locatable(ax)
			cax = div.append_axes('right', size='5%', pad=0.04)
			cb = fig.colorbar(im, cax=cax)
			cb.ax.tick_params(labelsize=6.8)
			cb.set_label(r'Residual ($\sigma$)', fontsize=7.2)
		fig.suptitle(rf'S94 331 (frame $t={pk}$, $m_d / z_{{5\mathrm{{d}}}} / \mathrm{{PSD}}$): modern 200-s S{sec_b} donor $T_0$ PRNU flat', y=0.955, fontsize=9.1)
		p_prnu = os.path.join(bench_out, 'diag_s94_modern_200s_prnu.png')
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			fig.savefig(p_prnu, dpi=300, bbox_inches='tight')
		plt.close(fig)
		print(f"  saved={p_prnu}", flush=True)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_motion_poly2_prnu.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

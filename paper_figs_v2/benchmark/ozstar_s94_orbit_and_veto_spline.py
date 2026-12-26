"""Head-to-head ozstar benchmark of two post-`2b16a01` ridge cleaners on S94 326 & S94 331:

  Option A (Orbit-1 <-> Orbit-2 phase-matched Earthshine template, |dmjd| >= 6.0 d):
    - orb_k1_bs    : single best other-orbit donor matched purely on (sign(dB/dt), B_med)
    - orb_k5_med   : pixelwise median of 5 closest other-orbit donors, Tukey-IRLS gamma
    - orb_k5_sm    : same K=5 median lightly smoothed (sigma=0.8 px) to cut shot-noise penalty
    - orb_svd3     : rank-3 SVD subspace of matched other-orbit episode (lowest shot noise),
                     projected per frame via Tukey-IRLS (c=4.685), SNR>=4 & rel_gain>=0.004

  Option B (Source-vetoed tight post-spline on `2b16a01` residuals):
    - veto_k6_l15  : blind compact-source veto (DoG |z|>3.5 & (coh<0.35 or iso_ratio>2.2), r=4 px),
                     tight 2D B-spline (knot_step=6, lam=15), Huber IRLS (c=2.5),
                     gated by checkerboard 2-fold held-out CV Huber gain >= 0.004
    - veto_k5_l5   : same veto + tighter (knot_step=5, lam=5)

  Combined:
    - orb_svd3_veto_k5 : Option A (orb_svd3) followed by Option B (veto_k5_l5)

Evaluates:
  1. White-noise NULL test (must give active=0 for every operator).
  2. Full unmasked sky metrics (`m_d / z5d / PSD`), `t130`/`t185`, `eo_z_rms`, and per-frame
     Ep2 (S94 326) / Ep3 (S94 331) profiles including the S94 331 switching notch.
  3. Blind canonical Q5_PRF / Q5_ann on 3 spots x 4 scenarios:
       - static_post_200     (present in both orbits -> explicitly measures >13 d static trade-off)
       - static_ep_only_200  (present only in target episode -> short-duration nova/transient)
       - flare_3f_120        (3-frame flare at peak)
       - mover_0p08          (8-frame moving asteroid at 0.08 px/frame)
  4. Saves 2 diagnostic 300-dpi PNGs:
       - fig_s94_orbit_vs_veto_2d.png
       - fig_s94_orbit_veto_diag.png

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
from scipy.ndimage import binary_dilation, gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from ozstar_s94_arc_removal import _pick_spots
from ozstar_s94_arc_removal_v2 import _q5_canonical_any
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from ozstar_s94_ridge_spatiotemporal_profile import _split_episodes
from tessreduce.spline_background import (
	_hollow_structure_tensor_2d,
	_masked_gauss_2d,
	build_separable_2d_spline,
	fit_spline_strap_background,
	quiet_ref_indices,
	separable_normal_matrix,
)


def _tukey_weights(u, c=4.685):
	au = np.abs(u) / float(c)
	w = np.where(au < 1.0, (1.0 - au * au) ** 2, 0.0)
	return w


def _tukey_loss(u, c=4.685):
	au = np.minimum(np.abs(u) / float(c), 1.0)
	return (float(c) ** 2 / 6.0) * (1.0 - (1.0 - au * au) ** 3)


def _huber_loss(u, c=2.5):
	au = np.abs(u)
	return np.where(au <= c, 0.5 * u * u, c * (au - 0.5 * c))


def _fit_irls_scalar(y, t_vec, sd, c=4.685, n_iter=4, g_max=1.5, min_snr=4.0, min_gain=0.004):
	"""Tukey-IRLS scalar fit y ~= gamma * t_vec, clamped to [0, g_max], gated by SNR & gain."""
	inv_s2 = 1.0 / np.maximum(sd * sd, 1e-8)
	g = 0.0
	den0 = float(np.sum(t_vec * t_vec * inv_s2))
	if den0 < 1e-12:
		return 0.0, False, 0.0, 0.0
	g = float(np.clip(np.sum(y * t_vec * inv_s2) / den0, 0.0, g_max))
	for _ in range(n_iter):
		r = (y - g * t_vec) / np.maximum(sd, 1e-6)
		w = _tukey_weights(r, c=c) * inv_s2
		den = float(np.sum(w * t_vec * t_vec))
		if den < 1e-12:
			return 0.0, False, 0.0, 0.0
		g = float(np.clip(np.sum(w * y * t_vec) / den, 0.0, g_max))
	r0 = y / np.maximum(sd, 1e-6)
	r1 = (y - g * t_vec) / np.maximum(sd, 1e-6)
	w_f = _tukey_weights(r1, c=c) * inv_s2
	den_f = float(np.sum(w_f * t_vec * t_vec))
	snr = (g * np.sqrt(den_f)) if den_f > 1e-12 else 0.0
	l0 = float(np.mean(_tukey_loss(r0, c=c)))
	l1 = float(np.mean(_tukey_loss(r1, c=c)))
	gain = (l0 - l1) / max(l0, 1e-12)
	ok = (g > 0.0) and (snr >= min_snr) and (gain >= min_gain)
	return (g if ok else 0.0), ok, snr, gain


def _fit_irls_basis(y, T_mat, sd, c=4.685, n_iter=5, ridge=1e-3, min_snr=4.0, min_gain=0.004, max_norm=2.5):
	"""Tukey-IRLS multi-component basis fit y ~= T_mat @ beta (columns orthonormalized)."""
	K = T_mat.shape[1]
	inv_s = 1.0 / np.maximum(sd, 1e-6)
	# Work in noise-whitened units for conditioning
	Tw = T_mat * inv_s[:, None]
	yw = y * inv_s
	Ht0 = Tw.T @ Tw + ridge * np.eye(K)
	try:
		beta = np.linalg.solve(Ht0, Tw.T @ yw)
	except np.linalg.LinAlgError:
		return np.zeros(K), False, 0.0, 0.0
	for _ in range(n_iter):
		r = yw - Tw @ beta
		w = _tukey_weights(r, c=c)
		H = (Tw.T * w[None, :]) @ Tw + ridge * np.eye(K)
		rhs = Tw.T @ (w * yw)
		try:
			beta = np.linalg.solve(H, rhs)
		except np.linalg.LinAlgError:
			return np.zeros(K), False, 0.0, 0.0
	bn = float(np.linalg.norm(beta))
	if bn > max_norm:
		beta = beta * (max_norm / bn)
	r0 = yw
	r1 = yw - Tw @ beta
	w_f = _tukey_weights(r1, c=c)
	# Joint Wald-like SNR: sqrt(beta^T H beta)
	Hf = (Tw.T * w_f[None, :]) @ Tw
	snr = float(np.sqrt(max(float(beta @ (Hf @ beta)), 0.0)))
	l0 = float(np.mean(_tukey_loss(r0, c=c)))
	l1 = float(np.mean(_tukey_loss(r1, c=c)))
	gain = (l0 - l1) / max(l0, 1e-12)
	ok = (snr >= min_snr) and (gain >= min_gain)
	return (beta if ok else np.zeros(K)), ok, snr, gain


def _hi_elev_indices(B_al, on_ccd, top_idx):
	"""Return all elevated Earthshine frames matching the spatio-temporal profile cutoff."""
	sky_1d = np.nanmedian(np.where(on_ccd[None, :, :], B_al, np.nan), axis=(1, 2))
	hi_cut = max(1000.0, 0.25 * float(np.nanpercentile(sky_1d, 98)))
	hi_idx = np.sort(np.flatnonzero(np.isfinite(sky_1d) & (sky_1d >= hi_cut)))
	if len(hi_idx) < 20:
		hi_idx = np.sort(np.asarray(top_idx, dtype=np.int64))
	return np.sort(np.unique(np.r_[hi_idx, np.asarray(top_idx, dtype=np.int64)]))


def _episode_sky_meta(B_al, mjd, on_ccd, elev_idx):
	"""Return episode list + per-episode median sky, sign(dB/dt), and per-frame sky."""
	sky_med = np.nanmedian(np.where(on_ccd[None, :, :], B_al, np.nan), axis=(1, 2))
	eps = _split_episodes(elev_idx, mjd, max_gap_min=30.0)
	meta = []
	for eid, e in enumerate(eps):
		t_mjd = float(np.median(mjd[e]))
		if len(e) >= 4:
			dt_h = (mjd[e] - mjd[e[0]]) * 24.0
			slope = float(np.polyfit(dt_h, sky_med[e], 1)[0])
		else:
			slope = 0.0
		meta.append(dict(
			ep_id=eid, frames=e, mjd_med=t_mjd, slope=slope,
			sign=1 if slope >= 0 else -1, sky=sky_med[e],
		))
	return sky_med, meta


def _apply_orbit_template(R_in, B_al, sig2, mjd, on_ccd, elev_idx, mode='orb_k5_med',
						  min_dmjd=6.0, k_don=5, smooth_sig=0.8, svd_k=3,
						  tukey_c=4.685, min_snr=4.0, min_gain=0.004):
	"""Apply Orbit-1 <-> Orbit-2 phase-matched Earthshine template on elevated frames."""
	R_out = R_in.copy()
	sky_med, ep_meta = _episode_sky_meta(B_al, mjd, on_ccd, elev_idx)
	ny, nx = R_in.shape[1:]
	n_act = 0
	gains, gammas, snrs = [], [], []
	snap_tpl = {}

	# Precompute per-episode SVD basis on sky-normalized (or raw) elevated residuals
	ep_svd = {}
	if mode == 'orb_svd3':
		for em in ep_meta:
			e = em['frames']
			if len(e) < max(6, svd_k + 2):
				continue
			# Zero NaNs strictly outside mask; weight lightly by median sky scale to stabilize ingress/egress
			X = np.stack([
				np.where(on_ccd & np.isfinite(R_in[t]), R_in[t], 0.0).ravel()
				for t in e
			], axis=0)
			# Normalize each frame by its RMS so brightest frame doesn't hog all 3 modes
			norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
			Xn = X / norms
			try:
				_, s, vt = np.linalg.svd(Xn, full_matrices=False)
			except np.linalg.LinAlgError:
				continue
			r_k = min(svd_k, vt.shape[0])
			# Basis columns in image pixel space (orthonormal)
			ep_svd[em['ep_id']] = vt[:r_k].T.copy()

	top_set = set(int(i) for i in elev_idx)
	for em in ep_meta:
		# Find all donor episodes separated by >= min_dmjd days
		cand_eps = [d for d in ep_meta if abs(d['mjd_med'] - em['mjd_med']) >= min_dmjd]
		if not cand_eps:
			continue
		same_sign = [d for d in cand_eps if d['sign'] == em['sign']]
		pool_eps = same_sign if same_sign else cand_eps
		# Pick donor episode whose median sky range best overlaps target episode
		best_ep = min(pool_eps, key=lambda d: abs(float(np.median(d['sky'])) - float(np.median(em['sky']))))
		# Pool all other-orbit frames with same sign (or fallback all other-orbit)
		d_frames = np.concatenate([d['frames'] for d in pool_eps])

		for t in em['frames']:
			if int(t) not in top_set:
				continue
			sd_2d = np.sqrt(np.maximum(sig2[t], 0.25))
			ok = on_ccd & np.isfinite(R_in[t]) & np.isfinite(sd_2d)
			if int(np.sum(ok)) < 100:
				continue
			y = R_in[t][ok]
			sd = sd_2d[ok]

			if mode == 'orb_svd3':
				U = ep_svd.get(best_ep['ep_id'])
				if U is None:
					continue
				T_mat = U[ok.ravel(), :]
				# Express in flux units roughly scaled by frame RMS for numerical sanity
				T_flux = T_mat * float(np.median(sd)) * np.sqrt(float(np.sum(ok)))
				beta, active, snr, gain = _fit_irls_basis(
					y, T_flux, sd, c=tukey_c, ridge=1e-3,
					min_snr=min_snr, min_gain=min_gain, max_norm=50.0,
				)
				if active:
					pred_2d = (U @ (beta * float(np.median(sd)) * np.sqrt(float(np.sum(ok))))).reshape(ny, nx)
					R_out[t] = np.where(on_ccd & np.isfinite(R_in[t]), R_in[t] - pred_2d, R_in[t])
					n_act += 1
					gains.append(gain)
					snrs.append(snr)
					gammas.append(float(np.linalg.norm(beta)))
					if t in (130, 185):
						snap_tpl[int(t)] = pred_2d
			else:
				# Match strictly by sky level B_med (100% blind to residual features!)
				kk = 1 if mode == 'orb_k1_bs' else min(k_don, len(d_frames))
				ord_d = np.argsort(np.abs(sky_med[d_frames] - sky_med[t]))[:kk]
				sel = d_frames[ord_d]
				if kk == 1:
					tpl_2d = np.where(np.isfinite(R_in[sel[0]]), R_in[sel[0]], np.nan)
				else:
					with warnings.catch_warnings():
						warnings.simplefilter('ignore')
						tpl_2d = np.nanmedian(R_in[sel], axis=0)
				if mode == 'orb_k5_sm':
					mv = on_ccd & np.isfinite(tpl_2d)
					tpl_2d = np.where(mv, _masked_gauss_2d(np.nan_to_num(tpl_2d, nan=0.0), mv, smooth_sig), np.nan)
				ok_t = ok & np.isfinite(tpl_2d)
				if int(np.sum(ok_t)) < 100:
					continue
				g, active, snr, gain = _fit_irls_scalar(
					R_in[t][ok_t], tpl_2d[ok_t], sd_2d[ok_t],
					c=tukey_c, g_max=1.5, min_snr=min_snr, min_gain=min_gain,
				)
				if active:
					R_out[t] = np.where(ok_t, R_in[t] - g * tpl_2d, R_in[t])
					n_act += 1
					gains.append(gain)
					gammas.append(g)
					snrs.append(snr)
					if t in (130, 185):
						snap_tpl[int(t)] = g * tpl_2d

	diag = dict(
		n_active=n_act,
		n_top=len(elev_idx),
		med_gain=round(float(np.median(gains)), 4) if gains else 0.0,
		med_gamma=round(float(np.median(gammas)), 4) if gammas else 0.0,
		med_snr=round(float(np.median(snrs)), 2) if snrs else 0.0,
	)
	return R_out, diag, snap_tpl


def _compact_source_veto_mask(z_2d, on_ccd, dog_thr=3.5, coh_max=0.35, iso_thr=2.2, r_veto=4):
	"""Blind per-frame compact-source veto mask for Option B post-spline.

	Flags pixels with strong isotropic DoG peak (`|G_1.0 - G_4.0| > dog_thr` in noise units)
	that EITHER have low hollow-donut arc coherence (`coh < coh_max`) OR are much brighter
	than the surrounding r=4..6 px ring (`iso_ratio > iso_thr`), then dilates by `r_veto` px.
	"""
	m = on_ccd & np.isfinite(z_2d)
	zz = np.nan_to_num(z_2d, nan=0.0)
	g1 = _masked_gauss_2d(zz, m, 1.0)
	g4 = _masked_gauss_2d(zz, m, 4.0)
	dog = g1 - g4
	# Empirical robust scale on DoG so ridges don't suppress or blow up threshold unnecessarily
	_, _, coh = _hollow_structure_tensor_2d(zz, m, r_h_t=5.0, sigma_g=1.0, sigma_t=3.5, clip_val=4.0)
	# Ring contrast: local |g1| vs max |g1| in annulus r=4..6 px (actually mean abs in annulus via donut)
	yy, xx = np.ogrid[-6:7, -6:7]
	rr = np.sqrt(yy * yy + xx * xx)
	ann = ((rr >= 4.0) & (rr <= 6.0)).astype(np.float64)
	ann /= ann.sum()
	from scipy.signal import fftconvolve
	ring_abs = fftconvolve(np.where(m, np.abs(zz), 0.0), ann, mode='same')
	ring_den = np.maximum(fftconvolve(m.astype(np.float64), ann, mode='same'), 1e-6)
	ring_mean = ring_abs / ring_den
	iso_ratio = np.abs(g1) / np.maximum(ring_mean, 0.8)
	# Local peak detector inside 3x3 for clean seed centers
	from scipy.ndimage import maximum_filter
	is_pk = (np.abs(dog) >= maximum_filter(np.abs(dog), size=3) - 1e-9) & (np.abs(dog) >= dog_thr)
	seeds = m & is_pk & ((coh < coh_max) | (iso_ratio > iso_thr))
	# Also guard any extreme >6 sigma positive core regardless of coherence (bright flare on an arc)
	seeds = seeds | (m & is_pk & (g1 > 6.0) & (iso_ratio > 1.8))
	yy_d, xx_d = np.ogrid[-r_veto:r_veto + 1, -r_veto:r_veto + 1]
	disk = (yy_d * yy_d + xx_d * xx_d) <= (r_veto * r_veto)
	veto = binary_dilation(seeds, structure=disk) & on_ccd
	return veto, int(np.sum(seeds))


def _fit_2d_spline_huber_cv(img, sd_2d, fit_mask, By, Bx, P_pen, huber_c=2.5, n_iter=3, min_cv_gain=0.004):
	"""Fit separable 2D B-spline with Huber IRLS on checkerboard train fold; evaluate on held-out fold."""
	ny, nx = img.shape
	ky_n, kx_n = By.shape[1], Bx.shape[1]
	yy, xx = np.mgrid[0:ny, 0:nx]
	train = fit_mask & (((yy + xx) % 2) == 0)
	val = fit_mask & (((yy + xx) % 2) == 1)
	if int(np.sum(train)) < 150 or int(np.sum(val)) < 150:
		return None, 0.0, False

	inv_s2 = 1.0 / np.maximum(sd_2d * sd_2d, 0.25)
	y_fill = np.nan_to_num(img, nan=0.0)
	w = np.where(train, inv_s2, 0.0)
	for _ in range(n_iter):
		H = separable_normal_matrix(By, Bx, w, P_pen)
		rhs = (By.T @ (w * y_fill) @ Bx).ravel()
		try:
			coef = np.linalg.solve(H, rhs).reshape(ky_n, kx_n)
		except np.linalg.LinAlgError:
			return None, 0.0, False
		pred = (By @ coef) @ Bx.T
		u = (y_fill - pred) / np.maximum(sd_2d, 0.5)
		hw = np.where(np.abs(u) <= huber_c, 1.0, huber_c / np.maximum(np.abs(u), 1e-8))
		w = np.where(train, inv_s2 * hw, 0.0)

	# Held-out checkerboard CV Huber gain
	u0 = (y_fill[val]) / np.maximum(sd_2d[val], 0.5)
	u1 = (y_fill[val] - pred[val]) / np.maximum(sd_2d[val], 0.5)
	l0 = float(np.mean(_huber_loss(u0, c=huber_c)))
	l1 = float(np.mean(_huber_loss(u1, c=huber_c)))
	cv_gain = (l0 - l1) / max(l0, 1e-12)
	if cv_gain < min_cv_gain:
		return None, cv_gain, False

	# Refit on full fit_mask once CV gate passes
	w = np.where(fit_mask, inv_s2, 0.0)
	for _ in range(n_iter):
		H = separable_normal_matrix(By, Bx, w, P_pen)
		rhs = (By.T @ (w * y_fill) @ Bx).ravel()
		try:
			coef = np.linalg.solve(H, rhs).reshape(ky_n, kx_n)
		except np.linalg.LinAlgError:
			return None, cv_gain, False
		pred = (By @ coef) @ Bx.T
		u = (y_fill - pred) / np.maximum(sd_2d, 0.5)
		hw = np.where(np.abs(u) <= huber_c, 1.0, huber_c / np.maximum(np.abs(u), 1e-8))
		w = np.where(fit_mask, inv_s2 * hw, 0.0)
	return pred, cv_gain, True


def _apply_veto_post_spline(R_in, sig2, on_ccd, top_idx, knot_step=5.0, lam=5.0,
							dog_thr=3.5, coh_max=0.35, iso_thr=2.2, r_veto=4,
							huber_c=2.5, min_cv_gain=0.004):
	"""Apply source-vetoed tight 2D post-spline to elevated frames."""
	R_out = R_in.copy()
	ny, nx = R_in.shape[1:]
	By, Bx, P_pen = build_separable_2d_spline(ny, nx, knot_step=knot_step, lam=lam)
	n_act = 0
	cv_gains, veto_fracs = [], []
	snap_veto = {}
	for t in top_idx:
		sd_2d = np.sqrt(np.maximum(sig2[t], 0.25))
		ok = on_ccd & np.isfinite(R_in[t]) & np.isfinite(sd_2d)
		z_2d = np.where(ok, R_in[t] / sd_2d, np.nan)
		veto, n_seeds = _compact_source_veto_mask(
			z_2d, ok, dog_thr=dog_thr, coh_max=coh_max, iso_thr=iso_thr, r_veto=r_veto,
		)
		fit_mask = ok & (~veto)
		pred, cvg, active = _fit_2d_spline_huber_cv(
			R_in[t], sd_2d, fit_mask, By, Bx, P_pen,
			huber_c=huber_c, n_iter=3, min_cv_gain=min_cv_gain,
		)
		if active and pred is not None:
			R_out[t] = np.where(ok, R_in[t] - pred, R_in[t])
			n_act += 1
			cv_gains.append(cvg)
			veto_fracs.append(float(np.sum(veto)) / max(int(np.sum(ok)), 1))
		if int(t) in (130, 185):
			snap_veto[int(t)] = dict(veto=veto, n_seeds=n_seeds, cv_gain=round(cvg, 4), active=active)
	diag = dict(
		n_active=n_act,
		n_top=len(top_idx),
		med_cv_gain=round(float(np.median(cv_gains)), 4) if cv_gains else 0.0,
		med_veto_frac=round(float(np.median(veto_fracs)), 4) if veto_fracs else 0.0,
	)
	return R_out, diag, snap_veto


def _run_prod(fd, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		stage2_streamline=True,
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def _run_all_ops(R_prod, st, mjd, top_idx, elev_idx=None):
	"""Run all Option A, Option B, and combined operators on one residual cube."""
	if elev_idx is None:
		elev_idx = _hi_elev_indices(st['B_al'], st['on_ccd'], top_idx)
	res = {}
	diags = {}
	snaps = {}
	for name, kw in [
		('orb_k1_bs', dict(mode='orb_k1_bs')),
		('orb_k5_med', dict(mode='orb_k5_med', k_don=5)),
		('orb_k5_sm', dict(mode='orb_k5_sm', k_don=5, smooth_sig=0.8)),
		('orb_svd3', dict(mode='orb_svd3', svd_k=3)),
	]:
		Ro, dg, sn = _apply_orbit_template(R_prod, st['B_al'], st['sig2'], mjd, st['on_ccd'], elev_idx, **kw)
		res[name], diags[name], snaps[name] = Ro, dg, sn

	for name, ks, lm in [('veto_k6_l15', 6.0, 15.0), ('veto_k5_l5', 5.0, 5.0)]:
		Ro, dg, sn = _apply_veto_post_spline(R_prod, st['sig2'], st['on_ccd'], elev_idx, knot_step=ks, lam=lm)
		res[name], diags[name], snaps[name] = Ro, dg, sn

	Ro_c, dg_c, sn_c = _apply_veto_post_spline(res['orb_svd3'], st['sig2'], st['on_ccd'], elev_idx, knot_step=5.0, lam=5.0)
	res['orb_svd3_veto_k5'], diags['orb_svd3_veto_k5'], snaps['orb_svd3_veto_k5'] = Ro_c, dg_c, sn_c
	return res, diags, snaps


def _null_test(seed=42):
	"""Verify every operator returns active=0 on pure independent Gaussian white noise."""
	rng = np.random.default_rng(seed)
	ny, nx = 90, 90
	T = 60
	on_ccd = np.ones((ny, nx), dtype=bool)
	on_ccd[:2, :] = False
	on_ccd[:, :2] = False
	R_n = rng.standard_normal((T, ny, nx)) * 5.0
	sig2 = np.full((T, ny, nx), 25.0)
	mjd = np.concatenate([np.linspace(0.0, 0.08, 30), np.linspace(13.0, 13.08, 30)])
	sky_prof = np.concatenate([np.linspace(40000.0, 12000.0, 30), np.linspace(40000.0, 12000.0, 30)])
	B_al = sky_prof[:, None, None] * np.ones((1, ny, nx))
	top = np.arange(T, dtype=np.int64)
	st = dict(B_al=B_al, sig2=sig2, on_ccd=on_ccd)
	_, diags, _ = _run_all_ops(R_n, st, mjd, top)
	return {k: v['n_active'] for k, v in diags.items()}


def _frame_psd_rms(R, sig2, on_ccd, sky_al, frames):
	psds, rmss = [], []
	for t in frames:
		sd = np.sqrt(np.maximum(sig2[t], 0.25))
		z = R[t] / sd
		psds.append(round(_fft_peak_ratio(z, sky_al)[0], 2))
		rmss.append(round(float(np.nanmedian(np.abs(z[on_ccd])) * 1.4826), 3))
	return psds, rmss


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_orbit_veto'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(null={}, fields={}, q5={}, ep_tracks={})

	# 1. White-noise NULL test
	print('=== 1. White-noise NULL test ===', flush=True)
	out['null'] = _null_test()
	print('  null_active =', json.dumps(out['null']), flush=True)

	# 2. Full evaluation on S94 326 & S94 331
	print('\n=== 2. Head-to-head on S94 326 & S94 331 (post-2b16a01) ===', flush=True)
	op_order = ['orb_k1_bs', 'orb_k5_med', 'orb_k5_sm', 'orb_svd3', 'veto_k6_l15', 'veto_k5_l5', 'orb_svd3_veto_k5']
	fig_data = {}
	for lbl, ref_t, track_ep in [('s94_326', 130, 2), ('s94_331', 185, 3)]:
		fd = _load_npz_field(cache_dir, lbl)
		R_prod, rc, B, d = _run_prod(fd, n_jobs=n_jobs)
		st = _eval_state(fd, R_prod, B, rc, diag=d)
		st['B_al'] = np.asarray(st['B_al'], dtype=np.float64) if 'B_al' in st else np.asarray(B, dtype=np.float64)
		# Guarantee B_al exists with shape matching R_prod
		if st['B_al'].shape != R_prod.shape:
			st['B_al'] = np.broadcast_to(np.nanmedian(B, axis=(1, 2))[:, None, None], R_prod.shape).copy()
		top = st['top']
		elev = _hi_elev_indices(st['B_al'], st['on_ccd'], top)
		_, ep_meta_dbg = _episode_sky_meta(st['B_al'], fd['mjd'], st['on_ccd'], elev)
		print(f"  [{lbl}] n_elev={len(elev)} episodes={[(e['ep_id'], int(e['frames'][0]), int(e['frames'][-1]), len(e['frames']), e['sign']) for e in ep_meta_dbg]}", flush=True)
		m_base = _metrics(R_prod, st, st['sky_al'])
		sig_ref = np.sqrt(np.maximum(st['sig2'][ref_t], 0.25))
		p_base_t = _fft_peak_ratio(R_prod[ref_t] / sig_ref, st['sky_al'])[0]

		res, diags, snaps = _run_all_ops(R_prod, st, fd['mjd'], top, elev_idx=elev)
		lrec = dict(prod_2b16a01=dict(metrics=m_base, **{f'psd_t{ref_t}': round(p_base_t, 1)}))
		print(f"  [{lbl}] prod_2b16a01 : {m_base['m_d']:.2f}/{m_base['z5d']:.1f}/{m_base['psd']:.0f} (t{ref_t}={p_base_t:.0f})", flush=True)
		for name in op_order:
			mm = _metrics(res[name], st, st['sky_al'])
			pt = _fft_peak_ratio(res[name][ref_t] / sig_ref, st['sky_al'])[0]
			lrec[name] = dict(metrics=mm, **{f'psd_t{ref_t}': round(pt, 1)}, diag=diags[name])
			print(f"  [{lbl}] {name:16s}: {mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (t{ref_t}={pt:.0f}, act={diags[name]['n_active']}/{diags[name]['n_top']})", flush=True)
		out['fields'][lbl] = lrec

		# Episode frame-by-frame track (shows S94 331 Ep3 notch & S94 326 Ep2 decay!)
		_, ep_meta = _episode_sky_meta(st['B_al'], fd['mjd'], st['on_ccd'], elev)
		ep = ep_meta[track_ep]['frames']
		t_min = ((fd['mjd'][ep] - fd['mjd'][ep[0]]) * 1440.0).round(2).tolist()
		tr = dict(t_min=t_min, frames=ep.tolist())
		for tag, arr in [('prod', R_prod), ('orb_k5_sm', res['orb_k5_sm']), ('orb_svd3', res['orb_svd3']), ('veto_k5_l5', res['veto_k5_l5']), ('combo', res['orb_svd3_veto_k5'])]:
			ps, rm = _frame_psd_rms(arr, st['sig2'], st['on_ccd'], st['sky_al'], ep)
			tr[tag] = dict(psd=ps, rms=rm)
		out['ep_tracks'][lbl] = tr

		fig_data[lbl] = dict(
			ref_t=ref_t, sky_ref=float(np.nanmedian(st['B_al'][ref_t][st['on_ccd']])),
			on_ccd=st['on_ccd'], sig_ref=sig_ref,
			imgs=dict(
				prod=R_prod[ref_t], orb_k5_sm=res['orb_k5_sm'][ref_t],
				orb_svd3=res['orb_svd3'][ref_t], veto_k5_l5=res['veto_k5_l5'][ref_t],
				combo=res['orb_svd3_veto_k5'][ref_t],
			),
			labels=dict(
				prod=f"{m_base['m_d']:.2f}/{m_base['z5d']:.1f}/{m_base['psd']:.0f} (t{ref_t}={p_base_t:.0f})",
				orb_k5_sm=f"{lrec['orb_k5_sm']['metrics']['m_d']:.2f}/{lrec['orb_k5_sm']['metrics']['z5d']:.1f}/{lrec['orb_k5_sm']['metrics']['psd']:.0f} (t{ref_t}={lrec['orb_k5_sm'][f'psd_t{ref_t}']:.0f})",
				orb_svd3=f"{lrec['orb_svd3']['metrics']['m_d']:.2f}/{lrec['orb_svd3']['metrics']['z5d']:.1f}/{lrec['orb_svd3']['metrics']['psd']:.0f} (t{ref_t}={lrec['orb_svd3'][f'psd_t{ref_t}']:.0f})",
				veto_k5_l5=f"{lrec['veto_k5_l5']['metrics']['m_d']:.2f}/{lrec['veto_k5_l5']['metrics']['z5d']:.1f}/{lrec['veto_k5_l5']['metrics']['psd']:.0f} (t{ref_t}={lrec['veto_k5_l5'][f'psd_t{ref_t}']:.0f})",
				combo=f"{lrec['orb_svd3_veto_k5']['metrics']['m_d']:.2f}/{lrec['orb_svd3_veto_k5']['metrics']['z5d']:.1f}/{lrec['orb_svd3_veto_k5']['metrics']['psd']:.0f} (t{ref_t}={lrec['orb_svd3_veto_k5'][f'psd_t{ref_t}']:.0f})",
			),
			tpl_svd3=snaps['orb_svd3'].get(ref_t, np.zeros_like(sig_ref)),
			veto_mask=snaps['veto_k5_l5'].get(ref_t, {}).get('veto', np.zeros_like(st['on_ccd'])),
		)

	# 3. Blind canonical Q5 (3 spots x 4 scenarios, reusing R_inj per spot/scenario!)
	print('\n=== 3. Blind canonical Q5 (S94 326 & S94 331, 3 spots x 4 scenarios) ===', flush=True)
	q5_ops = ['orb_k5_med', 'orb_k5_sm', 'orb_svd3', 'veto_k6_l15', 'veto_k5_l5', 'orb_svd3_veto_k5']
	for lbl, ep_idx in [('s94_326', 2), ('s94_331', 3)]:
		fd = _load_npz_field(cache_dir, lbl)
		R0_prod, rc0, B0, d0 = _run_prod(fd, n_jobs=n_jobs)
		st0 = _eval_state(fd, R0_prod, B0, rc0, diag=d0)
		st0['B_al'] = np.asarray(st0['B_al'], dtype=np.float64) if 'B_al' in st0 else np.asarray(B0, dtype=np.float64)
		if st0['B_al'].shape != R0_prod.shape:
			st0['B_al'] = np.broadcast_to(np.nanmedian(B0, axis=(1, 2))[:, None, None], R0_prod.shape).copy()
		T = fd['flux_raw'].shape[0]
		top0 = st0['top']
		elev0 = _hi_elev_indices(st0['B_al'], st0['on_ccd'], top0)
		_, ep_meta0 = _episode_sky_meta(st0['B_al'], fd['mjd'], st0['on_ccd'], elev0)
		ep_ef = ep_meta0[ep_idx]['frames']
		spots = _pick_spots(st0['sky_al'], n_spots=3, min_sep=14.0)
		q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
		post_m = ~np.isin(np.arange(T), q_union)
		st_ef = np.sort(np.intersect1d(top0, np.flatnonzero(post_m)))
		amp_st = np.where(post_m, 200.0, 0.0)
		amp_ep = np.where(np.isin(np.arange(T), ep_ef), 200.0, 0.0)
		pk = int(ep_ef[len(ep_ef) // 2])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)
		mov_ef = ep_ef[:min(8, len(ep_ef))]
		amp_mv = np.where(np.isin(np.arange(T), mov_ef), 200.0, 0.0)

		res0, _, _ = _run_all_ops(R0_prod, st0, fd['mjd'], top0, elev_idx=elev0)
		lrec = {}
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('static_ep_only_200', (0.0, 0.0), amp_ep, ep_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
		]:
			sc_prf = {k: [] for k in ['prod'] + q5_ops}
			sc_ann = {k: [] for k in ['prod'] + q5_ops}
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_p, rci, Bi, di = _run_prod(dict(fd, flux_raw=f_inj), n_jobs=n_jobs)
				sti = _eval_state(dict(fd, flux_raw=f_inj), Ri_p, Bi, rci, diag=di)
				sti['B_al'] = np.asarray(sti['B_al'], dtype=np.float64) if 'B_al' in sti else np.asarray(Bi, dtype=np.float64)
				if sti['B_al'].shape != Ri_p.shape:
					sti['B_al'] = np.broadcast_to(np.nanmedian(Bi, axis=(1, 2))[:, None, None], Ri_p.shape).copy()
				elevi = _hi_elev_indices(sti['B_al'], sti['on_ccd'], sti['top'])
				resi, _, _ = _run_all_ops(Ri_p, sti, fd['mjd'], sti['top'], elev_idx=elevi)
				qp, qa = _q5_canonical_any(Ri_p, R0_prod, fd['prf_2d'], sy, sx, vel, ef, amp_t)
				sc_prf['prod'].append(round(qp, 4))
				sc_ann['prod'].append(round(qa, 4))
				for k in q5_ops:
					qp, qa = _q5_canonical_any(resi[k], res0[k], fd['prf_2d'], sy, sx, vel, ef, amp_t)
					sc_prf[k].append(round(qp, 4))
					sc_ann[k].append(round(qa, 4))
			srec = {}
			p_med = float(np.median(sc_prf['prod']))
			for k in ['prod'] + q5_ops:
				km = float(np.median(sc_prf[k]))
				srec[k] = dict(prf=round(km, 4), delta=round(km - p_med, 4), ann=round(float(np.median(sc_ann[k])), 4), vals=sc_prf[k])
			lrec[scen] = srec
			row = ' '.join(f"{k}:{srec[k]['prf']:.3f}({srec[k]['delta']:+.3f})" for k in ['prod'] + q5_ops)
			print(f"  [{lbl:7s} {scen:18s}] {row}", flush=True)
		out['q5'][lbl] = lrec

	# 4. Diagnostic 300-dpi plots
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.0})

	# Fig 1: 2x5 residual comparison
	fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.9), gridspec_kw={'wspace': 0.34, 'hspace': 0.36, 'top': 0.87, 'bottom': 0.08, 'left': 0.05, 'right': 0.96})
	cols = [
		('prod', r'Prod \texttt{2b16a01}'),
		('orb_k5_sm', r'Opt A1: Orbit $K{=}5$ sm'),
		('orb_svd3', r'Opt A2: Orbit SVD-3'),
		('veto_k5_l5', r'Opt B: Veto $k5\,\lambda5$'),
		('combo', r'A2 + B (SVD-3 + veto)'),
	]
	for ri, lbl in enumerate(('s94_326', 's94_331')):
		fd_i = fig_data[lbl]
		for ci, (key, title) in enumerate(cols):
			ax = axes[ri, ci]
			z = np.where(fd_i['on_ccd'], fd_i['imgs'][key] / fd_i['sig_ref'], np.nan)
			im = ax.imshow(z, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{lbl.upper()} t={fd_i['ref_t']}: {title}\n{fd_i['labels'][key]}", fontsize=7.0, pad=2.5)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
			if ri == 1:
				ax.set_xlabel('Pixel X (px)', fontsize=8.0)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.2)
			if ci == 4:
				cb.set_label(r'Residual ($\sigma$)', fontsize=7.0)
	fig.suptitle(r'Post-\texttt{2b16a01} head-to-head: Orbit-1$\leftrightarrow$Orbit-2 template (Opt A) vs source-vetoed tight spline (Opt B)', y=0.955, fontsize=9.6)
	p_png1 = os.path.join(bench_out, 'fig_s94_orbit_vs_veto_2d.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png1, dpi=300, bbox_inches='tight')
	plt.close(fig)

	# Fig 2: 2x4 diagnostics (template, veto mask, episode PSD track, Q5 dot plot)
	fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), gridspec_kw={'wspace': 0.36, 'hspace': 0.40, 'top': 0.88, 'bottom': 0.09, 'left': 0.055, 'right': 0.96})
	for ri, lbl in enumerate(('s94_326', 's94_331')):
		fd_i = fig_data[lbl]
		tr = out['ep_tracks'][lbl]
		# Col 0: SVD-3 predicted template
		ax = axes[ri, 0]
		zt = np.where(fd_i['on_ccd'], fd_i['tpl_svd3'] / fd_i['sig_ref'], np.nan)
		im = ax.imshow(zt, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
		ax.set_title(f"{lbl.upper()} t={fd_i['ref_t']}: Opt A2 template", fontsize=7.6, pad=2.5)
		ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
		if ri == 1:
			ax.set_xlabel('Pixel X (px)', fontsize=8.0)
		div = make_axes_locatable(ax)
		cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
		cb.ax.tick_params(labelsize=6.2)
		cb.set_label(r'Template ($\sigma$)', fontsize=6.8)

		# Col 1: Opt B veto mask overlaid on prod residual
		ax = axes[ri, 1]
		zp = np.where(fd_i['on_ccd'], fd_i['imgs']['prod'] / fd_i['sig_ref'], np.nan)
		im = ax.imshow(zp, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
		ax.contour(fd_i['veto_mask'].astype(float), levels=[0.5], colors='crimson', linewidths=0.7)
		vf = 100.0 * float(np.sum(fd_i['veto_mask'])) / max(int(np.sum(fd_i['on_ccd'])), 1)
		ax.set_title(f"{lbl.upper()} t={fd_i['ref_t']}: Opt B veto ({vf:.1f}\\%)", fontsize=7.6, pad=2.5)
		if ri == 1:
			ax.set_xlabel('Pixel X (px)', fontsize=8.0)
		div = make_axes_locatable(ax)
		cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
		cb.ax.tick_params(labelsize=6.2)
		cb.set_label(r'Residual ($\sigma$)', fontsize=6.8)

		# Col 2: Episode PSD track
		ax = axes[ri, 2]
		tm = tr['t_min']
		ax.plot(tm, tr['prod']['psd'], color='black', lw=1.2, label=r'\texttt{2b16a01}')
		ax.plot(tm, tr['orb_k5_sm']['psd'], color='royalblue', lw=1.1, ls='--', label=r'Orbit $K{=}5$ sm')
		ax.plot(tm, tr['orb_svd3']['psd'], color='crimson', lw=1.1, label=r'Orbit SVD-3')
		ax.plot(tm, tr['veto_k5_l5']['psd'], color='seagreen', lw=1.0, ls=':', label=r'Veto $k5\,\lambda5$')
		ax.set_yscale('log')
		from matplotlib.ticker import LogLocator
		ax.yaxis.set_minor_locator(LogLocator(subs='all'))
		ep_lbl = 'Ep2' if lbl == 's94_326' else 'Ep3'
		ax.set_title(f"{lbl.upper()} {ep_lbl} FFT peak ratio", fontsize=7.6, pad=2.5)
		ax.set_ylabel('PSD peak ratio', fontsize=7.8)
		if ri == 1:
			ax.set_xlabel('Time from episode start (min)', fontsize=7.8)
		ax.legend(fontsize=6.2, frameon=True, loc='best')

		# Col 3: Q5_PRF comparison
		ax = axes[ri, 3]
		scens = ['static_post_200', 'static_ep_only_200', 'flare_3f_120', 'mover_0p08']
		slbls = ['Static\n(2 orb)', 'Static\n(1 ep)', 'Flare\n(3f)', 'Mover\n(0.08)']
		x0 = np.arange(len(scens))
		for off, k, col_c, mk, ltxt in [
			(-0.24, 'prod', 'black', 'o', r'\texttt{2b16a01}'),
			(-0.08, 'orb_k5_sm', 'royalblue', 's', r'Orbit $K{=}5$'),
			(0.08, 'orb_svd3', 'crimson', '^', r'SVD-3'),
			(0.24, 'veto_k5_l5', 'seagreen', 'D', r'Veto $k5\,\lambda5$'),
		]:
			ys = [out['q5'][lbl][sc][k]['prf'] for sc in scens]
			ax.plot(x0 + off, ys, marker=mk, ms=4.2, ls='none', color=col_c, label=ltxt)
		ax.axhline(1.0, color='gray', lw=0.7, ls=':')
		ax.set_xticks(x0)
		ax.set_xticklabels(slbls, fontsize=6.8)
		ax.set_ylim(-0.05, 1.08)
		ax.set_ylabel(r'Q5\_PRF median', fontsize=7.8)
		ax.set_title(f"{lbl.upper()} blind Q5 recovery", fontsize=7.6, pad=2.5)
		ax.legend(fontsize=6.0, frameon=True, loc='lower left')

	fig.suptitle(r'Diagnostics: matched-orbit template, compact-source veto mask, episode PSD, and blind Q5\_PRF', y=0.955, fontsize=9.4)
	p_png2 = os.path.join(bench_out, 'fig_s94_orbit_veto_diag.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png2, dpi=300, bbox_inches='tight')
	plt.close(fig)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_orbit_and_veto.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"\nDONE elapsed={out['elapsed_s']}s saved={p_json}\n  {p_png1}\n  {p_png2}", flush=True)


if __name__ == '__main__':
	main()

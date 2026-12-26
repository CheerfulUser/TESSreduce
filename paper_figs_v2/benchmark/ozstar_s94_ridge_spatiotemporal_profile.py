"""Build quantitative spatial and temporal profiles of the remaining S94 326 and S94 331
scattered-light ridges across all elevated frames (episodes).

Measures on BOTH pure bleed-isolated Stage-1 residuals AND production `2b16a01`
(bleed-iso + Stage-2 Radon + Stage-2b hollow-donut streamline):
  1. Per-frame sky level B_med(t), ridge RMS (sigma & e-/s), FFT peak ratio, |z|>4% frac.
  2. Consecutive-frame sub-pixel cross-correlation shifts (dy, dx) in px/frame and px/hr,
     plus unshifted r(0,0) vs shifted r(dy,dx) within each contiguous episode.
  3. Perpendicular 1D Hovmoller (space-time) diagrams crossing the strongest ridges:
       - S94 326: slice from (x=20, y=5) to (x=84, y=60) crossing the diagonal twin arcs
       - S94 331: slice from (x=45, y=15) to (x=45, y=82) crossing the horizontal & diagonal arcs
  4. 1D cross-sectional spatial profile (peak/trough amplitude in e-/s, % of sky, sigma,
     FWHM of peak & trough, peak-to-trough separation).
  5. SVD singular value spectrum & cumulative variance within each contiguous episode
     (distinguishes rank-1 static breathing from traveling/shifting ridges).
  6. Cross-episode comparison (are Episode 1 and Episode 2 ridges at the same pixels?).

Writes:
  - ozstar_s94_ridge_profile.json
  - fig_s94_326_ridge_profile.png (2x2, 300 dpi)
  - fig_s94_331_ridge_profile.png (2x2, 300 dpi)
  - fig_s94_326_ridge_episodes_filmstrip.png (filmstrip across Episode 1 & Episode 2!)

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

from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field
from tessreduce.spline_background import (
	_cpu_shift_star_only_and_nan,
	fit_spline_strap_background,
	grow_dynamic_bleed_mask,
)


def _subpixel_shift_corr(a, b, mask, max_shift=20):
	"""Return integer (dy, dx, r_shift), sub-pixel (dy_s, dx_s) via parabolic fit, and r_zero."""
	aa = np.where(mask & np.isfinite(a), a, 0.0)
	bb = np.where(mask & np.isfinite(b), b, 0.0)
	mv = mask & np.isfinite(a) & np.isfinite(b)
	r0 = float(np.corrcoef(a[mv], b[mv])[0, 1]) if int(np.sum(mv)) > 50 else 0.0
	ny, nx = aa.shape
	py, px = ny + 2 * max_shift, nx + 2 * max_shift
	cc = np.fft.irfft2(np.fft.rfft2(bb, s=(py, px)) * np.conj(np.fft.rfft2(aa, s=(py, px))), s=(py, px))
	sub = np.roll(np.roll(cc, max_shift, axis=0), max_shift, axis=1)[:2 * max_shift + 1, :2 * max_shift + 1]
	na, nb = float(np.sqrt(np.sum(aa * aa))), float(np.sqrt(np.sum(bb * bb)))
	if na < 1e-8 or nb < 1e-8:
		return 0, 0, 0.0, 0.0, 0.0, 0.0
	cn = sub / (na * nb)
	iy, ix = np.unravel_index(int(np.argmax(cn)), cn.shape)
	dy, dx = int(iy - max_shift), int(ix - max_shift)
	# Parabolic sub-pixel refinement on 3x1 cross
	dy_s, dx_s = float(dy), float(dx)
	if 0 < iy < cn.shape[0] - 1:
		den = cn[iy - 1, ix] - 2.0 * cn[iy, ix] + cn[iy + 1, ix]
		if abs(den) > 1e-12:
			dy_s += float(np.clip(0.5 * (cn[iy - 1, ix] - cn[iy + 1, ix]) / den, -0.5, 0.5))
	if 0 < ix < cn.shape[1] - 1:
		den = cn[iy, ix - 1] - 2.0 * cn[iy, ix] + cn[iy, ix + 1]
		if abs(den) > 1e-12:
			dx_s += float(np.clip(0.5 * (cn[iy, ix - 1] - cn[iy, ix + 1]) / den, -0.5, 0.5))
	return dy, dx, round(dy_s, 3), round(dx_s, 3), round(float(cn[iy, ix]), 4), round(r0, 4)


def _split_episodes(idx, mjd, max_gap_min=30.0):
	"""Group frame indices into contiguous episodes separated by > max_gap_min."""
	idx = np.sort(np.asarray(idx, dtype=np.int64))
	if len(idx) == 0:
		return []
	eps = [[int(idx[0])]]
	for k in range(1, len(idx)):
		dt_m = (float(mjd[idx[k]]) - float(mjd[idx[k - 1]])) * 1440.0
		if dt_m > max_gap_min:
			eps.append([int(idx[k])])
		else:
			eps[-1].append(int(idx[k]))
	return [np.array(e, dtype=np.int64) for e in eps]


def _fwhm_1d(u, prof, sign=1.0):
	"""Compute FWHM around main extremum of 1D profile."""
	y = sign * prof
	ip = int(np.nanargmax(y))
	pk = float(y[ip])
	if pk <= 0.0:
		return 0.0, float(u[ip]), float(prof[ip])
	half = 0.5 * pk
	l = ip
	while l > 0 and y[l - 1] > half:
		l -= 1
	r = ip
	while r < len(y) - 1 and y[r + 1] > half:
		r += 1
	du = float(u[1] - u[0]) if len(u) > 1 else 1.0
	return round(float((r - l) * du), 2), round(float(u[ip]), 2), round(float(prof[ip]), 2)


def _track_slice_peak(u, prof, half_win=None):
	"""Sub-pixel position of max |prof| or peak within slice (parabolic refine)."""
	y = np.nan_to_num(prof, nan=0.0)
	ip = int(np.argmax(y)) if half_win is None else int(half_win[0] + np.argmax(y[half_win[0]:half_win[1]]))
	pos = float(u[ip])
	if 0 < ip < len(y) - 1:
		den = y[ip - 1] - 2.0 * y[ip] + y[ip + 1]
		if abs(den) > 1e-12:
			du = float(u[1] - u[0])
			pos += float(np.clip(0.5 * (y[ip - 1] - y[ip + 1]) / den, -0.5, 0.5)) * du
	return pos, float(y[ip])


def _analyze_field(lbl, slice_p0, slice_p1, ref_t, out_dir, n_jobs=8):
	fd = _load_npz_field(os.path.join(os.environ['BENCH_IN'], 'suite_cache_t1'), lbl)
	R_p, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		stage2_streamline=True,
	)
	R_p = np.asarray(R_p, dtype=np.float64)
	rc = np.asarray(rc, dtype=np.float64)
	B = np.asarray(B, dtype=np.float64)
	st = _eval_state(fd, R_p, B, rc, diag=d)
	# Also compute pure bleed-isolated Stage-1 residuals so we see original ridge motion too
	bleed_raw = grow_dynamic_bleed_mask(fd['flux_raw'], fd['flux_raw'] - B, sat_thresh=7.2e4)
	R_s1 = _cpu_shift_star_only_and_nan(
		fd['flux_raw'], B, fd['shift'], np.zeros(len(B), dtype=bool),
		n_jobs=n_jobs, isolate_mask_3d=bleed_raw,
	) - rc

	mjd = np.asarray(fd['mjd'], dtype=np.float64)
	sky_1d = np.nanmedian(B, axis=(1, 2))
	sky_m = st['sky_al']
	sig3 = np.sqrt(np.maximum(st['sig2'], 0.25))
	# All elevated frames above 50% of 95th percentile sky (or >= 1000 e-/s), plus top-45
	hi_cut = max(1000.0, 0.25 * float(np.nanpercentile(sky_1d, 98)))
	hi_idx = np.sort(np.flatnonzero(np.isfinite(sky_1d) & (sky_1d >= hi_cut)))
	if len(hi_idx) < 20:
		hi_idx = np.sort(np.argsort(np.nan_to_num(sky_1d, nan=-1e9))[::-1][:40])
	episodes = _split_episodes(hi_idx, mjd, max_gap_min=30.0)
	print(f"\n=== [{lbl}] hi_cut={hi_cut:.0f} e-/s | n_hi={len(hi_idx)} frames | {len(episodes)} episodes: {[ (int(e[0]), int(e[-1]), len(e)) for e in episodes ]} ===", flush=True)

	# Build 1D perpendicular slice coordinates
	x0, y0 = slice_p0
	x1, y1 = slice_p1
	s_len = float(np.hypot(x1 - x0, y1 - y0))
	n_s = int(round(s_len * 2)) + 1
	xs = np.linspace(x0, x1, n_s)
	ys = np.linspace(y0, y1, n_s)
	u_px = np.linspace(0.0, s_len, n_s)

	# Track temporal stats across every frame in each episode
	ep_records = []
	for ei, ep in enumerate(episodes):
		if len(ep) < 2:
			continue
		t_min = (mjd[ep] - float(mjd[ep[0]])) * 1440.0
		b_ep = sky_1d[ep]
		rms_p = []
		rms_s1 = []
		z4_p = []
		psd_p = []
		psd_s1 = []
		hov_p = np.empty((len(ep), n_s), dtype=np.float64)
		hov_s1 = np.empty((len(ep), n_s), dtype=np.float64)
		hov_e = np.empty((len(ep), n_s), dtype=np.float64)
		for k, fi in enumerate(ep):
			zp = R_p[fi] / sig3[fi]
			zs = R_s1[fi] / sig3[fi]
			vp = zp[sky_m & np.isfinite(zp)]
			vs = zs[sky_m & np.isfinite(zs)]
			rms_p.append(round(float(1.4826 * np.median(np.abs(vp - np.median(vp)))), 3) if len(vp) else 0.0)
			rms_s1.append(round(float(1.4826 * np.median(np.abs(vs - np.median(vs)))), 3) if len(vs) else 0.0)
			z4_p.append(round(float(np.mean(np.abs(vp) > 4.0) * 100.0), 2) if len(vp) else 0.0)
			psd_p.append(round(_fft_peak_ratio(zp, sky_m)[0], 1))
			psd_s1.append(round(_fft_peak_ratio(zs, sky_m)[0], 1))
			hov_p[k] = map_coordinates(np.nan_to_num(zp, nan=0.0), [ys, xs], order=1, mode='nearest')
			hov_s1[k] = map_coordinates(np.nan_to_num(zs, nan=0.0), [ys, xs], order=1, mode='nearest')
			hov_e[k] = map_coordinates(np.nan_to_num(R_p[fi], nan=0.0), [ys, xs], order=1, mode='nearest')

		# Consecutive-frame velocity (dy, dx) on Stage-1 AND Production residuals (clipped +/-8 sigma)
		moves_s1, moves_p = [], []
		cum_dy, cum_dx = 0.0, 0.0
		cum_pos = [(0.0, 0.0)]
		for k in range(len(ep) - 1):
			a, b = int(ep[k]), int(ep[k + 1])
			dt_m = (float(mjd[b]) - float(mjd[a])) * 1440.0
			za_s = np.clip(R_s1[a] / sig3[a], -8.0, 8.0)
			zb_s = np.clip(R_s1[b] / sig3[b], -8.0, 8.0)
			dy, dx, dys, dxs, rs, r0 = _subpixel_shift_corr(za_s, zb_s, sky_m, max_shift=16)
			sp_px_hr = float(np.hypot(dys, dxs) / max(dt_m / 60.0, 1e-6))
			moves_s1.append(dict(pair=f'{a}->{b}', dt_min=round(dt_m, 2), dy_s=dys, dx_s=dxs, speed_px_hr=round(sp_px_hr, 2), r_zero=r0, r_shift=rs))
			cum_dy += dys
			cum_dx += dxs
			cum_pos.append((round(cum_dy, 3), round(cum_dx, 3)))

			za_p = np.clip(R_p[a] / sig3[a], -8.0, 8.0)
			zb_p = np.clip(R_p[b] / sig3[b], -8.0, 8.0)
			_, _, dys_p, dxs_p, rs_p, r0_p = _subpixel_shift_corr(za_p, zb_p, sky_m, max_shift=16)
			moves_p.append(dict(pair=f'{a}->{b}', dt_min=round(dt_m, 2), dy_s=dys_p, dx_s=dxs_p, r_zero=r0_p, r_shift=rs_p))

		# Anchor-frame correlation vs lag (how quickly does the ridge pattern decorrelate / move?)
		ipk = int(np.argmax(psd_p))
		anc = int(ep[ipk])
		z_anc = np.clip(R_s1[anc] / sig3[anc], -8.0, 8.0)
		anc_corr = []
		for k, fi in enumerate(ep):
			dt_a = (float(mjd[fi]) - float(mjd[anc])) * 1440.0
			zk = np.clip(R_s1[fi] / sig3[fi], -8.0, 8.0)
			_, _, dys_a, dxs_a, rs_a, r0_a = _subpixel_shift_corr(z_anc, zk, sky_m, max_shift=18)
			anc_corr.append(dict(t=int(fi), dt_min=round(dt_a, 2), dy_s=dys_a, dx_s=dxs_a, r_zero=r0_a, r_shift=rs_a))

		# SVD spectrum of centered episode matrix on sky pixels
		M_p = np.nan_to_num((R_p[ep] / sig3[ep])[:, sky_m], nan=0.0)
		M_p -= np.mean(M_p, axis=0, keepdims=True)
		M_s1 = np.nan_to_num((R_s1[ep] / sig3[ep])[:, sky_m], nan=0.0)
		M_s1 -= np.mean(M_s1, axis=0, keepdims=True)
		# Also uncentered SVD (captures static + breathing mode 1!)
		M_p_raw = np.nan_to_num((R_p[ep] / sig3[ep])[:, sky_m], nan=0.0)
		sv_p = np.linalg.svd(M_p_raw, compute_uv=False)
		ev_p = (sv_p ** 2) / max(float(np.sum(sv_p ** 2)), 1e-12)
		sv_s1 = np.linalg.svd(np.nan_to_num((R_s1[ep] / sig3[ep])[:, sky_m], nan=0.0), compute_uv=False)
		ev_s1 = (sv_s1 ** 2) / max(float(np.sum(sv_s1 ** 2)), 1e-12)

		med_spd = float(np.median([m['speed_px_hr'] for m in moves_s1 if m['r_shift'] > 0.35])) if any(m['r_shift'] > 0.35 for m in moves_s1) else 0.0
		med_r0 = float(np.median([m['r_zero'] for m in moves_s1]))
		med_rs = float(np.median([m['r_shift'] for m in moves_s1]))
		print(f"  Ep{ei} t=[{ep[0]}..{ep[-1]}] ({len(ep)}f, dur={t_min[-1]:.1f}m): sky=[{np.min(b_ep):.0f},{np.max(b_ep):.0f}] | peak_t={ep[ipk]} psd_s1={max(psd_s1):.0f} psd_p={max(psd_p):.0f} | r0_med={med_r0:.3f} rsh_med={med_rs:.3f} spd_med={med_spd:.2f} px/hr | total_shift=({cum_dy:+.2f},{cum_dx:+.2f}) px | SVD_p(top3)={[round(float(x),3) for x in ev_p[:3]]}", flush=True)
		ep_records.append(dict(
			ep_id=ei, frames=ep.tolist(), t_min=[round(float(x), 2) for x in t_min],
			dur_min=round(float(t_min[-1]), 2), sky_med=[round(float(x), 1) for x in b_ep],
			rms_p=rms_p, rms_s1=rms_s1, z4_p=z4_p, psd_p=psd_p, psd_s1=psd_s1,
			anchor_t=anc, anchor_corr=anc_corr,
			moves_s1=moves_s1, moves_p=moves_p, cum_pos=cum_pos,
			med_speed_px_hr=round(med_spd, 2), med_r_zero=round(med_r0, 4), med_r_shift=round(med_rs, 4),
			svd_ev_prod_top6=[round(float(x), 4) for x in ev_p[:6]],
			svd_cum_prod_top6=[round(float(x), 4) for x in np.cumsum(ev_p[:6])],
			svd_ev_s1_top6=[round(float(x), 4) for x in ev_s1[:6]],
			_hov_p=hov_p, _hov_s1=hov_s1, _hov_e=hov_e, _ep=ep, _t_min=t_min,
		))

	# Choose the episode containing ref_t (or strongest PSD_prod episode)
	best_ep = max(ep_records, key=lambda r: max(r['psd_p']) * (1.0 + 0.05 * len(r['frames'])))
	for r in ep_records:
		if int(ref_t) in r['frames']:
			best_ep = r
			break
	if ref_t not in best_ep['frames']:
		ref_t = int(best_ep['anchor_t'])
	k_ref = best_ep['frames'].index(int(ref_t))
	prof_z_p = best_ep['_hov_p'][k_ref]
	prof_z_s1 = best_ep['_hov_s1'][k_ref]
	prof_e_p = best_ep['_hov_e'][k_ref]
	sky_ref = float(sky_1d[ref_t])
	prof_pct_p = 100.0 * prof_e_p / max(sky_ref, 1.0)
	fwhm_pk, u_pk, v_pk = _fwhm_1d(u_px, prof_e_p, sign=1.0)
	fwhm_tr, u_tr, v_tr = _fwhm_1d(u_px, prof_e_p, sign=-1.0)

	# Cross-episode correlation if >= 2 episodes
	cross_ep = []
	for i in range(len(ep_records)):
		for j in range(i + 1, len(ep_records)):
			ti = ep_records[i]['anchor_t']
			tj = ep_records[j]['anchor_t']
			zi = np.clip(R_s1[ti] / sig3[ti], -8.0, 8.0)
			zj = np.clip(R_s1[tj] / sig3[tj], -8.0, 8.0)
			_, _, dys, dxs, rs, r0 = _subpixel_shift_corr(zi, zj, sky_m, max_shift=20)
			cross_ep.append(dict(ep_pair=f'Ep{i}(t={ti})->Ep{j}(t={tj})', dt_days=round(float(mjd[tj] - mjd[ti]), 2), r_zero=r0, dy_s=dys, dx_s=dxs, r_shift=rs))
			print(f"  Cross-episode Ep{i}(t={ti})<->Ep{j}(t={tj}) (dt={mjd[tj]-mjd[ti]:.2f}d): r0={r0:.3f} best=({dys:+.1f},{dxs:+.1f}) r_sh={rs:.3f}", flush=True)

	# Build 2x2 house-style publication figure
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.2})
	fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.0), gridspec_kw={'wspace': 0.34, 'hspace': 0.36, 'top': 0.90, 'bottom': 0.08, 'left': 0.075, 'right': 0.935})

	# Panel (a): residual frame at ref_t with slice line
	ax = axes[0, 0]
	im0 = ax.imshow(np.where(st['on_ccd'], R_p[ref_t] / sig3[ref_t], np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
	ax.plot([x0, x1], [y0, y1], color='royalblue', lw=1.6, ls='--', label='1D slice')
	ax.plot([x0], [y0], 'o', color='royalblue', ms=4.0)
	ax.set_title(rf'{lbl.upper()} $t={ref_t}$ (\texttt{{2b16a01}}, sky={sky_ref:,.0f}\,e$^-$/s)', fontsize=8.4, pad=4)
	ax.set_xlabel('Pixel X (px)', fontsize=8.6)
	ax.set_ylabel('Pixel Y (px)', fontsize=8.6)
	ax.legend(loc='upper right', fontsize=7.2, framealpha=0.8)
	cb0 = fig.colorbar(im0, cax=make_axes_locatable(ax).append_axes('right', size='5%', pad=0.05))
	cb0.set_label(r'Residual ($\sigma$)', fontsize=7.6)
	cb0.ax.tick_params(labelsize=7.0)

	# Panel (b): Hovmoller (space-time) diagram across the strongest episode (Stage-1 so motion is crystal clear!)
	ax = axes[0, 1]
	hov = best_ep['_hov_s1']
	ep_f = best_ep['_ep']
	im1 = ax.imshow(hov, origin='lower', aspect='auto', cmap='cividis', vmin=-6.0, vmax=6.0,
					extent=[u_px[0], u_px[-1], 0, len(ep_f) - 1], interpolation='nearest')
	ax.set_title(rf'Space--time slice (Ep{best_ep["ep_id"]}, $t={ep_f[0]}$--${ep_f[-1]}$, dur={best_ep["dur_min"]:.0f}\,min, S1)', fontsize=8.2, pad=4)
	ax.set_xlabel('Slice position $u$ (px)', fontsize=8.6)
	ax.set_ylabel('Episode frame index', fontsize=8.6)
	cb1 = fig.colorbar(im1, cax=make_axes_locatable(ax).append_axes('right', size='5%', pad=0.05))
	cb1.set_label(r'Residual ($\sigma$)', fontsize=7.6)
	cb1.ax.tick_params(labelsize=7.0)

	# Panel (c): Temporal drift relative to anchor frame (dx, dy) + r_shift & r_zero
	ax = axes[1, 0]
	ac = best_ep['anchor_corr']
	dts = [r['dt_min'] for r in ac]
	dys = [r['dy_s'] for r in ac]
	dxs = [r['dx_s'] for r in ac]
	r0s = [r['r_zero'] for r in ac]
	rss = [r['r_shift'] for r in ac]
	ax.plot(dts, dys, '-o', color='black', ms=2.8, lw=1.1, label=r'$\Delta y$ vs $t_{\mathrm{anc}}$ (px)')
	ax.plot(dts, dxs, '-s', color='royalblue', ms=2.6, lw=1.1, label=r'$\Delta x$ vs $t_{\mathrm{anc}}$ (px)')
	ax.axhline(0.0, color='0.55', lw=0.7, ls=':')
	ax.set_xlabel(rf'Time from anchor $t={best_ep["anchor_t"]}$ (min)', fontsize=8.6)
	ax.set_ylabel('Shift relative to anchor (px)', fontsize=8.6)
	ax.set_title(rf'Measured 2D drift (median speed {best_ep["med_speed_px_hr"]:.1f}\,px/hr)', fontsize=8.4, pad=4)
	ax2 = ax.twinx()
	ax2.plot(dts, r0s, '--', color='0.40', lw=0.9, label=r'$r(0,0)$')
	ax2.plot(dts, rss, ':', color='firebrick', lw=1.0, label=r'$r(\Delta y,\Delta x)$')
	ax2.set_ylabel('Correlation', fontsize=8.2)
	ax2.set_ylim(-0.2, 1.05)
	h1, l1 = ax.get_legend_handles_labels()
	h2, l2 = ax2.get_legend_handles_labels()
	ax.legend(h1 + h2, l1 + l2, loc='lower left', fontsize=6.6, ncol=2, framealpha=0.85)

	# Panel (d): 1D spatial cross-section (e-/s) comparing S1 vs production 2b16a01 + SVD inset text
	ax = axes[1, 1]
	prof_e_s1 = map_coordinates(np.nan_to_num(R_s1[ref_t], nan=0.0), [ys, xs], order=1, mode='nearest')
	ax.plot(u_px, prof_e_s1, color='0.45', lw=1.0, label='Bleed-iso Stage-1')
	ax.plot(u_px, prof_e_p, color='royalblue', lw=1.3, label=r'Production \texttt{2b16a01}')
	ax.axhline(0.0, color='0.6', lw=0.6, ls=':')
	svd_t3 = best_ep['svd_cum_prod_top6'][:3]
	ax.set_title(rf'Cross-section ($t={ref_t}$): pk={v_pk:+.0f} (FWHM {fwhm_pk:.1f}\,px), tr={v_tr:+.0f} (FWHM {fwhm_tr:.1f}\,px)', fontsize=7.6, pad=4)
	ax.set_xlabel('Slice position $u$ (px)', fontsize=8.6)
	ax.set_ylabel(r'Residual flux (e$^-$/s)', fontsize=8.6)
	ax.legend(loc='upper right', fontsize=7.0, framealpha=0.85)
	ax.text(0.03, 0.05, rf'SVD cum.\ var.\ (1--3): {svd_t3[0]:.2f}, {svd_t3[1]:.2f}, {svd_t3[2]:.2f}', transform=ax.transAxes, fontsize=7.0, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.7', alpha=0.85))

	fig.suptitle(rf'{lbl.upper()} ridge spatial \& temporal profile (total Ep{best_ep["ep_id"]} drift: {best_ep["cum_pos"][-1][0]:+.1f}, {best_ep["cum_pos"][-1][1]:+.1f}\,px)', y=0.96, fontsize=9.6)
	p_png = os.path.join(out_dir, f'fig_{lbl}_ridge_profile.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"  saved={p_png}", flush=True)

	# --- Per-pixel temporal waveforms & ACF_t timescale ---
	ep_f = best_ep['_ep']
	t_ep = best_ep['_t_min']
	probe_pts = [(52, 35), (62, 28), (72, 18)] if lbl == 's94_326' else [(45, 62), (65, 48), (78, 39)]
	pw_data = {}
	fig_w, ax_w = plt.subplots(2, 1, figsize=(9.2, 5.4), sharex=True, gridspec_kw={'hspace': 0.24, 'top': 0.89, 'bottom': 0.11, 'left': 0.10, 'right': 0.96})
	cols_w = ['black', 'royalblue', 'firebrick']
	for (px, py), col in zip(probe_pts, cols_w):
		lc_s1 = R_s1[ep_f, py, px]
		lc_p = R_p[ep_f, py, px]
		# Normalize temporal ACF at lags 1, 2, 3, 5 frames
		v = np.nan_to_num(lc_p - np.nanmedian(lc_p), nan=0.0)
		vv = float(np.sum(v * v))
		acfs = {}
		for lg in (1, 2, 3, 5, 10):
			if lg < len(v) and vv > 1e-12:
				acfs[str(lg)] = round(float(np.sum(v[:-lg] * v[lg:]) / vv), 3)
		ax_w[0].plot(t_ep, lc_s1, '-o', color=col, ms=2.4, lw=1.0, label=f'({px}, {py})')
		ax_w[1].plot(t_ep, lc_p, '-o', color=col, ms=2.4, lw=1.0, label=f'({px}, {py})')
		pw_data[f'({px},{py})'] = dict(
			lc_s1=[round(float(x), 1) for x in lc_s1],
			lc_prod=[round(float(x), 1) for x in lc_p],
			p2p_s1=round(float(np.nanmax(lc_s1) - np.nanmin(lc_s1)), 1),
			p2p_prod=round(float(np.nanmax(lc_p) - np.nanmin(lc_p)), 1),
			acf_t=acfs,
		)
	ax_w[0].axhline(0.0, color='0.6', lw=0.6, ls=':')
	ax_w[1].axhline(0.0, color='0.6', lw=0.6, ls=':')
	ax_w[0].set_ylabel(r'Stage-1 flux (e$^-$/s)', fontsize=9.0)
	ax_w[1].set_ylabel(r'\texttt{2b16a01} flux (e$^-$/s)', fontsize=9.0)
	ax_w[1].set_xlabel(rf'Time from Ep{best_ep["ep_id"]} start ($t={ep_f[0]}$, min)', fontsize=9.0)
	ax_w[0].set_title(r'Single-pixel temporal waveforms on ridge (bleed-iso Stage-1 vs production \texttt{2b16a01})', fontsize=8.8, pad=4)
	ax_w[0].legend(loc='best', fontsize=7.6, ncol=3, framealpha=0.85)
	fig_w.suptitle(rf'{lbl.upper()} Ep{best_ep["ep_id"]} ($t={ep_f[0]}$--${ep_f[-1]}$) single-pixel ridge passage waveform', y=0.96, fontsize=9.5)
	p_wf = os.path.join(out_dir, f'fig_{lbl}_pixel_waveforms.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig_w.savefig(p_wf, dpi=300, bbox_inches='tight')
	plt.close(fig_w)
	print(f"  saved={p_wf}", flush=True)

	# Strip internal numpy arrays before JSON dump
	clean_eps = [{k: v for k, v in r.items() if not k.startswith('_')} for r in ep_records]
	return dict(
		label=lbl, slice_p0=list(slice_p0), slice_p1=list(slice_p1), ref_t=int(ref_t),
		sky_ref=round(sky_ref, 1),
		cross_section=dict(
			peak_e=v_pk, peak_pct=round(100.0 * v_pk / max(sky_ref, 1.0), 3), peak_u=u_pk, peak_fwhm_px=fwhm_pk,
			trough_e=v_tr, trough_pct=round(100.0 * v_tr / max(sky_ref, 1.0), 3), trough_u=u_tr, trough_fwhm_px=fwhm_tr,
			peak_trough_sep_px=round(abs(u_pk - u_tr), 2),
		),
		pixel_waveforms=pw_data,
		episodes=clean_eps, cross_episode=cross_ep,
	)


def main():
	t0 = time.perf_counter()
	out_dir = os.environ.get('BENCH_OUT', os.path.join(os.environ.get('BENCH_IN', '.'), 'ozstar_s94_ridge_profile'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	os.makedirs(out_dir, exist_ok=True)
	res = {}
	res['s94_326'] = _analyze_field('s94_326', (20, 5), (84, 60), 130, out_dir, n_jobs=n_jobs)
	res['s94_331'] = _analyze_field('s94_331', (45, 15), (45, 82), 185, out_dir, n_jobs=n_jobs)
	res['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(out_dir, 'ozstar_s94_ridge_profile.json')
	with open(p_json, 'w') as f:
		json.dump(res, f, indent=2)
	print(f"DONE elapsed={res['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

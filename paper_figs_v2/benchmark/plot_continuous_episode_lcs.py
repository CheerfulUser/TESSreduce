"""Render crystal-clear stacked light-curve comparisons from continuous native-cadence
two-orbit Earthshine episode NPZ products (`ep_<field>.npz`).

Layout (1 crisp figure per field, 3 rows x 2 cols, shared y-limits on Default vs Spline+2c):
  - Row 1: Default 2-stage alone (empty sky | real Gaia star)
  - Row 2: Spline+2c alone, EXACT SAME y-limits (empty sky | real Gaia star)
  - Row 3: Direct comparison — zoomed peak-hour overlay (left) | sky spatial MAD vs time (right)
Plus a separate clean 4-field 2D peak residual map figure (`Default` vs `Spline+2c`, identical ±4 sigma).
"""
import os
import shutil
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review', 'continuous_ep_lcs'))
OUT_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review', 'ozstar_s94_diag'))

FIELDS = ['s94_331', 's94_326', 's67_south', 's43_ecl']


def _rms_mad(x):
	v = np.asarray(x, dtype=np.float64)
	v = v[np.isfinite(v)]
	if len(v) < 3:
		return np.nan
	return float(np.sqrt(np.mean(v * v)))


def _std_med(x):
	v = np.asarray(x, dtype=np.float64)
	v = v[np.isfinite(v)]
	if len(v) < 3:
		return np.nan
	return float(np.sqrt(np.mean((v - np.median(v)) ** 2)))


def _clean_ylim(*arrs):
	vals = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrs])
	vals = vals[np.isfinite(vals)]
	if len(vals) < 10:
		return (-100, 100), 0
	# Reject only extreme cliff outliers (>1.5x core 0.5..99.5% span beyond p0.5/p99.5)
	p_lo, p_hi = np.percentile(vals, [0.5, 99.5])
	c_span = max(p_hi - p_lo, 20.0)
	keep = (vals >= p_lo - 1.5 * c_span) & (vals <= p_hi + 1.5 * c_span)
	inliers = vals[keep] if np.any(keep) else vals
	lo, hi = float(np.min(inliers)), float(np.max(inliers))
	span = max(hi - lo, 20.0)
	ylo, yhi = lo - 0.14 * span, hi + 0.14 * span
	n_clip = int(np.sum((vals < ylo) | (vals > yhi)))
	return (ylo, yhi), n_clip


def _break_gaps(t, *ys, max_dt_hr=0.35):
	"""Insert NaN breaks wherever frame spacing exceeds `max_dt_hr` so lines never bridge downlink gaps."""
	t = np.asarray(t, dtype=np.float64)
	if len(t) < 2:
		return (t,) + tuple(np.asarray(y, dtype=np.float64) for y in ys)
	splits = np.flatnonzero(np.diff(t) > float(max_dt_hr)) + 1
	if len(splits) == 0:
		return (t,) + tuple(np.asarray(y, dtype=np.float64) for y in ys)
	out_t = np.insert(t, splits, np.nan)
	out_ys = tuple(np.insert(np.asarray(y, dtype=np.float64), splits, np.nan) for y in ys)
	return (out_t,) + out_ys


def plot_one(lbl):
	p = os.path.join(IN_DIR, f'ep_{lbl}.npz')
	if not os.path.exists(p):
		return None
	z = np.load(p, allow_pickle=True)
	title = str(z['title'])
	mjd = z['mjd'].astype(np.float64)
	mid_gap = int(z['mid_gap'])
	pk2 = int(z['pk2'])
	sky = z['sky_1d'].astype(np.float64)
	spots = z['spots_yx']
	si = int(z['spot_i'])
	sy_sky, sx_sky = int(spots[si][0]), int(spots[si][1])
	lc_sky_d = z['lc_spots_def'][si].astype(np.float64)
	lc_sky_s = z['lc_spots_spl'][si].astype(np.float64)
	smag = float(z['star_mag'])
	sy_st, sx_st = int(z['star_yx'][0]), int(z['star_yx'][1])
	lc_st_d = z['lc_star_def'].astype(np.float64)
	lc_st_s = z['lc_star_spl'].astype(np.float64)
	rms_d = z['rms_t_def'].astype(np.float64)
	rms_s = z['rms_t_spl'].astype(np.float64)
	# Focus on Orbit-2 continuous episode (every single native frame, zero gaps!)
	sl = slice(mid_gap, len(mjd))
	t_hr = (mjd[sl] - float(mjd[pk2])) * 24.0
	sky_d, sky_s = lc_sky_d[sl], lc_sky_s[sl]
	st_d, st_s = lc_st_d[sl], lc_st_s[sl]
	rd, rs = rms_d[sl], rms_s[sl]
	sky_ep = sky[sl]
	common = np.isfinite(sky_d) & np.isfinite(sky_s)
	common_st = np.isfinite(st_d) & np.isfinite(st_s)
	# Only count RMS on common valid frames so comparison is 100% apples-to-apples!
	sky_yl, n_clip_sky = _clean_ylim(sky_s[common], sky_d[common])
	st_yl, n_clip_st = _clean_ylim(st_s[common_st], st_d[common_st])
	n_frames = len(t_hr)
	dt_m = float(np.median(np.diff(np.sort(mjd[sl])))) * 1440.0

	fig, axes = plt.subplots(3, 2, figsize=(12.2, 8.6), gridspec_kw={
		'wspace': 0.22, 'hspace': 0.42, 'top': 0.89, 'bottom': 0.07, 'left': 0.08, 'right': 0.94,
	})

	t_pl, sky_d_pl, sky_s_pl, st_d_pl, st_s_pl, rd_pl, rs_pl, sky_ep_pl = _break_gaps(
		t_hr, sky_d, sky_s, st_d, st_s, rd, rs, sky_ep, max_dt_hr=max(0.35, 3.0 * dt_m / 60.0),
	)

	# Row 1: Default 2-stage ALONE
	ax = axes[0, 0]
	ax.plot(t_pl, sky_d_pl, 'o-', color='royalblue', ms=2.4, lw=0.75, alpha=0.9,
			label=f"Default 2-stage (RMS {_rms_mad(sky_d[common]):.1f})")
	ax.axhline(0.0, color='gray', lw=0.7, ls=':')
	ax.set_ylim(*sky_yl)
	if n_clip_sky:
		w_f = 'frame' if n_clip_sky == 1 else 'frames'
		ax.text(0.02, 0.07, f'({n_clip_sky} cliff {w_f} off-scale)', transform=ax.transAxes, fontsize=8.0, color='royalblue')
	ax.set_title(f'Empty sky $(x={sx_sky}, y={sy_sky})$ — Default 2-stage', fontsize=10.2, pad=4)
	ax.set_ylabel(r'Aperture flux (e$^-$/s)', fontsize=11)
	ax.legend(fontsize=8.5, loc='upper right', frameon=True)
	ax.grid(alpha=0.22)

	ax = axes[0, 1]
	ax.plot(t_pl, st_d_pl, 'o-', color='royalblue', ms=2.4, lw=0.75, alpha=0.9,
			label=f"Default 2-stage ($\\sigma={_std_med(st_d[common_st]):.1f}$, RMS {_rms_mad(st_d[common_st]):.1f})")
	ax.axhline(0.0, color='gray', lw=0.7, ls=':')
	ax.set_ylim(*st_yl)
	if n_clip_st:
		w_f = 'frame' if n_clip_st == 1 else 'frames'
		ax.text(0.02, 0.07, f'({n_clip_st} cliff {w_f} off-scale)', transform=ax.transAxes, fontsize=8.0, color='royalblue')
	ax.set_title(f'Real Gaia star ($G={smag:.1f}$, $x={sx_st}, y={sy_st}$) — Default 2-stage', fontsize=10.2, pad=4)
	ax.legend(fontsize=8.5, loc='upper right', frameon=True)
	ax.grid(alpha=0.22)

	# Row 2: Spline+2c ALONE (IDENTICAL y-limits!)
	ax = axes[1, 0]
	ax.plot(t_pl, sky_s_pl, 'o-', color='black', ms=2.4, lw=0.75, alpha=0.9,
			label=f"Spline+2c (RMS {_rms_mad(sky_s[common]):.1f})")
	ax.axhline(0.0, color='gray', lw=0.7, ls=':')
	ax.set_ylim(*sky_yl)
	ax.set_title(f'Empty sky $(x={sx_sky}, y={sy_sky})$ — Spline+2c (same y-scale)', fontsize=10.2, pad=4)
	ax.set_ylabel(r'Aperture flux (e$^-$/s)', fontsize=11)
	ax.legend(fontsize=8.5, loc='upper right', frameon=True)
	ax.grid(alpha=0.22)

	ax = axes[1, 1]
	ax.plot(t_pl, st_s_pl, 'o-', color='black', ms=2.4, lw=0.75, alpha=0.9,
			label=f"Spline+2c ($\\sigma={_std_med(st_s[common_st]):.1f}$, RMS {_rms_mad(st_s[common_st]):.1f})")
	ax.axhline(0.0, color='gray', lw=0.7, ls=':')
	ax.set_ylim(*st_yl)
	ax.set_title(f'Real Gaia star ($G={smag:.1f}$, $x={sx_st}, y={sy_st}$) — Spline+2c (same y-scale)', fontsize=10.2, pad=4)
	ax.legend(fontsize=8.5, loc='upper right', frameon=True)
	ax.grid(alpha=0.22)

	# Row 3 Left: Peak 3.6-hour zoom overlay (shifts window cleanly when pk2 is at right boundary)
	ax = axes[2, 0]
	z_hi = min(3.0, float(np.nanmax(t_hr)))
	z_lo = min(-0.6, z_hi - 3.6)
	zm = (t_hr >= z_lo) & (t_hr <= z_hi)
	cm_z = zm & common
	tz_pl, szd_pl, szs_pl = _break_gaps(t_hr[zm], sky_d[zm], sky_s[zm], max_dt_hr=max(0.35, 3.0 * dt_m / 60.0))
	ax.plot(tz_pl, szd_pl, 'o-', color='royalblue', ms=2.8, lw=0.9, alpha=0.85,
			label=f"Default sky (RMS {_rms_mad(sky_d[cm_z]):.1f})")
	ax.plot(tz_pl, szs_pl, 'o-', color='black', ms=2.8, lw=0.9, alpha=0.9,
			label=f"Spline+2c sky (RMS {_rms_mad(sky_s[cm_z]):.1f})")
	ax.axhline(0.0, color='gray', lw=0.7, ls=':')
	z_yl, _ = _clean_ylim(sky_s[cm_z], sky_d[cm_z])
	ax.set_ylim(*z_yl)
	ax.set_title(f'Empty sky zoom around peak Earthshine ($t_{{pk}}$ sky={sky[pk2]:.0f}\\,e$^-$\\!/s)', fontsize=10.0, pad=4)
	ax.set_xlabel('Time from Earthshine peak (hr)', fontsize=11)
	ax.set_ylabel(r'Aperture flux (e$^-$/s)', fontsize=11)
	ax.legend(fontsize=8.5, loc='best', frameon=True)
	ax.grid(alpha=0.22)

	# Row 3 Right: Per-frame spatial sky MAD vs time (with sky brightness curve)
	ax = axes[2, 1]
	ax.plot(t_pl, rd_pl, '-', color='royalblue', lw=1.1, label=f"Default MAD (max {np.nanmax(rd[common]):.1f})")
	ax.plot(t_pl, rs_pl, '-', color='black', lw=1.1, label=f"Spline+2c MAD (max {np.nanmax(rs[common]):.1f})")
	r_yl, _ = _clean_ylim(rs[common], rd[common])
	ax.set_ylim(0.0, max(r_yl[1], 5.0))
	ax.set_xlabel('Time from Earthshine peak (hr)', fontsize=11)
	ax.set_ylabel(r'Sky spatial MAD (e$^-$/s)', fontsize=11)
	ax.set_title('Frame-by-frame sky residual noise (every native frame)', fontsize=10.0, pad=4)
	ax2 = ax.twinx()
	ax2.plot(t_pl, sky_ep_pl / 1e3, '-', color='crimson', lw=0.8, alpha=0.55, label=r'Sky ($10^3$\,e$^-$/s)')
	ax2.set_ylabel(r'Sky ($10^3$\,e$^-$/s)', fontsize=10.5, color='crimson')
	ax2.tick_params(axis='y', colors='crimson', labelsize=9.0)
	h1, l1 = ax.get_legend_handles_labels()
	h2, l2 = ax2.get_legend_handles_labels()
	ax.legend(h1 + h2, l1 + l2, fontsize=8.2, loc='upper right', frameon=True)
	ax.grid(alpha=0.22)

	fig.suptitle(
		f'{title} — Continuous Orbit-2 Earthshine Episode ({n_frames} native frames, $\\Delta t={dt_m:.2f}$\\,min, zero subsampling)',
		fontsize=11.6, y=0.955,
	)
	out_png = os.path.join(OUT_DIR, f'fig_ep_lc_{lbl}.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(out_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f'SAVED {out_png}')
	return out_png


def plot_2d_side_by_side():
	avail = [lbl for lbl in FIELDS if os.path.exists(os.path.join(IN_DIR, f'ep_{lbl}.npz'))]
	if not avail:
		return
	fig, axes = plt.subplots(len(avail), 2, figsize=(7.6, 3.3 * len(avail)), gridspec_kw={
		'wspace': 0.28, 'hspace': 0.34, 'top': 0.92, 'bottom': 0.05, 'left': 0.09, 'right': 0.92,
	})
	if len(avail) == 1:
		axes = np.array([axes])
	for r_i, lbl in enumerate(avail):
		z = np.load(os.path.join(IN_DIR, f'ep_{lbl}.npz'), allow_pickle=True)
		title = str(z['title'])
		pk2 = int(z['pk2'])
		sky_pk = float(z['sky_1d'][pk2])
		sig = z['sig_pk2'].astype(np.float64)
		on_ccd = z['on_ccd'].astype(bool)
		m_d = np.where(on_ccd, z['map_def_pk2'].astype(np.float64) / sig, np.nan)
		m_s = np.where(on_ccd, z['map_spl_pk2'].astype(np.float64) / sig, np.nan)
		mad_d = float(np.nanmedian(np.abs(m_d[z['sky_mask'].astype(bool)])) * 1.4826)
		mad_s = float(np.nanmedian(np.abs(m_s[z['sky_mask'].astype(bool)])) * 1.4826)
		for c_i, (arr, name, mv) in enumerate(((m_d, 'Default 2-stage', mad_d), (m_s, 'Spline+2c', mad_s))):
			ax = axes[r_i, c_i]
			im = ax.imshow(arr, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f'{title} — {name} (MAD={mv:.2f}$\\sigma$)', fontsize=8.2, pad=5)
			ax.set_xlabel('Pixel X (px)', fontsize=8.5)
			if c_i == 0:
				ax.set_ylabel(f'Sky={sky_pk:.0f}\\,e$^-$\\!/s\nPixel Y (px)', fontsize=8.5)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.05))
			cb.set_label(r'Residual ($\sigma$)', fontsize=8.0)
	fig.suptitle(r'Peak Earthshine Frame: Default 2-Stage vs Spline+2c ($\pm 4\sigma$ matched scale)', fontsize=11.0, y=0.965)
	out_png = os.path.join(OUT_DIR, 'fig_ep_peak_2d_side_by_side.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(out_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f'SAVED {out_png}')


def main():
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({
		'text.usetex': has_tex,
		'font.family': 'serif',
		'font.size': 9.0,
		'axes.labelsize': 11.0,
		'xtick.labelsize': 9.0,
		'ytick.labelsize': 9.0,
	})
	targets = sys.argv[1:] if len(sys.argv) > 1 else FIELDS
	for lbl in targets:
		plot_one(lbl)
	plot_2d_side_by_side()


if __name__ == '__main__':
	main()

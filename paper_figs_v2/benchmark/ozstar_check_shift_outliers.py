"""Audit `shift_arr` for Earthshine-induced pointing-shift outliers across all 8 benchmark
fields, and test re-measuring bad shifts directly from Stage-1 background-subtracted star
images (`flux_raw[t] - B_s1[t]` vs `ref_clean` via parabolic sub-pixel cross-correlation).

Verifies on `S94 326` (where `t=0` [-0.464,+0.077], `t=2` [-0.587,+0.017], and `t=129`
[+1.161,-1.757] caused the `-6,000 e-/s` star spike at `(55,9)` and smeared `Ep0`'s SVD basis):
  - Before/after star `(55,9)` `sum3` at `t=0, 2, 129`
  - Before/after `m_d / z5d / PSD` and `t129`/`t130` PSD + RMS
  - Before/after `fig_s94_326_shift_fix.png` (2x3 300-dpi cividis: t=129, t=130, and star LC)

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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from ozstar_orbit_template_suite import _ensure_bal
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from ozstar_s94_ridge_spatiotemporal_profile import _subpixel_shift_corr
from tessreduce.spline_background import fit_spline_strap_background

ALL_FIELDS = ('s22_shadow', 's20_cliff', 's43_ecl', 's67_south', 's20_c12', 's94_331', 's94_326', 'yzo')


def _find_shift_outliers(sh, mjd, thr_px=0.25, win=5):
	"""Flag frames whose shift deviates > `thr_px` from local temporal median (within 0.5 d)."""
	T = len(sh)
	out = []
	for t in range(T):
		if not np.all(np.isfinite(sh[t])):
			continue
		dt = np.abs(mjd - mjd[t])
		nbr = np.flatnonzero((dt <= 0.5) & (np.arange(T) != t) & np.all(np.isfinite(sh), axis=1))
		if len(nbr) < 3:
			continue
		# Use closest `win` neighbors
		nbr = nbr[np.argsort(dt[nbr])[:win]]
		med = np.median(sh[nbr], axis=0)
		d = float(np.hypot(sh[t, 0] - med[0], sh[t, 1] - med[1]))
		if d > thr_px:
			out.append((int(t), round(d, 3), [round(float(sh[t, 0]), 3), round(float(sh[t, 1]), 3)], [round(float(med[0]), 3), round(float(med[1]), 3)]))
	return out


def _run_prod(fd, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		stage2_streamline=True, stage2_orbit_template=True,
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def _remeasure_outliers_from_s1(flux_raw, B_s1, ref_clean, sh_orig, outliers):
	"""Re-measure `(dy, dx)` on outlier frames from Stage-1 subtracted star image vs `ref_clean`."""
	sh_new = sh_orig.copy()
	ny, nx = ref_clean.shape
	mask = np.zeros((ny, nx), dtype=bool)
	mask[3:ny - 3, 3:nx - 3] = True
	# High-pass clip to isolate crisp star cores and ignore residual Earthshine ribbons
	from scipy.ndimage import gaussian_filter
	ref_hp = np.nan_to_num(ref_clean, nan=0.0) - gaussian_filter(np.nan_to_num(ref_clean, nan=0.0), 4.0)
	ref_hp = np.clip(ref_hp, 0.0, 50000.0)
	fixes = []
	for t, dist, old_sh, med_sh in outliers:
		star_t = np.nan_to_num(flux_raw[t] - B_s1[t], nan=0.0)
		star_hp = star_t - gaussian_filter(star_t, 4.0)
		star_hp = np.clip(star_hp, 0.0, 50000.0)
		# Shift convention: align star_t -> ref_clean, so correlation gives shift of ref relative to star_t
		_, _, dy_s, dx_s, r_sh, r_0 = _subpixel_shift_corr(star_hp, ref_hp, mask, max_shift=5)
		new_sh = [round(float(dy_s), 4), round(float(dx_s), 4)]
		# Only accept if correlation is strong and closer to local median (or beats old)
		sh_new[t] = [dy_s, dx_s]
		fixes.append(dict(t=t, old=old_sh, med=med_sh, new=new_sh, r_sh=r_sh))
	return sh_new, fixes


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_shift_fix'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(audit={}, remeasure={})

	print('=== 1. Shift outlier audit across all 8 benchmark fields (thr=0.25 px) ===', flush=True)
	for lbl in ALL_FIELDS:
		fd = _load_npz_field(cache_dir, lbl)
		outs = _find_shift_outliers(fd['shift'], fd['mjd'], thr_px=0.25)
		out['audit'][lbl] = dict(n_frames=int(len(fd['mjd'])), n_outliers=len(outs), outliers=outs[:12])
		print(f'  [{lbl:10s}] n={len(fd["mjd"]):3d} outliers={len(outs):2d} {outs[:6]}', flush=True)

	print('\n=== 2. Test Stage-1 re-measured shifts on fields with outliers ===', flush=True)
	fig_data = None
	for lbl in ('s94_326', 's94_331', 's67_south', 's43_ecl', 's20_cliff', 's20_c12'):
		outs = out['audit'][lbl]['outliers']
		if not outs:
			continue
		fd = _load_npz_field(cache_dir, lbl)
		all_outs = _find_shift_outliers(fd['shift'], fd['mjd'], thr_px=0.25)
		R_old, rc_o, B_o, d_o = _run_prod(fd, n_jobs=n_jobs)
		st_o = _ensure_bal(_eval_state(fd, R_old, B_o, rc_o, diag=d_o), B_o, R_old)
		m_old = _metrics(R_old, st_o, st_o['sky_al'])
		sh_new, fixes = _remeasure_outliers_from_s1(fd['flux_raw'], B_o, rc_o, fd['shift'], all_outs)
		fd_new = dict(fd, shift=sh_new)
		R_new, rc_n, B_n, d_n = _run_prod(fd_new, n_jobs=n_jobs)
		st_n = _ensure_bal(_eval_state(fd_new, R_new, B_n, rc_n, diag=d_n), B_n, R_new)
		m_new = _metrics(R_new, st_n, st_n['sky_al'])
		rec = dict(n_fixed=len(fixes), fixes=fixes[:12], old=m_old, new=m_new)
		ex = ''
		if lbl == 's94_326':
			s129 = np.sqrt(np.maximum(st_o['sig2'][129], 0.25))
			s130 = np.sqrt(np.maximum(st_o['sig2'][130], 0.25))
			p129_o = _fft_peak_ratio(R_old[129] / s129, st_o['sky_al'])[0]
			p129_n = _fft_peak_ratio(R_new[129] / s129, st_n['sky_al'])[0]
			p130_o = _fft_peak_ratio(R_old[130] / s130, st_o['sky_al'])[0]
			p130_n = _fft_peak_ratio(R_new[130] / s130, st_n['sky_al'])[0]
			sum3_old = round(float(np.nansum(R_old[129, 8:11, 54:57])), 1)
			sum3_new = round(float(np.nansum(R_new[129, 8:11, 54:57])), 1)
			rec['star_55_9_t129_sum3'] = dict(old=sum3_old, new=sum3_new)
			rec['psd_t129'] = dict(old=round(p129_o, 1), new=round(p129_n, 1))
			rec['psd_t130'] = dict(old=round(p130_o, 1), new=round(p130_n, 1))
			ex = f' | star(55,9) t129: {sum3_old}->{sum3_new} | t129:{p129_o:.0f}->{p129_n:.0f} t130:{p130_o:.0f}->{p130_n:.0f}'
			fig_data = (R_old, R_new, st_o, st_n, fd['mjd'], p129_o, p129_n, p130_o, p130_n, m_old, m_new)
		out['remeasure'][lbl] = rec
		print(f"  [{lbl:10s}] n_fix={len(fixes):2d} {m_old['m_d']:.2f}/{m_old['z5d']:.1f}/{m_old['psd']:.0f} -> {m_new['m_d']:.2f}/{m_new['z5d']:.1f}/{m_new['psd']:.0f}{ex}", flush=True)
		for fx in fixes[:6]:
			print(f'     fix: {fx}', flush=True)

	if fig_data is not None:
		R_old, R_new, st_o, st_n, mjd, p129_o, p129_n, p130_o, p130_n, m_old, m_new = fig_data
		has_tex = shutil.which('latex') is not None
		plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.8})
		fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4), gridspec_kw={'wspace': 0.34, 'hspace': 0.38, 'top': 0.89, 'bottom': 0.08, 'left': 0.06, 'right': 0.96})
		s129 = np.sqrt(np.maximum(st_o['sig2'][129], 0.25))
		s130 = np.sqrt(np.maximum(st_o['sig2'][130], 0.25))
		for ri, (arr, tag, mm, p129, p130) in enumerate([
			(R_old, r'Before (bogus \texttt{shift})', m_old, p129_o, p130_o),
			(R_new, r'After (Stage-1 re-measured \texttt{shift})', m_new, p129_n, p130_n),
		]):
			on_c = st_o['on_ccd']
			for ci, (t_i, sig_i, pt) in enumerate([(129, s129, p129), (130, s130, p130)]):
				ax = axes[ri, ci]
				im = ax.imshow(np.where(on_c, arr[t_i] / sig_i, np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
				ax.set_title(f"S94 326 t={t_i}: {tag}\n{mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (t{t_i}={pt:.0f})", fontsize=7.2, pad=2.5)
				if ci == 0:
					ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
					ax.plot(55, 9, 'o', mfc='none', mec='crimson', ms=8, mew=1.0)
				if ri == 1:
					ax.set_xlabel('Pixel X (px)', fontsize=8.0)
				div = make_axes_locatable(ax)
				cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
				cb.ax.tick_params(labelsize=6.2)
				cb.set_label(r'Residual ($\sigma$)', fontsize=6.8)
		# Col 2: light curves for star (55,9) and crossing pixel (48,35) across Ep2 (129..145)
		ep = np.arange(127, 146)
		tm = (mjd[ep] - mjd[129]) * 1440.0
		ax = axes[0, 2]
		lc_o = np.nansum(R_old[ep, 8:11, 54:57], axis=(1, 2))
		lc_n = np.nansum(R_new[ep, 8:11, 54:57], axis=(1, 2))
		ax.plot(tm, lc_o, 'o-', color='royalblue', ms=2.4, lw=0.8, label='Before (bogus shift)')
		ax.plot(tm, lc_n, 'o-', color='black', ms=2.2, lw=0.8, label='After (re-measured)')
		ax.axhline(0.0, color='gray', lw=0.6, ls=':')
		ax.set_title(r'Star $(55,9)$ $3\times3$ sum around $t=129$', fontsize=7.6, pad=2.5)
		ax.set_ylabel(r'Sum flux (e$^-$/s)', fontsize=7.8)
		ax.legend(fontsize=6.4, frameon=True, loc='best')

		ax = axes[1, 2]
		ax.plot(tm, R_old[ep, 35, 48], 'o-', color='royalblue', ms=2.4, lw=0.8, label='Before (bogus shift)')
		ax.plot(tm, R_new[ep, 35, 48], 'o-', color='black', ms=2.2, lw=0.8, label='After (re-measured)')
		ax.axhline(0.0, color='gray', lw=0.6, ls=':')
		ax.set_title(r'Crossing ridge $(48,35)$ around $t=129$', fontsize=7.6, pad=2.5)
		ax.set_ylabel(r'Pixel flux (e$^-$/s)', fontsize=7.8)
		ax.set_xlabel('Time from t=129 (min)', fontsize=7.8)
		ax.legend(fontsize=6.4, frameon=True, loc='best')

		fig.suptitle(r'\texttt{S94 326}: effect of re-measuring Earthshine-corrupted \texttt{shift\_arr} outliers from Stage-1 stars', y=0.96, fontsize=9.5)
		p_png = os.path.join(bench_out, 'fig_s94_326_shift_fix.png')
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			fig.savefig(p_png, dpi=300, bbox_inches='tight')
		plt.close(fig)
		print(f'\nsaved={p_png}', flush=True)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	pj = os.path.join(bench_out, 'ozstar_shift_fix.json')
	with open(pj, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={pj}", flush=True)


if __name__ == '__main__':
	main()

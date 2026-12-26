"""Fast ozstar forensic diagnostic after Stage-2c (`bc0d355`) targeting four concrete
remaining artifacts observed in the verified 2D maps and light curves:

  1. `S94 326` real Gaia star (G=11.75, x=55, y=9) `-6,000 e-/s` spike at t=129:
     inspect `flux_raw`, `B_s1`, `ref_clean`, `R_2b`, `R_2c`, `shift`, and nearby saturation.
  2. `S94 326 Ep2` crossing overshoot (`t=129..136`, `(50,34)` / `(48,35)`):
     test (a) sub-pixel shift registration of other-orbit basis `U`, (b) pure single-frame
     hollow-donut streamline pass AFTER Stage-2c (zero A->B->A cycle!).
  3. `S43 Ecliptic (40,64)` bright star ring and `S67 South (5,22),(5,82)` fixed residuals:
     inspect raw/ref/shift/Gaia and quantify how much of `S67`'s PSD=82 comes from those 2 spots.
  4. `S20 Cliff` and `S20 C12` 2D residual maps on `bc0d355` (single-orbit frontier).

Outputs:
  - ozstar_forensics_post_2c.json
  - fig_forensics_post_2c.png (2x4 300-dpi cividis diagnostic grid)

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

from ozstar_orbit_template_suite import _ensure_bal
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from ozstar_s94_ridge_spatiotemporal_profile import _subpixel_shift_corr
from tessreduce.spline_background import (
	_fit_tukey_irls_basis,
	_split_episodes_mjd,
	fit_spline_strap_background,
	fit_stage2_donut_streamline,
)


def _run_prod(fd, use_orb=True, stage2=True, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=bool(stage2),
		stage2_mode='radon' if stage2 else 'none',
		stage2_streamline=bool(stage2),
		stage2_orbit_template=bool(use_orb and stage2),
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def _nearby_gaia(gdf, cx, cy, r=6.0):
	hits = []
	for _, row in gdf.iterrows():
		x, y = float(row.get('x', -99)), float(row.get('y', -99))
		m = float(row.get('mag', 99))
		d = float(np.hypot(x - cx, y - cy))
		if d <= r:
			hits.append(dict(x=round(x, 2), y=round(y, 2), mag=round(m, 2), d=round(d, 2)))
	return sorted(hits, key=lambda h: h['d'])[:5]


def _test_shifted_orbit_svd(R_2b, B_al, sig2, bad, ev_mask, mjd, elev, svd_k=6):
	"""Check whether sub-pixel shifting Ep0 basis U onto Ep2 improves S94 326 t=130..136."""
	sky_1d = np.nanmedian(B_al, axis=(1, 2))
	eps = _split_episodes_mjd(elev, mjd, max_gap_min=30.0)
	if len(eps) < 4:
		return {}
	e0, e2 = eps[0], eps[2]
	ny, nx = R_2b.shape[1:]
	sig_all = np.sqrt(np.maximum(sig2, 0.25))
	# Build zero-meaned basis from e0
	R_e0 = np.where((~bad[e0]) & np.isfinite(R_2b[e0]), R_2b[e0], np.nan)
	ctr0 = np.nan_to_num(np.nanmedian(R_e0, axis=0), nan=0.0)
	R0_zm = R_e0 - ctr0[None, :, :]
	X0 = np.nan_to_num(R0_zm, nan=0.0).reshape(len(e0), ny * nx)
	norms0 = np.maximum(np.linalg.norm(X0, axis=1, keepdims=True), 1e-6)
	_, _, vt0 = np.linalg.svd(X0 / norms0, full_matrices=False)
	r_k = min(svd_k, max(1, len(e0) - 3), vt0.shape[0])
	U0 = vt0[:r_k].T.reshape(ny, nx, r_k)

	# Measure best sub-pixel shift between peak frame of Ep0 and peak frame of Ep2
	t_pk0 = int(e0[int(np.argmax(sky_1d[e0]))])
	t_pk2 = int(e2[int(np.argmax(sky_1d[e2]))])
	dy_i, dx_i, dy_s, dx_s, r_sh, r_0 = _subpixel_shift_corr(R_2b[t_pk0], R_2b[t_pk2], ev_mask, max_shift=5)

	# Evaluate unshifted vs shifted U0 across all frames of e2
	out = dict(t_pk0=t_pk0, t_pk2=t_pk2, shift_e0_to_e2=[dy_s, dx_s], r_zero=r_0, r_shift=r_sh, frames={})
	R_unsh = R_2b[e2].copy()
	R_shft = R_2b[e2].copy()
	U0_sh = np.stack([nd_shift(U0[:, :, j], [dy_s, dx_s], order=3, mode='nearest') for j in range(r_k)], axis=2)
	for mode_name, U_use, arr in [('unshifted', U0, R_unsh), ('shifted', U0_sh, R_shft)]:
		Uf = U_use.reshape(ny * nx, r_k)
		for li, fi in enumerate(e2):
			y2d = R_2b[fi]
			sd2d = sig_all[fi]
			ev = (~bad[fi]) & ev_mask & np.isfinite(y2d) & np.isfinite(sd2d)
			n_ev = int(np.sum(ev))
			if n_ev < 150:
				continue
			sc = float(np.median(sd2d[ev])) * np.sqrt(float(n_ev))
			beta, act, _, _ = _fit_tukey_irls_basis(y2d[ev], Uf[ev.ravel()] * sc, sd2d[ev], c=4.685, ridge=1e-3, min_snr=4.0, min_gain=0.004, max_norm=50.0)
			if act:
				pred = (Uf @ (beta * sc)).reshape(ny, nx)
				arr[li] = np.where((~bad[fi]) & np.isfinite(y2d), y2d - pred, y2d)
	# Also compute per-frame shift on the strongest crossing (y=25..55, x=35..65)
	for fi_t in (129, 130, 131, 132, 133, 134, 135):
		li = int(np.flatnonzero(e2 == fi_t)[0])
		s_t = sig_all[fi_t]
		out['frames'][str(fi_t)] = dict(
			rms_2b=round(float(np.nanmedian(np.abs((R_2b[fi_t] / s_t)[ev_mask])) * 1.4826), 3),
			rms_unsh=round(float(np.nanmedian(np.abs((R_unsh[li] / s_t)[ev_mask])) * 1.4826), 3),
			rms_shft=round(float(np.nanmedian(np.abs((R_shft[li] / s_t)[ev_mask])) * 1.4826), 3),
			px_48_35_unsh=round(float(R_unsh[li, 35, 48]), 1),
			px_48_35_shft=round(float(R_shft[li, 35, 48]), 1),
			px_50_34_unsh=round(float(R_unsh[li, 34, 50]), 1),
			px_50_34_shft=round(float(R_shft[li, 34, 50]), 1),
		)
	# Also check if a single-frame donut streamline pass AFTER unshifted Stage-2c cleans t=130 further
	s2_e2 = sig2[e2]
	b_e2 = bad[e2]
	B_post_sl, dg_sl = fit_stage2_donut_streamline(R_unsh, s2_e2, b_e2, ev_mask, ev_mask, np.arange(len(e2), dtype=np.int64))
	R_post_sl = R_unsh - B_post_sl
	li130 = int(np.flatnonzero(e2 == 130)[0])
	out['post_sl_diag'] = dg_sl
	out['t130_psd'] = dict(
		b2b=round(_fft_peak_ratio(R_2b[130] / sig_all[130], ev_mask)[0], 1),
		unsh=round(_fft_peak_ratio(R_unsh[li130] / sig_all[130], ev_mask)[0], 1),
		shft=round(_fft_peak_ratio(R_shft[li130] / sig_all[130], ev_mask)[0], 1),
		unsh_post_sl=round(_fft_peak_ratio(R_post_sl[li130] / sig_all[130], ev_mask)[0], 1),
	)
	out['t130_imgs'] = (R_unsh[li130], R_shft[li130], R_post_sl[li130], sig_all[130])
	return out


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_forensics_2c'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	res = {}

	# 1. S94 326: star (55,9) t=129 spike + Ep2 shifted SVD & post-streamline test
	print('=== 1. S94 326 forensics ===', flush=True)
	fd326 = _load_npz_field(cache_dir, 's94_326')
	R2b_326, rc_326, B_326, d2b_326 = _run_prod(fd326, use_orb=False, n_jobs=n_jobs)
	R2c_326, _, _, d2c_326 = _run_prod(fd326, use_orb=True, n_jobs=n_jobs)
	st326 = _ensure_bal(_eval_state(fd326, R2c_326, B_326, rc_326, diag=d2c_326), B_326, R2c_326)
	star_rows = []
	for t in (0, 1, 2, 128, 129, 130, 131, 132, 133):
		raw_patch = fd326['flux_raw'][t, 6:13, 52:59]
		b_patch = B_326[t, 6:13, 52:59]
		star_rows.append(dict(
			t=t,
			shift=[round(float(fd326['shift'][t, 0]), 3), round(float(fd326['shift'][t, 1]), 3)],
			raw_max=round(float(np.nanmax(raw_patch)), 1),
			raw_ctr=round(float(fd326['flux_raw'][t, 9, 55]), 1),
			b_med_patch=round(float(np.nanmedian(b_patch)), 1),
			r2b_ctr=round(float(R2b_326[t, 9, 55]), 1),
			r2c_ctr=round(float(R2c_326[t, 9, 55]), 1),
			r2c_sum3=round(float(np.nansum(R2c_326[t, 8:11, 54:57])), 1),
			raw_col_max=round(float(np.nanmax(fd326['flux_raw'][t, :, 55])), 1),
		))
	res['s94_326_star_55_9'] = dict(
		ref_ctr=round(float(rc_326[9, 55]), 1),
		nearby_gaia=_nearby_gaia(fd326['gaia_df'], 55, 9, r=6.0),
		frames=star_rows,
	)
	print('  star(55,9) nearby:', res['s94_326_star_55_9']['nearby_gaia'], flush=True)
	for r in star_rows:
		print('   ', r, flush=True)

	# Ep2 shifted SVD & post-SL test
	sky_1d = np.nanmedian(st326['B_al'], axis=(1, 2))
	elev326 = np.sort(np.flatnonzero(np.isfinite(sky_1d) & (sky_1d >= max(1000.0, 0.25 * float(np.nanpercentile(sky_1d, 98))))))
	bad326 = (~np.isfinite(R2b_326)) | (~st326['on_ccd'][None, :, :])
	ev326 = st326['on_ccd'] & (~st326['sat']) & (st326['w_st'] > 0.55)
	sh_test = _test_shifted_orbit_svd(R2b_326, st326['B_al'], st326['sig2'], bad326, ev326, fd326['mjd'], elev326)
	t130_imgs = sh_test.pop('t130_imgs')
	res['s94_326_ep2_shift_test'] = sh_test
	print('  Ep2 shift_e0_to_e2:', sh_test['shift_e0_to_e2'], 'r0->rsh:', sh_test['r_zero'], '->', sh_test['r_shift'], 't130_psd:', sh_test['t130_psd'], flush=True)
	print('  post_sl_diag:', sh_test['post_sl_diag'], flush=True)
	for k, v in sh_test['frames'].items():
		print(f'   t={k}:', v, flush=True)

	# 2. S43 Ecl (40,64) bright star ring
	print('\n=== 2. S43 Ecl (40,64) ring ===', flush=True)
	fd43 = _load_npz_field(cache_dir, 's43_ecl')
	R2c_43, rc_43, B_43, d2c_43 = _run_prod(fd43, use_orb=True, n_jobs=n_jobs)
	st43 = _ensure_bal(_eval_state(fd43, R2c_43, B_43, rc_43, diag=d2c_43), B_43, R2c_43)
	res['s43_star_40_64'] = dict(
		nearby_gaia=_nearby_gaia(fd43['gaia_df'], 40, 64, r=8.0),
		ref_max=round(float(np.nanmax(rc_43[56:72, 32:48])), 1),
		raw_t56_max=round(float(np.nanmax(fd43['flux_raw'][56, 56:72, 32:48])), 1),
		r2c_t56_min=round(float(np.nanmin(R2c_43[56, 56:72, 32:48])), 1),
		r2c_t56_max=round(float(np.nanmax(R2c_43[56, 56:72, 32:48])), 1),
		w_st_ctr=round(float(st43['w_st'][64, 40]), 3),
		sat_ctr=bool(st43['sat'][64, 40]),
	)
	print(' ', res['s43_star_40_64'], flush=True)

	# 3. S67 South (5,22) & (5,82) fixed residuals + PSD mask test
	print('\n=== 3. S67 South (5,22)/(5,82) residuals ===', flush=True)
	fd67 = _load_npz_field(cache_dir, 's67_south')
	R2c_67, rc_67, B_67, d2c_67 = _run_prod(fd67, use_orb=True, n_jobs=n_jobs)
	st67 = _ensure_bal(_eval_state(fd67, R2c_67, B_67, rc_67, diag=d2c_67), B_67, R2c_67)
	m67_all = _metrics(R2c_67, st67, st67['sky_al'])
	sky67_no2 = st67['sky_al'].copy()
	sky67_no2[16:28, :12] = False
	sky67_no2[76:, :12] = False
	m67_no2 = _metrics(R2c_67, st67, sky67_no2)
	sig67_186 = np.sqrt(np.maximum(st67['sig2'][186], 0.25))
	p67_all = _fft_peak_ratio(R2c_67[186] / sig67_186, st67['sky_al'])[0]
	p67_no2 = _fft_peak_ratio(R2c_67[186] / sig67_186, sky67_no2)[0]
	res['s67_south_spots'] = dict(
		spot_5_22=dict(nearby=_nearby_gaia(fd67['gaia_df'], 5, 22, r=8.0), ref_max=round(float(np.nanmax(rc_67[16:28, :12])), 1), raw186_max=round(float(np.nanmax(fd67['flux_raw'][186, 16:28, :12])), 1)),
		spot_5_82=dict(nearby=_nearby_gaia(fd67['gaia_df'], 5, 82, r=8.0), ref_max=round(float(np.nanmax(rc_67[76:, :12])), 1), raw186_max=round(float(np.nanmax(fd67['flux_raw'][186, 76:, :12])), 1)),
		metrics_all=m67_all, metrics_mask_2spots=m67_no2,
		t186_psd_all=round(p67_all, 1), t186_psd_mask_2spots=round(p67_no2, 1),
	)
	print(' ', res['s67_south_spots'], flush=True)

	# 4. S20 Cliff & S20 C12 (single-orbit frontier)
	print('\n=== 4. S20 Cliff & S20 C12 snapshots ===', flush=True)
	snaps_s20 = {}
	for lbl in ('s20_cliff', 's20_c12'):
		fd = _load_npz_field(cache_dir, lbl)
		R2c, rc, B, d2c = _run_prod(fd, use_orb=True, n_jobs=n_jobs)
		st = _ensure_bal(_eval_state(fd, R2c, B, rc, diag=d2c), B, R2c)
		ti = int(st['top'][0])
		sig_ti = np.sqrt(np.maximum(st['sig2'][ti], 0.25))
		mm = _metrics(R2c, st, st['sky_al'])
		snaps_s20[lbl] = (R2c[ti], sig_ti, st['on_ccd'], ti, mm)
		res[lbl] = dict(top0=ti, metrics=mm, span_d=round(float(fd['mjd'][-1] - fd['mjd'][0]), 2))
		print(f'  [{lbl}] top0={ti} span={res[lbl]["span_d"]}d metrics={mm}', flush=True)

	# 5. Diagnostic 2x4 300-dpi figure
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.5})
	fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), gridspec_kw={'wspace': 0.36, 'hspace': 0.38, 'top': 0.88, 'bottom': 0.08, 'left': 0.05, 'right': 0.96})
	panels = [
		(0, 0, t130_imgs[0] / t130_imgs[3], st326['on_ccd'], f"S94 326 t=130 unsh\nPSD={sh_test['t130_psd']['unsh']:.0f}"),
		(0, 1, t130_imgs[1] / t130_imgs[3], st326['on_ccd'], f"S94 326 t=130 shift\nPSD={sh_test['t130_psd']['shft']:.0f}"),
		(0, 2, t130_imgs[2] / t130_imgs[3], st326['on_ccd'], f"S94 326 t=130 +post-SL\nPSD={sh_test['t130_psd']['unsh_post_sl']:.0f}"),
		(0, 3, R2c_326[129] / np.sqrt(np.maximum(st326['sig2'][129], 0.25)), st326['on_ccd'], "S94 326 t=129 (edge)\nstar (55,9) spike"),
		(1, 0, R2c_43[56] / np.sqrt(np.maximum(st43['sig2'][56], 0.25)), st43['on_ccd'], "S43 ECL t=56\nring at (40,64)"),
		(1, 1, R2c_67[186] / sig67_186, st67['on_ccd'], f"S67 South t=186\nPSD={p67_all:.0f} (mask2={p67_no2:.0f})"),
		(1, 2, snaps_s20['s20_cliff'][0] / snaps_s20['s20_cliff'][1], snaps_s20['s20_cliff'][2], f"S20 Cliff t={snaps_s20['s20_cliff'][3]}\n{snaps_s20['s20_cliff'][4]['m_d']:.2f}/{snaps_s20['s20_cliff'][4]['z5d']:.1f}/{snaps_s20['s20_cliff'][4]['psd']:.0f}"),
		(1, 3, snaps_s20['s20_c12'][0] / snaps_s20['s20_c12'][1], snaps_s20['s20_c12'][2], f"S20 C12 t={snaps_s20['s20_c12'][3]}\n{snaps_s20['s20_c12'][4]['m_d']:.2f}/{snaps_s20['s20_c12'][4]['z5d']:.1f}/{snaps_s20['s20_c12'][4]['psd']:.0f}"),
	]
	for ri, ci, z, on_c, ttl in panels:
		ax = axes[ri, ci]
		im = ax.imshow(np.where(on_c, z, np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
		ax.set_title(ttl, fontsize=7.2, pad=2.5)
		if ci == 0:
			ax.set_ylabel('Pixel Y (px)', fontsize=7.8)
		if ri == 1:
			ax.set_xlabel('Pixel X (px)', fontsize=7.8)
		div = make_axes_locatable(ax)
		cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
		cb.ax.tick_params(labelsize=6.0)
		if ci == 3:
			cb.set_label(r'Residual ($\sigma$)', fontsize=6.8)
	# Mark inspected star spots
	axes[0, 3].plot(55, 9, 'o', mfc='none', mec='crimson', ms=8, mew=1.0)
	axes[1, 0].plot(40, 64, 'o', mfc='none', mec='crimson', ms=10, mew=1.0)
	axes[1, 1].plot([5, 5], [22, 82], 'o', mfc='none', mec='crimson', ms=8, mew=1.0)
	fig.suptitle(r'Post-Stage-2c forensics: \texttt{S94 326} shift/post-SL, star-ring origins, and single-orbit \texttt{S20}', y=0.955, fontsize=9.6)
	p_png = os.path.join(bench_out, 'fig_forensics_post_2c.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)

	res['elapsed_s'] = round(time.perf_counter() - t0, 2)
	pj = os.path.join(bench_out, 'ozstar_forensics_post_2c.json')
	with open(pj, 'w') as f:
		json.dump(res, f, indent=2)
	print(f"\nDONE elapsed={res['elapsed_s']}s saved={pj}\n  {p_png}", flush=True)


if __name__ == '__main__':
	main()

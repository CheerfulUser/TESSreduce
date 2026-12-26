"""End-to-end ozstar verification of integrated `refine_shift_outliers=True` inside
`fit_spline_strap_background` across all 8 benchmark fields (`off [bc0d355] -> on`).

Outputs:
  - ozstar_verify_shift_fix_prod.json
  - fig_final_prod_all_fixes_verified.png (2x3 300-dpi cividis: S94 326 t=129/130, S94 331 t=0)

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
from tessreduce.spline_background import fit_spline_strap_background

ALL_FIELDS = ('s22_shadow', 's20_cliff', 's43_ecl', 's67_south', 's20_c12', 's94_331', 's94_326', 'yzo')


def _run_prod(fd, refine_sh=True, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		stage2_streamline=True, stage2_orbit_template=True,
		refine_shift_outliers=bool(refine_sh),
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_verify_shift_prod'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(fields={})
	snaps = {}

	print('=== Production 8-field comparison (refine_shift_outliers OFF [bc0d355] vs ON) ===', flush=True)
	for lbl in ALL_FIELDS:
		fd = _load_npz_field(cache_dir, lbl)
		R_o, rc_o, B_o, d_o = _run_prod(fd, refine_sh=False, n_jobs=n_jobs)
		R_n, rc_n, B_n, d_n = _run_prod(fd, refine_sh=True, n_jobs=n_jobs)
		st = _ensure_bal(_eval_state(fd, R_n, B_n, rc_n, diag=d_n), B_n, R_n)
		mo, mn = _metrics(R_o, st, st['sky_al']), _metrics(R_n, st, st['sky_al'])
		nf = int(d_n.get('shift_outliers_fixed', 0))
		ff = d_n.get('shift_outlier_frames', [])
		rec = dict(off=mo, on=mn, shift_outliers_fixed=nf, shift_outlier_frames=ff)
		ex = ''
		if lbl == 's94_326':
			s129 = np.sqrt(np.maximum(st['sig2'][129], 0.25))
			s130 = np.sqrt(np.maximum(st['sig2'][130], 0.25))
			p129_o = _fft_peak_ratio(R_o[129] / s129, st['sky_al'])[0]
			p129_n = _fft_peak_ratio(R_n[129] / s129, st['sky_al'])[0]
			p130_o = _fft_peak_ratio(R_o[130] / s130, st['sky_al'])[0]
			p130_n = _fft_peak_ratio(R_n[130] / s130, st['sky_al'])[0]
			sum3_o = round(float(np.nansum(R_o[129, 8:11, 54:57])), 1)
			sum3_n = round(float(np.nansum(R_n[129, 8:11, 54:57])), 1)
			rec['star_55_9_t129_sum3'] = dict(off=sum3_o, on=sum3_n)
			rec['psd_t129'] = dict(off=round(p129_o, 1), on=round(p129_n, 1))
			rec['psd_t130'] = dict(off=round(p130_o, 1), on=round(p130_n, 1))
			ex = f' | star129:{sum3_o}->{sum3_n} t129:{p129_o:.0f}->{p129_n:.0f} t130:{p130_o:.0f}->{p130_n:.0f}'
			snaps['326_129'] = (R_o[129] / s129, R_n[129] / s129, st['on_ccd'], p129_o, p129_n, mo, mn)
			snaps['326_130'] = (R_o[130] / s130, R_n[130] / s130, st['on_ccd'], p130_o, p130_n, mo, mn)
		elif lbl == 's94_331':
			s0 = np.sqrt(np.maximum(st['sig2'][0], 0.25))
			p0_o = _fft_peak_ratio(R_o[0] / s0, st['sky_al'])[0]
			p0_n = _fft_peak_ratio(R_n[0] / s0, st['sky_al'])[0]
			rec['psd_t0'] = dict(off=round(p0_o, 1), on=round(p0_n, 1))
			ex = f' | t0:{p0_o:.0f}->{p0_n:.0f}'
			snaps['331_0'] = (R_o[0] / s0, R_n[0] / s0, st['on_ccd'], p0_o, p0_n, mo, mn)
		out['fields'][lbl] = rec
		print(f"  [{lbl:10s}] off={mo['m_d']:.2f}/{mo['z5d']:.1f}/{mo['psd']:.0f} -> on={mn['m_d']:.2f}/{mn['z5d']:.1f}/{mn['psd']:.0f} (sh_fix={nf} {ff[:8]}){ex}", flush=True)

	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.8})
	fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.2), gridspec_kw={'wspace': 0.34, 'hspace': 0.38, 'top': 0.89, 'bottom': 0.08, 'left': 0.06, 'right': 0.95})
	for ci, (key, title_f) in enumerate([('326_129', 'S94 326 t=129'), ('326_130', 'S94 326 t=130'), ('331_0', 'S94 331 t=0')]):
		zo, zn, on_c, po, pn, mo, mn = snaps[key]
		for ri, (z, pt, mm, tag) in enumerate([(zo, po, mo, r'Before (\texttt{bc0d355})'), (zn, pn, mn, r'After (+\texttt{refine\_shift\_outliers})')]):
			ax = axes[ri, ci]
			im = ax.imshow(np.where(on_c, z, np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{title_f}: {tag}\n{mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (PSD={pt:.0f})", fontsize=7.2, pad=2.5)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
				ax.plot(55, 9, 'o', mfc='none', mec='crimson', ms=8, mew=1.0)
			if ri == 1:
				ax.set_xlabel('Pixel X (px)', fontsize=8.0)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.2)
			if ci == 2:
				cb.set_label(r'Residual ($\sigma$)', fontsize=6.8)
	fig.suptitle(r'Integrated production verification: Stage-1b shift-outlier repair + Stage-2c \texttt{orbit\_svd}', y=0.96, fontsize=9.6)
	p_png = os.path.join(bench_out, 'fig_final_prod_all_fixes_verified.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	pj = os.path.join(bench_out, 'ozstar_verify_shift_fix_prod.json')
	with open(pj, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={pj}\n  {p_png}", flush=True)


if __name__ == '__main__':
	main()

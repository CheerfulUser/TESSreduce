"""End-to-end ozstar verification of production bleed-isolated order=5 shift inside
`fit_spline_strap_background` across all 8 benchmark fields + blind Q5 on S94 331 & S67 South.

Compares `isolate_mask_3d` (new production default) vs `order=5` without bleed isolation
on S94 331 t=185 (full 90x90 + comb zoom) in a 300-dpi 2x2 cividis figure.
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

from ozstar_s94_bleed_and_radon_sweep import _dual_q5, _inject_prf_raw, _pick_spots
from ozstar_s94_motion_poly2_prnu import _eval_state, _load_npz_field, _metrics
from tessreduce.spline_background import (
	_cpu_shift_star_only_and_nan,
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


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_verify_bleed'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(fields={}, q5={})

	print('=== 1. Production fit_spline_strap_background across 8 fields ===', flush=True)
	for lbl in ('s22_shadow', 's20_cliff', 's43_ecl', 's67_south', 's20_c12', 's94_331', 's94_326', 'yzo'):
		ts = time.perf_counter()
		fd = _load_npz_field(cache_dir, lbl)
		R, rc, B, d = _run_prod(fd, n_jobs=n_jobs)
		st = _eval_state(fd, R, B, rc, diag=d)
		m = _metrics(R, st, st['sky_al'])
		n_bf = int(d.get('n_dyn_bleed_frames', 0))
		n_act = int(d.get('stage2_diag', {}).get('radon', {}).get('n_active_frames', 0))
		dt = round(time.perf_counter() - ts, 1)
		out['fields'][lbl] = dict(metrics=m, n_dyn_bleed_frames=n_bf, n_radon_active=n_act, runtime_s=dt)
		print(f"  [{lbl:10s}] {m['m_d']:.2f}/{m['z5d']:.1f}/{m['psd']:.0f} (bleed_fr={n_bf:3d}, rad_act={n_act:3d}) {dt}s", flush=True)

		if lbl == 's94_331':
			# Compare full production output vs un-isolated Stage-1 reference on comb region
			R_s1_noiso = _cpu_shift_star_only_and_nan(fd['flux_raw'], B, fd['shift'], np.zeros(len(B), dtype=bool), n_jobs=n_jobs, isolate_mask_3d=None) - rc
			m_no = _metrics(R_s1_noiso, st, st['sky_al'])
			comb_no = [round(float(v), 1) for v in np.nanmedian(R_s1_noiso[st['top'], 75:88, 14:29], axis=(0, 1))]
			comb_pr = [round(float(v), 1) for v in np.nanmedian(R[st['top'], 75:88, 14:29], axis=(0, 1))]
			out['fields'][lbl]['comb_cols_noiso_s1'] = comb_no
			out['fields'][lbl]['comb_cols_prod'] = comb_pr
			print(f"    comb noiso_s1: {comb_no}", flush=True)
			print(f"    comb prod    : {comb_pr}", flush=True)
			has_tex = shutil.which('latex') is not None
			plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.0})
			fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2), gridspec_kw={'wspace': 0.34, 'hspace': 0.34, 'top': 0.90, 'bottom': 0.07, 'left': 0.09, 'right': 0.92})
			ti = 185
			sig_ti = np.sqrt(np.maximum(st['sig2'][ti], 0.25))
			for ri, (sl, slx, ttl_r) in enumerate([
				(slice(None), slice(None), 'Full 90x90'),
				(slice(68, 90), slice(10, 34), 'Comb zoom (y=68..89, x=10..33)'),
			]):
				for ci, (Rc, tag, mm) in enumerate([
					(R_s1_noiso, r'Un-isolated \texttt{order=5} (S1)', m_no),
					(R, r'Production \texttt{bkg-3d-precision}', m),
				]):
					ax = axes[ri, ci]
					im = ax.imshow(np.where(st['on_ccd'], Rc[ti] / sig_ti, np.nan)[sl, slx], origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
					ax.set_title(f"{ttl_r}: {tag}\n{mm['m_d']:.2f} / {mm['z5d']:.1f} / {mm['psd']:.0f}", fontsize=7.8, pad=3.0)
					if ci == 0:
						ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
					if ri == 1:
						ax.set_xlabel('Pixel X (px)', fontsize=8.0)
					div = make_axes_locatable(ax)
					cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
					cb.ax.tick_params(labelsize=6.6)
					cb.set_label(r'Residual ($\sigma$)', fontsize=7.0)
			fig.suptitle(r'S94 331 ($t=185$): production bleed-isolated \texttt{order=5} shift + Stage-2 Radon', y=0.96, fontsize=9.1)
			p_png = os.path.join(bench_out, 'fig_prod_s94_331_bleed_verified.png')
			with warnings.catch_warnings():
				warnings.simplefilter('ignore')
				fig.savefig(p_png, dpi=300, bbox_inches='tight')
			plt.close(fig)
			print(f"    saved={p_png}", flush=True)

	print('\n=== 2. Blind Q5_PRF / Q5_ann on S94 331 & S67 South (3 spots each) ===', flush=True)
	for lbl in ('s94_331', 's67_south'):
		fd = _load_npz_field(cache_dir, lbl)
		R0, rc0, B0, d0 = _run_prod(fd, n_jobs=n_jobs)
		st = _eval_state(fd, R0, B0, rc0, diag=d0)
		T = fd['flux_raw'].shape[0]
		spots = _pick_spots(st['sky_al'], n_spots=3, min_sep=14.0)
		q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
		post_m = ~np.isin(np.arange(T), q_union)
		st_ef = np.sort(np.intersect1d(st['top'], np.flatnonzero(post_m)))
		amp_st = np.where(post_m, 200.0, 0.0)
		pk = int(st_ef[len(st_ef) // 2])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)
		lrec = {}
		for scen, amp_t, ef in [('static_post_200', amp_st, st_ef), ('flare_3f_120', amp_fl, fl_ef)]:
			prfs, anns = [], []
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, t0=int(ef[0]))
				Ri, _, _, _ = _run_prod(dict(fd, flux_raw=f_inj), n_jobs=n_jobs)
				qp, qa = _dual_q5(Ri, R0, fd['prf_2d'], sy, sx, (0.0, 0.0), ef, amp_t)
				prfs.append(round(qp, 4))
				anns.append(round(qa, 4))
			lrec[scen] = dict(prf_med=round(float(np.median(prfs)), 4), ann_med=round(float(np.median(anns)), 4), prf_vals=prfs, ann_vals=anns)
			print(f"  [{lbl:9s} {scen:15s}] Q5_PRF={lrec[scen]['prf_med']:.4f} {prfs} | Q5_ann={lrec[scen]['ann_med']:.4f}", flush=True)
		out['q5'][lbl] = lrec

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_verify_bleed_fix.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

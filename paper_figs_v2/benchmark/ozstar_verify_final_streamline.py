"""End-to-end ozstar verification of integrated Stage-2b hollow-donut streamline
(`stage2_streamline=True`, `don_c4_lin`) + bleed-isolated `order=5` shift across all 8
benchmark fields, plus 2x3 300-dpi cividis residual figure (`S94 326 t=130`, `S94 331 t=185`).

Also verifies canonical blind Q5_PRF / Q5_ann on S94 326 and S94 331 comparing
`stage2_streamline=False` vs `stage2_streamline=True` (`static_post_200`, `flare_3f_120`, `mover_0p08`).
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

from ozstar_s94_arc_removal import _pick_spots
from ozstar_s94_arc_removal_v2 import _q5_canonical_any
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from tessreduce.spline_background import (
	_cpu_shift_star_only_and_nan,
	fit_spline_strap_background,
	quiet_ref_indices,
)


def _run_prod_sl(fd, use_sl=True, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		stage2_streamline=bool(use_sl),
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_verify_final'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(fields={}, q5={})
	snaps = {}

	print('=== 1. Production 8-field comparison (streamline OFF vs ON) ===', flush=True)
	for lbl in ('s22_shadow', 's20_cliff', 's43_ecl', 's67_south', 's20_c12', 's94_331', 's94_326', 'yzo'):
		fd = _load_npz_field(cache_dir, lbl)
		t_a = time.perf_counter()
		R_off, rc_o, B_o, d_o = _run_prod_sl(fd, use_sl=False, n_jobs=n_jobs)
		dt_off = round(time.perf_counter() - t_a, 1)
		t_b = time.perf_counter()
		R_on, rc_n, B_n, d_n = _run_prod_sl(fd, use_sl=True, n_jobs=n_jobs)
		dt_on = round(time.perf_counter() - t_b, 1)
		st = _eval_state(fd, R_on, B_n, rc_n, diag=d_n)
		mo, mn = _metrics(R_off, st, st['sky_al']), _metrics(R_on, st, st['sky_al'])
		n_bf = int(d_n.get('dynamic_bleed_frames', 0))
		n_rad = int(d_n.get('stage2_diag', {}).get('radon', {}).get('n_active_frames', 0))
		sl_d = d_n.get('stage2_diag', {}).get('streamline', {})
		rec = dict(off=mo, on=mn, dt_off_s=dt_off, dt_on_s=dt_on, dynamic_bleed_frames=n_bf, n_radon_active=n_rad, streamline_diag=sl_d)
		ex = ''
		if lbl in ('s94_326', 's94_331'):
			ti = 130 if lbl == 's94_326' else 185
			sig_ti = np.sqrt(np.maximum(st['sig2'][ti], 0.25))
			R_s1_noiso = _cpu_shift_star_only_and_nan(fd['flux_raw'], B_n, fd['shift'], np.zeros(len(B_n), dtype=bool), n_jobs=n_jobs, isolate_mask_3d=None) - rc_n
			ms1 = _metrics(R_s1_noiso, st, st['sky_al'])
			ps1 = _fft_peak_ratio(R_s1_noiso[ti] / sig_ti, st['sky_al'])[0]
			po = _fft_peak_ratio(R_off[ti] / sig_ti, st['sky_al'])[0]
			pn = _fft_peak_ratio(R_on[ti] / sig_ti, st['sky_al'])[0]
			rec[f'psd_t{ti}'] = dict(s1_noiso=round(ps1, 1), off=round(po, 1), on=round(pn, 1))
			ex = f" t{ti}:{po:.0f}->{pn:.0f}"
			snaps[lbl] = (
				(R_s1_noiso[ti], sig_ti, st['on_ccd'], ms1, ps1),
				(R_off[ti], sig_ti, st['on_ccd'], mo, po),
				(R_on[ti], sig_ti, st['on_ccd'], mn, pn),
			)
		out['fields'][lbl] = rec
		print(f"  [{lbl:10s}] off={mo['m_d']:.2f}/{mo['z5d']:.1f}/{mo['psd']:.0f} -> on={mn['m_d']:.2f}/{mn['z5d']:.1f}/{mn['psd']:.0f} (bleed={n_bf}, rad={n_rad}, sl={sl_d.get('n_active_frames',0)}, g={sl_d.get('med_gamma',0)}){ex} [{dt_off}s->{dt_on}s]", flush=True)

	# 2x3 visual figure
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.0})
	fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.2), gridspec_kw={'wspace': 0.34, 'hspace': 0.36, 'top': 0.89, 'bottom': 0.07, 'left': 0.07, 'right': 0.94})
	for ri, (lbl, name, tlbl) in enumerate([('s94_326', 'S94 326 t=130', 't130'), ('s94_331', 'S94 331 t=185', 't185')]):
		for ci, ((img, sig_ti, on_c, mm, pt), tag) in enumerate(zip(snaps[lbl], [r'Stage-1 (no bleed iso)', r'Stage-2 Radon (\texttt{33321c6})', r'Radon + donut streamline'])):
			ax = axes[ri, ci]
			im = ax.imshow(np.where(on_c, img / sig_ti, np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{name}: {tag}\n{mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} ({tlbl}={pt:.0f})", fontsize=7.6, pad=3.0)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
			if ri == 1:
				ax.set_xlabel('Pixel X (px)', fontsize=8.0)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.6)
			cb.set_label(r'Residual ($\sigma$)', fontsize=7.0)
	fig.suptitle(r'Production \texttt{bkg-3d-precision}: bleed-isolated shift + Stage-2 Radon + hollow-donut streamline', y=0.96, fontsize=9.1)
	p_png = os.path.join(bench_out, 'fig_final_prod_s94_verified.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"\nsaved={p_png}", flush=True)

	# 2. Blind canonical Q5 on S94 326 & S94 331 (OFF vs ON, 3 spots each)
	print('\n=== 2. Blind canonical Q5 (S94 326 & S94 331, OFF vs ON) ===', flush=True)
	for lbl in ('s94_326', 's94_331'):
		fd = _load_npz_field(cache_dir, lbl)
		R0_off, rc0, B0, d0 = _run_prod_sl(fd, use_sl=False, n_jobs=n_jobs)
		R0_on, _, _, _ = _run_prod_sl(fd, use_sl=True, n_jobs=n_jobs)
		st = _eval_state(fd, R0_on, B0, rc0, diag=d0)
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
		mov_ef = st_ef[:min(8, len(st_ef))]
		amp_mv = np.where(np.isin(np.arange(T), mov_ef), 200.0, 0.0)
		lrec = {}
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
		]:
			po_v, ao_v, pn_v, an_v = [], [], [], []
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_o, _, _, _ = _run_prod_sl(dict(fd, flux_raw=f_inj), use_sl=False, n_jobs=n_jobs)
				Ri_n, _, _, _ = _run_prod_sl(dict(fd, flux_raw=f_inj), use_sl=True, n_jobs=n_jobs)
				qp0, qa0 = _q5_canonical_any(Ri_o, R0_off, fd['prf_2d'], sy, sx, vel, ef, amp_t)
				qp1, qa1 = _q5_canonical_any(Ri_n, R0_on, fd['prf_2d'], sy, sx, vel, ef, amp_t)
				po_v.append(round(qp0, 4))
				ao_v.append(round(qa0, 4))
				pn_v.append(round(qp1, 4))
				an_v.append(round(qa1, 4))
			mo_p, mn_p = round(float(np.median(po_v)), 4), round(float(np.median(pn_v)), 4)
			lrec[scen] = dict(off_prf=mo_p, on_prf=mn_p, delta=round(mn_p - mo_p, 4), off_ann=round(float(np.median(ao_v)), 4), on_ann=round(float(np.median(an_v)), 4), on_vals=pn_v)
			print(f"  [{lbl:7s} {scen:15s}] off={mo_p:.4f} -> on={mn_p:.4f} ({mn_p - mo_p:+.4f}, a={lrec[scen]['on_ann']:.3f})", flush=True)
		out['q5'][lbl] = lrec

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_verify_final_streamline.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

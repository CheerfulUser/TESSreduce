"""Coherence-weighted hollow-donut (r >= 4.5-5 px, clip=4-6) blind-spot RK2 streamline
benchmark pushing S94 326 t=130 below PSD=200 while keeping `|Delta_Q5| ~ 0.000`.

Job 25529604 proved `sl_don_c6` cuts S94 326 t=130 PSD in half (633 -> 317), cuts
`mover_0p08` leak 11x (-0.0649 -> -0.0058), passes NULL=0.000000, and keeps static/flare
at +0.0000..+0.0011 — while capping `g=0.622` because low-coherence sky pixels dragged
down the global scalar `g`.

Scaling the subtracted prediction smoothly by `w_coh = clip((coh - c0) / (c1 - c0), 0, 1)`
suppresses noisy low-coherence pixels (protecting Q5 further!) while letting `g` jump to
~0.90-1.0 on coherent curved caustic arcs.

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

from ozstar_s94_arc_removal import _pick_spots, _run_prod
from ozstar_s94_arc_removal_v2 import _irls_gamma_gate, _q5_canonical_any
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_donut_streamline import _hollow_structure_tensor
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from ozstar_s94_streamline_v3 import _predict_sl
from tessreduce.spline_background import quiet_ref_indices


def _apply_donut_wc(R_in, sig2_in, sky_ok, don_ok, frames, cfg):
	R_out = R_in.copy()
	sig_all = np.sqrt(np.maximum(np.nan_to_num(sig2_in, nan=1.0), 0.25))
	work = R_in.copy()
	n_passes = int(cfg.get('n_passes', 3))
	min_rg = float(cfg.get('min_rel_gain', 0.004))
	c0, c1 = float(cfg.get('wc0', 0.30)), float(cfg.get('wc1', 0.60))
	touched = set()
	gammas = []
	for _ in range(n_passes):
		nxt = work.copy()
		any_p = False
		for fi in frames:
			y = work[fi]
			ok = don_ok & np.isfinite(y)
			ev = sky_ok & np.isfinite(y)
			if int(np.sum(ev)) < 150:
				continue
			sig = sig_all[fi]
			vals = y[ev]
			mad = max(1.4826 * float(np.median(np.abs(vals - np.median(vals)))), 0.25)
			sd = np.maximum(sig, mad)
			ty, tx, coh = _hollow_structure_tensor(
				y / sig, ok,
				r_h_t=cfg['r_h_t'], sigma_g=cfg.get('sigma_g', 1.0),
				sigma_t=cfg['sigma_t'], clip_val=cfg.get('clip_val', 4.0),
			)
			p_raw = _predict_sl(
				y, sd, ok, ty, tx, coh,
				r_h=cfg.get('r_h', 5.0), r_max=cfg['r_max'],
				step=cfg.get('step', 1.0), min_coh=c0,
				max_turn_deg=cfg.get('max_turn_deg', 70.0),
				linear_slope=cfg.get('linear_slope', False),
				slope_ridge=cfg.get('slope_ridge', 1.5),
				s_scale=cfg.get('s_scale', 12.0),
			)
			wc = np.clip((coh - c0) / max(c1 - c0, 1e-6), 0.0, 1.0)
			p = p_raw * wc
			g = _irls_gamma_gate(y, p, sig, sd, ev, min_rel_gain=min_rg)
			if g > 0.0:
				nxt[fi] = np.where(np.isfinite(y), y - g * p, np.nan)
				touched.add(int(fi))
				gammas.append(g)
				any_p = True
		work = nxt
		if not any_p:
			break
	for fi in touched:
		R_out[fi] = work[fi]
	return R_out, dict(n_act=len(touched), med_g=round(float(np.median(gammas)), 3) if gammas else 0.0)


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_s94_donut_wc'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)

	cfgs = [
		('don_c6_wc', dict(r_h_t=5.0, sigma_t=3.5, r_h=5.0, r_max=18.0, clip_val=6.0, wc0=0.30, wc1=0.60, n_passes=3, min_rel_gain=0.004)),
		('don_c4_wc', dict(r_h_t=5.0, sigma_t=3.5, r_h=5.0, r_max=18.0, clip_val=4.0, wc0=0.30, wc1=0.60, n_passes=3, min_rel_gain=0.004)),
		('don_c4_lin', dict(r_h_t=5.0, sigma_t=3.5, r_h=5.0, r_max=18.0, clip_val=4.0, wc0=0.30, wc1=0.60, n_passes=3, min_rel_gain=0.004, linear_slope=True)),
		('don_r4_wc', dict(r_h_t=4.5, sigma_t=3.0, r_h=5.0, r_max=18.0, clip_val=4.0, wc0=0.30, wc1=0.58, n_passes=3, min_rel_gain=0.004)),
		('don_c4_4p', dict(r_h_t=5.0, sigma_t=3.5, r_h=5.0, r_max=18.0, clip_val=4.0, wc0=0.25, wc1=0.55, n_passes=4, min_rel_gain=0.003)),
	]
	out = dict(null_checks={}, fields={}, q5={})

	print('=== 1. White-noise NULL checks ===', flush=True)
	rng = np.random.default_rng(7777)
	Rn = rng.normal(0.0, 1.0, size=(8, 90, 90))
	s2n = np.ones_like(Rn)
	mk = np.ones((90, 90), dtype=bool)
	for tag, kw in cfgs:
		Ro, do = _apply_donut_wc(Rn, s2n, mk, mk, np.arange(8), kw)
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
		print(f"\n[{lbl:9s}] prod={m0['m_d']:.2f}/{m0['z5d']:.1f}/{m0['psd']:.0f}{ex0}", flush=True)
		for tag, kw in cfgs:
			ts = time.perf_counter()
			Rm, dm = _apply_donut_wc(R_p, st['sig2'], sky_ok, don_ok, frames, kw)
			mm = _metrics(Rm, st, sky_ok)
			mm.update(n_act=dm['n_act'], med_g=dm['med_g'], runtime_s=round(time.perf_counter() - ts, 1))
			ex = ''
			if lbl == 's94_326':
				pt = _fft_peak_ratio(Rm[130] / np.sqrt(st['sig2'][130]), sky_ok)[0]
				mm['psd_t130'] = round(pt, 1)
				ex = f" t130={pt:.1f}"
				if tag in ('don_c4_wc', 'don_r4_wc', 'don_c4_4p'):
					snaps[('326', tag)] = (Rm[130], st['sig2'][130], st['on_ccd'], mm, pt)
			elif lbl == 's94_331':
				pt = _fft_peak_ratio(Rm[185] / np.sqrt(st['sig2'][185]), sky_ok)[0]
				mm['psd_t185'] = round(pt, 1)
				ex = f" t185={pt:.1f}"
				if tag in ('don_c4_wc', 'don_r4_wc', 'don_c4_4p'):
					snaps[('331', tag)] = (Rm[185], st['sig2'][185], st['on_ccd'], mm, pt)
			frec[tag] = mm
			print(f"  {tag:11s}: {mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (act={mm['n_act']}/{len(frames)}, g={mm['med_g']}){ex} {mm['runtime_s']}s", flush=True)
		out['fields'][lbl] = frec
		if lbl in ('s94_326', 's94_331'):
			prod_cache[lbl] = (fd, R_p, st, don_ok, sky_ok, frames)

	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.8})
	fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), gridspec_kw={'wspace': 0.30, 'hspace': 0.36, 'top': 0.89, 'bottom': 0.07, 'left': 0.045, 'right': 0.955})
	cols = [('prod', r'\texttt{33321c6}'), ('don_c4_wc', r'\texttt{don\_c4\_wc}'), ('don_r4_wc', r'\texttt{don\_r4\_wc}'), ('don_c4_4p', r'\texttt{don\_c4\_4p}')]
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
	fig.suptitle(r'Coherence-weighted hollow-donut blind-spot streamline on S94 326 \& S94 331', y=0.96, fontsize=9.2)
	p_png = os.path.join(bench_out, 'diag_s94_donut_wc.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"\nsaved={p_png}", flush=True)

	print('\n=== 3. Blind canonical Q5_PRF / Q5_ann (S94 326 & S94 331) ===', flush=True)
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
		for tag, kw in cfgs:
			R0_map[tag], _ = _apply_donut_wc(R0_p, st['sig2'], sky_ok, don_ok, frames, kw)
		lrec = {}
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
		]:
			srec = {k: {'prf': [], 'ann': []} for k in ['prod'] + [t for t, _ in cfgs]}
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_p, _, _, _ = _run_prod(dict(fd, flux_raw=f_inj), n_jobs=n_jobs)
				qp0, qa0 = _q5_canonical_any(Ri_p, R0_map['prod'], fd['prf_2d'], sy, sx, vel, ef, amp_t)
				srec['prod']['prf'].append(round(qp0, 4))
				srec['prod']['ann'].append(round(qa0, 4))
				for tag, kw in cfgs:
					Rim, _ = _apply_donut_wc(Ri_p, st['sig2'], sky_ok, don_ok, frames, kw)
					qp, qa = _q5_canonical_any(Rim, R0_map[tag], fd['prf_2d'], sy, sx, vel, ef, amp_t)
					srec[tag]['prf'].append(round(qp, 4))
					srec[tag]['ann'].append(round(qa, 4))
			lrec[scen] = {k: dict(prf_med=round(float(np.median(v['prf'])), 4), ann_med=round(float(np.median(v['ann'])), 4), prf_vals=v['prf']) for k, v in srec.items()}
			pm = lrec[scen]['prod']['prf_med']
			line = ' | '.join(f"{k}={lrec[scen][k]['prf_med']:.4f}({lrec[scen][k]['prf_med']-pm:+.4f},a{lrec[scen][k]['ann_med']:.3f})" for k in ['prod'] + [t for t, _ in cfgs])
			print(f"  [{lbl:7s} {scen:15s}] {line}", flush=True)
		out['q5'][lbl] = lrec

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_donut_wc.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

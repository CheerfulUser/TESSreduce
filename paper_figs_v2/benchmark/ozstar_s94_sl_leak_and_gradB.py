"""Two focused experiments on ozstar (top of production 33321c6):
  1. Causal diagnosis of why `sl_base` / `sl_t2p5_3p` leaked -0.032 / -0.048 on
     S94 326 `mover_0p08` (splits `Delta_theta`, `Delta_coh`, `Delta_g`, and `Delta_p`
     with `t_hat` fixed vs injected and `g` fixed vs injected).
  2. Test `sl_gradB` (blind-spot RK2 streamline guided STRICTLY by smooth Stage-1
     `grad(B_s1)` — immune to transient self-orientation!) plus `sl_R_lo_g` (fixed/higher
     `min_coh`) across `S94 326` (top-30 + t=130), `S94 331` (top-30 + t=185), `S67 South`,
     `S20 C12`, `YZO`, white-noise NULL, and canonical blind Q5 on `S94 326`.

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

from ozstar_s94_arc_removal import _pick_spots, _run_prod, _structure_tensor
from ozstar_s94_arc_removal_v2 import _irls_gamma_gate, _q5_canonical_any
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from ozstar_s94_streamline_v3 import _predict_sl
from tessreduce.spline_background import quiet_ref_indices


def _apply_sl_cfg(R_in, B_al_in, sig2_in, sky_ok, don_ok, frames, cfg):
	"""Apply iterative blind-spot RK2 streamline with either `grad(B_s1)` or `R` tangent guide."""
	R_out = R_in.copy()
	sig_all = np.sqrt(np.maximum(np.nan_to_num(sig2_in, nan=1.0), 0.25))
	work = R_in.copy()
	n_passes = int(cfg.get('n_passes', 1))
	guide = cfg.get('guide', 'R')
	min_rg = float(cfg.get('min_rel_gain', 0.008))
	touched = set()
	gammas = []
	# Precompute grad(B_s1) tangents once if guide == 'B'
	b_tans = {}
	if guide == 'B':
		for fi in frames:
			ok = don_ok & np.isfinite(B_al_in[fi])
			b_tans[int(fi)] = _structure_tensor(B_al_in[fi], ok, sigma_g=cfg['sigma_g'], sigma_t=cfg['sigma_t'], clip_val=1e9)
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
			if guide == 'B':
				ty, tx, coh = b_tans[int(fi)]
			elif guide == 'B_or_R':
				ty, tx, coh = _structure_tensor(B_al_in[fi], ok, sigma_g=cfg['sigma_g'], sigma_t=cfg['sigma_t'], clip_val=1e9)
			else:
				ty, tx, coh = _structure_tensor(y / sig, ok, sigma_g=cfg['sigma_g'], sigma_t=cfg['sigma_t'], clip_val=25.0)
			p = _predict_sl(
				y, sd, ok, ty, tx, coh,
				r_h=cfg.get('r_h', 5.0), r_max=cfg['r_max'], step=cfg.get('step', 1.0),
				min_coh=cfg['min_coh'], max_turn_deg=cfg['max_turn_deg'],
				linear_slope=cfg.get('linear_slope', False),
				slope_ridge=cfg.get('slope_ridge', 1.5),
				s_scale=cfg.get('s_scale', 12.0),
			)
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
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_s94_sl_gradB'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(leak_diagnosis={}, null_checks={}, fields={}, q5_s94_326={})

	# Load S94 326 once
	fd326 = _load_npz_field(cache_dir, 's94_326')
	R0_326, rc0, B0, d0 = _run_prod(fd326, n_jobs=n_jobs)
	st326 = _eval_state(fd326, R0_326, B0, rc0, diag=d0)
	don326 = st326['on_ccd'] & (~st326['sat']) & (st326['w_st'] > 0.25)
	sky326 = st326['sky_al']
	fr326 = sorted(set(st326['top'].tolist()) | {130})

	# --- 1. Exact causal diagnosis of `mover_0p08` leak on S94 326 ---
	print('=== 1. Causal diagnosis of S94 326 mover_0p08 leak ===', flush=True)
	T = fd326['flux_raw'].shape[0]
	spots = _pick_spots(sky326, n_spots=3, min_sep=14.0)
	q_idx = quiet_ref_indices(fd326['flux_raw'], fd326['mjd'], fd326['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
	q_int = quiet_ref_indices(fd326['flux_raw'], fd326['mjd'], fd326['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
	q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd326['ref_rel'])]))
	post_m = ~np.isin(np.arange(T), q_union)
	st_ef = np.sort(np.intersect1d(st326['top'], np.flatnonzero(post_m)))
	mov_ef = st_ef[:min(8, len(st_ef))]
	amp_mv = np.where(np.isin(np.arange(T), mov_ef), 200.0, 0.0)
	sy0, sx0 = spots[0]
	f_mv = _inject_prf_raw(fd326['flux_raw'], fd326['prf_2d'], sy0, sx0, fd326['shift'], amp_mv, vel_yx=(0.08, 0.0), t0=int(mov_ef[0]))
	Ri_mv, _, Bi_mv, _ = _run_prod(dict(fd326, flux_raw=f_mv), n_jobs=n_jobs)
	# Frame-by-frame split for sl_t2p5_3p single pass
	diag_rows = []
	for fi in mov_ef:
		y0, yi = R0_326[fi], Ri_mv[fi]
		sig = np.sqrt(np.maximum(st326['sig2'][fi], 0.25))
		ok0 = don326 & np.isfinite(y0)
		oki = don326 & np.isfinite(yi)
		ev = sky326 & np.isfinite(y0) & np.isfinite(yi)
		mad0 = max(1.4826 * float(np.median(np.abs(y0[ev] - np.median(y0[ev])))), 0.25)
		madi = max(1.4826 * float(np.median(np.abs(yi[ev] - np.median(yi[ev])))), 0.25)
		sd0, sdi = np.maximum(sig, mad0), np.maximum(sig, madi)
		ty0, tx0, coh0 = _structure_tensor(y0 / sig, ok0, sigma_g=1.0, sigma_t=2.5, clip_val=25.0)
		tyi, txi, cohi = _structure_tensor(yi / sig, oki, sigma_g=1.0, sigma_t=2.5, clip_val=25.0)
		p0 = _predict_sl(y0, sd0, ok0, ty0, tx0, coh0, r_h=5.0, r_max=18.0, min_coh=0.25, max_turn_deg=70.0)
		pi_injt = _predict_sl(yi, sdi, oki, tyi, txi, cohi, r_h=5.0, r_max=18.0, min_coh=0.25, max_turn_deg=70.0)
		pi_fixt = _predict_sl(yi, sdi, oki, ty0, tx0, coh0, r_h=5.0, r_max=18.0, min_coh=0.25, max_turn_deg=70.0)
		g0 = _irls_gamma_gate(y0, p0, sig, sd0, ev, min_rel_gain=0.004)
		gi = _irls_gamma_gate(yi, pi_injt, sig, sdi, ev, min_rel_gain=0.004)
		gif = _irls_gamma_gate(yi, pi_fixt, sig, sdi, ev, min_rel_gain=0.004)
		# Local change at (sy0, sx0)
		yt = int(round(sy0 + 0.08 * (fi - int(mov_ef[0]))))
		d_ang = float(np.degrees(np.arccos(np.clip(abs(ty0[yt, sx0] * tyi[yt, sx0] + tx0[yt, sx0] * txi[yt, sx0]), 0.0, 1.0))))
		row = dict(
			t=int(fi), g0=round(g0, 3), gi=round(gi, 3), g_fixt=round(gif, 3),
			coh0=round(float(coh0[yt, sx0]), 3), cohi=round(float(cohi[yt, sx0]), 3), d_ang_deg=round(d_ang, 1),
			dp_injt_e=round(float(gi * pi_injt[yt, sx0] - g0 * p0[yt, sx0]), 2),
			dp_fixt_e=round(float(gif * pi_fixt[yt, sx0] - g0 * p0[yt, sx0]), 2),
			dp_fixtg_e=round(float(g0 * pi_fixt[yt, sx0] - g0 * p0[yt, sx0]), 2),
			d_inj_raw_e=round(float(yi[yt, sx0] - y0[yt, sx0]), 2),
		)
		diag_rows.append(row)
		print(f"  t={row['t']:3d} g=({row['g0']:.2f}->{row['gi']:.2f}, fixt={row['g_fixt']:.2f}) coh=({row['coh0']:.2f}->{row['cohi']:.2f}, dth={row['d_ang_deg']:.1f}°) dp_injt={row['dp_injt_e']:+.2f} dp_fixt={row['dp_fixt_e']:+.2f} dp_fixtg={row['dp_fixtg_e']:+.2f} dR={row['d_inj_raw_e']:+.1f}", flush=True)
	out['leak_diagnosis'] = dict(spot=[sy0, sx0], mov_ef=mov_ef.tolist(), rows=diag_rows)

	# --- 2. Test grad(B_s1)-guided streamlines vs self-guided ---
	cfgs = [
		('sl_B_1p', dict(guide='B', sigma_g=1.5, sigma_t=3.5, r_h=5.0, r_max=20.0, min_coh=0.20, max_turn_deg=70.0, n_passes=1, min_rel_gain=0.006)),
		('sl_B_3p', dict(guide='B', sigma_g=1.5, sigma_t=3.5, r_h=5.0, r_max=18.0, min_coh=0.15, max_turn_deg=75.0, n_passes=3, min_rel_gain=0.004)),
		('sl_B_lin', dict(guide='B', sigma_g=1.5, sigma_t=3.5, r_h=5.0, r_max=18.0, min_coh=0.15, max_turn_deg=75.0, n_passes=3, min_rel_gain=0.004, linear_slope=True, slope_ridge=1.5, s_scale=12.0)),
		('sl_R_c45', dict(guide='R', sigma_g=1.0, sigma_t=2.5, r_h=5.0, r_max=18.0, min_coh=0.45, max_turn_deg=60.0, n_passes=2, min_rel_gain=0.006)),
	]
	print('\n=== 2. White-noise NULL checks ===', flush=True)
	rng = np.random.default_rng(7777)
	Rn = rng.normal(0.0, 1.0, size=(8, 90, 90))
	Bn = np.zeros_like(Rn)
	s2n = np.ones_like(Rn)
	mk = np.ones((90, 90), dtype=bool)
	for tag, kw in cfgs:
		Ro, do = _apply_sl_cfg(Rn, Bn, s2n, mk, mk, np.arange(8), kw)
		mx = float(np.max(np.abs(Ro - Rn)))
		out['null_checks'][tag] = dict(max_abs=round(mx, 6), n_act=do['n_act'])
		print(f"  NULL {tag:10s}: max_abs={mx:.6f} act={do['n_act']}", flush=True)

	print('\n=== 3. Real fields on top of production 33321c6 ===', flush=True)
	snaps = {}
	for lbl in ('s94_326', 's94_331', 's67_south', 's20_c12', 'yzo'):
		if lbl == 's94_326':
			fd, R_p, st, don_ok, sky_ok, frames = fd326, R0_326, st326, don326, sky326, fr326
		else:
			fd = _load_npz_field(cache_dir, lbl)
			R_p, rc, B, d = _run_prod(fd, n_jobs=n_jobs)
			st = _eval_state(fd, R_p, B, rc, diag=d)
			don_ok = st['on_ccd'] & (~st['sat']) & (st['w_st'] > 0.25)
			sky_ok = st['sky_al']
			frames = sorted(set(st['top'].tolist()) | ({185} if lbl == 's94_331' else set()))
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
			Rm, dm = _apply_sl_cfg(R_p, st['B_al'], st['sig2'], sky_ok, don_ok, frames, kw)
			mm = _metrics(Rm, st, sky_ok)
			mm.update(n_act=dm['n_act'], med_g=dm['med_g'], runtime_s=round(time.perf_counter() - ts, 1))
			ex = ''
			if lbl == 's94_326':
				pt = _fft_peak_ratio(Rm[130] / np.sqrt(st['sig2'][130]), sky_ok)[0]
				mm['psd_t130'] = round(pt, 1)
				ex = f" t130={pt:.1f}"
				if tag in ('sl_B_3p', 'sl_B_lin', 'sl_R_c45'):
					snaps[('326', tag)] = (Rm[130], st['sig2'][130], st['on_ccd'], mm, pt)
			elif lbl == 's94_331':
				pt = _fft_peak_ratio(Rm[185] / np.sqrt(st['sig2'][185]), sky_ok)[0]
				mm['psd_t185'] = round(pt, 1)
				ex = f" t185={pt:.1f}"
				if tag in ('sl_B_3p', 'sl_B_lin', 'sl_R_c45'):
					snaps[('331', tag)] = (Rm[185], st['sig2'][185], st['on_ccd'], mm, pt)
			frec[tag] = mm
			print(f"  {tag:10s}: {mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (act={mm['n_act']}/{len(frames)}, g={mm['med_g']}){ex} {mm['runtime_s']}s", flush=True)
		out['fields'][lbl] = frec

	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.8})
	fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), gridspec_kw={'wspace': 0.30, 'hspace': 0.36, 'top': 0.89, 'bottom': 0.07, 'left': 0.045, 'right': 0.955})
	cols = [('prod', r'\texttt{33321c6}'), ('sl_B_3p', r'\texttt{sl\_B\_3p}'), ('sl_B_lin', r'\texttt{sl\_B\_lin}'), ('sl_R_c45', r'\texttt{sl\_R\_c45}')]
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
	fig.suptitle(r'S94 curved arcs: transient-blind $\nabla B_{s1}$-guided streamline vs high-coherence \texttt{sl\_R}', y=0.96, fontsize=9.2)
	p_png = os.path.join(bench_out, 'diag_s94_sl_gradB.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"\nsaved={p_png}", flush=True)

	# --- 4. Blind canonical Q5 on S94 326 (static, flare, mover) ---
	print('\n=== 4. Blind canonical Q5 on S94 326 ===', flush=True)
	amp_st = np.where(post_m, 200.0, 0.0)
	pk = int(st_ef[len(st_ef) // 2])
	fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
	amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)
	R0_map = {'prod': R0_326}
	for tag, kw in cfgs:
		R0_map[tag], _ = _apply_sl_cfg(R0_326, st326['B_al'], st326['sig2'], sky326, don326, fr326, kw)
	for scen, vel, amp_t, ef in [
		('static_post_200', (0.0, 0.0), amp_st, st_ef),
		('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
		('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
	]:
		srec = {k: {'prf': [], 'ann': []} for k in ['prod'] + [t for t, _ in cfgs]}
		for sy, sx in spots:
			f_inj = _inject_prf_raw(fd326['flux_raw'], fd326['prf_2d'], sy, sx, fd326['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
			Ri_p, _, Bi, _ = _run_prod(dict(fd326, flux_raw=f_inj), n_jobs=n_jobs)
			Bi_al = np.empty_like(Bi)
			from scipy.ndimage import shift as nd_shift
			for fib in fr326:
				Bi_al[fib] = np.maximum(nd_shift(np.maximum(np.nan_to_num(Bi[fib], nan=0.0), 0.0), [float(fd326['shift'][fib, 0]), float(fd326['shift'][fib, 1])], mode='nearest', order=1), 0.0)
			qp0, qa0 = _q5_canonical_any(Ri_p, R0_map['prod'], fd326['prf_2d'], sy, sx, vel, ef, amp_t)
			srec['prod']['prf'].append(round(qp0, 4))
			srec['prod']['ann'].append(round(qa0, 4))
			for tag, kw in cfgs:
				Rim, _ = _apply_sl_cfg(Ri_p, Bi_al, st326['sig2'], sky326, don326, fr326, kw)
				qp, qa = _q5_canonical_any(Rim, R0_map[tag], fd326['prf_2d'], sy, sx, vel, ef, amp_t)
				srec[tag]['prf'].append(round(qp, 4))
				srec[tag]['ann'].append(round(qa, 4))
		out['q5_s94_326'][scen] = {k: dict(prf_med=round(float(np.median(v['prf'])), 4), ann_med=round(float(np.median(v['ann'])), 4), prf_vals=v['prf']) for k, v in srec.items()}
		pm = out['q5_s94_326'][scen]['prod']['prf_med']
		print(f"  [{scen:15s}] " + ' | '.join(f"{k}={out['q5_s94_326'][scen][k]['prf_med']:.4f}({out['q5_s94_326'][scen][k]['prf_med']-pm:+.4f},a{out['q5_s94_326'][scen][k]['ann_med']:.3f})" for k in ['prod'] + [t for t, _ in cfgs]), flush=True)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_s94_sl_leak_and_gradB.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

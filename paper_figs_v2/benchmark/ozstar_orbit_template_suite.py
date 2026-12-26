"""Comprehensive ozstar benchmark of Orbit-1 <-> Orbit-2 phase-matched Earthshine
template subtraction (`|dmjd| >= 6.0 d`) on top of production `2b16a01`.

Tests 6 Option-A variants (dropping slow Option B veto-spline which moved S94 326
1.80/4.1/25 -> 1.79/4.0/25, t130: 291 -> 288 and S94 331 1.80/2.1/12 -> 1.79/2.1/12):
  - orb_k1_bs   : single best other-orbit donor matched purely on (sign(dB/dt), B_med)
  - orb_k3_med  : pixelwise median of 3 closest other-orbit donors, Tukey-IRLS gamma
  - orb_k5_med  : pixelwise median of 5 closest other-orbit donors, Tukey-IRLS gamma
  - orb_svd3    : rank-3 SVD subspace of matched other-orbit episode, Tukey-IRLS
  - orb_svd6    : rank-6 SVD subspace of matched other-orbit episode, Tukey-IRLS
  - orb_svd6_k3 : orb_svd6 followed by orb_k3_med (gated)

Also checks:
  1. White-noise NULL test (every variant must give active=0).
  2. All 8 benchmark fields (unmasked full sky incl. straps).
  3. Blind canonical Q5 on S94 326 & S94 331 (3 spots x 4 scenarios):
       - static_post_200     (both orbits -> honest >13 d static transient trade-off)
       - static_ep_only_200  (single episode -> short-duration nova/transient)
       - flare_3f_120        (3-frame flare)
       - mover_0p08          (8-frame moving object)
  4. Saves 3 diagnostic 300-dpi PNGs:
       - fig_s94_orbit_methods_2d.png
       - fig_s94_orbit_diag_and_q5.png
       - fig_orbit_8fields_summary.png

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
from matplotlib.ticker import LogLocator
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
from ozstar_s94_orbit_and_veto_spline import (
	_episode_sky_meta,
	_fit_irls_basis,
	_fit_irls_scalar,
	_frame_psd_rms,
	_hi_elev_indices,
	_run_prod,
)
from tessreduce.spline_background import quiet_ref_indices

ALL_FIELDS = ('s22_shadow', 's20_cliff', 's43_ecl', 's67_south', 's20_c12', 's94_331', 's94_326', 'yzo')
OPS = ('orb_k1_bs', 'orb_k3_med', 'orb_k5_med', 'orb_svd3', 'orb_svd6', 'orb_svd6_k3')


def _ensure_bal(st, B, R):
	st['B_al'] = np.asarray(st['B_al'], dtype=np.float64) if 'B_al' in st else np.asarray(B, dtype=np.float64)
	if st['B_al'].shape != R.shape:
		st['B_al'] = np.broadcast_to(np.nanmedian(B, axis=(1, 2))[:, None, None], R.shape).copy()
	return st


def _apply_orb_variant(R_in, B_al, sig2, mjd, on_ccd, elev_idx, kind='orb_svd3',
					   min_dmjd=6.0, tukey_c=4.685, min_snr=4.0, min_gain=0.004):
	"""Apply one Orbit-1 <-> Orbit-2 phase-matched Earthshine template variant."""
	R_out = R_in.copy()
	sky_med, ep_meta = _episode_sky_meta(B_al, mjd, on_ccd, elev_idx)
	ny, nx = R_in.shape[1:]
	n_act = 0
	gains, gammas, snrs = [], [], []
	snap_tpl = {}

	is_svd = kind.startswith('orb_svd')
	svd_k = int(kind.replace('orb_svd', '')) if is_svd else 0
	k_don = 1 if kind == 'orb_k1_bs' else (3 if kind == 'orb_k3_med' else 5)

	ep_svd = {}
	if is_svd:
		for em in ep_meta:
			e = em['frames']
			if len(e) < max(6, svd_k + 2):
				continue
			X = np.stack([
				np.where(on_ccd & np.isfinite(R_in[t]), R_in[t], 0.0).ravel()
				for t in e
			], axis=0)
			norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
			Xn = X / norms
			try:
				_, _, vt = np.linalg.svd(Xn, full_matrices=False)
			except np.linalg.LinAlgError:
				continue
			r_k = min(svd_k, vt.shape[0])
			ep_svd[em['ep_id']] = vt[:r_k].T.copy()

	# Fallback for fields without >= 6 d separation (report active=0 cleanly!)
	target_set = set(int(i) for i in elev_idx)
	for em in ep_meta:
		cand_eps = [d for d in ep_meta if abs(d['mjd_med'] - em['mjd_med']) >= min_dmjd]
		if not cand_eps:
			continue
		same_sign = [d for d in cand_eps if d['sign'] == em['sign']]
		pool_eps = same_sign if same_sign else cand_eps
		best_ep = min(pool_eps, key=lambda d: abs(float(np.median(d['sky'])) - float(np.median(em['sky']))))
		d_frames = np.concatenate([d['frames'] for d in pool_eps])

		for t in em['frames']:
			if int(t) not in target_set:
				continue
			sd_2d = np.sqrt(np.maximum(sig2[t], 0.25))
			ok = on_ccd & np.isfinite(R_in[t]) & np.isfinite(sd_2d)
			if int(np.sum(ok)) < 100:
				continue
			if is_svd:
				U = ep_svd.get(best_ep['ep_id'])
				if U is None:
					continue
				y = R_in[t][ok]
				sd = sd_2d[ok]
				scale_f = float(np.median(sd)) * np.sqrt(float(np.sum(ok)))
				T_flux = U[ok.ravel(), :] * scale_f
				beta, active, snr, gain = _fit_irls_basis(
					y, T_flux, sd, c=tukey_c, ridge=1e-3,
					min_snr=min_snr, min_gain=min_gain, max_norm=50.0,
				)
				if active:
					pred_2d = (U @ (beta * scale_f)).reshape(ny, nx)
					R_out[t] = np.where(ok, R_in[t] - pred_2d, R_in[t])
					n_act += 1
					gains.append(gain)
					snrs.append(snr)
					gammas.append(float(np.linalg.norm(beta)))
					if int(t) in (130, 185):
						snap_tpl[int(t)] = pred_2d
			else:
				kk = min(k_don, len(d_frames))
				ord_d = np.argsort(np.abs(sky_med[d_frames] - sky_med[t]))[:kk]
				sel = d_frames[ord_d]
				if kk == 1:
					tpl_2d = np.where(np.isfinite(R_in[sel[0]]), R_in[sel[0]], np.nan)
				else:
					with warnings.catch_warnings():
						warnings.simplefilter('ignore')
						tpl_2d = np.nanmedian(R_in[sel], axis=0)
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
					if int(t) in (130, 185):
						snap_tpl[int(t)] = g * tpl_2d

	diag = dict(
		n_active=n_act,
		n_elev=len(elev_idx),
		med_gain=round(float(np.median(gains)), 4) if gains else 0.0,
		med_gamma=round(float(np.median(gammas)), 4) if gammas else 0.0,
		med_snr=round(float(np.median(snrs)), 2) if snrs else 0.0,
	)
	return R_out, diag, snap_tpl


def _run_suite_ops(R_prod, st, mjd, top_idx, elev_idx=None):
	if elev_idx is None:
		elev_idx = _hi_elev_indices(st['B_al'], st['on_ccd'], top_idx)
	res, diags, snaps = {}, {}, {}
	for k in ('orb_k1_bs', 'orb_k3_med', 'orb_k5_med', 'orb_svd3', 'orb_svd6'):
		res[k], diags[k], snaps[k] = _apply_orb_variant(R_prod, st['B_al'], st['sig2'], mjd, st['on_ccd'], elev_idx, kind=k)
	Ro, dg, sn = _apply_orb_variant(res['orb_svd6'], st['B_al'], st['sig2'], mjd, st['on_ccd'], elev_idx, kind='orb_k3_med')
	res['orb_svd6_k3'], diags['orb_svd6_k3'], snaps['orb_svd6_k3'] = Ro, dg, sn
	return res, diags, snaps


def _null_test(seed=42):
	rng = np.random.default_rng(seed)
	ny, nx, T = 90, 90, 60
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
	_, diags, _ = _run_suite_ops(R_n, st, mjd, top, elev_idx=top)
	return {k: v['n_active'] for k, v in diags.items()}


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_orbit_suite'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(null={}, fields={}, ep_tracks={}, q5={})

	print('=== 1. White-noise NULL test ===', flush=True)
	out['null'] = _null_test()
	print('  null_active =', json.dumps(out['null']), flush=True)

	print('\n=== 2. All 8 benchmark fields (post-2b16a01 Option A sweep) ===', flush=True)
	fig_s94 = {}
	for lbl in ALL_FIELDS:
		fd = _load_npz_field(cache_dir, lbl)
		R_prod, rc, B, d = _run_prod(fd, n_jobs=n_jobs)
		st = _ensure_bal(_eval_state(fd, R_prod, B, rc, diag=d), B, R_prod)
		elev = _hi_elev_indices(st['B_al'], st['on_ccd'], st['top'])
		_, ep_meta = _episode_sky_meta(st['B_al'], fd['mjd'], st['on_ccd'], elev)
		m0 = _metrics(R_prod, st, st['sky_al'])
		res, diags, snaps = _run_suite_ops(R_prod, st, fd['mjd'], st['top'], elev_idx=elev)
		rec = dict(
			n_elev=len(elev),
			n_eps=len(ep_meta),
			mjd_span_d=round(float(fd['mjd'][-1] - fd['mjd'][0]), 2),
			prod_2b16a01=m0,
		)
		ex = ''
		if lbl in ('s94_326', 's94_331'):
			ref_t = 130 if lbl == 's94_326' else 185
			sig_r = np.sqrt(np.maximum(st['sig2'][ref_t], 0.25))
			p0 = _fft_peak_ratio(R_prod[ref_t] / sig_r, st['sky_al'])[0]
			rec[f'psd_t{ref_t}_prod'] = round(p0, 1)
			ex = f" t{ref_t}:{p0:.0f}"
		for k in OPS:
			mk = _metrics(res[k], st, st['sky_al'])
			rec[k] = dict(metrics=mk, diag=diags[k])
			if lbl in ('s94_326', 's94_331'):
				ref_t = 130 if lbl == 's94_326' else 185
				sig_r = np.sqrt(np.maximum(st['sig2'][ref_t], 0.25))
				pk = _fft_peak_ratio(res[k][ref_t] / sig_r, st['sky_al'])[0]
				rec[k][f'psd_t{ref_t}'] = round(pk, 1)
		out['fields'][lbl] = rec

		s_k1 = rec['orb_k1_bs']['metrics']
		s_k5 = rec['orb_k5_med']['metrics']
		s_s3 = rec['orb_svd3']['metrics']
		s_s6 = rec['orb_svd6']['metrics']
		s_c = rec['orb_svd6_k3']['metrics']
		if lbl in ('s94_326', 's94_331'):
			ref_t = 130 if lbl == 's94_326' else 185
			ex = (f" | t{ref_t}: p={rec[f'psd_t{ref_t}_prod']:.0f}"
				  f" k1={rec['orb_k1_bs'][f'psd_t{ref_t}']:.0f}"
				  f" k3={rec['orb_k3_med'][f'psd_t{ref_t}']:.0f}"
				  f" k5={rec['orb_k5_med'][f'psd_t{ref_t}']:.0f}"
				  f" s3={rec['orb_svd3'][f'psd_t{ref_t}']:.0f}"
				  f" s6={rec['orb_svd6'][f'psd_t{ref_t}']:.0f}"
				  f" s6k3={rec['orb_svd6_k3'][f'psd_t{ref_t}']:.0f}")
			track_ep = 2 if lbl == 's94_326' else 3
			ep = ep_meta[track_ep]['frames']
			t_min = ((fd['mjd'][ep] - fd['mjd'][ep[0]]) * 1440.0).round(2).tolist()
			tr = dict(t_min=t_min, frames=ep.tolist(), ep_id=track_ep)
			for tag, arr in [('prod', R_prod), ('orb_k1_bs', res['orb_k1_bs']), ('orb_k5_med', res['orb_k5_med']), ('orb_svd3', res['orb_svd3']), ('orb_svd6', res['orb_svd6']), ('orb_svd6_k3', res['orb_svd6_k3'])]:
				ps, rm = _frame_psd_rms(arr, st['sig2'], st['on_ccd'], st['sky_al'], ep)
				tr[tag] = dict(psd=ps, rms=rm)
			out['ep_tracks'][lbl] = tr
			sig_r = np.sqrt(np.maximum(st['sig2'][ref_t], 0.25))
			fig_s94[lbl] = dict(
				ref_t=ref_t, on_ccd=st['on_ccd'], sig_r=sig_r,
				imgs={k: res[k][ref_t] for k in ('orb_k1_bs', 'orb_k5_med', 'orb_svd3', 'orb_svd6')},
				prod=R_prod[ref_t],
				tpl_s6=snaps['orb_svd6'].get(ref_t, np.zeros_like(sig_r)),
				tpl_k1=snaps['orb_k1_bs'].get(ref_t, np.zeros_like(sig_r)),
				lbls=dict(
					prod=f"{m0['m_d']:.2f}/{m0['z5d']:.1f}/{m0['psd']:.0f} (t{ref_t}={rec[f'psd_t{ref_t}_prod']:.0f})",
					orb_k1_bs=f"{s_k1['m_d']:.2f}/{s_k1['z5d']:.1f}/{s_k1['psd']:.0f} (t{ref_t}={rec['orb_k1_bs'][f'psd_t{ref_t}']:.0f})",
					orb_k5_med=f"{s_k5['m_d']:.2f}/{s_k5['z5d']:.1f}/{s_k5['psd']:.0f} (t{ref_t}={rec['orb_k5_med'][f'psd_t{ref_t}']:.0f})",
					orb_svd3=f"{s_s3['m_d']:.2f}/{s_s3['z5d']:.1f}/{s_s3['psd']:.0f} (t{ref_t}={rec['orb_svd3'][f'psd_t{ref_t}']:.0f})",
					orb_svd6=f"{s_s6['m_d']:.2f}/{s_s6['z5d']:.1f}/{s_s6['psd']:.0f} (t{ref_t}={rec['orb_svd6'][f'psd_t{ref_t}']:.0f})",
				),
			)
		print(f"  [{lbl:10s}] span={rec['mjd_span_d']:4.1f}d eps={len(ep_meta)} | p={m0['m_d']:.2f}/{m0['z5d']:.1f}/{m0['psd']:.0f}"
			  f" k1={s_k1['m_d']:.2f}/{s_k1['z5d']:.1f}/{s_k1['psd']:.0f}"
			  f" k5={s_k5['m_d']:.2f}/{s_k5['z5d']:.1f}/{s_k5['psd']:.0f}"
			  f" s3={s_s3['m_d']:.2f}/{s_s3['z5d']:.1f}/{s_s3['psd']:.0f}"
			  f" s6={s_s6['m_d']:.2f}/{s_s6['z5d']:.1f}/{s_s6['psd']:.0f}"
			  f" s6k3={s_c['m_d']:.2f}/{s_c['z5d']:.1f}/{s_c['psd']:.0f}{ex}", flush=True)

	# 3. Blind canonical Q5 on S94 326 & S94 331 (3 spots x 4 scenarios, no slow veto!)
	print('\n=== 3. Blind canonical Q5 (S94 326 & S94 331, 3 spots x 4 scenarios) ===', flush=True)
	for lbl, ep_idx in [('s94_326', 2), ('s94_331', 3)]:
		fd = _load_npz_field(cache_dir, lbl)
		R0_prod, rc0, B0, d0 = _run_prod(fd, n_jobs=n_jobs)
		st0 = _ensure_bal(_eval_state(fd, R0_prod, B0, rc0, diag=d0), B0, R0_prod)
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

		res0, _, _ = _run_suite_ops(R0_prod, st0, fd['mjd'], top0, elev_idx=elev0)
		lrec = {}
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('static_ep_only_200', (0.0, 0.0), amp_ep, ep_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
		]:
			sc_prf = {k: [] for k in ('prod',) + OPS}
			sc_ann = {k: [] for k in ('prod',) + OPS}
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_p, rci, Bi, di = _run_prod(dict(fd, flux_raw=f_inj), n_jobs=n_jobs)
				sti = _ensure_bal(_eval_state(dict(fd, flux_raw=f_inj), Ri_p, Bi, rci, diag=di), Bi, Ri_p)
				elevi = _hi_elev_indices(sti['B_al'], sti['on_ccd'], sti['top'])
				resi, _, _ = _run_suite_ops(Ri_p, sti, fd['mjd'], sti['top'], elev_idx=elevi)
				qp, qa = _q5_canonical_any(Ri_p, R0_prod, fd['prf_2d'], sy, sx, vel, ef, amp_t)
				sc_prf['prod'].append(round(qp, 4))
				sc_ann['prod'].append(round(qa, 4))
				for k in OPS:
					qp, qa = _q5_canonical_any(resi[k], res0[k], fd['prf_2d'], sy, sx, vel, ef, amp_t)
					sc_prf[k].append(round(qp, 4))
					sc_ann[k].append(round(qa, 4))
			srec = {}
			p_med = float(np.median(sc_prf['prod']))
			for k in ('prod',) + OPS:
				km = float(np.median(sc_prf[k]))
				srec[k] = dict(prf=round(km, 4), delta=round(km - p_med, 4), ann=round(float(np.median(sc_ann[k])), 4), vals=sc_prf[k])
			lrec[scen] = srec
			row = ' '.join(f"{k}:{srec[k]['prf']:.3f}({srec[k]['delta']:+.3f})" for k in ('prod', 'orb_k1_bs', 'orb_k5_med', 'orb_svd3', 'orb_svd6'))
			print(f"  [{lbl:7s} {scen:18s}] {row}", flush=True)
		out['q5'][lbl] = lrec

	# 4. Plots (300 dpi, house style)
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.0})

	# Fig 1: 2x5 S94 326 t=130 & S94 331 t=185
	fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.9), gridspec_kw={'wspace': 0.34, 'hspace': 0.36, 'top': 0.87, 'bottom': 0.08, 'left': 0.05, 'right': 0.96})
	cols = [
		('prod', r'Prod \texttt{2b16a01}'),
		('orb_k1_bs', r'Orbit $K{=}1$ ($B$-match)'),
		('orb_k5_med', r'Orbit $K{=}5$ median'),
		('orb_svd3', r'Orbit SVD-3'),
		('orb_svd6', r'Orbit SVD-6'),
	]
	for ri, lbl in enumerate(('s94_326', 's94_331')):
		fi = fig_s94[lbl]
		for ci, (key, ttl) in enumerate(cols):
			ax = axes[ri, ci]
			arr = fi['prod'] if key == 'prod' else fi['imgs'][key]
			z = np.where(fi['on_ccd'], arr / fi['sig_r'], np.nan)
			im = ax.imshow(z, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{lbl.upper()} t={fi['ref_t']}: {ttl}\n{fi['lbls'][key]}", fontsize=7.0, pad=2.5)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
			if ri == 1:
				ax.set_xlabel('Pixel X (px)', fontsize=8.0)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.2)
			if ci == 4:
				cb.set_label(r'Residual ($\sigma$)', fontsize=7.0)
	fig.suptitle(r'Orbit-1$\leftrightarrow$Orbit-2 phase-matched Earthshine templates on \texttt{S94 326} and \texttt{S94 331}', y=0.955, fontsize=9.8)
	p1 = os.path.join(bench_out, 'fig_s94_orbit_methods_2d.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p1, dpi=300, bbox_inches='tight')
	plt.close(fig)

	# Fig 2: 2x4 diagnostics & Q5
	fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.2), gridspec_kw={'wspace': 0.36, 'hspace': 0.42, 'top': 0.88, 'bottom': 0.09, 'left': 0.055, 'right': 0.96})
	for ri, lbl in enumerate(('s94_326', 's94_331')):
		fi = fig_s94[lbl]
		tr = out['ep_tracks'][lbl]
		# Col 0: Orbit SVD-6 template
		ax = axes[ri, 0]
		zt = np.where(fi['on_ccd'], fi['tpl_s6'] / fi['sig_r'], np.nan)
		im = ax.imshow(zt, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
		ax.set_title(f"{lbl.upper()} t={fi['ref_t']}: Orbit SVD-6 template", fontsize=7.5, pad=2.5)
		ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
		if ri == 1:
			ax.set_xlabel('Pixel X (px)', fontsize=8.0)
		div = make_axes_locatable(ax)
		cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
		cb.ax.tick_params(labelsize=6.2)
		cb.set_label(r'Template ($\sigma$)', fontsize=6.8)

		# Col 1: Episode PSD track
		ax = axes[ri, 1]
		tm = tr['t_min']
		ax.plot(tm, tr['prod']['psd'], color='black', lw=1.2, label=r'\texttt{2b16a01}')
		ax.plot(tm, tr['orb_k1_bs']['psd'], color='royalblue', lw=1.0, ls='--', label=r'$K{=}1$')
		ax.plot(tm, tr['orb_k5_med']['psd'], color='seagreen', lw=1.0, ls=':', label=r'$K{=}5$ med')
		ax.plot(tm, tr['orb_svd6']['psd'], color='crimson', lw=1.1, label=r'SVD-6')
		ax.set_yscale('log')
		ax.yaxis.set_minor_locator(LogLocator(subs='all'))
		ep_lbl = f"Ep{tr['ep_id']}"
		ax.set_title(f"{lbl.upper()} {ep_lbl} PSD peak ratio", fontsize=7.5, pad=2.5)
		ax.set_ylabel('PSD peak ratio', fontsize=7.8)
		if ri == 1:
			ax.set_xlabel('Time from episode start (min)', fontsize=7.8)
		ax.legend(fontsize=6.2, frameon=True, loc='best')

		# Col 2: Episode MAD/sigma track
		ax = axes[ri, 2]
		ax.plot(tm, tr['prod']['rms'], color='black', lw=1.2, label=r'\texttt{2b16a01}')
		ax.plot(tm, tr['orb_k1_bs']['rms'], color='royalblue', lw=1.0, ls='--', label=r'$K{=}1$')
		ax.plot(tm, tr['orb_k5_med']['rms'], color='seagreen', lw=1.0, ls=':', label=r'$K{=}5$ med')
		ax.plot(tm, tr['orb_svd6']['rms'], color='crimson', lw=1.1, label=r'SVD-6')
		ax.axhline(1.0, color='gray', lw=0.7, ls=':')
		ax.set_title(f"{lbl.upper()} {ep_lbl} residual RMS", fontsize=7.5, pad=2.5)
		ax.set_ylabel(r'MAD $\times 1.4826$ ($\sigma$)', fontsize=7.8)
		if ri == 1:
			ax.set_xlabel('Time from episode start (min)', fontsize=7.8)
		ax.legend(fontsize=6.2, frameon=True, loc='best')

		# Col 3: Q5_PRF recovery across 4 scenarios
		ax = axes[ri, 3]
		scens = ['static_post_200', 'static_ep_only_200', 'flare_3f_120', 'mover_0p08']
		slbls = ['Static\n(2 orb)', 'Static\n(1 ep)', 'Flare\n(3f)', 'Mover\n(0.08)']
		x0 = np.arange(len(scens))
		for off, k, col_c, mk, ltxt in [
			(-0.24, 'prod', 'black', 'o', r'\texttt{2b16a01}'),
			(-0.08, 'orb_k1_bs', 'royalblue', 's', r'$K{=}1$'),
			(0.08, 'orb_k5_med', 'seagreen', 'D', r'$K{=}5$ med'),
			(0.24, 'orb_svd6', 'crimson', '^', r'SVD-6'),
		]:
			ys = [out['q5'][lbl][sc][k]['prf'] for sc in scens]
			ax.plot(x0 + off, ys, marker=mk, ms=4.2, ls='none', color=col_c, label=ltxt)
		ax.axhline(1.0, color='gray', lw=0.7, ls=':')
		ax.set_xticks(x0)
		ax.set_xticklabels(slbls, fontsize=6.8)
		ax.set_ylim(-0.05, 1.08)
		ax.set_ylabel(r'Q5\_PRF median', fontsize=7.8)
		ax.set_title(f"{lbl.upper()} blind Q5 recovery", fontsize=7.5, pad=2.5)
		ax.legend(fontsize=6.0, frameon=True, loc='lower left')

	fig.suptitle(r'Matched-orbit template diagnostics and blind Q5\_PRF trade-off', y=0.955, fontsize=9.6)
	p2 = os.path.join(bench_out, 'fig_s94_orbit_diag_and_q5.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p2, dpi=300, bbox_inches='tight')
	plt.close(fig)

	# Fig 3: 8-field summary (1x3: m_d, z5d, PSD)
	fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), gridspec_kw={'wspace': 0.28, 'top': 0.84, 'bottom': 0.20, 'left': 0.06, 'right': 0.98})
	x = np.arange(len(ALL_FIELDS))
	flbls = [f.replace('_', '\n') for f in ALL_FIELDS]
	for ax, met, ylab, use_log in [
		(axes[0], 'm_d', r'MAD/$\sigma_{\rm diff}$', False),
		(axes[1], 'z5d', r'$|z| > 5$ (\%)', False),
		(axes[2], 'psd', 'PSD peak ratio', True),
	]:
		for off, k, col_c, mk, ltxt in [
			(-0.22, 'prod_2b16a01', 'black', 'o', r'\texttt{2b16a01}'),
			(-0.07, 'orb_k1_bs', 'royalblue', 's', r'Orbit $K{=}1$'),
			(0.08, 'orb_k5_med', 'seagreen', 'D', r'Orbit $K{=}5$ med'),
			(0.22, 'orb_svd6', 'crimson', '^', r'Orbit SVD-6'),
		]:
			ys = [out['fields'][f]['prod_2b16a01'][met] if k == 'prod_2b16a01' else out['fields'][f][k]['metrics'][met] for f in ALL_FIELDS]
			ax.plot(x + off, ys, marker=mk, ms=4.5, ls='none', color=col_c, label=ltxt)
		if met == 'm_d':
			ax.axhline(1.0, color='gray', lw=0.7, ls=':')
		if use_log:
			ax.set_yscale('log')
			ax.yaxis.set_minor_locator(LogLocator(subs='all'))
		ax.set_xticks(x)
		ax.set_xticklabels(flbls, fontsize=7.0)
		ax.set_ylabel(ylab, fontsize=8.8)
		ax.set_title(ylab, fontsize=8.8, pad=4.0)
		ax.legend(fontsize=6.6, frameon=True, loc='best')
	fig.suptitle(r'All 8 benchmark fields: \texttt{2b16a01} vs Orbit-1$\leftrightarrow$Orbit-2 phase-matched templates', y=0.955, fontsize=9.8)
	p3 = os.path.join(bench_out, 'fig_orbit_8fields_summary.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p3, dpi=300, bbox_inches='tight')
	plt.close(fig)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	pj = os.path.join(bench_out, 'ozstar_s94_orbit_suite.json')
	with open(pj, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"\nDONE elapsed={out['elapsed_s']}s saved={pj}\n  {p1}\n  {p2}\n  {p3}", flush=True)


if __name__ == '__main__':
	main()

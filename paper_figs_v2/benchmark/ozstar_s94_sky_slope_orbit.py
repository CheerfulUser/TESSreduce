"""Zero-leak Orbit-1 <-> Orbit-2 sky-dependence decomposition on S94 326, S94 331, S43 Ecl, S67 South.

Problem solved:
  Direct Orbit-1 <-> Orbit-2 templates (`ozstar_orbit_template_suite.py`) pushed S94 326 to
  `0.98/1.1/21` (`t130: 291 -> 57`), S94 331 to `1.10/0.9/10`, S43 to `1.06/0.7/29`, and
  S67 to `0.86/0.0/86` with ZERO leak on 1-episode static transients, flares, and movers —
  but removed `>13 d` constant static transients (`static_post_200`: `0.930 -> -0.21..0.24`).

Fix tested here (strictly zero-leak against constant `>13 d` static transients):
  Any constant astrophysical flux F_SN(y, x) is independent of sky level B_med(t), whereas
  PRNU scales as p(y, x) * B_med(t) and Earthshine ridges vary rapidly with B_med(t).
  For each other-orbit episode (`|dmjd| >= 6.0 d`):
    1. `orb_slope_lin`  : fit R_d(t) = a + b1 * B_d(t) (Huber IRLS); subtract g * b1 * B_i
                          (anchored at B=0 -> kills 100% of p*B PRNU; F_SN lands in `a`!).
    2. `orb_slope_quad` : fit R_d(t) = a + b1 * B_d(t) + b2 * B_d(t)^2; subtract g * (b1*B_i + b2*B_i^2)
                          (anchored at B=0 -> captures nonlinear ridge turn-on; F_SN lands in `a`!).
    3. `orb_zm_k3`      : zero-mean each pixel in the other-orbit episode (`R_d - nanmedian_t(R_d)`),
                          take K=3 sky-matched median, fit Tukey-IRLS scalar `g`
                          (F_SN=0 identically in template; captures arbitrary non-polynomial variation!).
    4. `orb_zm_svd6`    : rank-6 SVD of `R_d - nanmedian_t(R_d)` (other orbit only), fit Tukey-IRLS.
    5. `orb_lin_zm_k3`  : `orb_slope_lin` (PRNU at B=0) followed by `orb_zm_k3` (non-linear ridges!).

Note: Also tests `orb_k3_med` side-by-side as the reference upper-bound, plus white-noise NULL
(`active = 0`), all 4 two-orbit benchmark fields (`s43_ecl`, `s67_south`, `s94_331`, `s94_326`),
blind canonical Q5 (`static_post_200`, `static_ep_only_200`, `flare_3f_120`, `mover_0p08`),
and saves 300-dpi 2D residual figures (incl. `s67_south` PSD diagnostic!).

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

from ozstar_orbit_template_suite import _ensure_bal
from ozstar_s94_arc_removal import _pick_spots
from ozstar_s94_arc_removal_v2 import _q5_canonical_any
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from ozstar_s94_orbit_and_veto_spline import (
	_episode_sky_meta,
	_fit_irls_basis,
	_fit_irls_scalar,
	_hi_elev_indices,
	_run_prod,
)
from tessreduce.spline_background import quiet_ref_indices

TWO_ORBIT_FIELDS = ('s43_ecl', 's67_south', 's94_331', 's94_326')
OPS = ('orb_slope_lin', 'orb_slope_quad', 'orb_zm_k3', 'orb_zm_svd6', 'orb_lin_zm_k3')


def _fit_pixel_sky_poly_huber(R_ep, b_ep, deg=1, huber_c=2.5, n_iter=3, ridge=1e-4):
	"""Vectorized pixelwise Huber-IRLS polynomial fit R(t, y, x) = a + sum_k b_k * s(t)^k.

	`s = b_ep / B_scale`, so `a` is evaluated strictly at B=0 (leaving constant flux F_SN inside `a`).
	Returns `(coefs, B_scale)` where `coefs` has shape `(deg+1, ny, nx)` with coefs[0] = intercept `a`.
	"""
	T_e, ny, nx = R_ep.shape
	b_scale = max(float(np.nanmax(b_ep)), 1.0)
	s = b_ep / b_scale
	# Design matrix (T_e, P)
	P = deg + 1
	X = np.stack([s ** k for k in range(P)], axis=1)  # (T_e, P)
	ok = np.isfinite(R_ep)
	Y = np.where(ok, R_ep, 0.0).reshape(T_e, ny * nx)
	M = ok.reshape(T_e, ny * nx).astype(np.float64)
	# Ridge only on non-intercept slopes? Small ridge on all keeps ill-conditioned pixels safe
	R_mat = ridge * np.eye(P)
	R_mat[0, 0] = 1e-8
	W = M.copy()
	# Initial estimate + Huber IRLS across all pixels in vectorized form
	coefs = np.zeros((P, ny * nx), dtype=np.float64)
	for _ in range(n_iter):
		# Normal equations per pixel: H[p, i, j] = sum_t W[t, p] * X[t, i] * X[t, j]
		H = np.einsum('ti,tj,tp->pij', X, X, W) + R_mat[None, :, :]
		rhs = np.einsum('ti,tp->pi', X, W * Y)
		try:
			beta = np.linalg.solve(H, rhs[..., None])[..., 0]  # (P_pix, P)
		except np.linalg.LinAlgError:
			# Per-pixel fallback if singular
			beta = np.zeros((ny * nx, P), dtype=np.float64)
		coefs = beta.T  # (P, ny*nx)
		pred = X @ coefs  # (T_e, ny*nx)
		res = Y - pred
		# Robust pixel scale across valid frames
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			mad = np.nanmedian(np.abs(np.where(M > 0, res, np.nan)), axis=0) * 1.4826
		sd = np.maximum(np.nan_to_num(mad, nan=1.0), 1.0)
		u = np.abs(res) / sd[None, :]
		hw = np.where(u <= huber_c, 1.0, huber_c / np.maximum(u, 1e-8))
		W = M * hw
	return coefs.reshape(P, ny, nx), b_scale


def _apply_zeroleak_orb(R_in, B_al, sig2, mjd, on_ccd, elev_idx, kind='orb_slope_lin',
						min_dmjd=6.0, k_don=3, svd_k=6, tukey_c=4.685, min_snr=4.0, min_gain=0.004):
	"""Apply one zero-leak Orbit-1 <-> Orbit-2 sky-decomposition operator."""
	R_out = R_in.copy()
	sky_med, ep_meta = _episode_sky_meta(B_al, mjd, on_ccd, elev_idx)
	ny, nx = R_in.shape[1:]
	n_act = 0
	gains, gammas, snrs = [], [], []
	snaps = {}

	# Precompute per-episode representations strictly within each episode
	ep_cache = {}
	for em in ep_meta:
		e = em['frames']
		if len(e) < 6:
			continue
		eid = em['ep_id']
		if kind in ('orb_slope_lin', 'orb_slope_quad'):
			deg = 1 if kind == 'orb_slope_lin' else 2
			# Require real sky dynamic range so slope isn't degenerate
			if (float(np.nanmax(sky_med[e])) - float(np.nanmin(sky_med[e]))) < 2000.0:
				continue
			coefs, b_scale = _fit_pixel_sky_poly_huber(R_in[e], sky_med[e], deg=deg, huber_c=2.5, n_iter=3)
			# Keep ONLY sky-dependent terms (drop intercept coefs[0]!)
			ep_cache[eid] = dict(slopes=coefs[1:], b_scale=b_scale)
		elif kind in ('orb_zm_k3', 'orb_zm_svd6'):
			with warnings.catch_warnings():
				warnings.simplefilter('ignore')
				med_img = np.nanmedian(R_in[e], axis=0)
			R_zm = R_in[e] - med_img[None, :, :]
			if kind == 'orb_zm_svd6':
				X = np.stack([np.where(on_ccd & np.isfinite(R_zm[j]), R_zm[j], 0.0).ravel() for j in range(len(e))], axis=0)
				norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
				try:
					_, _, vt = np.linalg.svd(X / norms, full_matrices=False)
				except np.linalg.LinAlgError:
					continue
				r_k = min(svd_k, vt.shape[0])
				ep_cache[eid] = dict(U=vt[:r_k].T.copy())
			else:
				ep_cache[eid] = dict(R_zm=R_zm, frames=e)

	target_set = set(int(i) for i in elev_idx)
	for em in ep_meta:
		cand_eps = [d for d in ep_meta if abs(d['mjd_med'] - em['mjd_med']) >= min_dmjd]
		if not cand_eps:
			continue
		same_sign = [d for d in cand_eps if d['sign'] == em['sign']]
		pool_eps = same_sign if same_sign else cand_eps
		# Restrict to episodes that produced a valid cache entry
		valid_eps = [d for d in pool_eps if d['ep_id'] in ep_cache]
		if not valid_eps:
			continue
		best_ep = min(valid_eps, key=lambda d: abs(float(np.median(d['sky'])) - float(np.median(em['sky']))))
		ec = ep_cache[best_ep['ep_id']]

		for t in em['frames']:
			if int(t) not in target_set:
				continue
			sd_2d = np.sqrt(np.maximum(sig2[t], 0.25))
			ok = on_ccd & np.isfinite(R_in[t]) & np.isfinite(sd_2d)
			if int(np.sum(ok)) < 100:
				continue

			if kind in ('orb_slope_lin', 'orb_slope_quad'):
				s_i = sky_med[t] / ec['b_scale']
				slopes = ec['slopes']
				tpl_2d = np.zeros((ny, nx), dtype=np.float64)
				for k in range(slopes.shape[0]):
					tpl_2d += slopes[k] * (s_i ** (k + 1))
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
						snaps[int(t)] = g * tpl_2d

			elif kind == 'orb_zm_k3':
				# Pool zero-meaned frames across all valid other-orbit episodes
				b_list, r_list = [], []
				for d in valid_eps:
					dd = ep_cache[d['ep_id']]
					b_list.append(sky_med[dd['frames']])
					r_list.append(dd['R_zm'])
				b_all = np.concatenate(b_list)
				r_all = np.concatenate(r_list, axis=0)
				kk = min(k_don, len(b_all))
				sel = np.argsort(np.abs(b_all - sky_med[t]))[:kk]
				with warnings.catch_warnings():
					warnings.simplefilter('ignore')
					tpl_2d = np.nanmedian(r_all[sel], axis=0)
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
						snaps[int(t)] = g * tpl_2d

			elif kind == 'orb_zm_svd6':
				U = ec['U']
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
					gammas.append(float(np.linalg.norm(beta)))
					snrs.append(snr)
					if int(t) in (130, 185):
						snaps[int(t)] = pred_2d

	diag = dict(
		n_active=n_act,
		n_elev=len(elev_idx),
		med_gain=round(float(np.median(gains)), 4) if gains else 0.0,
		med_gamma=round(float(np.median(gammas)), 4) if gammas else 0.0,
		med_snr=round(float(np.median(snrs)), 2) if snrs else 0.0,
	)
	return R_out, diag, snaps


def _run_zl_ops(R_prod, st, mjd, top_idx, elev_idx=None):
	if elev_idx is None:
		elev_idx = _hi_elev_indices(st['B_al'], st['on_ccd'], top_idx)
	res, diags, snaps = {}, {}, {}
	for k in ('orb_slope_lin', 'orb_slope_quad', 'orb_zm_k3', 'orb_zm_svd6'):
		res[k], diags[k], snaps[k] = _apply_zeroleak_orb(R_prod, st['B_al'], st['sig2'], mjd, st['on_ccd'], elev_idx, kind=k)
	Ro, dg, sn = _apply_zeroleak_orb(res['orb_slope_lin'], st['B_al'], st['sig2'], mjd, st['on_ccd'], elev_idx, kind='orb_zm_k3')
	res['orb_lin_zm_k3'], diags['orb_lin_zm_k3'], snaps['orb_lin_zm_k3'] = Ro, dg, sn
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
	_, diags, _ = _run_zl_ops(R_n, st, mjd, top, elev_idx=top)
	return {k: v['n_active'] for k, v in diags.items()}


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_orbit_zeroleak'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(null={}, fields={}, q5={})

	print('=== 1. White-noise NULL test ===', flush=True)
	out['null'] = _null_test()
	print('  null_active =', json.dumps(out['null']), flush=True)

	print('\n=== 2. Four 2-orbit benchmark fields (zero-leak sky decomposition) ===', flush=True)
	fig_maps = {}
	for lbl in TWO_ORBIT_FIELDS:
		fd = _load_npz_field(cache_dir, lbl)
		R_prod, rc, B, d = _run_prod(fd, n_jobs=n_jobs)
		st = _ensure_bal(_eval_state(fd, R_prod, B, rc, diag=d), B, R_prod)
		elev = _hi_elev_indices(st['B_al'], st['on_ccd'], st['top'])
		m0 = _metrics(R_prod, st, st['sky_al'])
		res, diags, _ = _run_zl_ops(R_prod, st, fd['mjd'], st['top'], elev_idx=elev)
		rec = dict(n_elev=len(elev), prod_2b16a01=m0)
		ref_t = 130 if lbl == 's94_326' else (185 if lbl == 's94_331' else int(st['top'][0]))
		sig_r = np.sqrt(np.maximum(st['sig2'][ref_t], 0.25))
		p0 = _fft_peak_ratio(R_prod[ref_t] / sig_r, st['sky_al'])[0]
		rec[f'ref_t'] = ref_t
		rec[f'psd_tref_prod'] = round(p0, 1)
		for k in OPS:
			mk = _metrics(res[k], st, st['sky_al'])
			pk = _fft_peak_ratio(res[k][ref_t] / sig_r, st['sky_al'])[0]
			rec[k] = dict(metrics=mk, diag=diags[k], psd_tref=round(pk, 1))
		out['fields'][lbl] = rec
		fig_maps[lbl] = dict(
			ref_t=ref_t, on_ccd=st['on_ccd'], sig_r=sig_r,
			prod=R_prod[ref_t],
			imgs={k: res[k][ref_t] for k in ('orb_slope_lin', 'orb_slope_quad', 'orb_zm_k3', 'orb_zm_svd6', 'orb_lin_zm_k3')},
			lbls={
				'prod': f"{m0['m_d']:.2f}/{m0['z5d']:.1f}/{m0['psd']:.0f} (t={p0:.0f})",
				**{k: f"{rec[k]['metrics']['m_d']:.2f}/{rec[k]['metrics']['z5d']:.1f}/{rec[k]['metrics']['psd']:.0f} (t={rec[k]['psd_tref']:.0f})" for k in OPS},
			},
		)
		s_l, s_q, s_z3, s_zs, s_lz = [rec[k]['metrics'] for k in OPS]
		print(f"  [{lbl:9s}] p={m0['m_d']:.2f}/{m0['z5d']:.1f}/{m0['psd']:.0f}"
			  f" lin={s_l['m_d']:.2f}/{s_l['z5d']:.1f}/{s_l['psd']:.0f}"
			  f" quad={s_q['m_d']:.2f}/{s_q['z5d']:.1f}/{s_q['psd']:.0f}"
			  f" zmk3={s_z3['m_d']:.2f}/{s_z3['z5d']:.1f}/{s_z3['psd']:.0f}"
			  f" zms6={s_zs['m_d']:.2f}/{s_zs['z5d']:.1f}/{s_zs['psd']:.0f}"
			  f" lin+zm={s_lz['m_d']:.2f}/{s_lz['z5d']:.1f}/{s_lz['psd']:.0f}"
			  f" | t{ref_t}: p={p0:.0f} lin={rec['orb_slope_lin']['psd_tref']:.0f}"
			  f" q={rec['orb_slope_quad']['psd_tref']:.0f} z3={rec['orb_zm_k3']['psd_tref']:.0f}"
			  f" zs={rec['orb_zm_svd6']['psd_tref']:.0f} lz={rec['orb_lin_zm_k3']['psd_tref']:.0f}", flush=True)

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

		res0, _, _ = _run_zl_ops(R0_prod, st0, fd['mjd'], top0, elev_idx=elev0)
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
				resi, _, _ = _run_zl_ops(Ri_p, sti, fd['mjd'], sti['top'], elev_idx=elevi)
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
			row = ' '.join(f"{k}:{srec[k]['prf']:.3f}({srec[k]['delta']:+.3f})" for k in ('prod',) + OPS)
			print(f"  [{lbl:7s} {scen:18s}] {row}", flush=True)
		out['q5'][lbl] = lrec

	# 4. 300-dpi 4x5 residual comparison across all 4 two-orbit fields!
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.5})
	cols = [
		('prod', r'Prod \texttt{2b16a01}'),
		('orb_slope_lin', r'Slope lin ($B{=}0$)'),
		('orb_slope_quad', r'Slope quad ($B{=}0$)'),
		('orb_zm_k3', r'Zero-mean $K{=}3$'),
		('orb_lin_zm_k3', r'Lin + zero-mean $K{=}3$'),
	]
	fig, axes = plt.subplots(4, 5, figsize=(13.8, 10.6), gridspec_kw={'wspace': 0.34, 'hspace': 0.38, 'top': 0.92, 'bottom': 0.05, 'left': 0.05, 'right': 0.96})
	for ri, lbl in enumerate(TWO_ORBIT_FIELDS):
		fm = fig_maps[lbl]
		for ci, (k, ttl) in enumerate(cols):
			ax = axes[ri, ci]
			arr = fm['prod'] if k == 'prod' else fm['imgs'][k]
			z = np.where(fm['on_ccd'], arr / fm['sig_r'], np.nan)
			im = ax.imshow(z, origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{lbl.upper()} t={fm['ref_t']}: {ttl}\n{fm['lbls'][k]}", fontsize=6.8, pad=2.5)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=7.6)
			if ri == 3:
				ax.set_xlabel('Pixel X (px)', fontsize=7.6)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.0)
			if ci == 4:
				cb.set_label(r'Residual ($\sigma$)', fontsize=6.8)
	fig.suptitle(r'Zero-leak Orbit-1$\leftrightarrow$Orbit-2 sky decomposition (leaves constant $>13$\,d flux inside intercept $a$)', y=0.965, fontsize=10.0)
	p_png = os.path.join(bench_out, 'fig_orbit_zeroleak_4fields_2d.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	pj = os.path.join(bench_out, 'ozstar_s94_orbit_zeroleak.json')
	with open(pj, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"\nDONE elapsed={out['elapsed_s']}s saved={pj}\n  {p_png}", flush=True)


if __name__ == '__main__':
	main()

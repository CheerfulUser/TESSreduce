"""Step 1: Episode-local Bounded-Tukey Windowed Curved-Radon Jackknife benchmark.

Fixes all three root causes blocking S94 331 (`frame 127`):
  1. Bounded Tukey biweight selector loss (`rho_T(z)=1-(1-(z/c)^2)^3` for `|z|<c`, else `1.0`; `c=4.685`)
     and target-only Tukey weights in `_fit_gamma` -> immune to `3192 sigma` off-edge bleeds.
  2. Time-episode local grouping (`dt > 0.25 d`, max block size `16` frames, min `6` frames) so
     rotating wave angles across orbits (`S94 331`: `72 deg` vs `26 deg`) are never pooled.
  3. 2D short-window crest support (`r_max in (12.0, 18.0, 32.0, inf)`, `min_donors=6` for
     `r_max <= 14.0` else `10`, strict `|v' - v| >= r_h = 5.0` -> `min_d2 >= 25.0`) with
     frame-MAD-adaptive redescending Tukey donor weights (`c=5.0`) and paired ev/od modes.

Evaluates ALL 8 fields on UNMASKED full on-CCD non-star sky INCLUDING strap columns.
Zero network calls.
Writes:
  - `../data/benchmark/bkg_review/episode_tukey_radon_bench.json`
  - `../data/benchmark/bkg_review/checkpoints/diag_s94_331_episode_radon.png`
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

from bench_twostage_baseline import FIELDS, FIELD_LABELS, _strap_metrics
from bench_twostage_verified import _bare_ann_fraction, _dual_q5_normalized, _pick_multiple_spots
from bench_twostage_zeroleak import _inject_prf_raw
from bench_windowed_radon_3d import _load_field, _prep_stage1, apply_one_radon_windowed
from diagnose_e0_blindspot_physics import _metrics_on_mask
from tessreduce.spline_background import (
	_tukey_weights,
	fit_stage2_radon_curv_jackknife,
	quiet_ref_indices,
)

BKG_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review'))
CKPT_DIR = os.path.join(BKG_DIR, 'checkpoints')
OUT_JSON = os.path.join(BKG_DIR, 'episode_tukey_radon_bench.json')
OUT_PNG = os.path.join(CKPT_DIR, 'diag_s94_331_episode_radon.png')


def _tukey_loss(z, c=4.685):
	u = np.abs(z) / float(c)
	return np.where(u < 1.0, 1.0 - (1.0 - u * u) ** 3, 1.0)


def _split_time_episodes(frames, mjd=None, gap_days=0.25, max_block=16, min_block=6):
	"""Split elevated-sky frames into coherent time episodes of size [min_block, max_block]."""
	fr = np.sort(np.asarray(frames, dtype=np.int64))
	if len(fr) <= max_block:
		return [fr]
	if mjd is not None:
		breaks = np.where(np.diff(mjd[fr]) > float(gap_days))[0] + 1
		raw_eps = [ep for ep in np.split(fr, breaks) if len(ep) > 0]
	else:
		raw_eps = [fr]

	blocks = []
	for ep in raw_eps:
		if len(ep) <= max_block:
			blocks.append(ep)
			continue
		n_b = int(np.ceil(len(ep) / float(max_block)))
		ep_blocks = [b for b in np.array_split(ep, n_b) if len(b) > 0]
		# Merge tiny tail blocks (< min_block) strictly within the SAME time episode (never across MJD gaps!)
		merged = []
		for b in ep_blocks:
			if len(b) < min_block and merged:
				merged[-1] = np.sort(np.concatenate([merged[-1], b]))
			else:
				merged.append(b)
		if len(merged) >= 2 and len(merged[0]) < min_block:
			merged[1] = np.sort(np.concatenate([merged[0], merged[1]]))
			merged = merged[1:]
		blocks.extend(merged)
	return blocks


def fit_episode_tukey_radon(
	R_in, sig2_3d, bad_3d, donor_ok_2d, eval_mask_2d, frames,
	mjd=None, r_h=5.0, r_max_grid=(12.0, 18.0, 32.0, np.inf),
	m_max=6, tukey_c=4.685, donor_tukey_c=5.0, min_rel_gain=0.008,
	min_angle_sep=15.0, n_coarse=24, gap_days=0.25, max_block=16, min_block=6,
):
	"""Episode-local bounded-Tukey windowed 2D curved-Radon jackknife (strict min_d2 >= r_h^2)."""
	T, ny, nx = R_in.shape
	frames = np.asarray(frames, dtype=np.int64)
	B_out = np.zeros_like(R_in, dtype=np.float64)
	if len(frames) < 4:
		return B_out, dict(n_episodes=0, n_modes_total=0, episodes=[], min_d2=999.0)

	sig_all = np.sqrt(np.maximum(np.nan_to_num(sig2_3d, nan=1.0), 0.25))
	ok_all = (~bad_3d) & donor_ok_2d[None, :, :] & np.isfinite(R_in)
	donor_w = donor_ok_2d.astype(np.float64)
	kappas_mid = (-0.015, 0.0, 0.015)
	kappas_fine = (-0.020, -0.014, -0.008, -0.004, 0.0, 0.004, 0.008, 0.014, 0.020)

	def _md_for(rm):
		return 6 if (np.isfinite(rm) and rm <= 14.0) else 10

	def _frame_sig_d(res_sub, sig_sub, ev_sub):
		mad_t = np.ones(res_sub.shape[0], dtype=np.float64)
		for ti in range(res_sub.shape[0]):
			vals = res_sub[ti][ev_sub[ti]]
			if len(vals) >= 30:
				med = float(np.median(vals))
				mad_t[ti] = max(1.4826 * float(np.median(np.abs(vals - med))), 0.25)
		return np.maximum(sig_sub, mad_t[:, None, None])

	def _loss(res_sub, sig_sub, ev_sub):
		m = ev_sub & np.isfinite(res_sub)
		if int(np.sum(m)) < 100:
			return np.inf
		sig_d = _frame_sig_d(res_sub, sig_sub, ev_sub)
		return float(np.mean(_tukey_loss(res_sub[m] / sig_d[m], c=tukey_c)))

	def _fit_gamma(cur, p, sig_sub, ev_sub):
		m = ev_sub & (p != 0.0)
		if int(np.sum(m)) < 100:
			return 0.0
		sig_d = _frame_sig_d(cur, sig_sub, ev_sub)
		yt, pt, st_e, sd_e = cur[m], p[m], sig_sub[m], sig_d[m]
		# Target-only MAD-scaled redescending Tukey weight: preserves glare waves, zeroes >5*mad bleeds/stars!
		tw = _tukey_weights(yt / sd_e, c=tukey_c) / (st_e * st_e)
		den = float(np.sum(tw * pt * pt))
		num = float(np.sum(tw * pt * yt))
		if den <= 1e-10 or (num / np.sqrt(den)) < 4.0:
			return 0.0
		return float(np.clip(num / den, 0.0, 1.0))

	def _select(f_sel):
		cur = np.asarray(R_in[f_sel], dtype=np.float64).copy()
		sig_s, ok_s = sig_all[f_sel], ok_all[f_sel]
		ev_s = (~bad_3d[f_sel]) & eval_mask_2d[None, :, :] & np.isfinite(R_in[f_sel])
		# Compute fixed frame scale once per _select call (never moves loss baseline between candidates!)
		sig_d_fix = _frame_sig_d(cur, sig_s, ev_s)
		cur_loss = float(np.mean(_tukey_loss((cur / sig_d_fix)[ev_s], c=tukey_c)))
		def _loss_fix(res_sub):
			m = ev_s & np.isfinite(res_sub)
			return float(np.mean(_tukey_loss(res_sub[m] / sig_d_fix[m], c=tukey_c))) if int(np.sum(m)) >= 100 else np.inf
		modes = []
		thetas_c = np.linspace(0.0, np.pi, int(n_coarse), endpoint=False)
		rm_init = 14.0

		def _ang_far(deg_val):
			for md in modes:
				d = abs(deg_val - md['theta_deg']) % 180.0
				if min(d, 180.0 - d) < float(min_angle_sep):
					return False
			return True

		for _ in range(int(m_max)):
			scores = []
			for th in thetas_c:
				if not _ang_far(float(np.degrees(th))):
					continue
				p_c, _ = apply_one_radon_windowed(
					cur, sig_s, ok_s, donor_w, float(th), 0.0, r_h=r_h,
					r_max=rm_init, min_donors=_md_for(rm_init), tukey_c=donor_tukey_c,
				)
				scores.append((_loss_fix(cur - p_c), float(th)))
			scores.sort(key=lambda t: t[0])

			best_l, best_th, best_kap, best_rm, best_p = cur_loss, None, 0.0, rm_init, None
			seen = set()
			for _, th0 in scores[:2]:
				deg0 = int(round(np.degrees(th0)))
				for dd in (-6, -4, -2, 0, 2, 4, 6):
					deg = (deg0 + dd) % 180
					if deg in seen or (not _ang_far(float(deg))):
						continue
					seen.add(deg)
					th_f = float(np.radians(deg))
					for kap in kappas_mid:
						p_f, _ = apply_one_radon_windowed(
							cur, sig_s, ok_s, donor_w, th_f, float(kap), r_h=r_h,
							r_max=rm_init, min_donors=_md_for(rm_init), tukey_c=donor_tukey_c,
						)
						l_f = _loss_fix(cur - p_f)
						if l_f < best_l:
							best_l, best_th, best_kap, best_rm, best_p = l_f, th_f, float(kap), rm_init, p_f

			if best_th is not None:
				deg_b = int(round(np.degrees(best_th)))
				for dd in (-1, 0, 1):
					deg = (deg_b + dd) % 180
					if not _ang_far(float(deg)):
						continue
					th_f = float(np.radians(deg))
					for kap in kappas_fine:
						p_f, _ = apply_one_radon_windowed(
							cur, sig_s, ok_s, donor_w, th_f, float(kap), r_h=r_h,
							r_max=rm_init, min_donors=_md_for(rm_init), tukey_c=donor_tukey_c,
						)
						l_f = _loss_fix(cur - p_f)
						if l_f < best_l:
							best_l, best_th, best_kap, best_rm, best_p = l_f, th_f, float(kap), rm_init, p_f

				for rm in r_max_grid:
					p_r, _ = apply_one_radon_windowed(
						cur, sig_s, ok_s, donor_w, best_th, best_kap, r_h=r_h,
						r_max=rm, min_donors=_md_for(rm), tukey_c=donor_tukey_c,
					)
					l_r = _loss_fix(cur - p_r)
					if l_r < best_l:
						best_l, best_rm, best_p = l_r, rm, p_r

			if best_th is None:
				break
			gam = _fit_gamma(cur, best_p, sig_s, ev_s)
			l_gam = _loss_fix(cur - gam * best_p)
			rel_gain = (cur_loss - l_gam) / max(cur_loss, 1e-12)
			if gam <= 0.0 or rel_gain < float(min_rel_gain):
				break
			modes.append(dict(
				theta_deg=round(float(np.degrees(best_th)), 1),
				kappa=float(best_kap),
				r_max=(None if not np.isfinite(best_rm) else float(best_rm)),
				rel_gain=round(float(rel_gain), 4),
				sel_gam=round(gam, 3),
			))
			cur = cur - gam * best_p
			cur_loss = l_gam
		return modes

	def _paired_modes(a, b):
		def _far(m, n):
			d = abs(m['theta_deg'] - n['theta_deg']) % 180.0
			return min(d, 180.0 - d) > 6.0 or abs(m['kappa'] - n['kappa']) > 0.008
		return [m for m in a if any(not _far(m, n) for n in b)]

	def _apply(f_app, modes):
		if not modes:
			return [], 999.0
		cur = np.asarray(R_in[f_app], dtype=np.float64).copy()
		b_acc = np.zeros_like(cur)
		sig_a, ok_a = sig_all[f_app], ok_all[f_app]
		ev_a = (~bad_3d[f_app]) & eval_mask_2d[None, :, :] & np.isfinite(R_in[f_app])
		gammas, md2 = [], 999.0
		for md in modes:
			rm_v = np.inf if md['r_max'] is None else float(md['r_max'])
			p_a, d2_i = apply_one_radon_windowed(
				cur, sig_a, ok_a, donor_w, float(np.radians(md['theta_deg'])), md['kappa'],
				r_h=r_h, r_max=rm_v, min_donors=_md_for(rm_v), tukey_c=donor_tukey_c,
			)
			md2 = min(md2, d2_i)
			gam = _fit_gamma(cur, p_a, sig_a, ev_a)
			gammas.append(round(gam, 4))
			if gam > 0.0:
				step = gam * p_a
				cur -= step
				b_acc += step
		B_out[f_app] = b_acc
		return gammas, md2

	episodes = _split_time_episodes(frames, mjd=mjd, gap_days=gap_days, max_block=max_block, min_block=min_block)
	ep_meta = []
	min_d2_all = 999.0
	n_modes_tot = 0
	for ep in episodes:
		if len(ep) < 4:
			continue
		ev_ep, od_ep = ep[::2], ep[1::2]
		m_ev = _select(ev_ep)
		m_od = _select(od_ep)
		m_ev, m_od = _paired_modes(m_ev, m_od), _paired_modes(m_od, m_ev)
		g_od, d2_od = _apply(od_ep, m_ev)
		g_ev, d2_ev = _apply(ev_ep, m_od)
		min_d2_all = min(min_d2_all, d2_od, d2_ev)
		n_modes_tot += len(m_ev)
		ep_meta.append(dict(
			frames=[int(ep[0]), int(ep[-1])], n=int(len(ep)),
			n_modes_ev=len(m_ev), n_modes_od=len(m_od),
			modes_ev=m_ev, modes_od=m_od, gammas_od=g_od, gammas_ev=g_ev,
		))
	return B_out, dict(
		n_episodes=len(ep_meta), n_modes_total=int(n_modes_tot),
		episodes=ep_meta, min_d2=round(float(min_d2_all), 2),
	)


def _even_odd_z_rms(R_in, st):
	top = st['top30']
	ev_f, od_f = top[::2], top[1::2]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		med_ev = np.nanmedian(R_in[ev_f], axis=0)
		med_od = np.nanmedian(R_in[od_f], axis=0)
		sig_m = np.sqrt(np.maximum(np.nanmedian(st['sig2_3d'][top], axis=0), 0.25))
	dz = ((med_ev - med_od) / sig_m)[st['sky_all']]
	dz = dz[np.isfinite(dz)]
	return round(float(np.sqrt(np.mean(dz * dz))), 4) if len(dz) >= 50 else np.nan


def _syn_test():
	rng = np.random.default_rng(8181)
	T, ny, nx = 24, 90, 90
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
	dy, dx = yy - 45.0, xx - 45.0
	t1, t2 = np.radians(72.0), np.radians(18.0)
	v1, u1 = -dx * np.sin(t1) + dy * np.cos(t1), dx * np.cos(t1) + dy * np.sin(t1) + 0.006 * ((-dx * np.sin(t1) + dy * np.cos(t1)) ** 2)
	v2, u2 = -dx * np.sin(t2) + dy * np.cos(t2), dx * np.cos(t2) + dy * np.sin(t2)
	w1 = 9.0 * np.cos(2.0 * np.pi * u1 / 14.0) * np.exp(-0.5 * (v1 / 28.0) ** 2)
	w2 = 7.0 * np.cos(2.0 * np.pi * u2 / 14.0) * np.exp(-0.5 * (v2 / 26.0) ** 2)
	amp = 0.7 + 0.03 * np.arange(T, dtype=np.float64)
	bkg = amp[:, None, None] * (w1 + w2)[None, :, :]
	sig = 1.5
	noise = rng.normal(0.0, sig, (T, ny, nx))
	Rc = bkg + noise
	# Add massive 3000-sigma top-edge bleed column (testing Tukey immunity!)
	Rc[:, 75:, 15:22] += 4500.0
	gy, gx = np.mgrid[-4:5, -4:5].astype(np.float64)
	prf = np.exp(-0.5 * (gx * gx + gy * gy) / (0.85 ** 2))
	prf /= np.sum(prf)
	bare_ann = _bare_ann_fraction(prf)

	R_st = Rc.copy()
	R_st[:, 40:49, 40:49] += 200.0 * prf[None, :, :]
	R_fl = Rc.copy()
	R_fl[10:13, 26:35, 58:67] += 120.0 * prf[None, :, :]
	R_nu = rng.normal(0.0, sig, (T, ny, nx))

	sig2 = np.full((T, ny, nx), sig * sig, dtype=np.float64)
	bad = np.zeros((T, ny, nx), dtype=bool)
	ok = np.ones((ny, nx), dtype=bool)
	ok[:2, :] = False
	ok[-2:, :] = False
	ok[:, :2] = False
	ok[:, -2:] = False
	fr = np.arange(T, dtype=np.int64)
	mjd = 60000.0 + np.arange(T, dtype=np.float64) * 0.01

	bc, mc = fit_episode_tukey_radon(Rc, sig2, bad, ok, ok, fr, mjd=mjd)
	bs, _ = fit_episode_tukey_radon(R_st, sig2, bad, ok, ok, fr, mjd=mjd)
	bf, _ = fit_episode_tukey_radon(R_fl, sig2, bad, ok, ok, fr, mjd=mjd)
	bn, mn = fit_episode_tukey_radon(R_nu, sig2, bad, ok, ok, fr, mjd=mjd)

	clean_ok = ok.copy()
	clean_ok[72:, 12:25] = False
	rms0 = float(np.sqrt(np.mean(bkg[:, clean_ok] ** 2)))
	rms1 = float(np.sqrt(np.mean(((Rc - bc)[:, clean_ok] - noise[:, clean_ok]) ** 2)))
	qp_s, qa_s = _dual_q5_normalized(R_st - bs, Rc - bc, prf, bare_ann, 44.0, 44.0, (0.0, 0.0), fr, np.full(T, 200.0))
	af = np.zeros(T)
	af[10:13] = 120.0
	qp_f, qa_f = _dual_q5_normalized(R_fl - bf, Rc - bc, prf, bare_ann, 30.0, 62.0, (0.0, 0.0), np.array([10, 11, 12]), af)
	return dict(
		red=round(1.0 - rms1 / max(rms0, 1e-12), 4),
		min_d2=mc['min_d2'],
		n_modes_tot=mc['n_modes_total'],
		q5_st=[round(qp_s, 4), round(qa_s, 4)],
		q5_fl=[round(qp_f, 4), round(qa_f, 4)],
		null_modes=mn['n_modes_total'],
		null_rms=round(float(np.sqrt(np.mean(bn[:, ok] ** 2))), 5),
	)


def _plot_diag(snaps):
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 9})
	rows = ['s94_331', 's94_326', 's67_south']
	cols = ['k1', 'fc', 'ep_tuk']
	hdrs = ['Stage-1 + K1', 'Full-chord Radon', 'Episode-local Tukey Radon']
	fig, axes = plt.subplots(3, 3, figsize=(9.2, 7.6), gridspec_kw={'wspace': 0.34, 'hspace': 0.32, 'top': 0.91})
	for ri, lbl in enumerate(rows):
		sp = snaps[lbl]
		for ci, ck in enumerate(cols):
			ax = axes[ri, ci]
			im = ax.imshow(sp['imgs'][ck], origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			m = sp['metrics'][ck]
			ttl = f"{m['m_d']:.2f} / {m['z5d']:.1f} / {m['psd']:.0f}"
			if ri == 0:
				ttl = f"{hdrs[ci]}\n{ttl}"
			ax.set_title(ttl, fontsize=8.2, pad=3.0)
			if ci == 0:
				ax.set_ylabel(f"{FIELD_LABELS[lbl]}\nPixel Y (px)", fontsize=8.8)
			if ri == 2:
				ax.set_xlabel('Pixel X (px)', fontsize=8.8)
			div = make_axes_locatable(ax)
			cax = div.append_axes('right', size='5%', pad=0.04)
			cb = fig.colorbar(im, cax=cax)
			cb.ax.tick_params(labelsize=7.0)
			if ci == 2:
				cb.set_label(r'Residual ($\sigma$)', fontsize=8.0)
	fig.suptitle(r'Unmasked full-sky (incl. straps) top-30 metrics: $\mathrm{MAD}/\sigma_{\mathrm{diff}}$ / $z_{5\mathrm{d}}$ / PSD peak ratio', y=0.975, fontsize=9.2)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(OUT_PNG, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f'saved={OUT_PNG}', flush=True)


def main():
	t0 = time.perf_counter()
	syn = _syn_test()
	print(f"SYN (waves + 3000σ bleed + 200 st + 120 fl + null): {syn}", flush=True)

	field_res = {}
	snaps = {}
	for lbl in FIELDS:
		fd = _load_field(lbl)
		st = _prep_stage1(fd)
		top = st['top30']

		t1 = time.perf_counter()
		b_fc, m_fc = fit_stage2_radon_curv_jackknife(st['D_k1'], st['sig2_3d'], st['bad_3d'], st['donor_ok'], st['sky_all'], top, r_h=5.0)
		t_fc = time.perf_counter() - t1

		t2 = time.perf_counter()
		b_ep, m_ep = fit_episode_tukey_radon(st['D_k1'], st['sig2_3d'], st['bad_3d'], st['donor_ok'], st['sky_all'], top, mjd=st['mjd'])
		t_ep = time.perf_counter() - t2

		met = {}
		for nm, b_arr in (('k1', 0.0), ('fc', b_fc), ('ep_tuk', b_ep)):
			Re = st['D_k1'] - b_arr
			m = _metrics_on_mask(Re, st, fd, st['sky_all'])
			m['eo_z_rms'] = _even_odd_z_rms(Re, st)
			m['strap'] = _strap_metrics(Re, st)
			met[nm] = m
		field_res[lbl] = dict(metrics=met, meta=dict(fc=m_fc, ep_tuk=m_ep), timing_s=dict(fc=round(t_fc, 2), ep_tuk=round(t_ep, 2)))
		print(
			f"  {lbl:10s} | k1 {met['k1']['m_d']:.2f}/{met['k1']['z5d']:.1f}/{met['k1']['psd']:.0f} "
			f"| fc {met['fc']['m_d']:.2f}/{met['fc']['z5d']:.1f}/{met['fc']['psd']:.0f} eo={met['fc']['eo_z_rms']:.2f} ({t_fc:.1f}s) "
			f"| ep {met['ep_tuk']['m_d']:.2f}/{met['ep_tuk']['z5d']:.1f}/{met['ep_tuk']['psd']:.0f} eo={met['ep_tuk']['eo_z_rms']:.2f} ({t_ep:.1f}s,m={m_ep['n_modes_total']})",
			flush=True,
		)
		if lbl in ('s94_331', 's94_326', 's67_south'):
			pk = int(top[len(top) // 2])
			sig_pk = np.sqrt(np.maximum(st['sig2_3d'][pk], 0.25))
			snaps[lbl] = dict(
				imgs=dict(
					k1=st['D_k1'][pk] / sig_pk,
					fc=(st['D_k1'] - b_fc)[pk] / sig_pk,
					ep_tuk=(st['D_k1'] - b_ep)[pk] / sig_pk,
				),
				metrics=met,
			)

	print("\nMulti-spot raw-cube blind Q5 (n=6) on s94_331 & s94_326...", flush=True)
	q5 = {}
	for lbl in ('s94_331', 's94_326'):
		fd = _load_field(lbl)
		st0 = _prep_stage1(fd)
		T = fd['flux_raw'].shape[0]
		bare_ann = _bare_ann_fraction(fd['prf_2d'])
		q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
		post_m = ~np.isin(np.arange(T), q_union)
		st_ef = np.sort(np.intersect1d(st0['top30'], np.flatnonzero(post_m)))
		amp_st = np.where(post_m, 200.0, 0.0)
		pk = int(st_ef[len(st_ef) // 2])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)
		mv_ef = st_ef[:min(8, len(st_ef))]
		amp_mv = np.where(np.isin(np.arange(T), mv_ef), 200.0, 0.0)
		st_pick = dict(sky_al=st0['sky_all'], on_ccd_al=st0['on_ccd_al'], sat_mask_al=st0['sat_mask_al'], w_static_al=st0['w_static_al'], strap_eval_2d=st0['strap_3_2d'])
		spots = _pick_multiple_spots(st_pick, n_spots=6, min_sep=10.0, avoid_strap=True)

		fr_all = np.sort(np.unique(np.r_[st0['top30'], fl_ef, mv_ef]))
		bep_0, _ = fit_episode_tukey_radon(st0['D_k1'], st0['sig2_3d'], st0['bad_3d'], st0['donor_ok'], st0['sky_all'], fr_all, mjd=st0['mjd'])
		q_f = {}
		for sname, vel, amp_t, ef in (('static_post_200', (0.0, 0.0), amp_st, st_ef), ('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef), ('mover_0p08', (0.08, 0.0), amp_mv, mv_ef)):
			vp = {'k1': [], 'ep_tuk': []}
			for sy, sx, _ in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				sti = _prep_stage1(fd, flux_override=f_inj)
				bep_i, _ = fit_episode_tukey_radon(sti['D_k1'], sti['sig2_3d'], sti['bad_3d'], sti['donor_ok'], sti['sky_all'], fr_all, mjd=sti['mjd'])
				for arm, Ri, R0 in (('k1', sti['D_k1'], st0['D_k1']), ('ep_tuk', sti['D_k1'] - bep_i, st0['D_k1'] - bep_0)):
					qp, _ = _dual_q5_normalized(Ri, R0, fd['prf_2d'], bare_ann, sy, sx, vel, ef, amp_t)
					vp[arm].append(round(qp, 4))
			q_f[sname] = {k: dict(med=round(float(np.median(v)), 4), min=round(float(np.min(v)), 4), max=round(float(np.max(v)), 4), vals=v) for k, v in vp.items()}
		q5[lbl] = q_f
		print(f"  [Q5] {lbl}: " + ", ".join(f"{sn}: ep={d['ep_tuk']['med']:.3f}[{d['ep_tuk']['min']:.3f}-{d['ep_tuk']['max']:.3f}](k1={d['k1']['med']:.3f})" for sn, d in q_f.items()), flush=True)

	payload = dict(synthetic=syn, fields=field_res, q5=q5, elapsed_s=round(time.perf_counter() - t0, 1))
	with open(OUT_JSON, 'w') as f:
		json.dump(payload, f, indent=2)
	print(f"Saved {OUT_JSON} ({payload['elapsed_s']}s)", flush=True)
	_plot_diag(snaps)


if __name__ == '__main__':
	main()

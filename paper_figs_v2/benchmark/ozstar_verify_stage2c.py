"""End-to-end ozstar verification of integrated Stage-2c (`stage2_orbit_template=True`,
single-pass zero-meaned other-orbit rank-6 SVD) across all 8 benchmark fields:

  - Compares `stage2_orbit_template=False` (`2b16a01`) vs `True` (Stage-2c) on:
      s22_shadow, s20_cliff, s43_ecl, s67_south, s20_c12, s94_331, s94_326, yzo
  - Saves 300-dpi 4x3 residual PNG `fig_final_stage2c_4fields_verified.png` showing
    the actual integrated `stage2_orbit_template=True` residuals on all 4 two-orbit fields
    (`S43_ECL`, `S67_SOUTH`, `S94_331`, `S94_326`): Stage-1 -> `2b16a01` -> Stage-2c!
  - Runs canonical raw-cube blind Q5 on `S94 326` & `S94 331` (3 spots x 4 scenarios:
    `static_post_200`, `static_ep_only_200`, `flare_3f_120`, `mover_0p08`) comparing
    `off [2b16a01]` vs `on [Stage-2c]`.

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
from ozstar_s94_arc_removal import _pick_spots
from ozstar_s94_arc_removal_v2 import _q5_canonical_any
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _fft_peak_ratio, _load_npz_field, _metrics
from ozstar_s94_orbit_and_veto_spline import _episode_sky_meta, _hi_elev_indices
from tessreduce.spline_background import fit_spline_strap_background, quiet_ref_indices

ALL_FIELDS = ('s22_shadow', 's20_cliff', 's43_ecl', 's67_south', 's20_c12', 's94_331', 's94_326', 'yzo')
FIG_FIELDS = (('s43_ecl', 56), ('s67_south', 186), ('s94_331', 185), ('s94_326', 130))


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


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_verify_stage2c'))
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	out = dict(fields={}, q5={})
	snaps = {}
	ref_map = dict(FIG_FIELDS)

	print('=== 1. Production 8-field comparison (Stage-2c OFF [2b16a01] vs ON) ===', flush=True)
	for lbl in ALL_FIELDS:
		fd = _load_npz_field(cache_dir, lbl)
		ta = time.perf_counter()
		R_off, rc_o, B_o, d_o = _run_prod(fd, use_orb=False, n_jobs=n_jobs)
		dt_off = round(time.perf_counter() - ta, 1)
		tb = time.perf_counter()
		R_on, rc_n, B_n, d_n = _run_prod(fd, use_orb=True, n_jobs=n_jobs)
		dt_on = round(time.perf_counter() - tb, 1)
		st = _ensure_bal(_eval_state(fd, R_on, B_n, rc_n, diag=d_n), B_n, R_on)
		mo, mn = _metrics(R_off, st, st['sky_al']), _metrics(R_on, st, st['sky_al'])
		orb_d = d_n.get('stage2_diag', {}).get('orbit_svd', {})
		rec = dict(off=mo, on=mn, dt_off_s=dt_off, dt_on_s=dt_on, orbit_svd=orb_d)
		ex = ''
		if lbl in ref_map:
			ti = ref_map[lbl]
			R_s1, _, _, _ = _run_prod(fd, use_orb=False, stage2=False, n_jobs=n_jobs)
			ms1 = _metrics(R_s1, st, st['sky_al'])
			sig_ti = np.sqrt(np.maximum(st['sig2'][ti], 0.25))
			ps1 = _fft_peak_ratio(R_s1[ti] / sig_ti, st['sky_al'])[0]
			po = _fft_peak_ratio(R_off[ti] / sig_ti, st['sky_al'])[0]
			pn = _fft_peak_ratio(R_on[ti] / sig_ti, st['sky_al'])[0]
			rec[f'psd_t{ti}'] = dict(s1=round(ps1, 1), off=round(po, 1), on=round(pn, 1))
			ex = f" t{ti}:{ps1:.0f}->{po:.0f}->{pn:.0f}"
			snaps[lbl] = (
				(R_s1[ti], sig_ti, st['on_ccd'], ms1, ps1),
				(R_off[ti], sig_ti, st['on_ccd'], mo, po),
				(R_on[ti], sig_ti, st['on_ccd'], mn, pn),
			)
		out['fields'][lbl] = rec
		print(f"  [{lbl:10s}] off={mo['m_d']:.2f}/{mo['z5d']:.1f}/{mo['psd']:.0f} -> on={mn['m_d']:.2f}/{mn['z5d']:.1f}/{mn['psd']:.0f} (orb={orb_d.get('n_active_frames',0)}, eps={orb_d.get('n_episodes',0)}, g={orb_d.get('med_gain',0)}){ex} [{dt_off}s->{dt_on}s]", flush=True)

	# 2. 300-dpi 4x3 visual verification PNG (all 4 two-orbit fields)
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 7.8})
	fig, axes = plt.subplots(4, 3, figsize=(10.6, 11.4), gridspec_kw={'wspace': 0.32, 'hspace': 0.36, 'top': 0.93, 'bottom': 0.05, 'left': 0.07, 'right': 0.94})
	for ri, (lbl, ti) in enumerate(FIG_FIELDS):
		for ci, ((img, sig_ti, on_c, mm, pt), tag) in enumerate(zip(
			snaps[lbl],
			[r'Stage-1 (bleed-iso)', r'Prod \texttt{2b16a01} (R+SL)', r'Stage-2c (+orb zm-SVD-6)'],
		)):
			ax = axes[ri, ci]
			im = ax.imshow(np.where(on_c, img / sig_ti, np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			ax.set_title(f"{lbl.upper()} t={ti}: {tag}\n{mm['m_d']:.2f}/{mm['z5d']:.1f}/{mm['psd']:.0f} (t{ti}={pt:.0f})", fontsize=7.4, pad=2.8)
			if ci == 0:
				ax.set_ylabel('Pixel Y (px)', fontsize=8.0)
			if ri == 3:
				ax.set_xlabel('Pixel X (px)', fontsize=8.0)
			div = make_axes_locatable(ax)
			cb = fig.colorbar(im, cax=div.append_axes('right', size='5%', pad=0.04))
			cb.ax.tick_params(labelsize=6.4)
			if ci == 2:
				cb.set_label(r'Residual ($\sigma$)', fontsize=7.0)
	fig.suptitle(r'Integrated production \texttt{bkg-3d-precision}: Stage-1 vs \texttt{2b16a01} vs Stage-2c (\texttt{orbit\_svd})', y=0.968, fontsize=9.8)
	p_png = os.path.join(bench_out, 'fig_final_stage2c_4fields_verified.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"\nsaved={p_png}", flush=True)

	# 3. Canonical raw-cube blind Q5 (S94 326 & S94 331, 3 spots x 4 scenarios, ON end-to-end vs upstream OFF)
	print('\n=== 2. Canonical raw-cube blind Q5 (S94 326 & S94 331, integrated Stage-2c ON vs upstream 2b16a01) ===', flush=True)
	prev_zl_path = os.path.join(bench_out, 'ozstar_s94_orbit_zeroleak.json')
	prev_q5 = {}
	if os.path.isfile(prev_zl_path):
		with open(prev_zl_path) as f:
			prev_q5 = json.load(f).get('q5', {})
	for lbl, ep_idx in [('s94_326', 2), ('s94_331', 3)]:
		fd = _load_npz_field(cache_dir, lbl)
		R0_on, rc0, B0, d0 = _run_prod(fd, use_orb=True, n_jobs=n_jobs)
		st = _ensure_bal(_eval_state(fd, R0_on, B0, rc0, diag=d0), B0, R0_on)
		T = fd['flux_raw'].shape[0]
		top0 = st['top']
		elev0 = _hi_elev_indices(st['B_al'], st['on_ccd'], top0)
		_, ep_meta0 = _episode_sky_meta(st['B_al'], fd['mjd'], st['on_ccd'], elev0)
		ep_ef = ep_meta0[ep_idx]['frames']
		spots = _pick_spots(st['sky_al'], n_spots=3, min_sep=14.0)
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

		lrec = {}
		for scen, vel, amp_t, ef in [
			('static_post_200', (0.0, 0.0), amp_st, st_ef),
			('static_ep_only_200', (0.0, 0.0), amp_ep, ep_ef),
			('flare_3f_120', (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', (0.08, 0.0), amp_mv, mov_ef),
		]:
			pn_v, an_v = [], []
			for sy, sx in spots:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				Ri_n, _, _, _ = _run_prod(dict(fd, flux_raw=f_inj), use_orb=True, n_jobs=n_jobs)
				qp1, qa1 = _q5_canonical_any(Ri_n, R0_on, fd['prf_2d'], sy, sx, vel, ef, amp_t)
				pn_v.append(round(qp1, 4))
				an_v.append(round(qa1, 4))
			mn_p = round(float(np.median(pn_v)), 4)
			off_ref = prev_q5.get(lbl, {}).get(scen, {}).get('prod', {}).get('prf')
			dlt = round(mn_p - float(off_ref), 4) if off_ref is not None else None
			lrec[scen] = dict(off_prf_upstream=off_ref, on_prf=mn_p, delta=dlt, on_ann=round(float(np.median(an_v)), 4), on_vals=pn_v)
			dlt_s = f"{dlt:+.4f}" if dlt is not None else 'n/a'
			print(f"  [{lbl:7s} {scen:18s}] off_up={off_ref} -> on={mn_p:.4f} ({dlt_s}, a={lrec[scen]['on_ann']:.3f})", flush=True)
		out['q5'][lbl] = lrec

	out['elapsed_s'] = round(time.perf_counter() - t0, 2)
	p_json = os.path.join(bench_out, 'ozstar_verify_stage2c.json')
	with open(p_json, 'w') as f:
		json.dump(out, f, indent=2)
	print(f"DONE elapsed={out['elapsed_s']}s saved={p_json}", flush=True)


if __name__ == '__main__':
	main()

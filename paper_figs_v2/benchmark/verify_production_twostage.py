"""Step 3: End-to-end production-API verification of `tessreduce(..., bkg_method='spline')`
(default `bkg_stage2_mode='radon'`, leave-t-out neighbor-selected bounded-Tukey windowed
2D curved-Radon) vs `tessreduce(..., bkg_method='default')` on branch `bkg-3d-precision`.

Evaluates unmasked full on-CCD non-star sky INCLUDING all strap columns.
Zero network calls (uses cached TPFs, Gaia CSVs, PRF/TESSVectors offline hooks).
Verifies:
  1. Real `tessreduce.reduce()` API for `bkg_method='default'` vs `bkg_method='spline'`
     across all 8 fields + `s67_south` with `bkg_prnu_flat` loaded from `t0_cache`.
  2. Even-minus-odd high-sky median z-map RMS (`even_odd_z_rms`) confirming zero parity flicker.
  3. Downstream `diff_lc(plot=False)` smoke check on `yzo` and `s67_south` for both methods.
  4. Multi-spot (`n=6` off-strap; `n=3` strap `dx=0` and wing `dx=+2` on `s20_c12`) raw-cube
     blind `Q5_prf` and bare-norm `Q5_ann` across `default_2stage`, `k1_only`, and production
     `spline` (`stage2_mode='radon'`), storing EVERY per-spot value plus `med`, `iqr`, `min`, `max`.
  5. House-style 300-dpi publication figures (cividis 2D residual maps, unmasked full 90x90 frames,
     clean non-overlapping layout):
       - `../data/benchmark/bkg_review/checkpoints/fig_production_default_vs_spline_2d.png`
       - `../data/benchmark/bkg_review/checkpoints/fig_production_default_vs_spline_summary.png`
  6. Writes: `../data/benchmark/bkg_review/production_twostage_verified.json`
"""
import contextlib
import io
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
from scipy.ndimage import shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

import tessreduce as tr
import eval_3d_background_suite as ev
from bench_twostage_baseline import (
	FIELDS,
	FIELD_LABELS,
	T1_CACHE,
	TPF_MAP,
	_offline_tessreduce_hooks,
	_strap_metrics,
	_write_offline_gaia_csv,
	run_true_default_2stage,
)
from bench_twostage_verified import (
	_bare_ann_fraction,
	_dual_q5_normalized,
	_pick_multiple_spots,
)
from bench_twostage_zeroleak import _inject_prf_raw, _shift_noise_floor
from diagnose_e0_blindspot_physics import _metrics_on_mask
from tessreduce.spline_background import (
	build_spline_static_weights,
	fit_spline_strap_background,
	physical_strap_columns,
	quiet_ref_indices,
)

BKG_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review'))
T0_CACHE = os.path.join(BKG_DIR, 't0_cache')
CKPT_DIR = os.path.join(BKG_DIR, 'checkpoints')
STAGE2_JSON = os.path.join(BKG_DIR, 'stage2_decision.json')
SCALING_JSON = os.path.join(BKG_DIR, 'radon_scaling_266.json')
OUT_JSON = os.path.join(BKG_DIR, 'production_twostage_verified.json')
OUT_2D = os.path.join(CKPT_DIR, 'fig_production_default_vs_spline_2d.png')
OUT_SUM = os.path.join(CKPT_DIR, 'fig_production_default_vs_spline_summary.png')

Q5_FIELDS = ['s94_331', 's94_326', 's67_south', 's20_cliff', 's20_c12', 'yzo']


def _load_field(lbl):
	orig = ev.CACHE_DIR
	ev.CACHE_DIR = T1_CACHE
	try:
		return ev.load_cached_field(lbl)
	finally:
		ev.CACHE_DIR = orig


def _run_prod_tessreduce(lbl, fd, bkg_method='spline', prnu_flat=None, run_diff_lc=False):
	t0 = time.perf_counter()
	cat_csv = _write_offline_gaia_csv(lbl, fd)
	T = fd['flux_raw'].shape[0]
	diff_lc_ok = None
	diff_lc_nfin = None
	with _offline_tessreduce_hooks(fd), contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
		warnings.simplefilter('ignore')
		kw = dict(
			tpf=TPF_MAP[lbl], catalogue_path=cat_csv, calibrate=False,
			plot=False, verbose=0, kernel_match=False, corr_correction=False,
			reduce=False, parallel=True, num_cores=8, backend='threading',
			sourcehunt=True, ref_type='stack', bkg_method=bkg_method,
			create_lc=False, ref_ind=int(fd['ref_rel']),
		)
		if bkg_method == 'spline' and prnu_flat is not None:
			kw['bkg_prnu_flat'] = prnu_flat
		r = tr.tessreduce(**kw)
		r.flux_raw = np.asarray(fd['flux_raw'], dtype=np.float64).copy()
		r.flux = r.flux_raw.copy()
		r.eflux = np.asarray(fd['eflux'], dtype=np.float64).copy() if fd['eflux'] is not None else None
		r.shift = np.asarray(fd['shift'], dtype=np.float64).copy()
		r.mjd = np.asarray(fd['mjd'], dtype=np.float64).copy()
		r.quality = np.zeros(T, dtype=int)
		r.ref_ind = int(fd['ref_rel'])
		r.wcs = fd['wcs']
		r.column = int(fd['column'])
		r.sector = int(fd['sector'])
		r.camera = int(fd['camera'])
		r.ccd = int(fd['ccd'])
		r._raw_nan_mask = np.asarray(fd['raw_nan_mask'], dtype=bool).copy()
		r._texp_seconds = float(fd['texp_s'])
		r._vector_path = '__offline_disabled__'
		r.reduce()
		if run_diff_lc:
			try:
				lc, _ = r.diff_lc(plot=False)
				diff_lc_ok = True
				diff_lc_nfin = int(np.sum(np.isfinite(lc[1])))
			except Exception:
				diff_lc_ok = False
				diff_lc_nfin = 0
	elapsed = time.perf_counter() - t0
	return r, elapsed, diff_lc_ok, diff_lc_nfin


def _eval_mask_state(fd, r_sp):
	ny, nx = r_sp.flux.shape[1:]
	d = getattr(r_sp, '_spline_bkg_diagnostics', {}) or {}
	texp = float(d.get('t_exp_eff_seconds', fd['texp_s']))
	sigq = float(d.get('sigma_quiet_counts', 1.0))
	B_raw = np.asarray(r_sp.bkg, dtype=np.float64)
	sky_1d = np.nanmedian(B_raw, axis=(1, 2))
	T = len(sky_1d)
	top30 = np.sort(np.argsort(sky_1d)[::-1][:min(30, T)])

	im_2d = np.asarray(d.get('imaging_mask_2d', fd['on_ccd_2d']), dtype=bool)
	on_ccd = fd['on_ccd_2d'] & im_2d
	border = np.zeros((ny, nx), dtype=bool)
	border[:2, :] = True
	border[-2:, :] = True
	border[:, :2] = True
	border[:, -2:] = True
	on_ccd_al = on_ccd & (~border) & np.isfinite(r_sp.ref)

	sh = np.asarray(r_sp.shift, dtype=np.float64)
	max_dx = int(np.ceil(np.nanmax(np.abs(sh[:, 1])))) if np.isfinite(sh).any() else 1
	s1_cols = physical_strap_columns(nx, fd['column'], expand=1)
	s3_cols = physical_strap_columns(nx, fd['column'], expand=3)
	s_eval_cols = physical_strap_columns(nx, fd['column'], expand=max(3, 1 + max_dx))
	s1_2d = np.zeros((ny, nx), dtype=bool)
	s3_2d = np.zeros((ny, nx), dtype=bool)
	s_eval_2d = np.zeros((ny, nx), dtype=bool)
	if len(s1_cols):
		s1_2d[:, s1_cols] = True
	if len(s3_cols):
		s3_2d[:, s3_cols] = True
	if len(s_eval_cols):
		s_eval_2d[:, s_eval_cols] = True

	ws_al, _, _, sm_al, _ = build_spline_static_weights(
		np.where(on_ccd_al, np.asarray(r_sp.ref, dtype=np.float64), np.nan),
		fd['eflux'], fd['gaia_df'], fd['wcs'], s1_cols,
	)
	# Headline comparison mask is UNMASKED full on-CCD non-star sky INCLUDING all strap columns.
	sky_al = on_ccd_al & (~sm_al) & (ws_al > 0.55)
	if sky_al.sum() < 200:
		sky_al = on_ccd_al & (~sm_al) & (ws_al > 0.30)
	off_strap_al = sky_al & (~s_eval_2d)
	if off_strap_al.sum() < 200:
		off_strap_al = on_ccd_al & (~s_eval_2d) & (~sm_al) & (ws_al > 0.30)

	B_top = np.empty((len(top30), ny, nx), dtype=np.float64)
	for ki, ti in enumerate(top30):
		bt = np.maximum(np.nan_to_num(B_raw[ti], nan=0.0), 0.0)
		B_top[ki] = np.maximum(nd_shift(bt, [float(sh[ti, 0]), float(sh[ti, 1])], mode='nearest', order=1), 0.0)
	sig2_full = np.full((T, ny, nx), sigq ** 2, dtype=np.float64)
	B_full = np.zeros((T, ny, nx), dtype=np.float64)
	B_full[top30] = B_top
	sig2_full[top30] = B_top / max(texp, 1.0) + sigq ** 2

	return dict(
		B_def=B_full, sig2_3d=sig2_full, sig2_3d_al=sig2_full, top30=top30, texp=texp, sigq=sigq,
		sky_al=sky_al, off_strap_al=off_strap_al, on_ccd_al=on_ccd_al, sat_mask_al=sm_al, w_static_al=ws_al,
		strap_1_2d=s1_2d, strap_3_2d=s3_2d, strap_eval_2d=s_eval_2d,
	)


def _even_odd_z_rms(R_in, st):
	"""RMS of (median(even top-30) - median(odd top-30)) / sigma on sky pixels."""
	top = st['top30']
	ev_f, od_f = top[::2], top[1::2]
	if len(ev_f) < 2 or len(od_f) < 2:
		return np.nan
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		med_ev = np.nanmedian(R_in[ev_f], axis=0)
		med_od = np.nanmedian(R_in[od_f], axis=0)
		sig_m = np.sqrt(np.maximum(np.nanmedian(st['sig2_3d'][top], axis=0), 0.25))
	dz = ((med_ev - med_od) / sig_m)[st['sky_al']]
	dz = dz[np.isfinite(dz)]
	return round(float(np.sqrt(np.mean(dz * dz))), 4) if len(dz) >= 50 else np.nan


def _eval_cube_metrics(R_in, st, fd, eval_mask=None):
	em = st['sky_al'] if eval_mask is None else eval_mask
	m = _metrics_on_mask(R_in, st, fd, em)
	if eval_mask is None:
		m['off_strap'] = _metrics_on_mask(R_in, st, fd, st['off_strap_al'])
	m['strap'] = _strap_metrics(R_in, st)
	m['eo_z_rms'] = _even_odd_z_rms(R_in, st)
	return m


def _summarize_spots(vals):
	arr = np.asarray(vals, dtype=np.float64)
	fin = arr[np.isfinite(arr)]
	if len(fin) == 0:
		return dict(med=np.nan, iqr=np.nan, min=np.nan, max=np.nan, n=0, vals=[])
	return dict(
		med=round(float(np.median(fin)), 4),
		iqr=round(float(np.percentile(fin, 75) - np.percentile(fin, 25)), 4),
		min=round(float(np.min(fin)), 4),
		max=round(float(np.max(fin)), 4),
		n=int(len(fin)),
		vals=[round(float(v), 4) for v in arr],
	)


def _pick_contiguous_mov_ef(st_ef, mjd, sky_1d, max_len=8):
	"""Return up to max_len consecutive elevated-sky frames inside one contiguous MJD run."""
	fr = np.sort(np.asarray(st_ef, dtype=np.int64))
	if len(fr) <= 1:
		return fr
	dts = np.diff(mjd)
	fin_dt = dts[np.isfinite(dts) & (dts > 0)]
	med_dt = float(np.median(fin_dt)) if len(fin_dt) > 0 else 1e9
	breaks = np.where((~np.isfinite(np.diff(mjd[fr]))) | (np.diff(mjd[fr]) > 1.8 * med_dt))[0] + 1
	runs = [r for r in np.split(fr, breaks) if len(r) > 0]
	best = max(runs, key=lambda r: (len(r), float(np.nanmedian(sky_1d[r]))))
	if len(best) > max_len:
		s0 = (len(best) - max_len) // 2
		best = best[s0:s0 + max_len]
	return best


def _run_prod_q5():
	q5_out = {}
	for lbl in Q5_FIELDS:
		fd = _load_field(lbl)
		T, ny, nx = fd['flux_raw'].shape
		bare_ann = _bare_ann_fraction(fd['prf_2d'])

		_, rc0, B0, d0 = fit_spline_strap_background(
			fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
			fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
			enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
			texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
			strap_jackknife=True, stage2_refine=False,
		)
		sky_1d = np.nanmedian(B0, axis=(1, 2))
		top30 = np.sort(np.argsort(sky_1d)[::-1][:min(30, T)])
		q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))

		im_2d = np.asarray(d0.get('imaging_mask_2d', fd['on_ccd_2d']), dtype=bool)
		on_ccd = fd['on_ccd_2d'] & im_2d
		s1_cols = physical_strap_columns(nx, fd['column'], expand=1)
		s_eval_cols = physical_strap_columns(nx, fd['column'], expand=3)
		s_eval_2d = np.zeros((ny, nx), dtype=bool)
		if len(s_eval_cols):
			s_eval_2d[:, s_eval_cols] = True
		ws0, _, _, sm0, _ = build_spline_static_weights(
			np.where(on_ccd, rc0, np.nan), fd['eflux'], fd['gaia_df'], fd['wcs'], s1_cols
		)
		st_pick = dict(sky_al=on_ccd, on_ccd_al=on_ccd, sat_mask_al=sm0, w_static_al=ws0, strap_eval_2d=s_eval_2d)
		spots = _pick_multiple_spots(st_pick, n_spots=6, min_sep=10.0, avoid_strap=True)

		post_mask = ~np.isin(np.arange(T), q_union)
		st_ef = np.sort(np.intersect1d(top30, np.flatnonzero(post_mask)))
		if len(st_ef) < 3:
			cand = np.flatnonzero(post_mask)
			st_ef = np.sort(cand[np.argsort(sky_1d[cand])[::-1][:min(10, len(cand))]])
		amp_st = np.where(post_mask, 200.0, 0.0)

		pk = int(st_ef[len(st_ef) // 2]) if len(st_ef) else int(top30[-1])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		if len(fl_ef) == 0:
			fl_ef = np.array([pk], dtype=np.int64)
		amp_fl = np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0)

		mov_ef = _pick_contiguous_mov_ef(st_ef, np.asarray(fd['mjd'], dtype=np.float64), sky_1d, max_len=8)
		amp_mv = np.where(np.isin(np.arange(T), mov_ef), 200.0, 0.0)

		scenarios = [
			('static_post_200', spots, (0.0, 0.0), amp_st, st_ef),
			('flare_3f_120', spots, (0.0, 0.0), amp_fl, fl_ef),
			('mover_0p08', spots, (0.08, 0.0), amp_mv, mov_ef),
		]
		if lbl == 's20_c12':
			scols = physical_strap_columns(nx, fd['column'], expand=0)
			if len(scols):
				cx0 = int(scols[len(scols) // 2])
				ys_cand = [20, 45, 68]
				st_spots = [(y, cx0, 0.0) for y in ys_cand if 9 <= y < ny - 9 and 9 <= cx0 < nx - 9]
				wg_spots = [(y, min(nx - 10, cx0 + 2), 0.0) for y in ys_cand if 9 <= y < ny - 9 and 9 <= cx0 + 2 < nx - 9]
				scenarios.append(('strap_dx0_200', st_spots, (0.0, 0.0), amp_st, st_ef))
				scenarios.append(('wing_dx2_200', wg_spots, (0.0, 0.0), amp_st, st_ef))

		R0_def, _, _, _, _, _ = run_true_default_2stage(lbl, fd)
		R0_k1, _, _, _ = fit_spline_strap_background(
			fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
			fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
			enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
			texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
			strap_jackknife=True, stage2_refine=False,
		)
		R0_sp, _, _, _ = fit_spline_strap_background(
			fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
			fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
			enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
			texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
			strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
		)

		f_res = dict(bare_ann_frac=round(bare_ann, 4), spots=spots, scenarios={})
		for sname, sp_list, vel, amp_t, ef in scenarios:
			vals = {k: {'prf': [], 'ann': []} for k in ('default_2stage', 'k1_only', 'prod_spline')}
			for sy, sx, _ in sp_list:
				f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=vel, t0=int(ef[0]))
				fd_i = dict(fd)
				fd_i['flux_raw'] = f_inj
				Ri_def, _, _, _, _, _ = run_true_default_2stage(lbl, fd_i)
				Ri_k1, _, _, _ = fit_spline_strap_background(
					f_inj, fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
					fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
					enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
					texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
					strap_jackknife=True, stage2_refine=False,
				)
				Ri_sp, _, _, _ = fit_spline_strap_background(
					f_inj, fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
					fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
					enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
					texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
					strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
				)
				for arm, Ri, R0 in (
					('default_2stage', Ri_def, R0_def),
					('k1_only', Ri_k1, R0_k1),
					('prod_spline', Ri_sp, R0_sp),
				):
					qp, qa = _dual_q5_normalized(Ri, R0, fd['prf_2d'], bare_ann, sy, sx, vel, ef, amp_t)
					vals[arm]['prf'].append(qp)
					vals[arm]['ann'].append(qa)
			sc_out = {}
			for arm in ('default_2stage', 'k1_only', 'prod_spline'):
				sp_p = _summarize_spots(vals[arm]['prf'])
				sp_a = _summarize_spots(vals[arm]['ann'])
				sc_out[arm] = dict(prf=sp_p, ann=sp_a)
			f_res['scenarios'][sname] = sc_out
		q5_out[lbl] = f_res
		print(f"[Q5] {lbl}: " + ", ".join(
			f"{k}={v['prod_spline']['prf']['med']:.3f}[{v['prod_spline']['prf']['min']:.3f}-{v['prod_spline']['prf']['max']:.3f}]"
			f"(def={v['default_2stage']['prf']['med']:.3f},k1={v['k1_only']['prf']['med']:.3f})"
			for k, v in f_res['scenarios'].items()
		), flush=True)
	return q5_out


def _setup_rc():
	has_tex = shutil.which('latex') is not None
	rc = {
		'text.usetex': has_tex,
		'font.family': 'serif',
		'font.size': 9,
		'axes.labelsize': 10.0,
		'axes.titlesize': 8.2,
		'xtick.labelsize': 7.8,
		'ytick.labelsize': 7.8,
		'legend.fontsize': 7.6,
	}
	if has_tex:
		rc['text.latex.preamble'] = r'\usepackage{amsmath}'
	plt.rcParams.update(rc)


def _plot_2d(snaps, row_order):
	_setup_rc()
	n_r = len(row_order)
	fig, axes = plt.subplots(
		n_r, 2, figsize=(7.0, 2.08 * n_r),
		gridspec_kw={'wspace': 0.34, 'hspace': 0.42, 'top': 0.952, 'bottom': 0.032, 'left': 0.12, 'right': 0.92},
	)
	headers = ['Production default 2-stage', 'Production spline (K1+Radon)']
	for ri, rkey in enumerate(row_order):
		sp = snaps[rkey]
		for ci, ck in enumerate(['default', 'spline']):
			ax = axes[ri, ci]
			im = ax.imshow(sp['imgs'][ck], origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
			m = sp['metrics'][ck]
			if rkey == 's67_t0':
				mf = sp['metrics_full'][ck]
				lbl_c = 'Default 2-stage' if ci == 0 else 'Spline+T0+K1+Radon'
				ttl = f"{lbl_c} full: {mf['m_d']:.2f}/{mf['z5d']:.1f}/{mf['psd']:.0f}\n(ov: {m['m_d']:.2f}/{m['z5d']:.1f}/{m['psd']:.0f})"
			else:
				ttl = f"t30: {m['m_d']:.2f} / {m['z5d']:.1f} / {m['psd']:.0f}"
				if ri == 0:
					ttl = f"{headers[ci]}\n{ttl}"
			ax.set_title(ttl, fontsize=7.8, pad=3.0)
			if ci == 0:
				ax.set_ylabel(f"{sp['row_label']}\nPixel Y (px)", fontsize=8.6)
			if ri == n_r - 1:
				ax.set_xlabel('Pixel X (px)', fontsize=8.6)
			div = make_axes_locatable(ax)
			cax = div.append_axes('right', size='5%', pad=0.04)
			cb = fig.colorbar(im, cax=cax)
			cb.ax.tick_params(labelsize=7.0)
			cb.set_label(r'Residual ($\sigma$)', fontsize=7.6)
	fig.suptitle(
		r'Peak-glare frame (unmasked full 90$\times$90 incl. straps); top-30 sky ($\mathrm{MAD}/\sigma_{\mathrm{diff}}$ / $z_{5\mathrm{d}}$ / PSD peak)',
		y=0.985, fontsize=8.4,
	)
	os.makedirs(CKPT_DIR, exist_ok=True)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(OUT_2D, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f'saved={OUT_2D}', flush=True)


def _plot_summary(fields_res, t0_ov, q5_multi):
	_setup_rc()
	fig = plt.figure(figsize=(10.4, 6.8))
	gs_top = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.895, bottom=0.585, wspace=0.28)
	gs_bot = fig.add_gridspec(1, 2, left=0.065, right=0.985, top=0.415, bottom=0.085, wspace=0.20)

	x = np.arange(len(FIELDS))
	x_lbls = ['S22', 'S20\nCliff', 'S43', 'S67', 'S20\nC12', 'S94\n331', 'S94\n326', 'YZO']
	idx_s67 = FIELDS.index('s67_south')
	panel_specs = [
		('m_d', r'Top-30 scatter (MAD / $\sigma_{\mathrm{diff}}$)', False, 1.0, r'$\sigma_{\mathrm{diff}}$ floor (1.0)'),
		('z5d', r'Top-30 5$\times$5 box-mean p95 ($z_{5\mathrm{d}}$)', True, 2.0, r'Noise ref. ($z_{5\mathrm{d}}=2$)'),
		('psd', 'Top-30 2D FFT PSD peak ratio', True, 15.0, r'Ref. (PSD = 15)'),
	]
	l_h, l_l = None, None
	for pi, (mkey, ylabel, is_log, ref_y, ref_lbl) in enumerate(panel_specs):
		ax = fig.add_subplot(gs_top[0, pi])
		yd = [fields_res[f]['default'][mkey] for f in FIELDS]
		ys = [fields_res[f]['spline'][mkey] for f in FIELDS]
		ax.plot(x - 0.14, yd, color='black', marker='o', ms=5.4, ls='None', label='Production default 2-stage', zorder=3)
		ax.plot(x + 0.14, ys, color='royalblue', marker='^', ms=5.8, ls='None', label='Production spline (K1+Radon)', zorder=4)
		if t0_ov is not None:
			ax.plot([idx_s67 + 0.14], [t0_ov['spline_t0_full'][mkey]], color='crimson', marker='D', ms=6.0, ls='None', zorder=5,
					label=r'S67 spline + T0 \texttt{prnu\_flat} (full)')
		ax.axhline(ref_y, color='0.45', ls=':', lw=1.0, zorder=1, label=ref_lbl)
		if is_log:
			ax.set_yscale('log')
			ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
			ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs='all', numticks=40))
		ax.set_xticks(x)
		ax.set_xticklabels(x_lbls, fontsize=7.6)
		ax.set_xlim(-0.55, len(FIELDS) - 0.45)
		ax.set_ylabel(ylabel, fontsize=9.8)
		ax.set_title(ref_lbl, fontsize=7.6, color='0.35', pad=2.5)
		if pi == 0:
			ax.set_ylim(0.75, 4.35)
			h0, lb0 = ax.get_legend_handles_labels()
			l_h = h0[:-1]
			l_l = lb0[:-1]
		else:
			ax.set_ylim(1.0, None)
	if l_h:
		fig.legend(l_h, l_l, loc='upper center', ncol=3, bbox_to_anchor=(0.525, 0.978), fontsize=8.0, frameon=True)

	# Bottom row: Q5_PRF (left) and bare-norm Q5_ANN (right), median + min-max range across spots
	scen_meta = [
		('static_post_200', 'o', 'Static 200'),
		('flare_3f_120', 'D', 'Flare 3f 120'),
		('mover_0p08', 'v', 'Mover 0.08'),
		('strap_dx0_200', 'P', 'Strap dx=0'),
		('wing_dx2_200', 'X', 'Wing dx=+2'),
	]
	f_lbls = ['S94\n331', 'S94\n326', 'S67\nSouth', 'S20\nCliff', 'S20\nC12', 'YZO\nCtrl']
	arm_specs = [
		('default_2stage', -0.06, 'black', 'none', 'Default 2-stage'),
		('k1_only', 0.0, 'slategray', 'slategray', 'Stage-1 + K1 only'),
		('prod_spline', 0.06, 'royalblue', 'royalblue', 'Production spline (K1+Radon)'),
	]

	for qi, (qkey, ylbl, ttl, y_band, y_lims) in enumerate([
		('prf', r'Blind recovery ($Q_{5,\mathrm{PRF}}$)', r'Raw-cube blind $Q_{5,\mathrm{PRF}}$ (median \& min--max; $n=6$ off-strap, $n=3$ strap/wing)', True, (0.94, 1.025)),
		('ann', r'Blind recovery ($Q_{5,\mathrm{ann}}$, bare-norm)', r'Raw-cube blind $Q_{5,\mathrm{ann}}$ (median \& min--max; $n=6$ off-strap, $n=3$ strap/wing)', False, (0.72, 1.08)),
	]):
		ax = fig.add_subplot(gs_bot[0, qi])
		ylo, yhi = y_lims
		if y_band:
			ax.axhspan(0.985, 1.015, color='royalblue', alpha=0.13, zorder=0)
		ax.axhline(1.0, color='0.35', ls='--', lw=0.9, zorder=1)
		xs_f = []
		off_labels = []
		pos = 0.0
		for lbl in Q5_FIELDS:
			sc_map = q5_multi[lbl]['scenarios']
			present = [(k, mk, nm) for k, mk, nm in scen_meta if k in sc_map]
			xs_f.append(pos + 0.5 * max(len(present) - 1, 0) * 0.28)
			for ki, (sk, mk, _) in enumerate(present):
				xx = pos + ki * 0.28
				for akey, dx, ec, fc, _ in arm_specs:
					st_q = sc_map[sk][akey][qkey]
					med, lo, hi = st_q['med'], st_q['min'], st_q['max']
					if not np.isfinite(med):
						continue
					xp = xx + dx
					if med < ylo or med > yhi:
						y_edge = ylo + 0.002 if med < ylo else yhi - 0.002
						y_txt = ylo + 0.011 if med < ylo else yhi - 0.012
						if qkey == 'ann':
							y_txt = ylo + 0.045 if med < ylo else yhi - 0.05
						ax.annotate(
							f'{med:.2f}', xy=(xp, y_edge), xytext=(xp, y_txt),
							ha='center', va='center', fontsize=6.0, color=ec,
							arrowprops=dict(arrowstyle='->', color=ec, lw=0.7),
						)
						off_labels.append(med)
						continue
					ax.errorbar(
						xp, med, yerr=[[max(med - lo, 0.0)], [max(hi - med, 0.0)]],
						fmt=mk, ms=4.2, mfc=fc, mec=ec, ecolor=ec,
						elinewidth=0.75, capsize=1.6, mew=0.85, zorder=3 if akey != 'prod_spline' else 4,
					)
			pos += len(present) * 0.28 + 0.42
		ax.set_ylim(ylo, yhi)
		ax.set_xticks(xs_f)
		ax.set_xticklabels(f_lbls, fontsize=7.6)
		ax.set_ylabel(ylbl, fontsize=9.6)
		ax.set_title(ttl, fontsize=8.0, pad=3.5)

	# Shared legend cleanly between top and bottom rows (zero overlap with data!)
	h_arm = [
		plt.Line2D([], [], marker='o', ms=4.6, mfc=fc, mec=ec, mew=0.9, ls='None', label=nm)
		for _, _, ec, fc, nm in arm_specs
	]
	h_sc = [
		plt.Line2D([], [], marker=mk, ms=4.6, mfc='0.45', mec='0.45', ls='None', label=nm)
		for _, mk, nm in scen_meta
	]
	fig.legend(
		handles=h_arm + h_sc, loc='center', ncol=8,
		bbox_to_anchor=(0.525, 0.488), fontsize=7.1, frameon=True, columnspacing=1.1,
	)

	fig.suptitle(
		r'Unmasked full on-CCD sky including all strap columns (top row) and raw-cube blind injection recovery (bottom row)',
		y=0.996, fontsize=8.6,
	)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(OUT_SUM, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f'saved={OUT_SUM}', flush=True)


def main():
	t0_all = time.perf_counter()
	stage2_ref = {}
	if os.path.exists(STAGE2_JSON):
		with open(STAGE2_JSON) as f:
			stage2_ref = json.load(f)
	scaling_266 = {}
	if os.path.exists(SCALING_JSON):
		with open(SCALING_JSON) as f:
			scaling_266 = json.load(f)

	fields_res = {}
	snaps, row_order = {}, []
	t0_ov_res = None
	for lbl in FIELDS:
		fd = _load_field(lbl)
		do_lc = lbl in ('yzo', 's67_south')
		r_def, t_def, lc_def_ok, lc_def_n = _run_prod_tessreduce(lbl, fd, bkg_method='default', run_diff_lc=do_lc)
		r_sp, t_sp, lc_sp_ok, lc_sp_n = _run_prod_tessreduce(lbl, fd, bkg_method='spline', run_diff_lc=do_lc)
		st = _eval_mask_state(fd, r_sp)
		m_def = _eval_cube_metrics(np.asarray(r_def.flux, dtype=np.float64), st, fd)
		m_sp = _eval_cube_metrics(np.asarray(r_sp.flux, dtype=np.float64), st, fd)
		ny, nx = r_sp.flux.shape[1:]
		alpha_sh = _shift_noise_floor(np.asarray(r_sp.shift, dtype=np.float64), st['top30'], ny, nx)

		d_sp = getattr(r_sp, '_spline_bkg_diagnostics', {}) or {}
		rec = dict(
			alpha_shift=round(alpha_sh, 4),
			timing_s=dict(default=round(t_def, 2), spline=round(t_sp, 2)),
			default=m_def,
			spline=m_sp,
			strap_jk=d_sp.get('strap_jackknife_diag', {}),
			stage2=d_sp.get('stage2_diag', {}),
			prnu_flat_applied=bool(d_sp.get('prnu_flat_applied', False)),
		)
		if do_lc:
			rec['diff_lc_smoke'] = dict(
				default_ok=lc_def_ok, default_nfin=lc_def_n,
				spline_ok=lc_sp_ok, spline_nfin=lc_sp_n,
			)
		fields_res[lbl] = rec

		pk = int(st['top30'][len(st['top30']) // 2])
		sig_pk = np.sqrt(np.maximum(st['sig2_3d'][pk], 0.25))
		row_order.append(lbl)
		snaps[lbl] = dict(
			row_label=FIELD_LABELS[lbl],
			imgs=dict(
				default=np.asarray(r_def.flux[pk], dtype=np.float64) / sig_pk,
				spline=np.asarray(r_sp.flux[pk], dtype=np.float64) / sig_pk,
			),
			metrics=dict(default=m_def, spline=m_sp),
		)
		print(
			f"{lbl:10s} | def {m_def['m_d']:.2f}/{m_def['z5d']:.1f}/{m_def['psd']:.0f} eo={m_def['eo_z_rms']:.2f} ({t_def:.1f}s) "
			f"| spl {m_sp['m_d']:.2f}/{m_sp['z5d']:.1f}/{m_sp['psd']:.0f} eo={m_sp['eo_z_rms']:.2f} ({t_sp:.1f}s)",
			flush=True,
		)

		if lbl == 's67_south':
			t0_npz = os.path.join(T0_CACHE, 's67_south_s051_hp_aligned.npz')
			if os.path.exists(t0_npz):
				z = np.load(t0_npz)
				pf_t0 = float(z['rel_d_cov']) * np.nan_to_num(np.asarray(z['hp_don_al'], dtype=np.float64), nan=0.0)
				ov = np.asarray(z['ov_mask'], dtype=bool) & st['sky_al']
				r_t0, t_t0, _, _ = _run_prod_tessreduce(lbl, fd, bkg_method='spline', prnu_flat=pf_t0)
				m_def_ov = _eval_cube_metrics(np.asarray(r_def.flux, dtype=np.float64), st, fd, eval_mask=ov)
				m_sp_ov = _eval_cube_metrics(np.asarray(r_sp.flux, dtype=np.float64), st, fd, eval_mask=ov)
				m_t0_ov = _eval_cube_metrics(np.asarray(r_t0.flux, dtype=np.float64), st, fd, eval_mask=ov)
				m_t0_full = _eval_cube_metrics(np.asarray(r_t0.flux, dtype=np.float64), st, fd)
				t0_ov_res = dict(
					n_px=int(np.sum(ov)), timing_s=round(t_t0, 2),
					default=m_def_ov, spline=m_sp_ov, spline_t0=m_t0_ov,
					default_full=m_def, spline_t0_full=m_t0_full,
				)
				row_order.append('s67_t0')
				snaps['s67_t0'] = dict(
					row_label='S67 (+T0)',
					imgs=dict(
						default=np.asarray(r_def.flux[pk], dtype=np.float64) / sig_pk,
						spline=np.asarray(r_t0.flux[pk], dtype=np.float64) / sig_pk,
					),
					metrics=dict(default=m_def_ov, spline=m_t0_ov),
					metrics_full=dict(default=m_def, spline=m_t0_full),
				)
				print(
					f"  S67 T0 full | def {m_def['m_d']:.2f}/{m_def['z5d']:.1f}/{m_def['psd']:.0f} "
					f"| spl+T0 {m_t0_full['m_d']:.2f}/{m_t0_full['z5d']:.1f}/{m_t0_full['psd']:.0f} "
					f"|| ov ({int(np.sum(ov))} px) | def {m_def_ov['m_d']:.2f}/{m_def_ov['z5d']:.1f}/{m_def_ov['psd']:.0f} "
					f"| spl {m_sp_ov['m_d']:.2f}/{m_sp_ov['z5d']:.1f}/{m_sp_ov['psd']:.0f} "
					f"| spl+T0 {m_t0_ov['m_d']:.2f}/{m_t0_ov['z5d']:.1f}/{m_t0_ov['psd']:.0f}",
					flush=True,
				)

	print("\nRunning multi-spot raw-cube blind Q5 (default, k1_only, prod_spline radon)...", flush=True)
	q5_multi = _run_prod_q5()

	payload = dict(
		default_stage2_mode='radon',
		fields=fields_res,
		s67_t0_ov=t0_ov_res,
		q5_multi=q5_multi,
		scaling_266_neighbor_radon=scaling_266,
		total_elapsed_s=round(time.perf_counter() - t0_all, 1),
	)
	with open(OUT_JSON, 'w') as f:
		json.dump(payload, f, indent=2)
	print(f"Saved {OUT_JSON} ({payload['total_elapsed_s']}s)", flush=True)

	_plot_2d(snaps, row_order)
	_plot_summary(fields_res, t0_ov_res, q5_multi)


if __name__ == '__main__':
	main()

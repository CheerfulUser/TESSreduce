"""Local post-OzSTAR evaluation and 300-dpi house-style figure renderer for the
multi-sector detector-coordinate `bkg_prnu_flat` pilot (`multisector-prnu-pilot`).

Reads:
  - `../data/benchmark/bkg_review/ozstar_prnu_pilot/multisector_prnu_pilot_results.json`
  - `../data/benchmark/bkg_review/ozstar_prnu_pilot/multisector_prnu_pilot_maps.npz`

Runs end-to-end `tessreduce` (`a52c881`, `bkg_method='spline'`) with `bkg_prnu_flat=None`
vs `bkg_prnu_flat=e_eb_2band` and `bkg_prnu_flat=e_eb_lt4` on the 30-min full-sector
transient/glare cutouts (`s20_c12`, `sn2020fqv`, `ftl`, `sn2020ghq`), and renders two
300-dpi double-column house-style (`3.0 * FIG_WIDTH`, `12 pt` labels, `9 pt` ticks/legends)
figures:
  - `../data/benchmark/bkg_review/ozstar_prnu_pilot/fig_multisector_prnu_2d_a52c881.png`
  - `../data/benchmark/bkg_review/ozstar_prnu_pilot/fig_multisector_prnu_summary_and_lcs_a52c881.png`
  - `../data/benchmark/bkg_review/ozstar_prnu_pilot/local_transient_and_2d_prnu_eval.json`
"""
import contextlib
import gc
import io
import json
import os
import shutil
import sys
import time
import warnings

for _tex_dir in ('/Library/TeX/texbin', '/usr/texbin', '/opt/homebrew/bin'):
	if os.path.isdir(_tex_dir) and _tex_dir not in os.environ.get('PATH', ''):
		os.environ['PATH'] = _tex_dir + os.pathsep + os.environ.get('PATH', '')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

import tessreduce as tr
from ozstar_multisector_prnu_pilot import (
	_blk6_rms,
	_evaluate_arm_metrics,
	_load_suite_npz,
	_mad_sigma,
	_run_a52c881_arm,
)
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR
from tessreduce.spline_background import build_spline_static_weights, physical_strap_columns

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
PILOT_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_pilot')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')
FIG_WIDTH = 240.0 / 72.27

OUT_JSON = os.path.join(PILOT_DIR, 'local_transient_and_2d_prnu_eval.json')
OUT_2D_PNG = os.path.join(PILOT_DIR, 'fig_multisector_prnu_2d_a52c881.png')
OUT_SUM_PNG = os.path.join(PILOT_DIR, 'fig_multisector_prnu_summary_and_lcs_a52c881.png')


def _apply_house_rc():
	has_latex = shutil.which('latex') is not None and shutil.which('pdflatex') is not None
	plt.rcParams.update({
		'text.usetex': bool(has_latex),
		'font.family': 'serif',
		'mathtext.fontset': 'cm',
		'font.size': 9,
		'axes.labelsize': 12,
		'axes.titlesize': 9,
		'xtick.labelsize': 9,
		'ytick.labelsize': 9,
		'legend.fontsize': 9,
		'axes.unicode_minus': False,
	})


def _break_gaps(x, y, max_dx=0.40):
	ok = np.isfinite(x) & np.isfinite(y)
	if int(np.sum(ok)) < 2:
		return x[ok], y[ok]
	xo = np.asarray(x[ok], dtype=np.float64)
	yo = np.asarray(y[ok], dtype=np.float64)
	sp = np.flatnonzero(np.diff(xo) > float(max_dx)) + 1
	if sp.size == 0:
		return xo, yo
	return np.insert(xo, sp, np.nan), np.insert(yo, sp, np.nan)


def _run_transient_with_flat(t_cfg, prnu_flat=None):
	import joblib
	with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings(), joblib.parallel_backend('threading', n_jobs=8):
		warnings.simplefilter('ignore')
		obj = tr.tessreduce(
			tpf=t_cfg['tpf'],
			catalogue_path=t_cfg['cat'],
			vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
			bkg_method='spline',
			bkg_stage2_rolling_2d=True,
			bkg_prnu_flat=prnu_flat,
			calibrate=False,
			corr_correction=False,
			plot=False,
			diagnostic_plot=False,
			verbose=0,
			backend='threading',
			num_cores=8,
		)
		mjd = np.asarray(obj.lc[0], dtype=np.float64)
		flux = np.asarray(obj.lc[1], dtype=np.float64)
		eflux = np.asarray(obj.lc[2], dtype=np.float64) if len(obj.lc) > 2 else np.full_like(flux, np.nan)
		if getattr(obj, '_flux_nokernel', None) is not None:
			f_save = obj.flux
			obj.flux = np.asarray(obj._flux_nokernel, dtype=np.float64)
			lc_nok, _ = obj.diff_lc(plot=False)
			f_nok = np.asarray(lc_nok[1], dtype=np.float64)
			obj.flux = f_save
		else:
			f_nok = flux.copy()
		sky_1d = np.nanmedian(obj.bkg, axis=(1, 2)).astype(np.float64)
	t0, t1 = t_cfg['baseline']
	m_pre = np.isfinite(mjd) & np.isfinite(flux) & (mjd >= t0) & (mjd <= t1)
	pre_med = float(np.median(flux[m_pre])) if int(np.sum(m_pre)) >= 5 else 0.0
	pre_rms = float(np.std(flux[m_pre])) if int(np.sum(m_pre)) >= 10 else np.nan
	pre_mad = float(1.4826 * np.median(np.abs(flux[m_pre] - pre_med))) if int(np.sum(m_pre)) >= 10 else np.nan
	m_pre_nk = np.isfinite(mjd) & np.isfinite(f_nok) & (mjd >= t0) & (mjd <= t1)
	nok_rms = float(np.std(f_nok[m_pre_nk])) if int(np.sum(m_pre_nk)) >= 10 else np.nan
	# Elevated-glare subset inside pre-SN or Orbit-1 glare window
	m_gl = np.isfinite(mjd) & np.isfinite(flux) & np.isfinite(sky_1d) & (mjd <= t1 + 1.5) & (sky_1d > np.nanpercentile(sky_1d, 80))
	gl_rms = float(np.std(flux[m_gl])) if int(np.sum(m_gl)) >= 6 else np.nan
	del obj
	gc.collect()
	return dict(
		mjd=mjd,
		flux=flux,
		flux_zeroed=flux - pre_med,
		eflux=eflux,
		f_nok=f_nok,
		sky_1d=sky_1d,
		pre_med=round(pre_med, 4),
		pre_rms=round(pre_rms, 4),
		pre_mad=round(pre_mad, 4),
		nokernel_pre_rms=round(nok_rms, 4),
		glare_rms=round(gl_rms, 4),
	)


def main():
	t0 = time.perf_counter()
	oz_json_p = os.path.join(PILOT_DIR, 'multisector_prnu_pilot_results.json')
	oz_npz_p = os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz')
	with open(oz_json_p, 'r') as fh:
		oz_res = json.load(fh)
	maps = np.load(oz_npz_p)

	# 1. End-to-end transient light-curve test (`sn2020ghq`, `sn2020fqv`, `ftl`, `sn2020yzo`)
	cache_npz_p = os.path.join(PILOT_DIR, 'prnu_pilot_figure_cache.npz')
	t_by_name = {t['name']: t for t in TARGETS}
	lc_eval = {}
	lc_curves = {}
	cache_arrays = {}
	use_cache = os.path.isfile(cache_npz_p)
	z_cache = np.load(cache_npz_p) if use_cache else None

	for tname in ('sn2020ghq', 'sn2020fqv', 'ftl', 'sn2020yzo'):
		t_cfg = t_by_name[tname]
		if use_cache and f'lc_{tname}_mjd' in z_cache.files:
			mjd = np.asarray(z_cache[f'lc_{tname}_mjd'], dtype=np.float64)
			t0_b, t1_b = t_cfg['baseline']
			arms_loaded = {}
			for aname in ('0', 'l4', '2b'):
				fl = np.asarray(z_cache[f'lc_{tname}_f_{aname}'], dtype=np.float64)
				ef = np.asarray(z_cache[f'lc_{tname}_ef_{aname}'], dtype=np.float64)
				fnk = np.asarray(z_cache[f'lc_{tname}_fnk_{aname}'], dtype=np.float64)
				sk = np.asarray(z_cache[f'lc_{tname}_sky_{aname}'], dtype=np.float64)
				mp = np.isfinite(mjd) & np.isfinite(fl) & (mjd >= t0_b) & (mjd <= t1_b)
				pmed = float(np.median(fl[mp])) if int(np.sum(mp)) >= 5 else 0.0
				prms = float(np.std(fl[mp])) if int(np.sum(mp)) >= 10 else np.nan
				pmad = float(1.4826 * np.median(np.abs(fl[mp] - pmed))) if int(np.sum(mp)) >= 10 else np.nan
				mp_nk = np.isfinite(mjd) & np.isfinite(fnk) & (mjd >= t0_b) & (mjd <= t1_b)
				nk_rms = float(np.std(fnk[mp_nk])) if int(np.sum(mp_nk)) >= 10 else np.nan
				mg = np.isfinite(mjd) & np.isfinite(fl) & np.isfinite(sk) & (mjd <= t1_b + 1.5) & (sk > np.nanpercentile(sk, 80))
				grms = float(np.std(fl[mg])) if int(np.sum(mg)) >= 6 else np.nan
				arms_loaded[aname] = dict(
					mjd=mjd, flux=fl, flux_zeroed=fl - pmed, eflux=ef, f_nok=fnk, sky_1d=sk,
					pre_med=round(pmed, 4), pre_rms=round(prms, 4), pre_mad=round(pmad, 4),
					nokernel_pre_rms=round(nk_rms, 4), glare_rms=round(grms, 4),
				)
			r_0, r_l4, r_2b = arms_loaded['0'], arms_loaded['l4'], arms_loaded['2b']
		else:
			e_2b = np.asarray(maps[f'{tname}_eb_2band'], dtype=np.float64)
			e_l4 = np.asarray(maps[f'{tname}_eb_lt4'], dtype=np.float64)
			r_0 = _run_transient_with_flat(t_cfg, prnu_flat=None)
			r_l4 = _run_transient_with_flat(t_cfg, prnu_flat=e_l4)
			r_2b = _run_transient_with_flat(t_cfg, prnu_flat=e_2b)
		cache_arrays[f'lc_{tname}_mjd'] = r_0['mjd']
		for aname, r_a in (('0', r_0), ('l4', r_l4), ('2b', r_2b)):
			cache_arrays[f'lc_{tname}_f_{aname}'] = r_a['flux']
			cache_arrays[f'lc_{tname}_ef_{aname}'] = r_a['eflux']
			cache_arrays[f'lc_{tname}_fnk_{aname}'] = r_a['f_nok']
			cache_arrays[f'lc_{tname}_sky_{aname}'] = r_a['sky_1d']

		m_both = np.isfinite(r_0['flux']) & np.isfinite(r_2b['flux'])
		df_rms = float(np.sqrt(np.mean((r_2b['flux'][m_both] - r_0['flux'][m_both]) ** 2))) if np.any(m_both) else np.nan
		lc_eval[tname] = dict(
			label=t_cfg['label'],
			no_flat=dict(pre_rms=r_0['pre_rms'], pre_mad=r_0['pre_mad'], nokernel_pre_rms=r_0['nokernel_pre_rms'], glare_rms=r_0['glare_rms']),
			eb_lt4=dict(pre_rms=r_l4['pre_rms'], pre_mad=r_l4['pre_mad'], nokernel_pre_rms=r_l4['nokernel_pre_rms'], glare_rms=r_l4['glare_rms']),
			eb_2band=dict(pre_rms=r_2b['pre_rms'], pre_mad=r_2b['pre_mad'], nokernel_pre_rms=r_2b['nokernel_pre_rms'], glare_rms=r_2b['glare_rms'], delta_flux_rms=round(df_rms, 4)),
		)
		lc_curves[tname] = (t_cfg, r_0, r_l4, r_2b)
		print(
			f"[LC {tname:10s}] pre_rms: {r_0['pre_rms']:.3f} -> lt4 {r_l4['pre_rms']:.3f} | 2b {r_2b['pre_rms']:.3f} e-/s "
			f"(nokern: {r_0['nokernel_pre_rms']:.3f} -> {r_2b['nokernel_pre_rms']:.3f}) "
			f"|| glare_rms: {r_0['glare_rms']:.3f} -> lt4 {r_l4['glare_rms']:.3f} | 2b {r_2b['glare_rms']:.3f} e-/s",
			flush=True,
		)

	# 2. Extract peak-glare 2D frames for 5 representative benchmark fields (`s67_south`, `s94_331`, `s94_326`, `s43_ecl`, `s20_c12`)
	row_specs = [
		('s67_south', 'S67 South (200 s)'),
		('s94_331', 'S94 331 (200 s)'),
		('s94_326', 'S94 326 (200 s)'),
		('s43_ecl', 'S43 Ecliptic (600 s)'),
		('s20_c12', 'S20 C12 (1800 s)'),
	]
	fig_rows = []
	for key, title in row_specs:
		fd = _load_suite_npz(S1_CACHE, key)
		e_2b = np.asarray(maps[f'{key}_eb_2band'], dtype=np.float64)
		if use_cache and f'im_{key}_z0' in z_cache.files:
			z0 = np.asarray(z_cache[f'im_{key}_z0'], dtype=np.float64)
			z1 = np.asarray(z_cache[f'im_{key}_z1'], dtype=np.float64)
			sky_mask = np.asarray(z_cache[f'im_{key}_skymask'], dtype=bool)
			off_2d = np.asarray(z_cache[f'im_{key}_off2d'], dtype=bool)
		else:
			dc_0, rc_0, B_0, _ = _run_a52c881_arm(fd, prnu_flat=None, n_jobs=8)
			dc_2b, rc_2b, B_2b, _ = _run_a52c881_arm(fd, prnu_flat=e_2b, n_jobs=8)

			ef_2d = np.nanmedian(fd['eflux'], axis=0) if fd['eflux'].ndim == 3 else fd['eflux']
			s1_cols = physical_strap_columns(dc_0.shape[2], fd['column'], expand=1)
			s5_cols = physical_strap_columns(dc_0.shape[2], fd['column'], expand=5)
			w_st, _, sig_q, sat_m, _ = build_spline_static_weights(
				np.where(fd['on_ccd_2d'], rc_0, np.nan), ef_2d, fd['gaia_df'], fd['wcs'], s1_cols
			)
			sky_mask = fd['on_ccd_2d'] & (~sat_m) & (w_st > 0.55)
			off_2d = sky_mask.copy()
			if len(s5_cols):
				off_2d[:, s5_cols] = False

			sky_1d = np.nanmedian(B_0, axis=(1, 2))
			pk = int(np.nanargmax(np.where(np.isfinite(sky_1d), sky_1d, -1e18)))
			sig_pk = np.sqrt(np.maximum(B_0[pk], 0.0) / max(float(fd['texp_s']), 1.0) + float(sig_q) ** 2)
			z0 = np.where(fd['on_ccd_2d'], dc_0[pk] / np.maximum(sig_pk, 0.4), np.nan)
			z1 = np.where(fd['on_ccd_2d'], dc_2b[pk] / np.maximum(sig_pk, 0.4), np.nan)

		cache_arrays[f'im_{key}_z0'] = z0.astype(np.float32)
		cache_arrays[f'im_{key}_z1'] = z1.astype(np.float32)
		cache_arrays[f'im_{key}_skymask'] = sky_mask
		cache_arrays[f'im_{key}_off2d'] = off_2d

		fig_rows.append(dict(
			key=key,
			title=title,
			e_pct=np.where(fd['on_ccd_2d'], 100.0 * e_2b, np.nan),
			z0=z0,
			z1=z1,
			dz=z0 - z1,
			pk_mad_0=_mad_sigma(z0[sky_mask]),
			pk_mad_1=_mad_sigma(z1[sky_mask]),
			pk_blk_0=_blk6_rms(z0, off_2d),
			pk_blk_1=_blk6_rms(z1, off_2d),
			f_res=oz_res['fields'][key],
		))

	if z_cache is not None:
		z_cache.close()
	np.savez_compressed(cache_npz_p, **cache_arrays)

	# Render Figure 1: 5 x 4 2D PRNU Flat & Peak-Glare Residual Comparison
	_apply_house_rc()
	fig, axes = plt.subplots(
		len(fig_rows), 4,
		figsize=(3.0 * FIG_WIDTH, 0.80 * len(fig_rows) * FIG_WIDTH),
		gridspec_kw={'wspace': 0.34, 'hspace': 0.44},
	)
	for ri, fr in enumerate(fig_rows):
		f_res = fr['f_res']
		ebd = f_res['eb_diag']
		n_don = ebd.get('n_donors', 0)
		r_sh = ebd.get('bands', {}).get('lt4px', {}).get('r_splithalf', 0.0)
		r_00 = f_res.get('lag_scan', {}).get('r_00', 0.0) or 0.0

		panels = [
			(
				fr['e_pct'], (-0.20, 0.20),
				(r'(a) Multi-Sector PRNU (\%)' + '\n' if ri == 0 else '')
				+ f"$N={n_don}$, $r_{{\\mathrm{{AB}}}}={r_sh:.2f}$, $r_{{00}}={r_00:.2f}$",
				None,
			),
			(
				fr['z0'], (-4.0, 4.0),
				(r'(b) \texttt{a52c881} No Flat ($\sigma$)' + '\n' if ri == 0 else '')
				+ f"MAD {fr['pk_mad_0']:.2f}, Blk6 {fr['pk_blk_0']:.2f}",
				None,
			),
			(
				fr['z1'], (-4.0, 4.0),
				(r'(c) + Blind PRNU Flat ($\sigma$)' + '\n' if ri == 0 else '')
				+ f"MAD {fr['pk_mad_1']:.2f}, Blk6 {fr['pk_blk_1']:.2f}",
				None,
			),
			(
				fr['dz'], (-2.0, 2.0),
				(r'(d) Removed PRNU ($\sigma$)' + '\n' if ri == 0 else '')
				+ f"$\\Delta$MAD {fr['pk_mad_1']-fr['pk_mad_0']:+.2f}",
				r'Residual ($\sigma$)',
			),
		]
		for ci, (arr, (vlo, vhi), ttl, cbl) in enumerate(panels):
			ax = axes[ri, ci]
			im_m = ax.imshow(arr, origin='lower', cmap='cividis', vmin=vlo, vmax=vhi)
			ax.set_title(ttl, fontsize=9, pad=3)
			if ci == 0:
				ax.set_ylabel(f"{fr['title']}\nY (px)", fontsize=12)
			else:
				ax.set_yticklabels([])
			if ri == len(fig_rows) - 1:
				ax.set_xlabel('X (px)', fontsize=12)
			cb = fig.colorbar(im_m, cax=make_axes_locatable(ax).append_axes('right', size='5%', pad=0.05))
			cb.ax.tick_params(labelsize=9)
			if cbl is not None:
				cb.set_label(cbl, fontsize=12)

	fig.savefig(OUT_2D_PNG, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"saved_2d_png={OUT_2D_PNG}", flush=True)

	# Render Figure 2: 3 x 2 Quantitative Summary (Split-Half & Coherent Variance + 4 Baseline-Centered Transient LCs)
	fig2, axes2 = plt.subplots(
		3, 2,
		figsize=(3.0 * FIG_WIDTH, 3.0 * FIG_WIDTH),
		gridspec_kw={'wspace': 0.30, 'hspace': 0.44},
	)
	ax_a, ax_b = axes2[0, 0], axes2[0, 1]

	eval_keys = ['s67_south', 's94_331', 's94_326', 's43_ecl', 's20_c12', 'sn2020yzo']
	short_lbls = ['S67', 'S94 331', 'S94 326', 'S43', 'S20 C12', 'YZO']
	x_pos = np.arange(len(eval_keys), dtype=np.float64)

	r_lt4 = [oz_res['fields'][k]['eb_diag'].get('bands', {}).get('lt4px', {}).get('r_splithalf', 0.0) for k in eval_keys]
	r_ge4 = [oz_res['fields'][k]['eb_diag'].get('bands', {}).get('4to20px', {}).get('r_splithalf', 0.0) for k in eval_keys]
	r_t00 = [oz_res['fields'][k].get('lag_scan', {}).get('r_00') or 0.0 for k in eval_keys]

	w_bar = 0.26
	ax_a.bar(x_pos - w_bar, r_lt4, width=w_bar, color='royalblue', label=r'Donor Split-Half ($<4\,$px)')
	ax_a.bar(x_pos, r_ge4, width=w_bar, color='#d95f02', label=r'Donor Split-Half ($4$--$20\,$px)')
	ax_a.bar(x_pos + w_bar, r_t00, width=w_bar, color='#1b9e77', label=r'Donor vs Target Stage-1 ($r_{00}$)')
	ax_a.axhline(0.0, color='0.4', lw=0.8)
	ax_a.set_xticks(x_pos)
	ax_a.set_xticklabels(short_lbls, rotation=15)
	ax_a.set_ylim(-0.10, 1.15)
	ax_a.set_ylabel('Spatial Correlation $r$')
	ax_a.set_title(r'Cross-Sector Reproducibility \& Target Registration')
	ax_a.legend(loc='upper right', frameon=True, borderpad=0.3, labelspacing=0.2)

	w1_0 = [oz_res['fields'][k]['a52c881_eval']['baseline_no_flat']['coherent_w1_1to2px_z2'] or 0.0 for k in eval_keys]
	w1_1 = [oz_res['fields'][k]['a52c881_eval']['blind_eb_2band']['coherent_w1_1to2px_z2'] or 0.0 for k in eval_keys]
	ax_b.bar(x_pos - 0.16, w1_0, width=0.30, color='black', label=r'\texttt{a52c881} (No Flat)')
	ax_b.bar(x_pos + 0.16, w1_1, width=0.30, color='royalblue', label=r'\texttt{a52c881} + Blind PRNU Flat')
	ax_b.set_xticks(x_pos)
	ax_b.set_xticklabels(short_lbls, rotation=15)
	ax_b.set_ylabel(r'Coherent $1$--$2\,$px Variance ($\sigma^2$)')
	ax_b.set_title(r'Elevated-Sky $1$--$2\,$px Coherent Speckle Variance')
	ax_b.legend(loc='upper left', frameon=True, borderpad=0.3, labelspacing=0.2)

	lc_panels = [
		(axes2[1, 0], 'sn2020ghq', 2.5),
		(axes2[1, 1], 'sn2020fqv', 2.5),
		(axes2[2, 0], 'ftl', 3.5),
		(axes2[2, 1], 'sn2020yzo', 2.5),
	]
	for idx_p, (ax_lc, tname, post_days) in enumerate(lc_panels):
		t_cfg, r_0, r_l4, r_2b = lc_curves[tname]
		t0_ref = t_cfg['baseline'][1]
		dt0 = r_0['mjd'] - t0_ref
		dt2 = r_2b['mjd'] - t0_ref
		m0 = np.isfinite(dt0) & np.isfinite(r_0['flux_zeroed']) & (dt0 <= post_days)
		m2 = np.isfinite(dt2) & np.isfinite(r_2b['flux_zeroed']) & (dt2 <= post_days)
		yerr0 = np.where(np.isfinite(r_0['eflux'][m0]) & (r_0['eflux'][m0] > 0), r_0['eflux'][m0], 0.0)
		ax_lc.errorbar(
			dt0[m0], r_0['flux_zeroed'][m0], yerr=yerr0, fmt='o', color='black',
			ms=2.0, mew=0, elinewidth=0.5, capsize=0, alpha=0.80,
			label=f"No Flat (Pre RMS {r_0['pre_rms']:.2f} e$^{{-}}$/s)",
		)
		xg, yg = _break_gaps(dt2[m2], r_2b['flux_zeroed'][m2], max_dx=0.40)
		ax_lc.plot(
			xg, yg, '-', color='royalblue', lw=1.1,
			label=f"+ Blind PRNU Flat (Pre RMS {r_2b['pre_rms']:.2f} e$^{{-}}$/s)",
		)
		if tname == 'sn2020fqv':
			t0_b, t1_b = t_cfg['baseline']
			mp_nk = np.isfinite(r_2b['mjd']) & np.isfinite(r_2b['f_nok']) & (r_2b['mjd'] >= t0_b) & (r_2b['mjd'] <= t1_b)
			nk_z = r_2b['f_nok'] - (float(np.median(r_2b['f_nok'][mp_nk])) if np.any(mp_nk) else 0.0)
			mnk = np.isfinite(dt2) & np.isfinite(nk_z) & (dt2 <= post_days)
			xnk, ynk = _break_gaps(dt2[mnk], nk_z[mnk], max_dx=0.40)
			ax_lc.plot(
				xnk, ynk, '--', color='#1b9e77', lw=1.0,
				label=f"+ PRNU Pre-Kernel (Pre RMS {r_2b['nokernel_pre_rms']:.2f} e$^{{-}}$/s)",
			)
		ax_lc.axhline(0.0, color='0.5', lw=0.8, ls=':')
		ax_lc.axvline(0.0, color='0.65', lw=0.7, ls='--')
		if idx_p >= 2:
			ax_lc.set_xlabel(r'Time Relative to Baseline End $t - t_0$ (d)')
		if idx_p % 2 == 0:
			ax_lc.set_ylabel(r'Relative Flux ($\mathrm{e^- s^{-1}}$)')
		ax_lc.set_title(t_cfg['label'])
		ax_lc.legend(loc='upper left', frameon=True, borderpad=0.3, labelspacing=0.2)

	fig2.savefig(OUT_SUM_PNG, dpi=300, bbox_inches='tight')
	plt.close(fig2)
	print(f"saved_sum_png={OUT_SUM_PNG}", flush=True)

	out_payload = dict(
		ozstar_pilot_summary=oz_res,
		local_transient_lcs=lc_eval,
		elapsed_s=round(time.perf_counter() - t0, 2),
	)
	with open(OUT_JSON, 'w') as fh:
		json.dump(out_payload, fh, indent=2)
	print(f"saved_json={OUT_JSON} ({out_payload['elapsed_s']}s)", flush=True)


if __name__ == '__main__':
	main()

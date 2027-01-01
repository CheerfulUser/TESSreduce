r"""Local 6-transient end-to-end verification and 300-dpi house-style figure renderer for
the gated `< 4 px` orthogonal post-Stage-2 (`Architecture A_exact`) PRNU pipeline.

Reads:
  - `../data/benchmark/bkg_review/ozstar_prnu_gated/gated_multisector_prnu_results.json`
  - `../data/benchmark/bkg_review/ozstar_prnu_gated/gated_multisector_prnu_maps.npz`
  - `../data/benchmark/bkg_review/ozstar_prnu_pilot/modern_epoch_samechip_prnu_check.json`

Evaluates all 6 transient targets (`AT 2020ghq`, `SN 2020fqv`, `SN 2020ftl`, `SN 2020yzo`
with their gated `< 4 px` multi-sector PRNU flats + `bkg_prnu_gain='auto'`, plus
`SN 2020cdj` and `SN 2020adw` verifying baseline and lag-gate null rejection safety)
and renders:
  - `../data/benchmark/bkg_review/ozstar_prnu_gated/fig_multisector_prnu_gated_2d.png`
  - `../data/benchmark/bkg_review/ozstar_prnu_gated/fig_multisector_prnu_gated_summary_and_lcs.png`
  - `../data/benchmark/bkg_review/ozstar_prnu_gated/local_gated_prnu_full_eval.json`
"""
import argparse
import contextlib
import gc
import io
import json
import os
import pickle
import shutil
import sys
import time
import warnings

for _tex_dir in ('/Library/TeX/texbin', '/usr/texbin', '/opt/homebrew/bin'):
	if os.path.isdir(_tex_dir) and _tex_dir not in os.environ.get('PATH', ''):
		os.environ['PATH'] = _tex_dir + os.pathsep + os.environ.get('PATH', '')

from astropy.io import fits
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
from ozstar_multisector_prnu_pilot import _blk6_rms, _load_suite_npz, _mad_sigma
from ozstar_rebuild_gated_prnu_flats import _run_production_arm
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR
from tessreduce.spline_background import build_spline_static_weights, physical_strap_columns

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
GATED_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_gated')
PILOT_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_pilot')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')
FIG_WIDTH = 240.0 / 72.27

OUT_JSON = os.path.join(GATED_DIR, 'local_gated_prnu_full_eval.json')
OUT_2D_PNG = os.path.join(GATED_DIR, 'fig_multisector_prnu_gated_2d.png')
OUT_SUM_PNG = os.path.join(GATED_DIR, 'fig_multisector_prnu_gated_summary_and_lcs.png')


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


def _run_transient_arm(t_cfg, prnu_flat=None):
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
			bkg_prnu_gain='auto',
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
		diag = getattr(obj, '_spline_bkg_diagnostics', {}) or {}
		prnu_applied = bool(diag.get('prnu_flat_applied', False))
		prnu_gain_diag = dict(diag.get('prnu_gain_diag', {}))

	t0_b, t1_b = t_cfg['baseline']
	m_pre = np.isfinite(mjd) & np.isfinite(flux) & (mjd >= t0_b) & (mjd <= t1_b)
	pre_med = float(np.median(flux[m_pre])) if int(np.sum(m_pre)) >= 5 else 0.0
	pre_rms = float(np.std(flux[m_pre])) if int(np.sum(m_pre)) >= 10 else np.nan
	pre_mad = float(1.4826 * np.median(np.abs(flux[m_pre] - pre_med))) if int(np.sum(m_pre)) >= 10 else np.nan
	m_pre_nk = np.isfinite(mjd) & np.isfinite(f_nok) & (mjd >= t0_b) & (mjd <= t1_b)
	nok_med = float(np.median(f_nok[m_pre_nk])) if int(np.sum(m_pre_nk)) >= 5 else 0.0
	nok_rms = float(np.std(f_nok[m_pre_nk])) if int(np.sum(m_pre_nk)) >= 10 else np.nan
	nok_mad = float(1.4826 * np.median(np.abs(f_nok[m_pre_nk] - nok_med))) if int(np.sum(m_pre_nk)) >= 10 else np.nan
	m_gl = np.isfinite(mjd) & np.isfinite(flux) & np.isfinite(sky_1d) & (mjd <= t1_b + 1.5) & (sky_1d > np.nanpercentile(sky_1d, 80))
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
		nokernel_pre_mad=round(nok_mad, 4),
		glare_rms=round(gl_rms, 4),
		prnu_flat_applied=prnu_applied,
		prnu_gain_diag=prnu_gain_diag,
	)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--replot-only', action='store_true')
	args = ap.parse_args()

	t0 = time.perf_counter()
	os.makedirs(GATED_DIR, exist_ok=True)
	oz_json_p = os.path.join(GATED_DIR, 'gated_multisector_prnu_results.json')
	oz_npz_p = os.path.join(GATED_DIR, 'gated_multisector_prnu_maps.npz')
	cache_pkl_p = os.path.join(GATED_DIR, 'local_curves_and_2d_cache.pkl')
	with open(oz_json_p, 'r') as fh:
		oz_res = json.load(fh)
	maps = np.load(oz_npz_p)

	mod_ffi_p = os.path.join(PILOT_DIR, 'modern_epoch_samechip_prnu_check.json')
	mod_ffi = json.load(open(mod_ffi_p, 'r')) if os.path.isfile(mod_ffi_p) else {'checks': []}

	if args.replot_only and os.path.isfile(cache_pkl_p):
		with open(cache_pkl_p, 'rb') as fpk:
			ck_local = pickle.load(fpk)
		lc_eval = ck_local['lc_eval']
		lc_curves = ck_local['lc_curves']
		fig_rows = ck_local['fig_rows']
		for fr in fig_rows:
			fr['f_res'] = oz_res['fields'][fr['key']]
		print(f"Loaded local transient & 2D cache from {cache_pkl_p}", flush=True)
	else:
		# 1. Run all 6 transient benchmark targets
		t_by_name = {t['name']: t for t in TARGETS}
		lc_eval = {}
		lc_curves = {}
		for tname in ('sn2020ghq', 'sn2020fqv', 'ftl', 'sn2020yzo', 'sn2020cdj', 'sn2020adw'):
			t_cfg = t_by_name[tname]
			r_0 = _run_transient_arm(t_cfg, prnu_flat=None)
			if f'{tname}_eb_lt4' in maps.files:
				pf_use = np.asarray(maps[f'{tname}_eb_lt4'], dtype=np.float64)
				arm_mode = 'matched_gated_lt4'
			else:
				# Verify mismatched-chip flat is cleanly gated to alpha == 0.0 on `sn2020cdj` / `sn2020adw`
				pf_raw_m = np.asarray(maps['sn2020fqv_eb_lt4'], dtype=np.float64)
				with fits.open(t_cfg['tpf'], memmap=True) as h_t:
					fl_sh = h_t[1].data['FLUX'].shape[1:]
				pf_use = np.zeros(fl_sh, dtype=np.float64)
				hy = min(fl_sh[0], pf_raw_m.shape[0])
				hx = min(fl_sh[1], pf_raw_m.shape[1])
				pf_use[:hy, :hx] = pf_raw_m[:hy, :hx]
				arm_mode = 'mismatched_flat_null_gate_check'

			r_1 = _run_transient_arm(t_cfg, prnu_flat=pf_use)
			m_both = np.isfinite(r_0['flux']) & np.isfinite(r_1['flux'])
			df_rms = float(np.sqrt(np.mean((r_1['flux'][m_both] - r_0['flux'][m_both]) ** 2))) if np.any(m_both) else 0.0
			lc_eval[tname] = dict(
				label=t_cfg['label'],
				mode=arm_mode,
				no_flat=dict(
					pre_rms=r_0['pre_rms'], pre_mad=r_0['pre_mad'],
					nokernel_pre_rms=r_0['nokernel_pre_rms'], nokernel_pre_mad=r_0['nokernel_pre_mad'],
					glare_rms=r_0['glare_rms'],
				),
				gated_a_exact_lt4=dict(
					prnu_flat_applied=r_1['prnu_flat_applied'],
					prnu_gain_diag=r_1['prnu_gain_diag'],
					pre_rms=r_1['pre_rms'], pre_mad=r_1['pre_mad'],
					nokernel_pre_rms=r_1['nokernel_pre_rms'], nokernel_pre_mad=r_1['nokernel_pre_mad'],
					glare_rms=r_1['glare_rms'],
					delta_flux_rms=round(df_rms, 5),
				),
			)
			lc_curves[tname] = (t_cfg, r_0, r_1)
			print(
				f"[LC {tname:10s}] ({arm_mode}) applied={r_1['prnu_flat_applied']} alpha={r_1['prnu_gain_diag'].get('alpha')} | "
				f"pre_rms: {r_0['pre_rms']:.4f} -> {r_1['pre_rms']:.4f} | pre_mad: {r_0['pre_mad']:.4f} -> {r_1['pre_mad']:.4f} | "
				f"nokern_mad: {r_0['nokernel_pre_mad']:.4f} -> {r_1['nokernel_pre_mad']:.4f} | "
				f"glare_rms: {r_0['glare_rms']:.4f} -> {r_1['glare_rms']:.4f} e-/s",
				flush=True,
			)

		# 2. Extract peak-glare 2D residual frames for 5 representative benchmark cubes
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
			e_l4 = np.asarray(maps[f'{key}_eb_lt4'], dtype=np.float64)
			dc_0, rc_0, B_0, _ = _run_production_arm(fd, prnu_flat=None, n_jobs=8)
			dc_1, _, _, dg_1 = _run_production_arm(fd, prnu_flat=e_l4, n_jobs=8)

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
			z1 = np.where(fd['on_ccd_2d'], dc_1[pk] / np.maximum(sig_pk, 0.4), np.nan)

			fig_rows.append(dict(
				key=key,
				title=title,
				e_pct=np.where(fd['on_ccd_2d'], 100.0 * e_l4, np.nan),
				z0=z0,
				z1=z1,
				dz=z0 - z1,
				pk_mad_0=_mad_sigma(z0[sky_mask]),
				pk_mad_1=_mad_sigma(z1[sky_mask]),
				pk_blk_0=_blk6_rms(z0, off_2d),
				pk_blk_1=_blk6_rms(z1, off_2d),
				alpha_hat=dg_1.get('prnu_gain_diag', {}).get('alpha', 0.0),
				f_res=oz_res['fields'][key],
			))
		with open(cache_pkl_p, 'wb') as fpk:
			pickle.dump(dict(lc_eval=lc_eval, lc_curves=lc_curves, fig_rows=fig_rows), fpk)

	# 3. Render Figure 1: 5 x 4 2D Gated `< 4 px` PRNU Flat & Peak-Glare Residual Comparison
	_apply_house_rc()
	fig, axes = plt.subplots(
		len(fig_rows), 4,
		figsize=(3.0 * FIG_WIDTH, 0.80 * len(fig_rows) * FIG_WIDTH),
		gridspec_kw={'wspace': 0.42, 'hspace': 0.44},
	)
	for ri, fr in enumerate(fig_rows):
		f_res = fr['f_res']
		ebd = f_res['eb_diag']
		n_don = ebd.get('n_donors', 0)
		r_sh = ebd.get('lt4px_band', {}).get('r_splithalf', 0.0)

		panels = [
			(
				fr['e_pct'], (-0.20, 0.20),
				(r'(a) Gated $<4\,$px PRNU (\%)' + '\n' if ri == 0 else '')
				+ f"$N={n_don}$, $r_{{\\mathrm{{AB}}}}={r_sh:.2f}$, $\\hat{{\\alpha}}={fr['alpha_hat']:.2f}$",
				None,
			),
			(
				fr['z0'], (-4.0, 4.0),
				(r'(b) Spline + Stage-2 No Flat' + '\n' if ri == 0 else '')
				+ f"MAD {fr['pk_mad_0']:.2f}, Blk6 {fr['pk_blk_0']:.2f}",
				None,
			),
			(
				fr['z1'], (-4.0, 4.0),
				(r'(c) + Orthogonal Post-S2 PRNU' + '\n' if ri == 0 else '')
				+ f"MAD {fr['pk_mad_1']:.2f}, Blk6 {fr['pk_blk_1']:.2f}",
				None,
			),
			(
				fr['dz'], (-2.0, 2.0),
				(r'(d) Removed PRNU Speckle' + '\n' if ri == 0 else '')
				+ f"$\\Delta$MAD {fr['pk_mad_1']-fr['pk_mad_0']:+.2f}",
				r'Residual ($\sigma$)',
			),
		]
		for ci, (arr, (vlo, vhi), ttl, cbl) in enumerate(panels):
			ax = axes[ri, ci]
			im_m = ax.imshow(arr, origin='lower', cmap='cividis', vmin=vlo, vmax=vhi)
			ax.set_title(ttl, fontsize=9, pad=3)
			if ci == 0:
				ax.set_ylabel(f"{fr['title']}\nRow (px)", fontsize=12)
			else:
				ax.set_yticklabels([])
			if ri == len(fig_rows) - 1:
				ax.set_xlabel('Column (px)', fontsize=12)
			cb = fig.colorbar(im_m, cax=make_axes_locatable(ax).append_axes('right', size='5%', pad=0.05))
			cb.ax.tick_params(labelsize=9)
			if cbl is not None:
				cb.set_label(cbl, fontsize=12)

	fig.savefig(OUT_2D_PNG, dpi=300, bbox_inches='tight')
	plt.close(fig)
	print(f"saved_2d_png={OUT_2D_PNG}", flush=True)

	# 4. Render Figure 2: 3 x 2 Summary (Reproducibility / Gain + Coherent Speckle + 4 Transient LCs)
	fig2, axes2 = plt.subplots(
		3, 2,
		figsize=(3.0 * FIG_WIDTH, 3.0 * FIG_WIDTH),
		gridspec_kw={'wspace': 0.30, 'hspace': 0.44},
	)
	ax_a, ax_b = axes2[0, 0], axes2[0, 1]

	eval_keys = ['s67_south', 's94_331', 's94_326', 's43_ecl', 's20_c12', 'sn2020yzo']
	short_lbls = ['S67', 'S94 331', 'S94 326', 'S43', 'S20 C12', 'YZO']
	x_pos = np.arange(len(eval_keys), dtype=np.float64)

	r_lt4 = [oz_res['fields'][k]['eb_diag'].get('lt4px_band', {}).get('r_splithalf', 0.0) for k in eval_keys]
	r_t00 = [oz_res['fields'][k]['a_exact_eval']['prnu_gain_diag'].get('r_00', 0.0) for k in eval_keys]
	a_hat = [oz_res['fields'][k]['a_exact_eval']['prnu_gain_diag'].get('alpha', 0.0) for k in eval_keys]

	w_bar = 0.26
	ax_a.bar(x_pos - w_bar, r_lt4, width=w_bar, color='black', label=r'Donor Split-Half $r_{\mathrm{AB}}$ ($<4\,$px)')
	ax_a.bar(x_pos, r_t00, width=w_bar, color='royalblue', label=r'Target Zero-Lag $r_{00}$')
	ax_a.bar(x_pos + w_bar, a_hat, width=w_bar, color='#1b9e77', label=r'Target EB Gain $\hat{\alpha}$')
	ax_a.axhline(0.0, color='0.4', lw=0.8)
	ax_a.set_xticks(x_pos)
	ax_a.set_xticklabels(short_lbls, rotation=15)
	ymax_a = max([1.15] + r_lt4 + r_t00 + a_hat)
	ax_a.set_ylim(-0.05, 1.56 * ymax_a)
	ax_a.set_ylabel('Correlation / Scalar Gain')
	ax_a.set_title(r'Multi-Sector Split-Half $r_{\mathrm{AB}}$, Target $r_{00}$, and Gain $\hat{\alpha}$')
	ax_a.legend(loc='upper right', frameon=True, borderpad=0.3, labelspacing=0.2)

	w1_0 = [oz_res['fields'][k]['a_exact_eval']['baseline_no_flat']['coherent_w1_1to2px_z2'] or 0.0 for k in eval_keys]
	w1_1 = [oz_res['fields'][k]['a_exact_eval']['gated_a_exact_lt4']['coherent_w1_1to2px_z2'] or 0.0 for k in eval_keys]
	ax_b.bar(x_pos - 0.16, w1_0, width=0.30, color='black', label='Spline + Stage-2 (No Flat)')
	ax_b.bar(x_pos + 0.16, w1_1, width=0.30, color='royalblue', label='+ Gated Post-Stage-2 PRNU')
	ax_b.set_xticks(x_pos)
	ax_b.set_xticklabels(short_lbls, rotation=15)
	ymax_b = max([0.25] + w1_0 + w1_1)
	ax_b.set_ylim(0.0, 1.42 * ymax_b)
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
		t_cfg, r_0, r_1 = lc_curves[tname]
		t0_ref = t_cfg['baseline'][1]
		dt0 = r_0['mjd'] - t0_ref
		dt1 = r_1['mjd'] - t0_ref
		m0 = np.isfinite(dt0) & np.isfinite(r_0['flux_zeroed']) & (dt0 <= post_days)
		m1 = np.isfinite(dt1) & np.isfinite(r_1['flux_zeroed']) & (dt1 <= post_days)
		yerr0 = np.where(np.isfinite(r_0['eflux'][m0]) & (r_0['eflux'][m0] > 0), r_0['eflux'][m0], 0.0)
		ax_lc.errorbar(
			dt0[m0], r_0['flux_zeroed'][m0], yerr=yerr0, fmt='o', color='black',
			ms=2.0, mew=0, elinewidth=0.5, capsize=0, alpha=0.80,
			label=f"No Flat (Pre MAD {r_0['pre_mad']:.2f} e$^{{-}}$/s)",
		)
		xg, yg = _break_gaps(dt1[m1], r_1['flux_zeroed'][m1], max_dx=0.40)
		ax_lc.plot(
			xg, yg, '-', color='royalblue', lw=1.15,
			label=f"+ Gated PRNU (Pre MAD {r_1['pre_mad']:.2f} e$^{{-}}$/s)",
		)
		ax_lc.axhline(0.0, color='0.5', lw=0.8, ls=':')
		ax_lc.axvline(0.0, color='0.65', lw=0.7, ls='--')
		if idx_p >= 2:
			ax_lc.set_xlabel(r'Time Relative to Baseline End $t - t_0$ (d)')
		if idx_p % 2 == 0:
			ax_lc.set_ylabel(r'Relative Flux ($\mathrm{e^-\,s^{-1}}$)')
		ax_lc.set_title(t_cfg['label'])
		ax_lc.legend(loc='upper left', frameon=True, borderpad=0.3, labelspacing=0.2)

	fig2.savefig(OUT_SUM_PNG, dpi=300, bbox_inches='tight')
	plt.close(fig2)
	print(f"saved_sum_png={OUT_SUM_PNG}", flush=True)

	out_payload = dict(
		ozstar_gated_summary=oz_res,
		modern_ffi_samechip_summary=mod_ffi,
		local_transient_lcs=lc_eval,
		elapsed_s=round(time.perf_counter() - t0, 2),
	)
	with open(OUT_JSON, 'w') as fh:
		json.dump(out_payload, fh, indent=2)
	print(f"saved_json={OUT_JSON} ({out_payload['elapsed_s']}s)", flush=True)


if __name__ == '__main__':
	main()

r"""Local end-to-end `bkg_prnu_flat='auto'` 6-transient verification and 300-dpi house-style
figure renderer for the 16-CCD (`2048 x 2048`) multi-sector `< 4 px` master PRNU maps.

Reads:
  - `../data/benchmark/bkg_review/ozstar_master_16ccd/master_16ccd_prnu_results.json`
  - `../data/benchmark/bkg_review/ozstar_master_16ccd/master_16ccd_9fields_slices.npz`
  - `~/.tessreduce/prnu/master_prnu_cam*_ccd*.npz` (synced from OzSTAR)

Outputs:
  - `../data/benchmark/bkg_review/ozstar_master_16ccd/local_16ccd_master_prnu_eval.json`
  - `../data/benchmark/bkg_review/ozstar_master_16ccd/fig_16ccd_master_prnu_overview.png`
  - `../data/benchmark/bkg_review/ozstar_master_16ccd/fig_16ccd_master_prnu_2d_slices.png`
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
from tessreduce.catalog_tools import cache_dir
from tessreduce.spline_background import build_spline_static_weights, physical_strap_columns

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
OUT_DIR = os.path.join(BKG_DIR, 'ozstar_master_16ccd')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')
FIG_WIDTH = 240.0 / 72.27

OUT_JSON = os.path.join(OUT_DIR, 'local_16ccd_master_prnu_eval.json')
OUT_OV_PNG = os.path.join(OUT_DIR, 'fig_16ccd_master_prnu_overview.png')
OUT_2D_PNG = os.path.join(OUT_DIR, 'fig_16ccd_master_prnu_2d_slices.png')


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


def _run_transient_arm(t_cfg, prnu_flat=None, prnu_path=None):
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
			bkg_prnu_path=prnu_path,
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
		master_prnu_diag = dict(diag.get('master_prnu_diag', {})) if diag.get('master_prnu_diag') else None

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
		master_prnu_diag=master_prnu_diag,
	)


def _check_header_vs_tesswcs_origins():
	"""Verify `1CRV4P`/`2CRV4P` FITS header origins match `tesswcs` 1-based FFI `(col, row)` across all 6 TESScut files."""
	import logging
	import tesswcs
	from astropy.coordinates import SkyCoord
	from astropy.wcs import WCS
	checks = {}
	lvl = tesswcs.log.level
	tesswcs.log.setLevel(logging.ERROR)
	try:
		for t_cfg in TARGETS:
			fp = t_cfg['tpf']
			if not os.path.isfile(fp):
				continue
			with fits.open(fp, memmap=True) as hdul:
				h0 = hdul[0].header
				h1 = hdul[1].header
				h2 = hdul[2].header if len(hdul) > 2 else h1
				sec = int(h0['SECTOR'])
				cam = int(h0['CAMERA'])
				ccd = int(h0['CCD'])
				raw_c1 = h1.get('1CRV4P', h1.get('1CRV5P', None))
				raw_r1 = h1.get('2CRV4P', h1.get('2CRV5P', None))
				raw_c2 = h2.get('CRVAL1P', None)
				raw_r2 = h2.get('CRVAL2P', None)
				c_hdr = int(round(float(raw_c1))) if raw_c1 is not None else (int(round(float(raw_c2))) if raw_c2 is not None else None)
				r_hdr = int(round(float(raw_r1))) if raw_r1 is not None else (int(round(float(raw_r2))) if raw_r2 is not None else None)
				hdr_src = 'HDU1_1CRV4P' if raw_c1 is not None else ('HDU2_CRVAL1P' if raw_c2 is not None else 'none')
				with warnings.catch_warnings():
					warnings.simplefilter('ignore')
					w_cut = WCS(h2)
				ra0, dec0 = w_cut.all_pix2world(0, 0, 0)
				wf = tesswcs.WCS.from_sector(sec, cam, ccd)
				x0, y0 = wf.world_to_pixel(SkyCoord(float(ra0), float(dec0), unit='deg'))
				c_wcs = int(np.round(float(x0))) + 1
				r_wcs = int(np.round(float(y0))) + 1
				checks[t_cfg['name']] = dict(
					sector=sec, camera=cam, ccd=ccd,
					header_source=hdr_src,
					header_col=c_hdr, header_row=r_hdr,
					tesswcs_col=c_wcs, tesswcs_row=r_wcs,
					tesswcs_exact_col=round(float(x0) + 1.0, 4),
					tesswcs_exact_row=round(float(y0) + 1.0, 4),
					dcol_int=(int(c_hdr - c_wcs) if c_hdr is not None else None),
					drow_int=(int(r_hdr - r_wcs) if r_hdr is not None else None),
				)
	finally:
		tesswcs.log.setLevel(lvl)
	return checks


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--replot-only', action='store_true')
	ap.add_argument('--refresh-targets', default='', help='Comma-separated target names to recompute in cache')
	ap.add_argument('--refresh-mismatch', action='store_true', help='Recompute wrong-chip mismatch null control on sn2020ghq')
	ap.add_argument('--prnu-dir', default=None)
	args = ap.parse_args()

	t0 = time.perf_counter()
	os.makedirs(OUT_DIR, exist_ok=True)
	prnu_dir = args.prnu_dir or cache_dir('prnu')
	oz_json_p = os.path.join(OUT_DIR, 'master_16ccd_prnu_results.json')
	oz_npz_p = os.path.join(OUT_DIR, 'master_16ccd_9fields_slices.npz')
	cache_pkl_p = os.path.join(OUT_DIR, 'local_16ccd_curves_and_2d_cache.pkl')

	with open(oz_json_p, 'r') as fh:
		oz_res = json.load(fh)
	slices = np.load(oz_npz_p, allow_pickle=False)

	import subprocess
	try:
		head_sha = subprocess.check_output(['git', '-C', REPO_DIR, 'rev-parse', '--short', 'HEAD'], timeout=5).decode().strip()
	except Exception:
		head_sha = oz_res.get('git_commit')

	refresh_set = {s.strip() for s in args.refresh_targets.split(',') if s.strip()}
	if (args.replot_only or refresh_set or args.refresh_mismatch) and os.path.isfile(cache_pkl_p):
		with open(cache_pkl_p, 'rb') as fpk:
			ck = pickle.load(fpk)
		lc_eval = ck['lc_eval']
		lc_curves = ck['lc_curves']
		mismatch_ctrl = ck['mismatch_ctrl']
		fig_rows = ck['fig_rows']
		print(f'Loaded cache {cache_pkl_p}', flush=True)
		if refresh_set or args.refresh_mismatch:
			t_by_name = {t['name']: t for t in TARGETS}
			for tname in sorted(refresh_set):
				t_cfg = dict(t_by_name[tname])
				if tname == 'sn2020adw':
					t_cfg['label'] = 'SN 2020adw (S20)'
				r_0 = _run_transient_arm(t_cfg, prnu_flat=None)
				r_1 = _run_transient_arm(t_cfg, prnu_flat='auto', prnu_path=prnu_dir)
				m_both = np.isfinite(r_0['flux']) & np.isfinite(r_1['flux'])
				df_rms = float(np.sqrt(np.mean((r_1['flux'][m_both] - r_0['flux'][m_both]) ** 2))) if np.any(m_both) else 0.0
				lc_eval[tname] = dict(
					label=t_cfg['label'],
					computed_at_commit=head_sha,
					no_flat=dict(
						pre_rms=r_0['pre_rms'], pre_mad=r_0['pre_mad'],
						nokernel_pre_rms=r_0['nokernel_pre_rms'], nokernel_pre_mad=r_0['nokernel_pre_mad'],
						glare_rms=r_0['glare_rms'],
					),
					master_auto=dict(
						prnu_flat_applied=r_1['prnu_flat_applied'],
						prnu_gain_diag=r_1['prnu_gain_diag'],
						master_prnu_diag=r_1['master_prnu_diag'],
						pre_rms=r_1['pre_rms'], pre_mad=r_1['pre_mad'],
						nokernel_pre_rms=r_1['nokernel_pre_rms'], nokernel_pre_mad=r_1['nokernel_pre_mad'],
						glare_rms=r_1['glare_rms'],
						delta_flux_rms=round(df_rms, 5),
					),
				)
				lc_curves[tname] = (t_cfg, r_0, r_1)
				print(
					f"[REFRESH-LC {tname:10s}] applied={r_1['prnu_flat_applied']} alpha={r_1['prnu_gain_diag'].get('alpha')} "
					f"file={(r_1['master_prnu_diag'] or {}).get('file')} | "
					f"pre_mad: {r_0['pre_mad']:.4f} -> {r_1['pre_mad']:.4f}",
					flush=True,
				)
			if args.refresh_mismatch or ('sn2020ghq' in refresh_set):
				t_ctrl = t_by_name['sn2020ghq']
				pf_wrong_src = np.asarray(slices['s94_331_master_lt4'], dtype=np.float64)
				with fits.open(t_ctrl['tpf'], memmap=True) as h_t:
					sh_ctrl = h_t[1].data['FLUX'].shape[1:]
				pf_wrong = np.zeros(sh_ctrl, dtype=np.float64)
				hy, hx = min(sh_ctrl[0], pf_wrong_src.shape[0]), min(sh_ctrl[1], pf_wrong_src.shape[1])
				pf_wrong[:hy, :hx] = pf_wrong_src[:hy, :hx]
				r_ctrl_0 = lc_curves['sn2020ghq'][1]
				r_ctrl_bad = _run_transient_arm(t_ctrl, prnu_flat=pf_wrong)
				m_b = np.isfinite(r_ctrl_0['flux']) & np.isfinite(r_ctrl_bad['flux'])
				mismatch_ctrl = dict(
					target='sn2020ghq',
					wrong_flat='s94_331_master_lt4',
					computed_at_commit=head_sha,
					applied=r_ctrl_bad['prnu_flat_applied'],
					prnu_gain_diag=r_ctrl_bad['prnu_gain_diag'],
					delta_flux_rms=round(float(np.sqrt(np.mean((r_ctrl_bad['flux'][m_b] - r_ctrl_0['flux'][m_b]) ** 2))), 6),
				)
			if 'sn2020adw' in lc_eval:
				lc_eval['sn2020adw']['label'] = 'SN 2020adw (S20)'
			with open(cache_pkl_p, 'wb') as fpk:
				pickle.dump(dict(lc_eval=lc_eval, lc_curves=lc_curves, mismatch_ctrl=mismatch_ctrl, fig_rows=fig_rows), fpk)
		elif 'sn2020adw' in lc_eval:
			lc_eval['sn2020adw']['label'] = 'SN 2020adw (S20)'
	else:
		t_by_name = {t['name']: t for t in TARGETS}
		lc_eval = {}
		lc_curves = {}
		for tname in ('sn2020ghq', 'sn2020fqv', 'ftl', 'sn2020yzo', 'sn2020cdj', 'sn2020adw'):
			t_cfg = t_by_name[tname]
			r_0 = _run_transient_arm(t_cfg, prnu_flat=None)
			r_1 = _run_transient_arm(t_cfg, prnu_flat='auto', prnu_path=prnu_dir)
			m_both = np.isfinite(r_0['flux']) & np.isfinite(r_1['flux'])
			df_rms = float(np.sqrt(np.mean((r_1['flux'][m_both] - r_0['flux'][m_both]) ** 2))) if np.any(m_both) else 0.0
			lc_eval[tname] = dict(
				label='SN 2020adw (S20)' if tname == 'sn2020adw' else t_cfg['label'],
				computed_at_commit=head_sha,
				no_flat=dict(
					pre_rms=r_0['pre_rms'], pre_mad=r_0['pre_mad'],
					nokernel_pre_rms=r_0['nokernel_pre_rms'], nokernel_pre_mad=r_0['nokernel_pre_mad'],
					glare_rms=r_0['glare_rms'],
				),
				master_auto=dict(
					prnu_flat_applied=r_1['prnu_flat_applied'],
					prnu_gain_diag=r_1['prnu_gain_diag'],
					master_prnu_diag=r_1['master_prnu_diag'],
					pre_rms=r_1['pre_rms'], pre_mad=r_1['pre_mad'],
					nokernel_pre_rms=r_1['nokernel_pre_rms'], nokernel_pre_mad=r_1['nokernel_pre_mad'],
					glare_rms=r_1['glare_rms'],
					delta_flux_rms=round(df_rms, 5),
				),
			)
			lc_curves[tname] = (t_cfg, r_0, r_1)
			print(
				f"[AUTO-LC {tname:10s}] applied={r_1['prnu_flat_applied']} alpha={r_1['prnu_gain_diag'].get('alpha')} "
				f"file={(r_1['master_prnu_diag'] or {}).get('file')} | "
				f"pre_mad: {r_0['pre_mad']:.4f} -> {r_1['pre_mad']:.4f} | "
				f"pre_rms: {r_0['pre_rms']:.4f} -> {r_1['pre_rms']:.4f} e-/s",
				flush=True,
			)

		# Explicit wrong-chip mismatch null control on high-glare `sn2020ghq` (`n_hi = 285`)
		t_ctrl = t_by_name['sn2020ghq']
		pf_wrong_src = np.asarray(slices['s94_331_master_lt4'], dtype=np.float64)
		with fits.open(t_ctrl['tpf'], memmap=True) as h_t:
			sh_ctrl = h_t[1].data['FLUX'].shape[1:]
		pf_wrong = np.zeros(sh_ctrl, dtype=np.float64)
		hy, hx = min(sh_ctrl[0], pf_wrong_src.shape[0]), min(sh_ctrl[1], pf_wrong_src.shape[1])
		pf_wrong[:hy, :hx] = pf_wrong_src[:hy, :hx]
		r_ctrl_0 = lc_curves['sn2020ghq'][1]
		r_ctrl_bad = _run_transient_arm(t_ctrl, prnu_flat=pf_wrong)
		m_b = np.isfinite(r_ctrl_0['flux']) & np.isfinite(r_ctrl_bad['flux'])
		mismatch_ctrl = dict(
			target='sn2020ghq',
			wrong_flat='s94_331_master_lt4',
			computed_at_commit=head_sha,
			applied=r_ctrl_bad['prnu_flat_applied'],
			prnu_gain_diag=r_ctrl_bad['prnu_gain_diag'],
			delta_flux_rms=round(float(np.sqrt(np.mean((r_ctrl_bad['flux'][m_b] - r_ctrl_0['flux'][m_b]) ** 2))), 6),
		)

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
			e_l4 = np.asarray(slices[f'{key}_master_lt4'], dtype=np.float64)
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
			))
		with open(cache_pkl_p, 'wb') as fpk:
			pickle.dump(dict(lc_eval=lc_eval, lc_curves=lc_curves, mismatch_ctrl=mismatch_ctrl, fig_rows=fig_rows), fpk)

	_apply_house_rc()

	# Figure 1: 3 x 2 16-CCD Overview + B2 5-Arm Ablation + Auto-PRNU Transient Light Curves
	fig1, axes1 = plt.subplots(
		3, 2,
		figsize=(3.0 * FIG_WIDTH, 3.05 * FIG_WIDTH),
		gridspec_kw={'wspace': 0.30, 'hspace': 0.48},
	)
	chips = [f'cam{c}_ccd{d}' for c in range(1, 5) for d in range(1, 5)]
	chip_lbls = [f'C{c}D{d}' for c in range(1, 5) for d in range(1, 5)]
	xc = np.arange(16, dtype=np.float64)
	csum = oz_res['chip_summaries']
	r_sh_16 = [csum[k]['master_diag']['r_splithalf_lt4'] for k in chips]
	cov_16 = [csum[k]['master_diag']['frac_active_kept'] for k in chips]
	sig_16 = [csum[k]['master_diag']['sig_true_pct_chip'] for k in chips]
	q_lo = [min(csum[k]['master_diag']['sig_true_pct_quadrants']) for k in chips]
	q_hi = [max(csum[k]['master_diag']['sig_true_pct_quadrants']) for k in chips]

	ax = axes1[0, 0]
	ax.axhline(1.0, color='0.55', lw=0.7, ls=':')
	ax.bar(xc - 0.18, r_sh_16, width=0.34, color='black', label=r'Split-Half $r_{\mathrm{AB}}$ ($<4\,$px)')
	ax.bar(xc + 0.18, cov_16, width=0.34, color='royalblue', label='Active Pixel Coverage')
	ax.set_xticks(xc)
	ax.set_xticklabels(chip_lbls, rotation=45, ha='right')
	ax.set_ylim(0.0, 1.38)
	ax.set_ylabel('Correlation / Fraction')
	ax.set_title('16-CCD Master PRNU Split-Half Reproducibility and Coverage')
	ax.legend(loc='upper right', ncol=2, frameon=True, borderpad=0.28, labelspacing=0.2, columnspacing=0.8)

	ax = axes1[0, 1]
	yerr_q = np.vstack([np.maximum(0.0, np.asarray(sig_16) - np.asarray(q_lo)), np.maximum(0.0, np.asarray(q_hi) - np.asarray(sig_16))])
	ax.errorbar(
		xc, sig_16, yerr=yerr_q, fmt='o', color='black', ms=3.5, elinewidth=0.8, capsize=2,
		label=r'Chip $\sigma_{\mathrm{PRNU}}$ (Quadrant Range)',
	)
	g1_map = oz_res.get('g1_16ccd_modern_s109_check', {})
	g1_x, g1_r = [], []
	for idx_c, ck_name in enumerate(chips):
		rep_g = g1_map.get(ck_name) or {}
		if rep_g.get('status') == 'ok' and rep_g.get('r_00') is not None:
			g1_x.append(idx_c)
			g1_r.append(float(rep_g['r_00']))
	ax.set_xticks(xc)
	ax.set_xticklabels(chip_lbls, rotation=45, ha='right')
	ax.set_ylim(0.0, max(0.18, 1.45 * max(q_hi)))
	ax.set_ylabel(r'Intrinsic $<4\,$px PRNU (\%)')
	ax.set_title(r'16-CCD Intrinsic $<4\,$px PRNU Amplitude and 2026 S109 Check')
	if g1_x:
		ax2 = ax.twinx()
		ax2.plot(g1_x, g1_r, 'D', color='royalblue', ms=4.0, label=r'2026 S109 Zero-Lag $r_{00}$')
		ax2.set_ylim(0.0, 1.15)
		ax2.set_ylabel(r'2026 S109 $r_{00}$', color='royalblue')
		ax2.tick_params(axis='y', colors='royalblue')
		h1, l1 = ax.get_legend_handles_labels()
		h2, l2 = ax2.get_legend_handles_labels()
		ax.legend(h1 + h2, l1 + l2, loc='upper right', frameon=True, borderpad=0.3, labelspacing=0.2)
	else:
		ax.legend(loc='upper right', frameon=True, borderpad=0.3, labelspacing=0.2)

	# Row 2: B2 4/5-arm ablation across 6 cubes (`Top-15 MAD` and `1-2 px Coherent Speckle`)
	b2 = oz_res['b2_6cube_ablation_and_q5']
	eval_keys = ['s67_south', 's94_331', 's94_326', 's43_ecl', 's20_c12', 'sn2020yzo']
	short_lbls = ['S67', 'S94 331', 'S94 326', 'S43', 'S20 C12', 'YZO']
	xp = np.arange(len(eval_keys), dtype=np.float64)

	arm_defs = [
		('no_flat', 'No Flat', 'black'),
		('gated_nd3', r'Gated ($n\ge 3$, 10-Cap)', '0.62'),
		('pilot_masked_to_gated', r'Pilot Masked ($n\ge 3$)', '#d95f02'),
		('pilot_full', 'Pilot Cutout (10-Cap)', '#1b9e77'),
		('master_16ccd_lco', '16-CCD Master (LCO)', 'royalblue'),
	]
	avail_arms = [(ak, al, ac) for (ak, al, ac) in arm_defs if ak in b2['s67_south']['arms']]
	wb = 0.82 / max(len(avail_arms), 1)

	ax = axes1[1, 0]
	all_m = []
	for ai, (ak, al, ac) in enumerate(avail_arms):
		vals = [b2[fk]['arms'][ak]['top15_mad_z'] for fk in eval_keys]
		all_m.extend(vals)
		off = (ai - 0.5 * (len(avail_arms) - 1)) * wb
		ax.bar(xp + off, vals, width=wb * 0.92, color=ac, label=al)
	ax.axhline(1.0, color='0.45', lw=0.8, ls=':')
	ax.set_xticks(xp)
	ax.set_xticklabels(short_lbls, rotation=15)
	ax.set_ylim(0.0, 1.58 * max(all_m))
	ax.set_ylabel(r'Peak-Glare Sky MAD ($\sigma$)')
	ax.set_title('Coverage and Donor-Gate Ablation: Peak-Glare Sky MAD')
	ax.legend(loc='upper left', ncol=2, frameon=True, borderpad=0.25, labelspacing=0.18, columnspacing=0.7)

	ax = axes1[1, 1]
	all_w = []
	for ai, (ak, al, ac) in enumerate(avail_arms):
		vals = [b2[fk]['arms'][ak]['coherent_w1_1to2px_z2'] or 0.0 for fk in eval_keys]
		all_w.extend(vals)
		off = (ai - 0.5 * (len(avail_arms) - 1)) * wb
		ax.bar(xp + off, vals, width=wb * 0.92, color=ac, label=al)
	ax.set_xticks(xp)
	ax.set_xticklabels(short_lbls, rotation=15)
	ax.set_ylim(0.0, 1.58 * max([0.25] + all_w))
	ax.set_ylabel(r'Coherent $1$--$2\,$px Variance ($\sigma^2$)')
	ax.set_title(r'Elevated-Sky $1$--$2\,$px Coherent Speckle Variance')
	ax.legend(loc='upper left', ncol=2, frameon=True, borderpad=0.25, labelspacing=0.18, columnspacing=0.7)

	for ci_lc, (ax_lc, tname, post_days) in enumerate((
		(axes1[2, 0], 'sn2020ghq', 2.5),
		(axes1[2, 1], 'sn2020fqv', 2.5),
	)):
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
			label=f"+ Auto 16-CCD PRNU (Pre MAD {r_1['pre_mad']:.2f} e$^{{-}}$/s)",
		)
		ax_lc.axhline(0.0, color='0.5', lw=0.8, ls=':')
		ax_lc.axvline(0.0, color='0.65', lw=0.7, ls='--')
		ylo_c, yhi_c = ax_lc.get_ylim()
		ax_lc.set_ylim(ylo_c, yhi_c + 0.25 * (yhi_c - ylo_c))
		ax_lc.set_xlabel(r'Time Relative to Baseline End $t - t_0$ (d)')
		ax_lc.set_ylabel(r'Relative Flux ($\mathrm{e^-\,s^{-1}}$)')
		ax_lc.set_title(t_cfg['label'])
		ax_lc.legend(loc='upper left', frameon=True, borderpad=0.3, labelspacing=0.2)

	fig1.savefig(OUT_OV_PNG, dpi=300, bbox_inches='tight')
	plt.close(fig1)
	print(f'saved_overview_png={OUT_OV_PNG}', flush=True)

	# Figure 2: 5 x 4 2D Master-PRNU Slices & Peak-Glare Residual Comparison
	fig2, axes2 = plt.subplots(
		len(fig_rows), 4,
		figsize=(3.0 * FIG_WIDTH, 0.85 * len(fig_rows) * FIG_WIDTH),
		gridspec_kw={'wspace': 0.42, 'hspace': 0.52},
	)
	for ri, fr in enumerate(fig_rows):
		fk = fr['key']
		sl_d = oz_res['benchmark_9field_slices'][fk]
		ck_k = f"cam{sl_d['camera']}_ccd{sl_d['ccd']}"
		md = csum[ck_k]['master_diag']
		excl_cid = sl_d.get('excluded_cluster_id', None)
		lco_info = csum[ck_k].get('leave_cluster_out', {}).get(f'cluster_{excl_cid}') if excl_cid is not None else None
		if lco_info is not None:
			n_don = lco_info['n_remaining_donors']
			r_sh = lco_info['r_splithalf_lt4']
		else:
			n_don = md['n_donors'] - len(sl_d.get('excluded_sectors', []))
			r_sh = md['r_splithalf_lt4']

		panels = [
			(
				fr['e_pct'], (-0.20, 0.20),
				(r'(a) 16-CCD Master PRNU (\%)' + '\n' if ri == 0 else '')
				+ f"$N={n_don}$, $r_{{\\mathrm{{AB}}}}={r_sh:.2f}$, $\\hat{{\\alpha}}={fr['alpha_hat']:.2f}$",
				None,
			),
			(
				fr['z0'], (-4.0, 4.0),
				(r'(b) Spline + Stage-2 No Flat ($\sigma$)' + '\n' if ri == 0 else '')
				+ f"MAD {fr['pk_mad_0']:.2f}, Blk6 {fr['pk_blk_0']:.2f}",
				None,
			),
			(
				fr['z1'], (-4.0, 4.0),
				(r'(c) + 16-CCD Post-S2 PRNU ($\sigma$)' + '\n' if ri == 0 else '')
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
			ax = axes2[ri, ci]
			im_m = ax.imshow(arr, origin='lower', cmap='cividis', vmin=vlo, vmax=vhi)
			ax.set_title(ttl, fontsize=9, pad=3)
			if ci == 0:
				ax.set_ylabel(f"{fr['title']}\nRow (px)", fontsize=12)
			else:
				ax.set_yticklabels([])
			if ri == len(fig_rows) - 1:
				ax.set_xlabel('Column (px)', fontsize=12)
			cb = fig2.colorbar(im_m, cax=make_axes_locatable(ax).append_axes('right', size='5%', pad=0.05))
			cb.ax.tick_params(labelsize=9)
			if cbl is not None:
				cb.set_label(cbl, fontsize=12)

	fig2.savefig(OUT_2D_PNG, dpi=300, bbox_inches='tight')
	plt.close(fig2)
	print(f'saved_2d_png={OUT_2D_PNG}', flush=True)

	origin_checks = _check_header_vs_tesswcs_origins()
	out_payload = dict(
		git_commit=head_sha,
		ozstar_collector_commit=oz_res.get('git_commit'),
		header_1crv4p_vs_tesswcs_origin_check=origin_checks,
		local_auto_transient_lcs=lc_eval,
		wrong_chip_mismatch_null_control=mismatch_ctrl,
		elapsed_s=round(time.perf_counter() - t0, 2),
	)
	with open(OUT_JSON, 'w') as fh:
		json.dump(out_payload, fh, indent=2)
	print(f"saved_json={OUT_JSON} ({out_payload['elapsed_s']}s)", flush=True)


if __name__ == '__main__':
	main()

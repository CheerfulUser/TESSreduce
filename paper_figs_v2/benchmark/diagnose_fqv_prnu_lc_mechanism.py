"""Isolate the exact pipeline stage (`B_final` PRNU term vs `shift` vs `Stage-2` vs
`kernel_match` vs `corr_correction`) producing the `dF_rms = 6.95 e-/s` difference on
`SN 2020fqv` (NGC 4568, S23) when `bkg_prnu_flat=e_eb_2band` is enabled.

Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/fqv_prnu_mechanism.json`.
"""
import contextlib
import io
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

import tessreduce as tr
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR

PILOT_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review', 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'fqv_prnu_mechanism.json')


def _run_fqv(t_cfg, prnu_flat=None, corr=False):
	with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
		warnings.simplefilter('ignore')
		obj = tr.tessreduce(
			tpf=t_cfg['tpf'],
			catalogue_path=t_cfg['cat'],
			vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
			bkg_method='spline',
			bkg_stage2_rolling_2d=True,
			bkg_prnu_flat=prnu_flat,
			calibrate=False,
			corr_correction=corr,
			plot=False,
			diagnostic_plot=False,
			verbose=0,
			num_cores=8,
		)
		lc_kern = np.asarray(obj.lc, dtype=np.float64).copy()
		if getattr(obj, '_flux_nokernel', None) is not None:
			f_save = obj.flux
			obj.flux = np.asarray(obj._flux_nokernel, dtype=np.float64)
			lc_nok, _ = obj.diff_lc(plot=False)
			lc_nok = np.asarray(lc_nok, dtype=np.float64).copy()
			obj.flux = f_save
		else:
			lc_nok = lc_kern.copy()
	return dict(
		mjd=lc_kern[0],
		f_kern=lc_kern[1],
		f_nok=lc_nok[1],
		bkg_c=np.asarray(obj.bkg[:, 42:48, 42:48], dtype=np.float64),
		sky_med=np.nanmedian(obj.bkg, axis=(1, 2)).astype(np.float64),
		shift=np.asarray(obj.shift, dtype=np.float64).copy(),
		ref_c=np.asarray(obj.ref[42:48, 42:48], dtype=np.float64).copy(),
		diag=getattr(obj, '_spline_bkg_diagnostics', {}),
	)


def main():
	t_cfg = next(t for t in TARGETS if t['name'] == 'sn2020fqv')
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	e_2b = np.asarray(maps['sn2020fqv_eb_2band'], dtype=np.float64)

	a0 = _run_fqv(t_cfg, prnu_flat=None, corr=False)
	a1 = _run_fqv(t_cfg, prnu_flat=e_2b, corr=False)
	c0 = _run_fqv(t_cfg, prnu_flat=None, corr=True)
	c1 = _run_fqv(t_cfg, prnu_flat=e_2b, corr=True)

	t = a0['mjd']
	t0, t1 = t_cfg['baseline']
	m_pre = np.isfinite(t) & (t >= t0) & (t <= t1)
	m_orb1_early = np.isfinite(t) & (t < 58932.0)

	def _st(arr):
		v = arr[m_pre & np.isfinite(arr)]
		return dict(
			pre_rms=round(float(np.std(v)), 4),
			pre_mad=round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4),
			early_minus_late=round(float(np.nanmedian(arr[m_orb1_early]) - np.nanmedian(arr[m_pre & (~m_orb1_early)])), 4),
		)

	dbkg_center = np.nanmean(a1['bkg_c'] - a0['bkg_c'], axis=(1, 2))
	dshift = a1['shift'] - a0['shift']
	df_nok = a1['f_nok'] - a0['f_nok']
	df_kern = a1['f_kern'] - a0['f_kern']

	rep = dict(
		e_2b_center_6x6_pct=(100.0 * e_2b[42:48, 42:48]).round(4).tolist(),
		e_2b_center_mean_pct=round(float(100.0 * np.mean(e_2b[43:47, 43:47])), 5),
		sky_med_p10_p50_p95_max=[round(float(x), 1) for x in (np.nanpercentile(a0['sky_med'], [10, 50, 95]).tolist() + [np.nanmax(a0['sky_med'])])],
		sky_med_early_orb1_median=round(float(np.nanmedian(a0['sky_med'][m_orb1_early])), 1),
		max_abs_dshift_px=round(float(np.nanmax(np.abs(dshift))), 6),
		rms_dshift_px=round(float(np.sqrt(np.nanmean(dshift ** 2))), 6),
		dbkg_center_early_median=round(float(np.nanmedian(dbkg_center[m_orb1_early])), 4),
		dbkg_center_max_abs=round(float(np.nanmax(np.abs(dbkg_center))), 4),
		df_nokernel_early_median=round(float(np.nanmedian(df_nok[m_orb1_early])), 4),
		df_nokernel_rms_pre=round(float(np.sqrt(np.nanmean(df_nok[m_pre] ** 2))), 4),
		df_kernel_early_median=round(float(np.nanmedian(df_kern[m_orb1_early])), 4),
		df_kernel_rms_pre=round(float(np.sqrt(np.nanmean(df_kern[m_pre] ** 2))), 4),
		no_flat_nokernel=_st(a0['f_nok']),
		flat_nokernel=_st(a1['f_nok']),
		no_flat_kernel_nocorr=_st(a0['f_kern']),
		flat_kernel_nocorr=_st(a1['f_kern']),
		no_flat_kernel_corr=_st(c0['f_kern']),
		flat_kernel_corr=_st(c1['f_kern']),
		diag_0_s2=a0['diag'].get('stage2_diag', {}),
		diag_1_s2=a1['diag'].get('stage2_diag', {}),
	)
	with open(OUT_JSON, 'w') as fh:
		json.dump(rep, fh, indent=2)
	print(json.dumps(rep, indent=2), flush=True)


if __name__ == '__main__':
	main()

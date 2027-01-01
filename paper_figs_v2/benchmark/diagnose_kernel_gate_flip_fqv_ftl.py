"""Pinpoint the exact sub-operation (`Stage-2` vs `dR_var` vs `var_bad` vs `coef_use`
vs `prnu_flat` post-Stage-2 / post-kernel linear application) causing the `SN 2020fqv`
(`4.48 -> 8.39 e-/s`) and `SN 2020ftl` (`3.39 -> 3.86 e-/s`) post-kernel light-curve changes.

Also tests `C1` linear post-gate decoupling (`flux_final = flux_flat_off - shift(pf_lt4 * (B_s1 - b_ref_2d))`,
where Stage-2 `OrbitSVD` / `Radon` / `Rolling2D` and `match_kernels_spatial_eb` weights `K(t)` are locked
to the flat-off state, OR `pf_lt4` subtracted in Stage 1 while `match_kernels_spatial_eb` locks its kernel
coefficients `K(t)` and `dR_var` or freezes `dR_var`!).

Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/kernel_gate_flip_audit.json`.
"""
import contextlib
import io
import json
import os
import sys
import warnings

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

import tessreduce as tr
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR
from tessreduce.spline_background import _cpu_shift_star_only_and_nan

PILOT_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review', 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'kernel_gate_flip_audit.json')


def _reduce_obj(t_cfg, prnu_flat=None):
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
	return obj


def _lc_metrics(mjd, flux, sky_1d, baseline):
	t0, t1 = baseline
	mp = np.isfinite(mjd) & np.isfinite(flux) & (mjd >= t0) & (mjd <= t1)
	mg = np.isfinite(mjd) & np.isfinite(flux) & np.isfinite(sky_1d) & (mjd <= t1 + 1.5) & (sky_1d > np.nanpercentile(sky_1d, 80))
	v = flux[mp]
	return dict(
		pre_rms=round(float(np.std(v)), 4),
		pre_mad=round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4),
		glare_rms=round(float(np.std(flux[mg])), 4) if int(np.sum(mg)) >= 6 else None,
	)


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	t_by_name = {t['name']: t for t in TARGETS}
	report = {}

	for tname in ('sn2020fqv', 'ftl', 'sn2020ghq'):
		t_cfg = t_by_name[tname]
		e_l4 = np.asarray(maps[f'{tname}_eb_lt4'], dtype=np.float64)

		o0 = _reduce_obj(t_cfg, prnu_flat=None)
		o1 = _reduce_obj(t_cfg, prnu_flat=e_l4)

		dr0 = np.asarray(getattr(o0, '_kernel_ref_outburst', np.zeros_like(o0.ref)), dtype=np.float64)
		dr1 = np.asarray(getattr(o1, '_kernel_ref_outburst', np.zeros_like(o1.ref)), dtype=np.float64)
		k0 = np.asarray(o0.delta_kernel, dtype=np.float64)
		k1 = np.asarray(o1.delta_kernel, dtype=np.float64)

		# Test C1_linear_post: subtract shifted `e_l4 * (B_0 - b_ref_2d)` directly from flat-off `o0.flux`
		# (so ALL nonlinear gates — Stage-2, kernel K(t), dR_var, scene_photometry snap/order — stay 100% locked!)
		B0 = np.asarray(o0.bkg, dtype=np.float64)
		sky0 = np.nanmedian(B0, axis=(1, 2))
		valid_f = np.isfinite(sky0) & (np.sum(np.isfinite(o0.flux), axis=(1, 2)) > 100)
		ord_q = np.flatnonzero(valid_f)[np.argsort(sky0[valid_f])]
		q_idx = ord_q[:min(45, max(15, len(ord_q) // 4))]
		b_ref_2d = np.nanmedian(B0[q_idx], axis=0)
		prnu_det = e_l4[None, :, :] * (B0 - b_ref_2d[None, :, :])
		prnu_al = _cpu_shift_star_only_and_nan(
			prnu_det, np.zeros_like(prnu_det), o0.shift, ~valid_f, n_jobs=8, out_dtype=np.float64,
		)

		f_orig = o0.flux.copy()
		o0.flux = f_orig - prnu_al
		lc_c1_post, _ = o0.diff_lc(plot=False)
		o0.flux = f_orig

		# Also test: apply `o0`'s flat-off kernel & dR_var onto `o1._flux_nokernel`!
		# Wait: difference between `o0._flux_nokernel - prnu_al` and `o1._flux_nokernel` tells us
		# how much Stage-2 OrbitSVD/Radon already absorbed `prnu_al`!
		fnk0 = np.asarray(o0._flux_nokernel, dtype=np.float64)
		fnk1 = np.asarray(o1._flux_nokernel, dtype=np.float64)
		s2_rebound_rms = float(np.sqrt(np.nanmean(((fnk0 - fnk1) - prnu_al) ** 2)))
		prnu_al_rms = float(np.sqrt(np.nanmean(prnu_al ** 2)))

		report[tname] = dict(
			dR_var_sum_flat_off=round(float(np.nansum(dr0)), 3),
			dR_var_sum_flat_on=round(float(np.nansum(dr1)), 3),
			dR_var_peak_flat_off=round(float(np.nanmax(dr0)), 3),
			dR_var_peak_flat_on=round(float(np.nanmax(dr1)), 3),
			delta_kernel_rms=round(float(np.sqrt(np.nanmean((k1 - k0) ** 2))), 6),
			delta_kernel_center_max=round(float(np.nanmax(np.abs(k1[:, 2, 2] - k0[:, 2, 2]))), 5),
			ref_ind_0=int(o0.ref_ind),
			ref_ind_1=int(o1.ref_ind),
			prnu_al_3d_rms=round(prnu_al_rms, 4),
			s2_diff_from_linear_rms=round(s2_rebound_rms, 4),
			no_flat=_lc_metrics(o0.lc[0], o0.lc[1], sky0, t_cfg['baseline']),
			coupled_flat_lt4=_lc_metrics(o1.lc[0], o1.lc[1], sky0, t_cfg['baseline']),
			c1_linear_post_lt4=_lc_metrics(lc_c1_post[0], lc_c1_post[1], sky0, t_cfg['baseline']),
		)
		print(tname, json.dumps(report[tname], indent=2), flush=True)

	with open(OUT_JSON, 'w') as fh:
		json.dump(report, fh, indent=2)
	print(f'saved={OUT_JSON}', flush=True)


if __name__ == '__main__':
	main()

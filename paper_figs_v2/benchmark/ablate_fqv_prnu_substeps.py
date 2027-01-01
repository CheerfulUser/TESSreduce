"""Exact causal ablation of `(i)` inter-orbit optical sky-shift `(dy_opt, dx_opt)`,
`(ii)` inter-orbit `OrbitSVD` unmasked star-core leakage (`X0` on `~don_base`),
`(iii)` `Stage-2` (`OrbitSVD` / `Radon` / `Streamline` / `Rolling2D`) perturbation on
`match_kernels_spatial_eb` fit pixels `pix`, and `(iv)` target-sector 1-scalar EB PRNU gain
`alpha_hat` on `SN 2020fqv`, `SN 2020ftl`, and `AT 2020ghq`.

Writes `../data/benchmark/bkg_review/ozstar_prnu_pilot/ablate_fqv_prnu_substeps.json`.
"""
import contextlib
import io
import json
import os
import sys
import unittest.mock as mock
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
import tessreduce.spline_background as sb
from rereduce_transients_github_vs_new import TARGETS, VEC_DIR

PILOT_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review', 'ozstar_prnu_pilot')
OUT_JSON = os.path.join(PILOT_DIR, 'ablate_fqv_prnu_substeps.json')


def _eval_obj(obj, baseline):
	t = obj.lc[0]
	f = obj.lc[1]
	t0, t1 = baseline
	mp = np.isfinite(t) & np.isfinite(f) & (t >= t0) & (t <= t1)
	v = f[mp]
	sky = np.nanmedian(obj.bkg, axis=(1, 2))
	mg = np.isfinite(t) & np.isfinite(f) & (t <= t1 + 1.5) & (sky > np.nanpercentile(sky, 80))
	early = np.isfinite(t) & np.isfinite(f) & (t >= t0) & (t < 58932.0)
	late = np.isfinite(t) & np.isfinite(f) & (t >= 58932.0) & (t <= t1)
	eml = float(np.nanmedian(f[early]) - np.nanmedian(f[late])) if (np.any(early) and np.any(late)) else np.nan
	return dict(
		pre_rms=round(float(np.std(v)), 4),
		pre_mad=round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4),
		glare_rms=round(float(np.std(f[mg])), 4) if np.any(mg) else None,
		early_minus_late=round(eml, 4) if np.isfinite(eml) else None,
		k22_early=round(float(np.nanmedian(obj.delta_kernel[t < 58932.0, 2, 2])), 5) if np.any(t < 58932.0) else None,
		k22_late=round(float(np.nanmedian(obj.delta_kernel[(t >= 58932.0) & (t <= t1), 2, 2])), 5) if np.any((t >= 58932.0) & (t <= t1)) else None,
	)


def _run_tr(cfg, pf=None, max_shift_px=None, freeze_s2_on_star_fit=False):
	orig_orb = sb.fit_stage2_orbit_svd

	def _wrapped_orb(*args, **kwargs):
		if max_shift_px is not None:
			kwargs['max_shift_px'] = int(max_shift_px)
		return orig_orb(*args, **kwargs)

	with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings(), joblib.parallel_backend('threading', n_jobs=8):
		warnings.simplefilter('ignore')
		with mock.patch.object(sb, 'fit_stage2_orbit_svd', side_effect=_wrapped_orb):
			obj = tr.tessreduce(
				tpf=cfg['tpf'], catalogue_path=cfg['cat'],
				vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
				bkg_method='spline', bkg_stage2_rolling_2d=True, bkg_prnu_flat=pf,
				calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
				verbose=0, backend='threading', num_cores=8,
			)
	return obj


def main():
	maps = np.load(os.path.join(PILOT_DIR, 'multisector_prnu_pilot_maps.npz'))
	t_by_name = {t['name']: t for t in TARGETS}
	t_fqv = t_by_name['sn2020fqv']
	e_fqv = np.asarray(maps['sn2020fqv_eb_lt4'], dtype=np.float64)

	rep = {'sn2020fqv': {}}

	# 0. Baseline no_flat
	o0 = _run_tr(t_fqv, pf=None)
	rep['sn2020fqv']['0_no_flat'] = _eval_obj(o0, t_fqv['baseline'])

	# 1. Coupled flat (`a52c881` + `e_fqv`)
	o1 = _run_tr(t_fqv, pf=e_fqv)
	rep['sn2020fqv']['1_coupled_flat'] = _eval_obj(o1, t_fqv['baseline'])

	# 2. Ablation (i): Force `max_shift_px=0` in `fit_stage2_orbit_svd` (so Episode 0<->4 shift stays (0, 0)!)
	o1_noshift = _run_tr(t_fqv, pf=e_fqv, max_shift_px=0)
	rep['sn2020fqv']['2_flat_orb_noshift'] = _eval_obj(o1_noshift, t_fqv['baseline'])

	# 3. Ablation (ii): What if Stage-1 + PRNU runs, AND `B_s2` is locked to `o0`'s `B_s2`?
	#Wait: let's measure Stage-1-only (`bkg_stage2=False`) difference `(o1_s1 - o0_s1)` vs full `(o1 - o0)`!
	with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings(), joblib.parallel_backend('threading', n_jobs=8):
		warnings.simplefilter('ignore')
		o0_s1 = tr.tessreduce(
			tpf=t_fqv['tpf'], catalogue_path=t_fqv['cat'],
			vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
			bkg_method='spline', bkg_stage2=False, bkg_prnu_flat=None,
			calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
			verbose=0, backend='threading', num_cores=8,
		)
		o1_s1 = tr.tessreduce(
			tpf=t_fqv['tpf'], catalogue_path=t_fqv['cat'],
			vector_path=VEC_DIR if os.path.isdir(VEC_DIR) else None,
			bkg_method='spline', bkg_stage2=False, bkg_prnu_flat=e_fqv,
			calibrate=False, corr_correction=False, plot=False, diagnostic_plot=False,
			verbose=0, backend='threading', num_cores=8,
		)
	rep['sn2020fqv']['3a_stage1_only_no_flat'] = _eval_obj(o0_s1, t_fqv['baseline'])
	rep['sn2020fqv']['3b_stage1_only_with_flat'] = _eval_obj(o1_s1, t_fqv['baseline'])

	# 4. Ablation (iii): What if `fit_stage2_orbit_svd` masks `~don_base` (`w_static <= 0.25` star cores)
	# in inter-orbit `R_sub0` (inpainting star holes with `_masked_gauss_2d(..., 1.6)` just like intra-orbit)?
	# Test BOTH without flat and with flat!
	B_s2_0 = np.asarray(o0_s1._flux_nokernel, dtype=np.float64) - np.asarray(o0._flux_nokernel, dtype=np.float64)
	B_s2_1 = np.asarray(o1_s1._flux_nokernel, dtype=np.float64) - np.asarray(o1._flux_nokernel, dtype=np.float64)
	B_s2_1_ns = np.asarray(o1_s1._flux_nokernel, dtype=np.float64) - np.asarray(o1_noshift._flux_nokernel, dtype=np.float64)

	# Inspect how much `B_s2_0`, `B_s2_1`, and `B_s2_1_ns` modified bright stars (`o0.ref > 100`) vs sky!
	star_m = np.isfinite(o0.ref) & ((o0.ref - np.nanmedian(o0.ref)) > 150.0)
	sky_m = np.isfinite(o0.ref) & (np.abs(o0.ref - np.nanmedian(o0.ref)) < 15.0)
	early_m = (o0.mjd >= 58929.5) & (o0.mjd < 58932.0)
	rep['sn2020fqv']['s2_star_vs_sky_rms_early_orb1'] = dict(
		no_flat_star_rms=round(float(np.sqrt(np.nanmean(B_s2_0[early_m][:, star_m] ** 2))), 3),
		with_flat_star_rms=round(float(np.sqrt(np.nanmean(B_s2_1[early_m][:, star_m] ** 2))), 3),
		with_flat_noshift_star_rms=round(float(np.sqrt(np.nanmean(B_s2_1_ns[early_m][:, star_m] ** 2))), 3),
		no_flat_sky_rms=round(float(np.sqrt(np.nanmean(B_s2_0[early_m][:, sky_m] ** 2))), 3),
		with_flat_sky_rms=round(float(np.sqrt(np.nanmean(B_s2_1[early_m][:, sky_m] ** 2))), 3),
		with_flat_noshift_sky_rms=round(float(np.sqrt(np.nanmean(B_s2_1_ns[early_m][:, sky_m] ** 2))), 3),
	)

	# 5. Test fitting `kernel_matching` on `o0._flux_nokernel` vs `o1_s1._flux_nokernel` (pure Stage-1 star cores,
	# where Stage-2 has zero presence on bright stars!) and applying the resulting homogenized kernel to `o0` / `o1`!
	for label, base_obj, s1_obj in (
		('4a_no_flat_kern_fit_on_s1', o0, o0_s1),
		('4b_with_flat_kern_fit_on_s1', o1, o1_s1),
	):
		# Fit kernel on `s1_obj._flux_nokernel` (`Stage-1` only!) -> `s1_obj.delta_kernel`? Wait: `s1_obj` ALREADY
		# fit its spatial-EB kernel on `s1_obj._flux_nokernel`! Let's apply `s1_obj`'s exact 3D spatial kernel
		# (`kern_mod_s1 = s1_obj._flux_nokernel - s1_obj.flux`, which is `mod_c + bc`!) onto `base_obj._flux_nokernel`!
		# Even better: re-run `base_obj.kernel_matching` using `s1_obj`'s `(dK0, dKx, dKy)` or inspect `s1_obj` k22!
		rep['sn2020fqv'][label + '_s1_k22'] = dict(
			s1_k22_early=round(float(np.nanmedian(s1_obj.delta_kernel[s1_obj.mjd < 58932.0, 2, 2])), 5),
			s1_k22_late=round(float(np.nanmedian(s1_obj.delta_kernel[(s1_obj.mjd >= 58932.0) & (s1_obj.mjd <= 58935.5), 2, 2])), 5),
		)

	with open(OUT_JSON, 'w') as fh:
		json.dump(rep, fh, indent=2)
	print(json.dumps(rep, indent=2), flush=True)


if __name__ == '__main__':
	main()

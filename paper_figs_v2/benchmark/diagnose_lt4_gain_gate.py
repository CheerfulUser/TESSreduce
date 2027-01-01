"""Diagnostic test for `< 4 px` B3 Starlet band-matched `_estimate_prnu_scalar_gain_eb`
and moderate-sky gain range (`alpha <= 2.35`) on `s20_c12`, `AT 2020ghq`, `SN 2020fqv`,
and mismatched-chip null control `SN 2020cdj`.

Metrics evaluated (defined prior to run):
  1. `s20_c12`: `r_00`, `alpha_hat`, `top15_mad_z`, `top15_mad_strap_z`, `coherent_w1_1to2px_z2`.
  2. `sn2020ghq` & `sn2020fqv`: `r_00`, `alpha_hat`, `pre_rms`, `pre_mad`, `nokernel_pre_mad`, `glare_rms`.
  3. `sn2020cdj` (mismatched flat): must remain `alpha_hat == 0.0` (`delta_flux_rms == 0.0`).
"""
import json
import os
import sys

from astropy.io import fits
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

from evaluate_and_plot_gated_prnu_local import _run_transient_arm
from ozstar_multisector_prnu_pilot import _evaluate_arm_metrics, _load_suite_npz
from ozstar_rebuild_gated_prnu_flats import _run_production_arm
from rereduce_transients_github_vs_new import TARGETS

BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
GATED_DIR = os.path.join(BKG_DIR, 'ozstar_prnu_gated')
S1_CACHE = os.path.join(BKG_DIR, 'suite_cache_t1')


def main():
	maps = np.load(os.path.join(GATED_DIR, 'gated_multisector_prnu_maps.npz'))

	# 1. `s20_c12` 2D cube benchmark
	fd = _load_suite_npz(S1_CACHE, 's20_c12')
	e_s20 = np.asarray(maps['s20_c12_eb_lt4'], dtype=np.float64)
	dc0, rc0, B0, dg0 = _run_production_arm(fd, prnu_flat=None, n_jobs=8)
	dc1, rc1, B1, dg1 = _run_production_arm(fd, prnu_flat=e_s20, n_jobs=8)
	m0 = _evaluate_arm_metrics(fd, dc0, rc0, B0, dg0)
	m1 = _evaluate_arm_metrics(fd, dc1, rc1, B1, dg1)
	print('s20_c12_gain_diag=' + json.dumps(dg1.get('prnu_gain_diag', {})))
	print('s20_c12_no_flat=' + json.dumps(m0))
	print('s20_c12_with_flat=' + json.dumps(m1))

	# 2. `sn2020ghq`, `sn2020fqv`, and mismatched `sn2020cdj`
	t_by_name = {t['name']: t for t in TARGETS}
	for tname in ('sn2020ghq', 'sn2020fqv', 'sn2020cdj'):
		t_cfg = t_by_name[tname]
		r0 = _run_transient_arm(t_cfg, prnu_flat=None)
		if f'{tname}_eb_lt4' in maps.files:
			pf = np.asarray(maps[f'{tname}_eb_lt4'], dtype=np.float64)
		else:
			pf_m = np.asarray(maps['sn2020fqv_eb_lt4'], dtype=np.float64)
			with fits.open(t_cfg['tpf'], memmap=True) as ht:
				sh = ht[1].data['FLUX'].shape[1:]
			pf = np.zeros(sh, dtype=np.float64)
			pf[:min(sh[0], pf_m.shape[0]), :min(sh[1], pf_m.shape[1])] = pf_m[:min(sh[0], pf_m.shape[0]), :min(sh[1], pf_m.shape[1])]
		r1 = _run_transient_arm(t_cfg, prnu_flat=pf)
		rec = dict(
			target=tname,
			applied=r1['prnu_flat_applied'],
			gain_diag=r1['prnu_gain_diag'],
			pre_rms=(r0['pre_rms'], r1['pre_rms']),
			pre_mad=(r0['pre_mad'], r1['pre_mad']),
			nokern_mad=(r0['nokernel_pre_mad'], r1['nokernel_pre_mad']),
			glare_rms=(r0['glare_rms'], r1['glare_rms']),
		)
		print('lc_diag=' + json.dumps(rec))


if __name__ == '__main__':
	main()

"""Verify `fit_spline_strap_background` post-Stage-2 PRNU hook diagnostics on synthetic and real cubes."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(HERE, '..', '..'))
if REPO_DIR not in sys.path:
	sys.path.insert(0, REPO_DIR)

from tessreduce.spline_background import fit_spline_strap_background, quiet_ref_indices


def main():
	rng = np.random.default_rng(4242)
	T, ny, nx = 24, 48, 48
	sky = np.concatenate([np.full(12, 100.0), np.full(12, 1100.0)])
	pf_true = rng.uniform(-0.025, 0.025, (ny, nx))
	pf_in = pf_true.copy()
	pf_in[5, 5] = np.nan
	flux_raw = sky[:, None, None] * (1.0 + pf_true[None, :, :]) + rng.normal(0.0, 0.8, (T, ny, nx))
	yy, xx = np.mgrid[:9, :9]
	prf = np.exp(-0.5 * ((xx - 4.0) ** 2 + (yy - 4.0) ** 2) / (0.85 ** 2))
	prf /= np.sum(prf)
	flux_raw[:, 20:29, 20:29] += 200.0 * prf[None, :, :]
	eflux = np.full((ny, nx), 0.8, dtype=np.float64)
	shifts = np.zeros((T, 2), dtype=np.float64)
	mjd = np.linspace(60000.0, 60004.0, T)

	q_idx = quiet_ref_indices(flux_raw, mjd, 2, time_window=0.85, max_frames=300)
	diff_no, rc_no, b_no, d_no = fit_spline_strap_background(
		flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
		center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
		stage2_refine=False, prnu_flat=None,
	)
	diff_pf, rc_pf, b_pf, d_pf = fit_spline_strap_background(
		flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
		center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
		stage2_refine=False, prnu_flat=pf_in,
	)
	sky_m = np.ones((ny, nx), dtype=bool)
	sky_m[18:31, 18:31] = False
	sky_m[5, 5] = False
	out = dict(
		q_idx=q_idx.tolist(),
		b_no_med_low=round(float(np.median(b_no[:12, sky_m])), 4),
		b_no_med_hi=round(float(np.median(b_no[12:, sky_m])), 4),
		rc_no_med=round(float(np.median(rc_no[sky_m])), 4),
		diff_no_hi_mean=round(float(np.mean(diff_no[12:, sky_m])), 4),
		diff_no_hi_std=round(float(np.std(diff_no[12:, sky_m])), 4),
		diff_no_hi_rms=round(float(np.sqrt(np.mean(diff_no[12:, sky_m] ** 2))), 4),
		diff_pf_hi_mean=round(float(np.mean(diff_pf[12:, sky_m])), 4),
		diff_pf_hi_std=round(float(np.std(diff_pf[12:, sky_m])), 4),
		diff_pf_hi_rms=round(float(np.sqrt(np.mean(diff_pf[12:, sky_m] ** 2))), 4),
		prnu_gain_diag=d_pf['prnu_gain_diag'],
	)
	print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
	main()

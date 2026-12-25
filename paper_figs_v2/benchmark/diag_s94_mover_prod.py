"""G1 acceptance check: soft-min Radon on ALL 6 spots of s94_331 mover_0p08 (old gap + contiguous mov_ef)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

from bench_twostage_verified import _bare_ann_fraction, _dual_q5_normalized, _pick_multiple_spots
from bench_twostage_zeroleak import _inject_prf_raw
from bench_windowed_radon_3d import _load_field
from tessreduce.spline_background import (
	build_spline_static_weights,
	fit_spline_strap_background,
	physical_strap_columns,
	quiet_ref_indices,
)


def _pick_contiguous_mov_ef(st_ef, mjd, sky_1d, max_len=8):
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


def main():
	fd = _load_field('s94_331')
	T, ny, nx = fd['flux_raw'].shape
	bare_ann = _bare_ann_fraction(fd['prf_2d'])

	R0_k1, rc0, B0, d0_k1 = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=False,
	)
	R0_sp, _, _, d0_sp = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=8, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
	)
	sky_1d = np.nanmedian(B0, axis=(1, 2))
	top30 = np.sort(np.argsort(sky_1d)[::-1][:min(30, T)])
	q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
	q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
	q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
	post_mask = ~np.isin(np.arange(T), q_union)
	st_ef = np.sort(np.intersect1d(top30, np.flatnonzero(post_mask)))

	im_2d = np.asarray(d0_k1.get('imaging_mask_2d', fd['on_ccd_2d']), dtype=bool)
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

	mov_old = st_ef[:min(8, len(st_ef))]
	mov_new = _pick_contiguous_mov_ef(st_ef, np.asarray(fd['mjd'], dtype=np.float64), sky_1d, max_len=8)
	print(f"spots={spots}")
	print(f"R0 stage2: {d0_sp['stage2_diag']['radon']}")

	for tag, mov_ef in (('old_gap_mov_ef', mov_old), ('contiguous_mov_ef', mov_new)):
		t0 = int(mov_ef[0])
		amp_mv = np.where(np.isin(np.arange(T), mov_ef), 200.0, 0.0)
		print(f"\n=== {tag}: mov_ef={mov_ef.tolist()} t0={t0} ===")
		max_abs_dp = 0.0
		k1_vals, sp_vals = [], []
		for si, (sy, sx, _) in enumerate(spots):
			f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_mv, vel_yx=(0.08, 0.0), t0=t0)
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
			qp_k1, qa_k1 = _dual_q5_normalized(Ri_k1, R0_k1, fd['prf_2d'], bare_ann, sy, sx, (0.08, 0.0), mov_ef, amp_mv)
			qp_sp, qa_sp = _dual_q5_normalized(Ri_sp, R0_sp, fd['prf_2d'], bare_ann, sy, sx, (0.08, 0.0), mov_ef, amp_mv)
			k1_vals.append(qp_k1)
			sp_vals.append(qp_sp)
			frame_dps = []
			for t in mov_ef:
				pk1, _ = _dual_q5_normalized(Ri_k1, R0_k1, fd['prf_2d'], bare_ann, sy, sx, (0.08, 0.0), [int(t)], amp_mv)
				psp, _ = _dual_q5_normalized(Ri_sp, R0_sp, fd['prf_2d'], bare_ann, sy, sx, (0.08, 0.0), [int(t)], amp_mv)
				dp = psp - pk1
				frame_dps.append(round(dp, 4))
				max_abs_dp = max(max_abs_dp, abs(dp))
			print(f"  spot{si} ({sy},{sx}): k1=({qp_k1:.4f},{qa_k1:.4f}) sp=({qp_sp:.4f},{qa_sp:.4f}) d={qp_sp-qp_k1:+.4f} frame_dp={frame_dps}", flush=True)
		print(f"  SUMMARY {tag}: k1_med={np.median(k1_vals):.4f} sp_med={np.median(sp_vals):.4f} min_d={min(s-k for s,k in zip(sp_vals,k1_vals)):+.4f} max_abs_frame_dp={max_abs_dp:.4f}", flush=True)


if __name__ == '__main__':
	main()

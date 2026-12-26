"""Full continuous-sector TESSreduce reduction & light-curve comparison on ozstar.

Loads the real un-subsampled astrocut FITS from `FULL_TPF_DIR` and the cached offline
Gaia catalogue from `BENCH_IN/suite_cache_t1/<field>.npz` (zero external network calls).
Runs both `bkg_method='default'` (2-stage) and `bkg_method='spline'` (Stage-1b shift repair
+ Stage-2 Radon + Stage-2b hollow-donut streamline + Stage-2c phase-locked orbit SVD) on
every frame of the sector, records exact per-stage timings and `n_hi_frames`, and saves:
  - full_sector_<field>.json
  - fig_full_lc_<field>.png (3x2, 300 dpi: empty sky, real Gaia star, sky/RMS & 2D peak)

Env vars: FIELD (`s43_ecl` | `s67_south` | `s94_326` | `s94_331`), FULL_TPF_DIR, BENCH_IN,
          BENCH_OUT, N_JOBS, TMPDIR, USE_GPU (`0` | `1`).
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
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

import tessreduce as tr
from ozstar_make_lightcurves import _ap_lc, _pick_isolated_gaia_star, _rms_mad
from ozstar_s94_arc_removal import _pick_spots

TPF_FILES = {
	's43_ecl': 'tess-s0043-1-3_7.287433_4.721151_90x90_astrocut.fits',
	's67_south': 'tess-s0067-2-4_303.115500_-55.356300_90x90_astrocut.fits',
	's94_326': 'tess-s0094-3-2_326.659583_-81.077222_90x90_astrocut.fits',
	's94_331': 'tess-s0094-3-2_331.873750_-80.109583_90x90_astrocut.fits',
}
TITLES = {
	's43_ecl': 'S43 Ecliptic',
	's67_south': 'S67 South',
	's94_326': 'S94 326',
	's94_331': 'S94 331',
}


def _write_gaia_csv(cache_dir, lbl, work_dir):
	import pandas as pd
	p = os.path.join(cache_dir, f'{lbl}.npz')
	with np.load(p, allow_pickle=True) as z:
		n = len(z['gaia_ra'])
		df = pd.DataFrame({
			'ra': np.asarray(z['gaia_ra'], dtype=np.float64),
			'dec': np.asarray(z['gaia_dec'], dtype=np.float64),
			'gmag': np.asarray(z['gaia_mag'], dtype=np.float64),
			'rpmag': np.asarray(z['gaia_mag'], dtype=np.float64),
			'bpmag': np.asarray(z['gaia_mag'], dtype=np.float64),
			'mag': np.asarray(z['gaia_mag'], dtype=np.float64),
			'source_id': np.arange(n, dtype=np.int64),
		})
	out_csv = os.path.join(work_dir, f'gaia_{lbl}.csv')
	df.to_csv(out_csv, index=False)
	return out_csv


def _run_reduce(tpf_path, gaia_csv, bkg_method, n_jobs=4, use_gpu=False):
	t0 = time.perf_counter()
	with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
		warnings.simplefilter('ignore')
		r = tr.tessreduce(
			tpf=tpf_path,
			catalogue_path=gaia_csv,
			calibrate=False,
			plot=False,
			verbose=0,
			kernel_match=False,
			corr_correction=False,
			reduce=True,
			parallel=True,
			num_cores=n_jobs,
			backend='threading',
			sourcehunt=True,
			create_lc=False,
			bkg_method=bkg_method,
			ref_type='stack',
			gpu=bool(use_gpu),
			vector_path='__offline_disabled__',
		)
	dt = time.perf_counter() - t0
	return r, dt


def main():
	t_all = time.perf_counter()
	lbl = os.environ.get('FIELD', 's43_ecl').strip()
	if lbl not in TPF_FILES:
		raise ValueError(f'Unknown FIELD={lbl!r}')
	tpf_dir = os.environ.get('FULL_TPF_DIR', '/fred/oz335/rridden/tessreduce_bkg_bench/inputs_full_tpf')
	bench_in = os.environ.get('BENCH_IN', '/fred/oz335/rridden/tessreduce_bkg_bench/inputs')
	bench_out = os.environ.get('BENCH_OUT', '/fred/oz335/rridden/tessreduce_bkg_bench/results_full')
	work_dir = os.environ.get('TMPDIR', bench_out)
	n_jobs = int(os.environ.get('N_JOBS', '4'))
	use_gpu = os.environ.get('USE_GPU', '0') == '1'
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	tpf_path = os.path.join(tpf_dir, TPF_FILES[lbl])
	gaia_csv = _write_gaia_csv(cache_dir, lbl, work_dir)

	print(f'=== FULL SECTOR [{lbl}] tpf={TPF_FILES[lbl]} n_jobs={n_jobs} gpu={use_gpu} ===', flush=True)
	t_s = time.perf_counter()
	r_spl, dt_spl = _run_reduce(tpf_path, gaia_csv, 'spline', n_jobs=n_jobs, use_gpu=use_gpu)
	diag = dict(getattr(r_spl, '_spline_bkg_diagnostics', {}))
	s2d = dict(diag.get('stage2_diag', {}))
	mjd = np.asarray(r_spl.mjd, dtype=np.float64)
	T = len(mjd)
	dm_min = np.diff(np.sort(mjd[np.isfinite(mjd)])) * 1440.0
	print(f"  spline done in {dt_spl:.1f}s | T={T} span={np.nanmax(mjd)-np.nanmin(mjd):.2f}d med_dt={np.median(dm_min):.2f}m max_gap={np.max(dm_min)/1440:.2f}d", flush=True)
	print(f"  stage2_diag: n_hi={s2d.get('n_hi_frames', 0)} hi_thresh={s2d.get('hi_thresh', None)} t_radon={s2d.get('t_radon_s', 0)}s t_sl={s2d.get('t_streamline_s', 0)}s t_orb={s2d.get('t_orbit_s', 0)}s sh_fix={diag.get('shift_outliers_fixed', 0)} part_z={diag.get('partial_zero_frames', 0)}", flush=True)
	print(f"  orbit_svd: {s2d.get('orbit_svd', {})}", flush=True)

	R_spl = np.asarray(r_spl.flux, dtype=np.float64)
	B_spl = np.asarray(r_spl.bkg, dtype=np.float64)
	rc = np.asarray(r_spl.ref, dtype=np.float64)
	wcs_spl = r_spl.wcs
	del r_spl
	import gc
	gc.collect()

	# Save spline-only checkpoint metrics immediately before running default 2-stage
	p_part = os.path.join(bench_out, f'full_sector_{lbl}_spline_ckpt.json')
	with open(p_part, 'w') as f:
		json.dump(dict(
			field=lbl, T=int(T), dt_spline_s=round(dt_spl, 1),
			partial_zero_frames=int(diag.get('partial_zero_frames', 0)),
			shift_outliers_fixed=int(diag.get('shift_outliers_fixed', 0)),
			stage2_diag={k: v for k, v in s2d.items() if k in ('mode', 'enabled', 'n_hi_frames', 'hi_thresh', 't_radon_s', 't_streamline_s', 't_orbit_s', 'orbit_svd')},
		), f, indent=2)

	# Run default 2-stage for apples-to-apples full-sector comparison
	r_def, dt_def = _run_reduce(tpf_path, gaia_csv, 'default', n_jobs=n_jobs, use_gpu=use_gpu)
	print(f"  default done in {dt_def:.1f}s", flush=True)

	R_def = np.asarray(r_def.flux, dtype=np.float64)
	del r_def
	gc.collect()
	ny, nx = rc.shape

	sky_1d = np.nanmedian(B_spl, axis=(1, 2))
	sky_q = float(np.nanmedian(sky_1d))
	mad_q = float(1.4826 * np.nanmedian(np.abs(sky_1d - sky_q)))
	hi_cut = max(sky_q + 5.0 * max(mad_q, float(diag.get('sigma_quiet_counts', 1.0))), 150.0)
	elev = np.flatnonzero(np.isfinite(sky_1d) & (sky_1d > hi_cut))
	if len(elev) == 0:
		elev = np.argsort(np.nan_to_num(sky_1d, nan=-1e9))[::-1][:min(60, T)]
	pk_t = int(np.nanargmax(np.nan_to_num(sky_1d, nan=-1e9)))
	# Zoom window +/- 90 min around peak frame
	dt_pk_m = (mjd - float(mjd[pk_t])) * 1440.0
	zm = np.flatnonzero(np.isfinite(dt_pk_m) & (np.abs(dt_pk_m) <= 90.0))

	# Clean unmasked empty-sky mask (from spline sat_mask + border + finite)
	on_ccd = np.isfinite(rc) & np.asarray(diag.get('imaging_mask_2d', np.ones((ny, nx), dtype=bool)), dtype=bool)
	sat = np.asarray(diag.get('sat_mask', np.zeros((ny, nx), dtype=bool)), dtype=bool)
	border = np.zeros((ny, nx), dtype=bool)
	border[:3, :] = True
	border[-3:, :] = True
	border[:, :3] = True
	border[:, -3:] = True
	sky_mask = on_ccd & (~sat) & (~border) & (np.abs(rc) < max(50.0, 3.0 * float(diag.get('sigma_quiet_counts', 5.0))))
	if int(np.sum(sky_mask)) < 200:
		sky_mask = on_ccd & (~sat) & (~border)

	spots = _pick_spots(sky_mask, n_spots=5, min_sep=12.0)
	spot_rms = [(_rms_mad(_ap_lc(R_def, a, b), elev), a, b) for a, b in spots]
	_, sy, sx = max(spot_rms, key=lambda q: q[0])
	lc_sky_d = _ap_lc(R_def, sy, sx)
	lc_sky_s = _ap_lc(R_spl, sy, sx)

	# Build Gaia DataFrame with pixel coords for isolated star selection
	import pandas as pd
	gdf = pd.read_csv(gaia_csv)
	gx, gy = wcs_spl.all_world2pix(gdf['ra'], gdf['dec'], 0)
	gdf['x'], gdf['y'] = gx, gy
	star = _pick_isolated_gaia_star(gdf, on_ccd, rc)
	if star is not None:
		smag, ssy, ssx, srpk = star
		lc_st_d = _ap_lc(R_def, ssy, ssx)
		lc_st_s = _ap_lc(R_spl, ssy, ssx)
	else:
		smag, ssy, ssx, srpk, lc_st_d, lc_st_s = None, None, None, None, None, None

	# Per-frame full-sky spatial MAD (e-/s)
	rms_t_d = np.nanmedian(np.abs(np.where(sky_mask[None, :, :], R_def, np.nan)), axis=(1, 2)) * 1.4826
	rms_t_s = np.nanmedian(np.abs(np.where(sky_mask[None, :, :], R_spl, np.nan)), axis=(1, 2)) * 1.4826

	summary = dict(
		field=lbl,
		tpf=TPF_FILES[lbl],
		T=int(T),
		span_d=round(float(np.nanmax(mjd) - np.nanmin(mjd)), 3),
		med_dt_min=round(float(np.median(dm_min)), 3),
		max_gap_d=round(float(np.max(dm_min) / 1440.0), 3),
		n_elev=int(len(elev)),
		pk_t=pk_t,
		pk_sky=round(float(sky_1d[pk_t]), 1),
		dt_default_s=round(dt_def, 1),
		dt_spline_s=round(dt_spl, 1),
		partial_zero_frames=int(diag.get('partial_zero_frames', 0)),
		shift_outliers_fixed=int(diag.get('shift_outliers_fixed', 0)),
		stage2_diag={k: v for k, v in s2d.items() if k in ('mode', 'enabled', 'n_hi_frames', 'hi_thresh', 't_radon_s', 't_streamline_s', 't_orbit_s', 'orbit_svd')},
		empty_sky=dict(
			spot=[int(sx), int(sy)],
			all_rms_def=round(_rms_mad(lc_sky_d), 2),
			all_rms_spl=round(_rms_mad(lc_sky_s), 2),
			elev_rms_def=round(_rms_mad(lc_sky_d, elev), 2),
			elev_rms_spl=round(_rms_mad(lc_sky_s, elev), 2),
			five_spot_all_def=round(float(np.median([_rms_mad(_ap_lc(R_def, a, b)) for a, b in spots])), 2),
			five_spot_all_spl=round(float(np.median([_rms_mad(_ap_lc(R_spl, a, b)) for a, b in spots])), 2),
			five_spot_elev_def=round(float(np.median([_rms_mad(_ap_lc(R_def, a, b), elev) for a, b in spots])), 2),
			five_spot_elev_spl=round(float(np.median([_rms_mad(_ap_lc(R_spl, a, b), elev) for a, b in spots])), 2),
		),
		spatial_mad=dict(
			med_all_def=round(float(np.nanmedian(rms_t_d)), 2),
			med_all_spl=round(float(np.nanmedian(rms_t_s)), 2),
			med_elev_def=round(float(np.nanmedian(rms_t_d[elev])), 2),
			med_elev_spl=round(float(np.nanmedian(rms_t_s[elev])), 2),
			p99_def=round(float(np.nanpercentile(rms_t_d, 99)), 2),
			p99_spl=round(float(np.nanpercentile(rms_t_s, 99)), 2),
		),
		star=(None if star is None else dict(
			mag=round(smag, 2), xy=[int(ssx), int(ssy)], ref_peak=round(srpk, 1),
			all_rms_def=round(_rms_mad(lc_st_d), 2),
			all_rms_spl=round(_rms_mad(lc_st_s), 2),
			elev_rms_def=round(_rms_mad(lc_st_d, elev), 2),
			elev_rms_spl=round(_rms_mad(lc_st_s, elev), 2),
		)),
		elapsed_s=round(time.perf_counter() - t_all, 1),
	)

	# ── 3x2 Full-sector light curve & peak residual figure ───────────────────
	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({'text.usetex': has_tex, 'font.family': 'serif', 'font.size': 8.5, 'axes.labelsize': 9.2, 'xtick.labelsize': 8.0, 'ytick.labelsize': 8.0})
	t_d = mjd - float(np.nanmin(mjd))
	fig, axes = plt.subplots(3, 2, figsize=(12.6, 8.8), gridspec_kw={'wspace': 0.25, 'hspace': 0.44, 'top': 0.90, 'bottom': 0.07, 'left': 0.07, 'right': 0.95})

	# Helper to prevent rare unmasked default-pipeline cliff outliers from flattening display scale
	def _robust_ylim(ax, *arrs):
		vals = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrs if a is not None])
		vals = vals[np.isfinite(vals)]
		if len(vals) < 10:
			return
		lo, hi = np.percentile(vals, [0.3, 99.7])
		v_min, v_max = float(np.min(vals)), float(np.max(vals))
		span = max(hi - lo, 20.0)
		if (v_max - v_min) > 4.0 * span:
			ax.set_ylim(lo - 0.15 * span, hi + 0.15 * span)

	# Row 1: Empty-sky aperture LC (full sector + +/- 90 min peak zoom)
	ax = axes[0, 0]
	ax.plot(t_d, lc_sky_d, 'o', color='royalblue', ms=1.2, mew=0, alpha=0.55, label=f"Default 2-stage (RMS {_rms_mad(lc_sky_d):.1f}, hi {_rms_mad(lc_sky_d, elev):.1f})")
	ax.plot(t_d, lc_sky_s, 'o', color='black', ms=1.2, mew=0, alpha=0.75, label=f"Spline+2c (RMS {_rms_mad(lc_sky_s):.1f}, hi {_rms_mad(lc_sky_s, elev):.1f})")
	ax.axhline(0.0, color='gray', lw=0.6, ls=':')
	_robust_ylim(ax, lc_sky_s, lc_sky_d)
	ax.set_title(f"{TITLES[lbl]} empty sky $(x={sx}, y={sy})$ — Full sector ($T={T}$)", fontsize=8.8, pad=3.0)
	ax.set_ylabel(r'Aperture flux (e$^-$/s)', fontsize=9.0)
	ax.set_xlabel('Time from sector start (d)', fontsize=9.0)
	ax.legend(fontsize=6.6, frameon=True, loc='best')

	ax = axes[0, 1]
	ax.plot(dt_pk_m[zm], lc_sky_d[zm], 'o-', color='royalblue', ms=1.8, lw=0.6, alpha=0.8, label=f"Default (RMS {_rms_mad(lc_sky_d, zm):.1f})")
	ax.plot(dt_pk_m[zm], lc_sky_s[zm], 'o', color='black', ms=2.0, mew=0, label=f"Spline+2c (RMS {_rms_mad(lc_sky_s, zm):.1f})")
	ax.axhline(0.0, color='gray', lw=0.6, ls=':')
	_robust_ylim(ax, lc_sky_s[zm], lc_sky_d[zm])
	ax.set_title(f"Peak Earthshine zoom ($t={pk_t}$, sky={sky_1d[pk_t]:.0f}\\,e$^-$\\!/s)", fontsize=8.8, pad=3.0)
	ax.set_xlabel('Time from peak sky (min)', fontsize=9.0)
	ax.legend(fontsize=6.6, frameon=True, loc='best')

	# Row 2: Real isolated Gaia star diff LC (full sector + peak zoom)
	ax = axes[1, 0]
	if star is not None:
		ax.plot(t_d, lc_st_d, 'o', color='royalblue', ms=1.2, mew=0, alpha=0.55, label=f"Default (RMS {_rms_mad(lc_st_d):.1f}, hi {_rms_mad(lc_st_d, elev):.1f})")
		ax.plot(t_d, lc_st_s, 'o', color='black', ms=1.2, mew=0, alpha=0.75, label=f"Spline+2c (RMS {_rms_mad(lc_st_s):.1f}, hi {_rms_mad(lc_st_s, elev):.1f})")
		ax.axhline(0.0, color='gray', lw=0.6, ls=':')
		_robust_ylim(ax, lc_st_s, lc_st_d)
		ax.set_title(f"{TITLES[lbl]} real Gaia star ($G={smag:.1f}$, $x={ssx}, y={ssy}$)", fontsize=8.8, pad=3.0)
		ax.set_ylabel(r'Diff. flux (e$^-$/s)', fontsize=9.0)
		ax.set_xlabel('Time from sector start (d)', fontsize=9.0)
		ax.legend(fontsize=6.6, frameon=True, loc='best')
		ax = axes[1, 1]
		ax.plot(dt_pk_m[zm], lc_st_d[zm], 'o-', color='royalblue', ms=1.8, lw=0.6, alpha=0.8, label=f"Default (RMS {_rms_mad(lc_st_d, zm):.1f})")
		ax.plot(dt_pk_m[zm], lc_st_s[zm], 'o', color='black', ms=2.0, mew=0, label=f"Spline+2c (RMS {_rms_mad(lc_st_s, zm):.1f})")
		ax.axhline(0.0, color='gray', lw=0.6, ls=':')
		_robust_ylim(ax, lc_st_s[zm], lc_st_d[zm])
		ax.set_title(f"Real Gaia star — peak Earthshine zoom", fontsize=8.8, pad=3.0)
		ax.set_xlabel('Time from peak sky (min)', fontsize=9.0)
		ax.legend(fontsize=6.6, frameon=True, loc='best')
	else:
		axes[1, 0].set_title('No isolated Gaia star found')
		axes[1, 1].set_title('No isolated Gaia star found')

	# Row 3 Left: Spatial sky residual MAD vs time (plus sky level curve on twin axis)
	ax = axes[2, 0]
	ax.plot(t_d, rms_t_d, '-', color='royalblue', lw=0.7, alpha=0.85, label=f"Default MAD (p99={summary['spatial_mad']['p99_def']:.1f})")
	ax.plot(t_d, rms_t_s, '-', color='black', lw=0.7, label=f"Spline+2c MAD (p99={summary['spatial_mad']['p99_spl']:.1f})")
	ax.set_ylabel(r'Sky spatial MAD (e$^-$/s)', fontsize=9.0)
	ax.set_xlabel('Time from sector start (d)', fontsize=9.0)
	ax.set_title(f"Full-sector sky residual MAD vs time ($N_{{\\rm hi}}={s2d.get('n_hi_frames', 0)}$)", fontsize=8.8, pad=3.0)
	ax2 = ax.twinx()
	ax2.plot(t_d, sky_1d / 1e3, '-', color='crimson', lw=0.5, alpha=0.45, label=r'Sky ($10^3$\,e$^-$/s)')
	ax2.set_ylabel(r'Sky ($10^3$\,e$^-$/s)', fontsize=8.5, color='crimson')
	ax2.tick_params(axis='y', colors='crimson', labelsize=7.5)
	h1, l1 = ax.get_legend_handles_labels()
	h2, l2 = ax2.get_legend_handles_labels()
	ax.legend(h1 + h2, l1 + l2, fontsize=6.2, frameon=True, loc='upper right')

	# Row 3 Right: Peak residual 2D image (Spline+2c in sigma)
	ax = axes[2, 1]
	texp = float(diag.get('t_exp_eff_seconds', 200.0))
	sigq = float(diag.get('sigma_quiet_counts', 1.0))
	sig_pk = np.sqrt(np.maximum(B_spl[pk_t] / max(texp, 1.0) + sigq ** 2, 0.25))
	im = ax.imshow(np.where(on_ccd, R_spl[pk_t] / sig_pk, np.nan), origin='lower', cmap='cividis', vmin=-4.0, vmax=4.0, interpolation='nearest')
	ax.set_title(f"Peak sky residual map ($t={pk_t}$, Spline+2c)", fontsize=8.8, pad=3.0)
	ax.set_xlabel('Pixel X (px)', fontsize=9.0)
	ax.set_ylabel('Pixel Y (px)', fontsize=9.0)
	div = make_axes_locatable(ax)
	cb = fig.colorbar(im, cax=div.append_axes('right', size='4.6%', pad=0.05))
	cb.set_label(r'Residual ($\sigma$)', fontsize=8.0)

	fig.suptitle(f"Full continuous sector: {TITLES[lbl]} ($T={T}$ frames, {summary['span_d']:.1f}\\,d, max gap {summary['max_gap_d']:.2f}\\,d)", y=0.96, fontsize=10.8)
	p_png = os.path.join(bench_out, f'fig_full_lc_{lbl}.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p_png, dpi=300, bbox_inches='tight')
	plt.close(fig)

	p_json = os.path.join(bench_out, f'full_sector_{lbl}.json')
	with open(p_json, 'w') as f:
		json.dump(summary, f, indent=2)
	print(f"DONE [{lbl}] elapsed={summary['elapsed_s']}s saved={p_json}\n  {p_png}", flush=True)


if __name__ == '__main__':
	main()

"""Generate 300-dpi light-curve figures comparing `default` 2-stage (offline),
production `2b16a01` (Radon + hollow-donut streamline), and Stage-2c `bc0d355`
(+ single-pass zero-meaned other-orbit rank-6 SVD) across real sky, ridges,
real Gaia stars, and raw-cube injected transients.

Figures written:
  1. fig_lc_empty_sky_4fields.png (4x2): S94 326, S94 331, S67 South, S43 Ecliptic
       - Left: full-sector empty-sky aperture LC (3 px ap, 5-9 px annulus)
       - Right: zoomed peak Earthshine episode (min from episode start)
  2. fig_lc_ridges_and_stars.png (3x2):
       - Row 1: S94 326 crossing ridge pixel (x=48, y=35) full + Ep2 zoom
       - Row 2: S94 331 Ep3 glitch notch pixel (x=78, y=39) full + Ep3 zoom
       - Row 3: Real isolated Gaia star difference-flux LCs (S94 326 & S67 South)
  3. fig_lc_transients_q5.png (3x2): raw-cube injected PRF-fitted LCs
       - Row 1: static_post_200 (>13 d SN plateau) on S94 326 & S94 331
       - Row 2: flare_3f_120 (3-frame flare, zoomed) on S94 326 & S94 331
       - Row 3: decay_sn_0p15 (0.15 mag/day decaying SN) on S94 326 & S94 331

Env vars: BENCH_IN, BENCH_OUT, N_JOBS, TMPDIR.
"""
from copy import deepcopy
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
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

import tessreduce as tr
from ozstar_orbit_template_suite import _ensure_bal
from ozstar_s94_arc_removal import _pick_spots
from ozstar_s94_bleed_and_radon_sweep import _inject_prf_raw
from ozstar_s94_motion_poly2_prnu import _eval_state, _load_npz_field
from ozstar_s94_orbit_and_veto_spline import _episode_sky_meta, _hi_elev_indices
from tessreduce.spline_background import fit_spline_strap_background, quiet_ref_indices

TWO_ORBIT = ('s94_326', 's94_331', 's67_south', 's43_ecl')
FIELD_TITLES = {
	's94_326': 'S94 326',
	's94_331': 'S94 331',
	's67_south': 'S67 South',
	's43_ecl': 'S43 Ecliptic',
}


def _run_prod(fd, use_orb=True, stage2=True, n_jobs=8):
	R, rc, B, d = fit_spline_strap_background(
		fd['flux_raw'], fd['eflux'], fd['shift'], fd['mjd'], fd['ref_rel'],
		fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
		enable_hunt=True, n_jobs=n_jobs, raw_nan_mask=fd['raw_nan_mask'],
		texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
		strap_jackknife=True, stage2_refine=bool(stage2),
		stage2_mode='radon' if stage2 else 'none',
		stage2_streamline=bool(stage2),
		stage2_orbit_template=bool(use_orb and stage2),
	)
	return np.asarray(R, dtype=np.float64), np.asarray(rc, dtype=np.float64), np.asarray(B, dtype=np.float64), d


def _run_default_2stage_npz(fd, work_dir, lbl, n_jobs=8):
	"""Run offline default 2-stage `tessreduce` directly from NPZ cube (returns None on error)."""
	gaia_csv = os.path.join(work_dir, f'gaia_{lbl}.csv')
	gdf = fd['gaia_df'].copy()
	if 'ra' not in gdf.columns:
		gdf['ra'] = 0.0
	if 'dec' not in gdf.columns:
		gdf['dec'] = 0.0
	if 'gmag' not in gdf.columns and 'mag' in gdf.columns:
		gdf['gmag'] = gdf['mag']
	if 'rpmag' not in gdf.columns and 'mag' in gdf.columns:
		gdf['rpmag'] = gdf['mag']
	if 'bpmag' not in gdf.columns and 'mag' in gdf.columns:
		gdf['bpmag'] = gdf['mag']
	gdf.to_csv(gaia_csv, index=False)
	T = fd['flux_raw'].shape[0]
	bad_f = np.nansum(fd['flux_raw'], axis=(1, 2)) == 0
	try:
		with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
			warnings.simplefilter('ignore')
			r = tr.tessreduce(
				tpf=None, catalogue_path=gaia_csv, calibrate=False,
				plot=False, verbose=0, kernel_match=False, corr_correction=False,
				reduce=False, parallel=True, num_cores=n_jobs, backend='threading',
				sourcehunt=True, bkg_gauss_sigma=4, ref_type='stack',
			)
			r.flux_raw = np.asarray(fd['flux_raw'], dtype=np.float64).copy()
			r.flux = r.flux_raw.copy()
			r.eflux = np.asarray(fd['eflux'], dtype=np.float64).copy() if fd['eflux'] is not None else None
			r.shift = np.asarray(fd['shift'], dtype=np.float64).copy()
			r.mjd = np.asarray(fd['mjd'], dtype=np.float64).copy()
			r.quality = np.zeros(T, dtype=int)
			r.ref_ind = int(fd['ref_rel'])
			r.wcs = fd['wcs']
			r.column = int(fd['column'])
			r.sector = 94 if 's94' in lbl else (67 if 's67' in lbl else 43)
			r.camera = 3
			r.ccd = 2
			r._vector_path = '__offline_disabled__'
			r.get_ref()
			r.make_mask(catalogue_path=gaia_csv, maglim=18, strapsize=7, scale=1)
			frac = np.nansum((r.mask == 0) * 1.0) / (r.mask.shape[0] * r.mask.shape[1])
			if frac < 0.05:
				r.make_mask(catalogue_path=gaia_csv, maglim=15, strapsize=7, scale=0.2)
			r.background(rerun_negative=True)
			r.flux -= r.bkg
			qe_safe = np.where(np.isfinite(r.qe) & (r.qe > 0), r.qe, 1.0)
			r.flux = r.flux_raw / qe_safe
			r.shift_images()
			r._flux_aligned = deepcopy(r.flux)
			r.flux[bad_f] = np.nan
			r._diff_reference()
			r.flux -= r.ref
			r.make_mask(catalogue_path=gaia_csv, maglim=13, strapsize=7, scale=0.5, useref=False)
			frac2 = np.nansum((r.mask == 0) * 1.0) / (r.mask.shape[0] * r.mask.shape[1])
			if frac2 < 0.05:
				r.make_mask(catalogue_path=gaia_csv, maglim=11, strapsize=7, scale=0.25, useref=False)
			r.background(
				calc_qe=False, strap_iso=False, source_hunt=bool(r._sourcehunt),
				gauss_smooth=r._bkg_gauss_sigma, interpolate=False,
				rerun_negative=False, rerun_diff=True, blend_dynamic=True,
			)
			r.flux -= r.bkg
			return np.asarray(r.flux, dtype=np.float64)
	except Exception as exc:
		print(f'  [WARN] default 2-stage failed on {lbl}: {type(exc).__name__}: {exc}', flush=True)
		return None


def _ap_lc(cube, sy, sx, r_ap=2.5, r_in=5.0, r_out=9.0):
	"""Simple local-annulus aperture LC at (sy, sx) in flux units (e-/s)."""
	T, ny, nx = cube.shape
	yy, xx = np.ogrid[:ny, :nx]
	rr2 = (yy - sy) ** 2 + (xx - sx) ** 2
	ap = rr2 <= r_ap * r_ap
	ann = (rr2 >= r_in * r_in) & (rr2 <= r_out * r_out)
	out = np.full(T, np.nan, dtype=np.float64)
	for t in range(T):
		av = cube[t][ap]
		av = av[np.isfinite(av)]
		if len(av) == 0:
			continue
		sv = cube[t][ann]
		sv = sv[np.isfinite(sv)]
		bg = float(np.median(sv)) if len(sv) >= 5 else 0.0
		out[t] = float(np.sum(av) - len(av) * bg)
	return out


def _prf_lc(cube, prf_2d, sy, sx):
	"""Local PRF + constant background fit LC at (sy, sx) in flux units (e-/s)."""
	T, ny, nx = cube.shape
	ph, pw = prf_2d.shape
	hy, hx = ph // 2, pw // 2
	y0, y1 = max(0, sy - hy), min(ny, sy - hy + ph)
	x0, x1 = max(0, sx - hx), min(nx, sx - hx + pw)
	sub_p = prf_2d[y0 - (sy - hy):y1 - (sy - hy), x0 - (sx - hx):x1 - (sx - hx)].ravel()
	ps = float(np.sum(sub_p))
	if ps > 0:
		sub_p = sub_p / ps
	out = np.full(T, np.nan, dtype=np.float64)
	for t in range(T):
		st = cube[t, y0:y1, x0:x1].ravel()
		m = np.isfinite(st)
		if int(np.sum(m)) < 9:
			continue
		A = np.column_stack([sub_p[m], np.ones(int(np.sum(m)), dtype=np.float64)])
		try:
			beta = np.linalg.lstsq(A, st[m], rcond=None)[0]
			out[t] = float(beta[0])
		except np.linalg.LinAlgError:
			pass
	return out


def _rms_mad(x, idx=None):
	v = np.asarray(x if idx is None else x[idx], dtype=np.float64)
	v = v[np.isfinite(v)]
	if len(v) < 3:
		return np.nan
	return float(1.4826 * np.median(np.abs(v - np.median(v))))


def _pick_isolated_gaia_star(gaia_df, on_ccd, ref_clean):
	"""Pick a bright, unsaturated, well-contained Gaia star near the middle of the cutout."""
	ny, nx = on_ccd.shape
	cands = []
	for _, row in gaia_df.iterrows():
		x = float(row.get('x', -99))
		y = float(row.get('y', -99))
		mag = float(row.get('mag', row.get('rpmag', 99)))
		if not (8 <= x <= nx - 9 and 8 <= y <= ny - 9 and np.isfinite(mag)):
			continue
		if 11.5 <= mag <= 15.5:
			iy, ix = int(round(y)), int(round(x))
			if on_ccd[iy, ix] and np.isfinite(ref_clean[iy, ix]):
				cands.append((mag, iy, ix, float(ref_clean[iy, ix])))
	if not cands:
		return None
	# Prefer moderately bright non-saturated star (peak ~ 100-5000 e-/s)
	good = [c for c in cands if 80.0 <= c[3] <= 8000.0]
	chosen = sorted(good if good else cands, key=lambda c: c[0])[0]
	return chosen  # (mag, sy, sx, ref_peak)


def main():
	t0 = time.perf_counter()
	bench_in = os.environ.get('BENCH_IN', os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review')))
	bench_out = os.environ.get('BENCH_OUT', os.path.join(bench_in, 'ozstar_lightcurves'))
	work_dir = os.environ.get('TMPDIR', bench_out)
	n_jobs = int(os.environ.get('N_JOBS', '8'))
	cache_dir = os.path.join(bench_in, 'suite_cache_t1')
	os.makedirs(bench_out, exist_ok=True)
	summary = dict(empty_sky={}, ridges={}, stars={}, transients={})

	has_tex = shutil.which('latex') is not None
	plt.rcParams.update({
		'text.usetex': has_tex,
		'font.family': 'serif',
		'font.size': 8.5,
		'axes.labelsize': 9.5,
		'xtick.labelsize': 8.0,
		'ytick.labelsize': 8.0,
	})

	data = {}
	for lbl in TWO_ORBIT:
		print(f'=== Computing reductions for {lbl} ===', flush=True)
		fd = _load_npz_field(cache_dir, lbl)
		R_def = _run_default_2stage_npz(fd, work_dir, lbl, n_jobs=n_jobs)
		R_2b, rc, B, d_2b = _run_prod(fd, use_orb=False, stage2=True, n_jobs=n_jobs)
		R_2c, _, _, d_2c = _run_prod(fd, use_orb=True, stage2=True, n_jobs=n_jobs)
		st = _ensure_bal(_eval_state(fd, R_2c, B, rc, diag=d_2c), B, R_2c)
		elev = _hi_elev_indices(st['B_al'], st['on_ccd'], st['top'])
		_, ep_meta = _episode_sky_meta(st['B_al'], fd['mjd'], st['on_ccd'], elev)
		# Pick peak episode (highest max sky)
		pk_ep = max(ep_meta, key=lambda e: float(np.max(e['sky'])))
		data[lbl] = dict(fd=fd, R_def=R_def, R_2b=R_2b, R_2c=R_2c, rc=rc, st=st, elev=elev, pk_ep=pk_ep)
		print(f"  done {lbl} (def={'ok' if R_def is not None else 'none'}, n_elev={len(elev)}, pk_ep={pk_ep['ep_id']}:{len(pk_ep['frames'])}f)", flush=True)

	# ── FIG 1: Empty-sky light curves (4x2) ──────────────────────────────────
	fig, axes = plt.subplots(4, 2, figsize=(12.2, 10.2), gridspec_kw={'wspace': 0.22, 'hspace': 0.42, 'top': 0.92, 'bottom': 0.06, 'left': 0.07, 'right': 0.97})
	for ri, lbl in enumerate(TWO_ORBIT):
		di = data[lbl]
		fd, st, pk_ep = di['fd'], di['st'], di['pk_ep']
		t_d = fd['mjd'] - float(fd['mjd'][0])
		ef = pk_ep['frames']
		t_ep_m = (fd['mjd'][ef] - float(fd['mjd'][ef[0]])) * 1440.0
		spots = _pick_spots(st['sky_al'], n_spots=5, min_sep=12.0)
		# Pick spot with largest 2b16a01 RMS during peak episode to show worst-case sky clearly
		spot_rms = [(_rms_mad(_ap_lc(di['R_2b'], sy, sx), ef), sy, sx) for sy, sx in spots]
		_, sy, sx = max(spot_rms, key=lambda q: q[0])

		lc_2b = _ap_lc(di['R_2b'], sy, sx)
		lc_2c = _ap_lc(di['R_2c'], sy, sx)
		lc_df = _ap_lc(di['R_def'], sy, sx) if di['R_def'] is not None else None
		med_rms_2b = float(np.median([_rms_mad(_ap_lc(di['R_2b'], a, b), di['elev']) for a, b in spots]))
		med_rms_2c = float(np.median([_rms_mad(_ap_lc(di['R_2c'], a, b), di['elev']) for a, b in spots]))
		med_rms_df = float(np.median([_rms_mad(_ap_lc(di['R_def'], a, b), di['elev']) for a, b in spots])) if di['R_def'] is not None else np.nan
		summary['empty_sky'][lbl] = dict(
			spot=[int(sx), int(sy)],
			rms_elev_5spot_def=round(med_rms_df, 2) if np.isfinite(med_rms_df) else None,
			rms_elev_5spot_2b=round(med_rms_2b, 2),
			rms_elev_5spot_2c=round(med_rms_2c, 2),
			pk_ep_rms_2b=round(_rms_mad(lc_2b, ef), 2),
			pk_ep_rms_2c=round(_rms_mad(lc_2c, ef), 2),
		)

		for ci, (tx, sl, xl) in enumerate([
			(t_d, slice(None), 'Time from sector start (d)'),
			(t_ep_m, ef, 'Time from peak episode start (min)'),
		]):
			ax = axes[ri, ci]
			if lc_df is not None:
				r_df = _rms_mad(lc_df[sl])
				ax.plot(tx, lc_df[sl], 'o-', color='gray', ms=1.6, lw=0.6, alpha=0.75, label=f"Default 2-stage (RMS {r_df:.1f})")
			r_2b = _rms_mad(lc_2b[sl])
			r_2c = _rms_mad(lc_2c[sl])
			ax.plot(tx, lc_2b[sl], 'o-', color='royalblue', ms=1.7, lw=0.7, alpha=0.85, label=f"\\texttt{{2b16a01}} (RMS {r_2b:.1f})")
			ax.plot(tx, lc_2c[sl], 'o', color='black', ms=1.9, mew=0, label=f"Stage-2c \\texttt{{bc0d355}} (RMS {r_2c:.1f})")
			ax.axhline(0.0, color='gray', lw=0.6, ls=':')
			ttl = f"{FIELD_TITLES[lbl]} empty sky $(x={sx}, y={sy})$ — {'Full sector' if ci == 0 else 'Peak episode zoom'}"
			ax.set_title(ttl, fontsize=8.8, pad=3.0)
			if ci == 0:
				ax.set_ylabel(r'Aperture flux (e$^-$/s)', fontsize=9.0)
			if ri == 3:
				ax.set_xlabel(xl, fontsize=9.0)
			ax.legend(fontsize=6.8, frameon=True, loc='best')

	fig.suptitle(r'Empty-sky aperture light curves ($r_{\rm ap}=2.5$\,px, annulus $5$--$9$\,px): Default vs \texttt{2b16a01} vs Stage-2c \texttt{bc0d355}', y=0.965, fontsize=10.8)
	p1 = os.path.join(bench_out, 'fig_lc_empty_sky_4fields.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p1, dpi=300, bbox_inches='tight')
	plt.close(fig)

	# ── FIG 2: Ridge spots + real isolated Gaia stars (3x2) ──────────────────
	fig, axes = plt.subplots(3, 2, figsize=(12.2, 8.2), gridspec_kw={'wspace': 0.22, 'hspace': 0.44, 'top': 0.91, 'bottom': 0.07, 'left': 0.07, 'right': 0.97})
	for ri, (lbl, rx, ry, rname) in enumerate([
		('s94_326', 48, 35, r'S94 326 crossing ridge $(x=48, y=35)$'),
		('s94_331', 78, 39, r'S94 331 glitch notch $(x=78, y=39)$'),
	]):
		di = data[lbl]
		fd, pk_ep = di['fd'], di['pk_ep']
		t_d = fd['mjd'] - float(fd['mjd'][0])
		ef = pk_ep['frames']
		t_ep_m = (fd['mjd'][ef] - float(fd['mjd'][ef[0]])) * 1440.0
		# Single-pixel flux directly on the ridge/notch (matches earlier pixel waveform plots)
		lc_2b = di['R_2b'][:, ry, rx]
		lc_2c = di['R_2c'][:, ry, rx]
		lc_df = di['R_def'][:, ry, rx] if di['R_def'] is not None else None
		summary['ridges'][lbl] = dict(
			xy=[rx, ry],
			pk_rms_def=round(_rms_mad(lc_df, ef), 1) if lc_df is not None else None,
			pk_rms_2b=round(_rms_mad(lc_2b, ef), 1),
			pk_rms_2c=round(_rms_mad(lc_2c, ef), 1),
			pk_p2p_2b=round(float(np.nanmax(lc_2b[ef]) - np.nanmin(lc_2b[ef])), 1),
			pk_p2p_2c=round(float(np.nanmax(lc_2c[ef]) - np.nanmin(lc_2c[ef])), 1),
		)
		for ci, (tx, sl, xl) in enumerate([
			(t_d, slice(None), 'Time from sector start (d)'),
			(t_ep_m, ef, 'Time from peak episode start (min)'),
		]):
			ax = axes[ri, ci]
			if lc_df is not None:
				ax.plot(tx, lc_df[sl], 'o-', color='gray', ms=1.5, lw=0.6, alpha=0.7, label=f"Default (RMS {_rms_mad(lc_df[sl]):.1f})")
			ax.plot(tx, lc_2b[sl], 'o-', color='royalblue', ms=1.7, lw=0.7, alpha=0.85, label=f"\\texttt{{2b16a01}} (RMS {_rms_mad(lc_2b[sl]):.1f})")
			ax.plot(tx, lc_2c[sl], 'o-', color='black', ms=1.9, mew=0, lw=0.7, label=f"Stage-2c (RMS {_rms_mad(lc_2c[sl]):.1f})")
			ax.axhline(0.0, color='gray', lw=0.6, ls=':')
			ax.set_title(f"{rname} — {'Full sector' if ci == 0 else 'Peak episode zoom'}", fontsize=8.8, pad=3.0)
			if ci == 0:
				ax.set_ylabel(r'Pixel flux (e$^-$/s)', fontsize=9.0)
			if ri == 1:
				ax.set_xlabel(xl, fontsize=9.0)
			ax.legend(fontsize=6.8, frameon=True, loc='best')

	# Row 3: real isolated Gaia stars
	for ci, lbl in enumerate(('s94_326', 's67_south')):
		di = data[lbl]
		fd, st = di['fd'], di['st']
		star = _pick_isolated_gaia_star(fd['gaia_df'], st['on_ccd'], di['rc'])
		ax = axes[2, ci]
		if star is not None:
			mag, sy, sx, rpk = star
			t_d = fd['mjd'] - float(fd['mjd'][0])
			lc_2b = _ap_lc(di['R_2b'], sy, sx)
			lc_2c = _ap_lc(di['R_2c'], sy, sx)
			lc_df = _ap_lc(di['R_def'], sy, sx) if di['R_def'] is not None else None
			summary['stars'][lbl] = dict(
				mag=round(mag, 2), xy=[sx, sy], ref_peak=round(rpk, 1),
				rms_elev_def=round(_rms_mad(lc_df, di['elev']), 1) if lc_df is not None else None,
				rms_elev_2b=round(_rms_mad(lc_2b, di['elev']), 1),
				rms_elev_2c=round(_rms_mad(lc_2c, di['elev']), 1),
			)
			if lc_df is not None:
				ax.plot(t_d, lc_df, 'o-', color='gray', ms=1.5, lw=0.5, alpha=0.7, label=f"Default (hi RMS {_rms_mad(lc_df, di['elev']):.1f})")
			ax.plot(t_d, lc_2b, 'o-', color='royalblue', ms=1.6, lw=0.6, alpha=0.85, label=f"\\texttt{{2b16a01}} (hi RMS {_rms_mad(lc_2b, di['elev']):.1f})")
			ax.plot(t_d, lc_2c, 'o', color='black', ms=1.8, mew=0, label=f"Stage-2c (hi RMS {_rms_mad(lc_2c, di['elev']):.1f})")
			ax.axhline(0.0, color='gray', lw=0.6, ls=':')
			ax.set_title(f"{FIELD_TITLES[lbl]} real Gaia star ($G={mag:.1f}$, $x={sx}, y={sy}$)", fontsize=8.8, pad=3.0)
		else:
			ax.set_title(f"{FIELD_TITLES[lbl]} real star (none selected)", fontsize=8.8)
		ax.set_xlabel('Time from sector start (d)', fontsize=9.0)
		if ci == 0:
			ax.set_ylabel(r'Diff. flux (e$^-$/s)', fontsize=9.0)
		ax.legend(fontsize=6.8, frameon=True, loc='best')

	fig.suptitle(r'Single-pixel ridge/notch light curves and real Gaia star difference light curves', y=0.965, fontsize=10.8)
	p2 = os.path.join(bench_out, 'fig_lc_ridges_and_stars.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p2, dpi=300, bbox_inches='tight')
	plt.close(fig)

	# ── FIG 3: Raw-cube injected transient PRF light curves (3x2) ────────────
	fig, axes = plt.subplots(3, 2, figsize=(12.2, 8.2), gridspec_kw={'wspace': 0.22, 'hspace': 0.44, 'top': 0.91, 'bottom': 0.07, 'left': 0.07, 'right': 0.97})
	for ci, lbl in enumerate(('s94_326', 's94_331')):
		di = data[lbl]
		fd, st, pk_ep = di['fd'], di['st'], di['pk_ep']
		T = fd['flux_raw'].shape[0]
		t_d = fd['mjd'] - float(fd['mjd'][0])
		spots = _pick_spots(st['sky_al'], n_spots=1, min_sep=14.0)
		sy, sx = spots[0]
		q_idx = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=2.0, max_frames=min(60, T), use_gpu=False)
		q_int = quiet_ref_indices(fd['flux_raw'], fd['mjd'], fd['ref_rel'], time_window=0.85, max_frames=300, use_gpu=False)
		q_union = np.sort(np.unique(np.r_[q_idx, q_int, int(fd['ref_rel'])]))
		post_m = ~np.isin(np.arange(T), q_union)
		t0_sn = float(fd['mjd'][int(np.flatnonzero(post_m)[0])]) if np.any(post_m) else float(fd['mjd'][0])
		dt_sn = np.maximum(fd['mjd'] - t0_sn, 0.0)
		ef = pk_ep['frames']
		pk = int(ef[len(ef) // 2])
		fl_ef = np.array([i for i in (pk - 1, pk, pk + 1) if 0 <= i < T and i not in q_union], dtype=np.int64)
		z_lo, z_hi = max(0, pk - 14), min(T, pk + 15)
		z_sl = slice(z_lo, z_hi)

		scens = [
			(0, 'static_post_200', np.where(post_m, 200.0, 0.0), slice(None), t_d, 'Time from sector start (d)', f'{FIELD_TITLES[lbl]}: Static plateau (200 e$^-$/s)'),
			(1, 'flare_3f_120', np.where(np.isin(np.arange(T), fl_ef), 120.0, 0.0), z_sl, (fd['mjd'][z_sl] - float(fd['mjd'][pk])) * 1440.0, 'Time from flare peak (min)', f'{FIELD_TITLES[lbl]}: 3-frame flare (120 e$^-$/s)'),
			(2, 'decay_sn_0p15', np.where(post_m, 200.0 * (10.0 ** (-0.4 * 0.15 * dt_sn)), 0.0), slice(None), t_d, 'Time from sector start (d)', f'{FIELD_TITLES[lbl]}: Decaying SN (0.15 mag/d)'),
		]
		summary['transients'][lbl] = {}
		for ri, sname, amp_t, sl, tx, xl, ttl in scens:
			f_inj = _inject_prf_raw(fd['flux_raw'], fd['prf_2d'], sy, sx, fd['shift'], amp_t, vel_yx=(0.0, 0.0), t0=int(fl_ef[0]))
			fd_i = dict(fd, flux_raw=f_inj)
			Ri_2b, _, _, _ = _run_prod(fd_i, use_orb=False, stage2=True, n_jobs=n_jobs)
			Ri_2c, _, _, _ = _run_prod(fd_i, use_orb=True, stage2=True, n_jobs=n_jobs)
			# Subtract clean baseline at the same spot to measure pure transient recovery + noise
			lc_2b = _prf_lc(Ri_2b, fd['prf_2d'], sy, sx)
			lc_2c = _prf_lc(Ri_2c, fd['prf_2d'], sy, sx)
			ax = axes[ri, ci]
			ax.plot(tx, amp_t[sl], '--', color='crimson', lw=1.0, label='Injected truth')
			ax.plot(tx, lc_2b[sl], 'o', color='royalblue', ms=1.8, mew=0, alpha=0.75, label=f"\\texttt{{2b16a01}} (err RMS {_rms_mad(lc_2b - amp_t, di['elev']):.1f})")
			ax.plot(tx, lc_2c[sl], 'o', color='black', ms=1.9, mew=0, label=f"Stage-2c (err RMS {_rms_mad(lc_2c - amp_t, di['elev']):.1f})")
			summary['transients'][lbl][sname] = dict(
				spot=[int(sx), int(sy)],
				err_rms_elev_2b=round(_rms_mad(lc_2b - amp_t, di['elev']), 2),
				err_rms_elev_2c=round(_rms_mad(lc_2c - amp_t, di['elev']), 2),
			)
			ax.set_title(ttl, fontsize=8.8, pad=3.0)
			if ci == 0:
				ax.set_ylabel(r'PRF flux (e$^-$/s)', fontsize=9.0)
			if ri == 2:
				ax.set_xlabel(xl, fontsize=9.0)
			ax.legend(fontsize=6.6, frameon=True, loc='best')

	fig.suptitle(r'Raw-cube injected transient PRF light curves: \texttt{2b16a01} vs Stage-2c \texttt{bc0d355}', y=0.965, fontsize=10.8)
	p3 = os.path.join(bench_out, 'fig_lc_transients_q5.png')
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		fig.savefig(p3, dpi=300, bbox_inches='tight')
	plt.close(fig)

	pj = os.path.join(bench_out, 'ozstar_lightcurves_summary.json')
	summary['elapsed_s'] = round(time.perf_counter() - t0, 2)
	with open(pj, 'w') as f:
		json.dump(summary, f, indent=2)
	print(f"DONE elapsed={summary['elapsed_s']}s saved={pj}\n  {p1}\n  {p2}\n  {p3}", flush=True)


if __name__ == '__main__':
	main()

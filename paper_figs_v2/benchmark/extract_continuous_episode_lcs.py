"""Extract two continuous native-cadence Earthshine episodes per field and run
Default 2-stage vs Spline+2c, saving compact NPZ products for clear light-curve plots.

Each window keeps every single frame (zero subsampling inside the plotted episode),
including both the steep Earthshine peak, full decay, and quiet baseline tail, with
both Orbit-1 and Orbit-2 episodes so Stage-2c orbit SVD is active.
"""
import contextlib
import gc
import io
import os
import sys
import time
import warnings

import lightkurve as lk
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

import tessreduce as tr
from ozstar_make_lightcurves import _ap_lc
from ozstar_s94_arc_removal import _pick_spots

TESSCUT_DIR = os.path.expanduser('~/.lightkurve/cache/tesscut')
CACHE_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review', 'suite_cache_t1'))
OUT_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review', 'continuous_ep_lcs'))

FIELDS = {
	's94_331': ('tess-s0094-3-2_331.873750_-80.109583_90x90_astrocut.fits', 'S94 331 (200 s)', 220, 12.0),
	's94_326': ('tess-s0094-3-2_326.659583_-81.077222_90x90_astrocut.fits', 'S94 326 (200 s)', 220, 12.0),
	's67_south': ('tess-s0067-2-4_303.115500_-55.356300_90x90_astrocut.fits', 'S67 South (200 s)', 340, 12.0),
	's43_ecl': ('tess-s0043-1-3_7.287433_4.721151_90x90_astrocut.fits', 'S43 Ecliptic (600 s)', 180, 10.0),
}


def _write_gaia_csv(lbl):
	p = os.path.join(CACHE_DIR, f'{lbl}.npz')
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
	out_csv = os.path.join(OUT_DIR, f'gaia_{lbl}.csv')
	df.to_csv(out_csv, index=False)
	return out_csv


def _pick_two_continuous_peaks(tpf, win_len, min_sep_d):
	flux = np.asarray(tpf.flux.value)
	mjd = np.asarray(tpf.time.mjd, dtype=np.float64)
	sky = np.nanmedian(flux, axis=(1, 2)).astype(np.float64)
	# Pick brightest frame in the entire file, then brightest frame >= min_sep_d away
	order = np.argsort(np.where(np.isfinite(sky) & (sky > 100.0), sky, -1e18))[::-1]
	p1 = int(order[0])
	p2 = None
	for i in order[1:]:
		if np.isfinite(mjd[i]) and np.isfinite(mjd[p1]) and abs(float(mjd[i] - mjd[p1])) >= min_sep_d:
			p2 = int(i)
			break
	if p2 is None:
		raise RuntimeError('Could not find two orbit-separated Earthshine peaks')
	peaks = sorted([p1, p2])
	T = len(mjd)
	idx_list = []
	for pk in peaks:
		# Center wide window around each peak (capture quiet approach, steep peak, decay, and quiet tail)
		s0 = max(0, pk - win_len // 2)
		s1 = min(T, s0 + win_len)
		idx_list.extend(range(s0, s1))
	idx = np.asarray(sorted(set(idx_list)), dtype=np.int64)
	return idx, peaks


def _pick_star_near_middle(gdf, on_ccd, rc, mag_lo=10.8, mag_hi=13.2):
	ny, nx = rc.shape
	ok = gdf[np.isfinite(gdf['x']) & np.isfinite(gdf['y']) & np.isfinite(gdf['gmag'])]
	ok = ok[(ok['gmag'] >= mag_lo) & (ok['gmag'] <= mag_hi)]
	ok = ok[(ok['x'] >= 8) & (ok['x'] <= nx - 9) & (ok['y'] >= 8) & (ok['y'] <= ny - 9)]
	best = None
	for _, row in ok.iterrows():
		sx, sy = int(round(float(row['x']))), int(round(float(row['y'])))
		if not np.all(on_ccd[sy - 3:sy + 4, sx - 3:sx + 4]):
			continue
		rpk = float(np.nanmax(rc[sy - 2:sy + 3, sx - 2:sx + 3]))
		if not np.isfinite(rpk) or rpk < 250.0:
			continue
		# Prefer well-centered bright stars
		score = float(row['gmag']) + 0.02 * float(np.hypot(sx - nx / 2.0, sy - ny / 2.0))
		if best is None or score < best[0]:
			best = (score, float(row['gmag']), sy, sx, rpk)
	return None if best is None else best[1:]


def _run_one(tpf_sub, gaia_csv, bkg_method, ref_ind=None, n_jobs=4):
	t0 = time.perf_counter()
	with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
		warnings.simplefilter('ignore')
		r = tr.tessreduce(
			tpf=tpf_sub,
			catalogue_path=gaia_csv,
			ref_ind=ref_ind,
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
			gpu=False,
			vector_path='__offline_disabled__',
		)
	return r, time.perf_counter() - t0


def process_field(lbl, fname, title, win_len, min_sep_d, n_jobs=4):
	t0 = time.perf_counter()
	os.makedirs(OUT_DIR, exist_ok=True)
	gaia_csv = _write_gaia_csv(lbl)
	tpf_path = os.path.join(TESSCUT_DIR, fname)
	tpf_full = lk.TessTargetPixelFile(tpf_path, quality_bitmask='default')
	idx, peaks_full = _pick_two_continuous_peaks(tpf_full, win_len=win_len, min_sep_d=min_sep_d)
	tpf_sub_spl = tpf_full[idx]
	tpf_sub_def = tpf_full[idx]
	sky_sub = np.nanmedian(np.asarray(tpf_sub_spl.flux.value), axis=(1, 2))
	q_ref = int(np.argmin(np.where(np.isfinite(sky_sub) & (sky_sub > 20.0), sky_sub, 1e18)))
	print(f'[{lbl}] T_sub={len(idx)} peaks_full={peaks_full} ref_ind={q_ref} ref_sky={sky_sub[q_ref]:.1f}', flush=True)

	r_spl, dt_spl = _run_one(tpf_sub_spl, gaia_csv, 'spline', ref_ind=q_ref, n_jobs=n_jobs)
	diag = dict(getattr(r_spl, '_spline_bkg_diagnostics', {}))
	s2d = dict(diag.get('stage2_diag', {}))
	mjd = np.asarray(r_spl.mjd, dtype=np.float64)
	R_spl = np.asarray(r_spl.flux, dtype=np.float32)
	B_spl = np.asarray(r_spl.bkg, dtype=np.float32)
	rc = np.asarray(r_spl.ref, dtype=np.float32)
	wcs_spl = r_spl.wcs
	del r_spl
	gc.collect()

	r_def, dt_def = _run_one(tpf_sub_def, gaia_csv, 'default', ref_ind=q_ref, n_jobs=n_jobs)
	R_def = np.asarray(r_def.flux, dtype=np.float32)
	del r_def
	gc.collect()

	ny, nx = rc.shape
	sky_1d = np.nanmedian(B_spl, axis=(1, 2)).astype(np.float64)
	texp = float(diag.get('t_exp_eff_seconds', 200.0))
	sigq = float(diag.get('sigma_quiet_counts', 1.0))
	on_ccd = np.isfinite(rc) & np.asarray(diag.get('imaging_mask_2d', np.ones((ny, nx), dtype=bool)), dtype=bool)
	sat = np.asarray(diag.get('sat_mask', np.zeros((ny, nx), dtype=bool)), dtype=bool)
	border = np.zeros((ny, nx), dtype=bool)
	border[:3, :] = True
	border[-3:, :] = True
	border[:, :3] = True
	border[:, -3:] = True
	sky_mask = on_ccd & (~sat) & (~border) & (np.abs(rc) < max(50.0, 3.0 * sigq))
	if int(np.sum(sky_mask)) < 200:
		sky_mask = on_ccd & (~sat) & (~border)

	# Pick 5 empty-sky spots and choose the one with the strongest Earthshine residual in Default
	spots = _pick_spots(sky_mask, n_spots=5, min_sep=12.0)
	lc_spots_def = np.array([_ap_lc(R_def, a, b) for a, b in spots], dtype=np.float32)
	lc_spots_spl = np.array([_ap_lc(R_spl, a, b) for a, b in spots], dtype=np.float32)
	# Also pick the single worst pixel row/col in Default on the brightest frame
	# Find the orbit-2 peak index (second half of window)
	mid_gap = int(np.argmax(np.diff(mjd))) + 1
	pk2 = mid_gap + int(np.nanargmax(np.where(np.isfinite(sky_1d[mid_gap:]), sky_1d[mid_gap:], -1e18)))
	pk1 = int(np.nanargmax(np.where(np.isfinite(sky_1d[:mid_gap]), sky_1d[:mid_gap], -1e18)))

	gdf = pd.read_csv(gaia_csv)
	gx, gy = wcs_spl.all_world2pix(gdf['ra'], gdf['dec'], 0)
	gdf['x'], gdf['y'] = gx, gy
	star = _pick_star_near_middle(gdf, on_ccd, rc)
	if star is not None:
		smag, sy, sx, srpk = star
		lc_star_def = _ap_lc(R_def, sy, sx).astype(np.float32)
		lc_star_spl = _ap_lc(R_spl, sy, sx).astype(np.float32)
	else:
		smag, sy, sx, srpk = np.nan, -1, -1, np.nan
		lc_star_def = np.full(len(mjd), np.nan, dtype=np.float32)
		lc_star_spl = np.full(len(mjd), np.nan, dtype=np.float32)

	# Also pick a pixel directly on a physical ridge / worst Default sky residual at pk2
	sm_pk = sky_mask & np.isfinite(R_def[pk2]) & np.isfinite(R_spl[pk2])
	rms_t_def = (np.nanmedian(np.abs(np.where(sky_mask[None, :, :], R_def, np.nan)), axis=(1, 2)) * 1.4826).astype(np.float32)
	rms_t_spl = (np.nanmedian(np.abs(np.where(sky_mask[None, :, :], R_spl, np.nan)), axis=(1, 2)) * 1.4826).astype(np.float32)
	# Worst spot on elevated frames (robust to 3 cliff frames using p90)
	hi_m = np.isfinite(sky_1d) & (sky_1d > max(float(np.nanmedian(sky_1d)) * 2.0, 500.0))
	def _p90_abs(a):
		v = np.abs(a[hi_m & np.isfinite(a)])
		return float(np.percentile(v, 90)) if len(v) else 0.0
	spot_i = int(np.argmax([_p90_abs(lc_spots_def[k]) for k in range(len(spots))]))

	sig_pk2 = np.sqrt(np.maximum(B_spl[pk2] / max(texp, 1.0) + sigq ** 2, 0.25)).astype(np.float32)

	out_npz = os.path.join(OUT_DIR, f'ep_{lbl}.npz')
	np.savez_compressed(
		out_npz,
		title=np.array(title),
		mjd=mjd,
		mid_gap=np.int32(mid_gap),
		pk1=np.int32(pk1),
		pk2=np.int32(pk2),
		sky_1d=sky_1d.astype(np.float32),
		spots_yx=np.asarray(spots, dtype=np.int32),
		spot_i=np.int32(spot_i),
		lc_spots_def=lc_spots_def,
		lc_spots_spl=lc_spots_spl,
		star_mag=np.float32(smag),
		star_yx=np.asarray([sy, sx], dtype=np.int32),
		lc_star_def=lc_star_def,
		lc_star_spl=lc_star_spl,
		rms_t_def=rms_t_def,
		rms_t_spl=rms_t_spl,
		map_def_pk2=R_def[pk2].astype(np.float32),
		map_spl_pk2=R_spl[pk2].astype(np.float32),
		sig_pk2=sig_pk2,
		on_ccd=on_ccd,
		sky_mask=sky_mask,
		n_hi_frames=np.int32(s2d.get('n_hi_frames', 0)),
		part_z=np.int32(diag.get('partial_zero_frames', 0)),
		sh_fix=np.int32(diag.get('shift_outliers_fixed', 0)),
		dt_spl_s=np.float32(dt_spl),
		dt_def_s=np.float32(dt_def),
	)
	print(
		f"  DONE [{lbl}] spl={dt_spl:.1f}s def={dt_def:.1f}s "
		f"part_z={diag.get('partial_zero_frames', 0)} sh_fix={diag.get('shift_outliers_fixed', 0)} "
		f"pk2={pk2} sky_pk2={sky_1d[pk2]:.0f} star=({sx},{sy},G={smag:.2f}) "
		f"spot=({spots[spot_i][1]},{spots[spot_i][0]}) tot={time.perf_counter()-t0:.1f}s -> {out_npz}",
		flush=True,
	)


def main():
	targets = sys.argv[1:] if len(sys.argv) > 1 else list(FIELDS.keys())
	for lbl in targets:
		fn, title, wl, ms = FIELDS[lbl]
		process_field(lbl, fn, title, wl, ms, n_jobs=4)


if __name__ == '__main__':
	main()

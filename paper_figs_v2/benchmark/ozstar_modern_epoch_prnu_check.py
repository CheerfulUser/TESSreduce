"""Direct same-chip, same-pixel modern-epoch (`2023–2026`, `S66, S92, S93, S104`) PRNU
verification on OzSTAR raw calibrated flight FFIs (`image_files/*-ffic.fits`), testing
whether the `1.18 (S20/S31) -> 0.96 (S43) -> 0.75 (S67) -> 0.53 (S94)` PRNU regression
slope progression is genuine mission-epoch evolution on the exact same physical CCD pixels
or a `Cam3-CCD2` chip effect.

Tested same-chip, same-pixel footprints:
  1) `Cam1-CCD2` (`s20_c12` bbox `col0=951, row0=1338, 90x90`):
     - `S66` (`2023`, `12,154` raw FFIs) vs `s20_c12_eb_lt4` (`S22..S54` donors)
     - `S93` (`2025`, `11,045` raw FFIs, 1 sector from `S94`!) vs `s20_c12_eb_lt4`
  2) `Cam4-CCD3` (`sn2020yzo` bbox `col0=1680, row0=927, 90x90`):
     - `S92` (`2025`, `11,253` raw FFIs, 2 sectors from `S94`!) vs `sn2020yzo_eb_lt4` (`S3..S50` donors)
  3) `Cam1-CCD3` (`s43_ecl` `col0=1935, row0=760`, `sn2020fqv` `col0=677, row0=1386`, `ftl` `col0=349, row0=132`):
     - `S104` (`2026`, `11,227` raw FFIs) vs `e_eb_lt4` (`S22..S55` donors)

Writes `/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_pilot/modern_epoch_samechip_prnu_check.json`.
"""
from concurrent.futures import ThreadPoolExecutor
import gc
import glob
import json
import os
import sys
import time
import warnings

from astropy.io import fits
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

from multisector_prnu_fixtures import TARGET_FIELDS
from ozstar_multisector_prnu_pilot import (
	_load_donor_gaia_and_wcs,
	extract_single_donor_prnu,
	project_out_stage1_spline_2d,
	split_lt4_and_ge4,
	zero_strap5_column_medians,
)
from tessreduce.spline_background import cpu_refine_shifts_streaming


def _probe_single_ffi(args):
	fp, r0_0, r1_0, c0_0, c1_0 = args
	try:
		with fits.open(fp, mode='denywrite', memmap=True, lazy_load_hdus=True) as hdul:
			h1 = hdul[1].header
			dq = int(h1.get('DQUALITY', h1.get('QUALITY', 0)) or 0)
			if (dq & 0b001011011111) != 0:
				return None
			t0 = float(h1.get('TSTART', hdul[0].header.get('TSTART', np.nan)))
			t1 = float(h1.get('TSTOP', hdul[0].header.get('TSTOP', np.nan)))
			exp_d = float(h1.get('EXPOSURE', h1.get('LIVETIME', 0.00183333)))
			patch = np.asarray(hdul[1].section[r0_0:r1_0, c0_0:c1_0], dtype=np.float32)
		fin = patch[np.isfinite(patch) & (patch > 0.0)]
		if fin.size < 16:
			return None
		med = float(np.median(fin))
		if not (20.0 < med < 7.2e4):
			return None
		return (fp, 0.5 * (t0 + t1), exp_d * 86400.0, dq, med)
	except Exception:
		return None


def load_modern_ffi_subcube(sec_dir, col0_1based, row0_1based, ny, nx, pad=4, stride=12, n_q=60, max_hi=220, io_threads=12):
	"""Coarse-to-fine scan of `image_files/*-ffic.fits`, slicing only `n_q + max_hi` frames."""
	ffi_files = sorted(glob.glob(os.path.join(sec_dir, 'image_files', '*ffic.fits')))
	if len(ffi_files) < 80:
		return None, dict(status='no_ffi_files', n_total=len(ffi_files))

	# 1. Coarse `8 x 8` center sky probe across every `stride`-th FFI (`~900` FFIs -> ~2-3 s)
	cp0 = int(col0_1based) + nx // 2 - 4 - 1
	rp0 = int(row0_1based) + ny // 2 - 4 - 1
	coarse_files = ffi_files[::max(1, int(stride))]
	with ThreadPoolExecutor(max_workers=io_threads) as ex:
		coarse_res = [r for r in ex.map(_probe_single_ffi, [(f, rp0, rp0 + 8, cp0, cp0 + 8) for f in coarse_files]) if r is not None]

	if len(coarse_res) < 40:
		return None, dict(status='too_few_valid_coarse_ffis', n_valid=len(coarse_res))

	skies_c = np.array([r[4] for r in coarse_res], dtype=np.float64)
	p20_c = float(np.percentile(skies_c, 20.0))
	p98_c = float(np.percentile(skies_c, 98.0))
	pmax_c = float(np.max(skies_c))
	swing_c = p98_c - p20_c
	n_elev_c = int(np.sum((skies_c - p20_c) > 180.0))
	if swing_c < 120.0 or n_elev_c < 4:
		return None, dict(
			status='low_earthshine_swing',
			n_ffis=len(ffi_files),
			sky_p20=round(p20_c, 1),
			sky_p98=round(p98_c, 1),
			sky_max=round(pmax_c, 1),
			sky_swing=round(swing_c, 1),
			n_coarse_elev=n_elev_c,
		)

	# 2. Fine probe around all coarse elevated windows (`skies_c - p20_c > 140`) + quiet sample
	coarse_idx_map = {f: idx for idx, f in enumerate(ffi_files)}
	fine_set = set()
	for r in coarse_res:
		idx0 = coarse_idx_map[r[0]]
		if (r[4] - p20_c) > 140.0:
			for k in range(max(0, idx0 - stride), min(len(ffi_files), idx0 + stride + 1), 2):
				fine_set.add(ffi_files[k])
	# Add 90 quiet frames near p20
	q_sorted_c = sorted(coarse_res, key=lambda r: abs(r[4] - p20_c))[:90]
	for r in q_sorted_c:
		fine_set.add(r[0])

	fine_list = sorted(fine_set)
	with ThreadPoolExecutor(max_workers=io_threads) as ex:
		fine_res = [r for r in ex.map(_probe_single_ffi, [(f, rp0, rp0 + 8, cp0, cp0 + 8) for f in fine_list]) if r is not None]

	fine_res.sort(key=lambda r: r[4])
	nq_use = min(n_q, max(20, len(fine_res) // 4))
	nh_use = min(max_hi, len(fine_res) - nq_use)
	chosen = sorted(fine_res[:nq_use] + fine_res[-nh_use:], key=lambda r: r[1])

	# 3. Slice exact padded `[r0_0:r1_0, c0_0:c1_0]` from the chosen FFIs
	req_c0 = max(1, int(col0_1based) - int(pad))
	req_r0 = max(1, int(row0_1based) - int(pad))
	req_c1 = min(2136, int(col0_1based) + int(nx) + int(pad) - 1)
	req_r1 = min(2078, int(row0_1based) + int(ny) + int(pad) - 1)
	r0_0, r1_0 = req_r0 - 1, req_r1
	c0_0, c1_0 = req_c0 - 1, req_c1

	def _read_slice(rec):
		fp, btjd_i, texp_i, dq_i, _ = rec
		with fits.open(fp, mode='denywrite', memmap=True, lazy_load_hdus=True) as hdul:
			fl = np.asarray(hdul[1].section[r0_0:r1_0, c0_0:c1_0], dtype=np.float32)
			er = (
				np.asarray(hdul[2].section[r0_0:r1_0, c0_0:c1_0], dtype=np.float32)
				if len(hdul) > 2 and getattr(hdul[2], 'shape', None) == hdul[1].shape
				else np.ones_like(fl, dtype=np.float32)
			)
		return btjd_i, texp_i, dq_i, fl, er

	with ThreadPoolExecutor(max_workers=io_threads) as ex:
		slices = list(ex.map(_read_slice, chosen))

	flux_p = np.stack([s[3] for s in slices], axis=0)
	err_p = np.stack([s[4] for s in slices], axis=0)
	btjd = np.array([s[0] for s in slices], dtype=np.float64)
	texp_s = float(np.median([s[1] for s in slices]))
	qual = np.array([s[2] for s in slices], dtype=np.int64)
	sy0 = int(row0_1based) - req_r0
	sx0 = int(col0_1based) - req_c0
	assert (req_c0 + sx0) == int(col0_1based) and (req_r0 + sy0) == int(row0_1based)
	return dict(
		flux_pad=flux_p, err_pad=err_p, btjd=btjd, qual=qual,
		c0_pad=req_c0, r0_pad=req_r0, sy0=sy0, sx0=sx0,
		ny=ny, nx=nx, texp_s=texp_s,
	), dict(
		status='ok',
		n_ffis_total=len(ffi_files),
		n_sliced=len(chosen),
		sky_p20=round(p20_c, 1),
		sky_p98=round(p98_c, 1),
		sky_max=round(pmax_c, 1),
		sky_swing=round(swing_c, 1),
	)


def compare_modern_vs_y34_flat(e_mod, prec_mod, e_ref_lt4, col0_1based):
	"""Compare modern single-sector `< 4 px` PRNU map `e_mod` against `S3–S55` `e_ref_lt4`."""
	ny, nx = e_mod.shape
	em_lt4, _ = split_lt4_and_ge4(np.where(prec_mod > 0, e_mod, 0.0))
	em_lt4 = zero_strap5_column_medians(em_lt4, np.where(prec_mod > 0, prec_mod, 1.0), col0_1based)

	lags = {}
	for dy in (-1, 0, 1):
		for dx in (-1, 0, 1):
			ya0, ya1 = max(0, dy), min(ny, ny + dy)
			xa0, xa1 = max(0, dx), min(nx, nx + dx)
			yb0, yb1 = max(0, -dy), min(ny, ny - dy)
			xb0, xb1 = max(0, -dx), min(nx, nx - dx)
			a = e_ref_lt4[ya0:ya1, xa0:xa1]
			b = em_lt4[yb0:yb1, xb0:xb1]
			p = prec_mod[yb0:yb1, xb0:xb1]
			m = np.isfinite(a) & np.isfinite(b) & (a != 0.0) & (p > 0) & (np.abs(b) < 0.015)
			r_l = float(np.corrcoef(a[m], b[m])[0, 1]) if int(np.sum(m)) >= 150 else np.nan
			lags[f'dy{dy:+d}_dx{dx:+d}'] = round(r_l, 4) if np.isfinite(r_l) else None

	m0 = np.isfinite(em_lt4) & (e_ref_lt4 != 0.0) & (prec_mod > 0) & (np.abs(em_lt4) < 0.015)
	if int(np.sum(m0)) < 150:
		return dict(status='too_few_overlap_pixels', lags=lags)
	# Regress `e_modern_lt4 ~ g_modern_over_y34 * e_ref_lt4` (errors are on `e_modern`, `e_ref_lt4` is EB-shrunk!)
	wp = prec_mod[m0]
	a0, b0 = e_ref_lt4[m0], em_lt4[m0]
	g_unw = float(np.sum(a0 * b0) / max(np.sum(a0 * a0), 1e-18))
	g_w = float(np.sum(wp * a0 * b0) / max(np.sum(wp * a0 * a0), 1e-18))
	best_lag = max((k for k, v in lags.items() if v is not None), key=lambda k: lags[k], default=None)
	return dict(
		status='ok',
		n_overlap_pix=int(np.sum(m0)),
		best_lag=best_lag,
		r_00=lags.get('dy+0_dx+0'),
		max_off_lag_r=max(v for k, v in lags.items() if k != 'dy+0_dx+0' and v is not None),
		g_modern_over_y34_unweighted=round(g_unw, 4),
		g_modern_over_y34_precweighted=round(g_w, 4),
		lags=lags,
	)


def main():
	t0 = time.perf_counter()
	tessdata = os.environ.get('TESSDATA', '/fred/oz335/TESSdata')
	bench_out = os.environ.get('BENCH_OUT', '/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_pilot')
	n_jobs = int(os.environ.get('N_JOBS', '16'))
	maps = np.load(os.path.join(bench_out, 'multisector_prnu_pilot_maps.npz'))

	tests = [
		('s20_c12', 66, 1, 2),
		('s20_c12', 93, 1, 2),
		('sn2020yzo', 92, 4, 3),
		('s43_ecl', 104, 1, 3),
		('sn2020fqv', 104, 1, 3),
		('ftl', 104, 1, 3),
	]
	report = {'checks': [], 'elapsed_s': 0.0}
	for fkey, mod_sec, cam, ccd in tests:
		finfo = TARGET_FIELDS[fkey]
		c0, r0, ny, nx = int(finfo['col0_1based']), int(finfo['row0_1based']), int(finfo['ny']), int(finfo['nx'])
		sec_dir = os.path.join(tessdata, f'Sector{mod_sec}', f'Cam{cam}', f'Ccd{ccd}')
		print(f'\n=== Checking {fkey} on Modern Sector {mod_sec} Cam{cam}-CCD{ccd} (col0={c0}, row0={r0}) ===', flush=True)
		sub, p_info = load_modern_ffi_subcube(sec_dir, c0, r0, ny, nx, pad=4, stride=10, io_threads=min(12, n_jobs))
		rec = dict(field=fkey, modern_sector=mod_sec, camera=cam, ccd=ccd, probe=p_info)
		if sub is None:
			print(f'  -> Skipped ({p_info})', flush=True)
			report['checks'].append(rec)
			continue
		gdf, wcs_sub = _load_donor_gaia_and_wcs(sec_dir, c0, r0, ny, nx, chip_key=(cam, ccd))
		e_mod, prec_mod, d_diag = extract_single_donor_prnu(
			sub['flux_pad'], sub['err_pad'], sub['btjd'], sub['qual'],
			sub['c0_pad'], sub['r0_pad'], sub['sy0'], sub['sx0'],
			ny, nx, sub['texp_s'], c0, r0, gaia_df=gdf, wcs_sub=wcs_sub, n_jobs=min(8, n_jobs),
		)
		del sub, gdf, wcs_sub
		gc.collect()
		rec['donor_diag'] = d_diag
		if e_mod is not None:
			e_ref = np.asarray(maps[f'{fkey}_eb_lt4'], dtype=np.float64)
			cmp_rep = compare_modern_vs_y34_flat(e_mod, prec_mod, e_ref, c0)
			rec['vs_y34_eb_lt4'] = cmp_rep
			print(f'  -> Donor diag: {d_diag}\n  -> vs Y3-Y4 EB flat: {cmp_rep}', flush=True)
		else:
			print(f'  -> Extraction skipped: {d_diag}', flush=True)
		report['checks'].append(rec)

	report['elapsed_s'] = round(time.perf_counter() - t0, 2)
	out_p = os.path.join(bench_out, 'modern_epoch_samechip_prnu_check.json')
	with open(out_p, 'w') as fh:
		json.dump(report, fh, indent=2)
	print(f'\nsaved={out_p} ({report["elapsed_s"]}s)', flush=True)


def run_local_selftest():
	import shutil
	mock_dir = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review', '_mock_modern_ffi_test')
	im_dir = os.path.join(mock_dir, 'image_files')
	os.makedirs(im_dir, exist_ok=True)
	try:
		rng = np.random.default_rng(42)
		for k in range(90):
			sky_v = 120.0 + (2500.0 if 30 <= k < 60 else 0.0)
			img = (sky_v + rng.normal(0.0, 2.0, (60, 70))).astype(np.float32)
			phdu = fits.PrimaryHDU()
			ihdu = fits.ImageHDU(data=img)
			ihdu.header['TSTART'] = 3100.0 + k * 0.0023
			ihdu.header['TSTOP'] = 3100.002 + k * 0.0023
			ihdu.header['EXPOSURE'] = 0.00183333
			ihdu.header['DQUALITY'] = 0
			ehdu = fits.ImageHDU(data=np.ones_like(img))
			fits.HDUList([phdu, ihdu, ehdu]).writeto(os.path.join(im_dir, f'tess-mock-{k:04d}-s_ffic.fits'), overwrite=True)
		sub, p_info = load_modern_ffi_subcube(mock_dir, col0_1based=10, row0_1based=8, ny=32, nx=32, pad=2, stride=2, n_q=20, max_hi=30, io_threads=4)
		assert sub is not None and p_info['status'] == 'ok', f'Bad mock subcube: {p_info}'
		assert sub['flux_pad'].shape[1:] == (36, 36)
		print(f'[LOCAL SELFTEST PASS] p_info={p_info} shape={sub["flux_pad"].shape}', flush=True)
	finally:
		shutil.rmtree(mock_dir, ignore_errors=True)


if __name__ == '__main__':
	if '--local-selftest' in sys.argv:
		run_local_selftest()
	else:
		main()

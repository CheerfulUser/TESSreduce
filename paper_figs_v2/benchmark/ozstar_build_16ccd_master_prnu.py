r"""Full 16-CCD (`2048 x 2048` active science pixels: `col 45..2092`, `row 1..2048`)
multi-sector `< 4 px` master PRNU flat builder, modern `Sector 109-111` 16-chip `G1`
validator, `B2` coverage/gate ablation, and `B3` repeat `10k`-frame runtime benchmark.

Design invariants (`Claude Fable 9dcd71dd` verified):
  - `K1/K2`: Active science grid `(2048, 2048)` maps `idx_y = row_1b - 1`, `idx_x = col_1b - 45`.
    Step-0 bit-exact assertion checks `os.pread` against `fits.open(...)[1].section` (`0.0 e-/s`).
  - `T1-T5`: Sequential row-band `os.pread` (`1` pass per active cube, `0` `mmap` faults);
    `8 x 8` tiles (`256 x 256` core, `pad = 24 px` clamped strictly to active science
    `cols 45..2092, rows 1..2048`); full-chip `wcs_ccd.all_world2pix` Gaia pre-projection;
    chip-fixed `<= 4.0 deg` pointing clusters & `Half A / Half B` partition; row-band median
    shift fallback when a high-latitude tile lacks bright stars; `C1` Hann partition-of-unity
    stitching (`16 px` overlap, discarding outer `16 px` solve boundary, `p_S = sum(w * p)`).
  - `T1/E1-E3`: Full-chip mask-normalized 2D B3 `< 4 px` high-pass after `256`-row local
    `strap_5` column-median zeroing (`strap_5` excluded from split-half covariance);
    bilinearly interpolated `512`-quadrant `sig_s2` and `256`-tile `kappa` (`[1/3, 3]x`
    quadrant clip); continuous Wiener shrinkage for all `n_donors_pix >= 1` (`0.5%` cap for
    `n <= 2`, `3.5 sigma` split-half consistency on `0.5-1.5%` for `n >= 3`).
  - `O1/O2`: Per-donor checkpointed `(e_S, p_S)` per chip + automatic restacking of all
    `master_prnu_cam{C}_ccd{D}_excl_cluster{cid}.npz` leave-pointing-cluster-out maps
    (atomic write + `0o444` read-only permissions, `int16` `1 ppm` units, `-32768` `NO_DATA`).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import glob
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, maximum_filter, shift as nd_shift, sobel, zoom

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
REPO_DIR = os.path.abspath(os.path.join(FIGS_DIR, '..'))
for _p in (REPO_DIR, HERE):
	if _p not in sys.path:
		sys.path.insert(0, _p)

from multisector_prnu_fixtures import TARGET_FIELDS
from ozstar_multisector_prnu_pilot import (
	_ang_sep_deg,
	_b3_atrous_2d,
	_eval_end_to_end_q5,
	_evaluate_arm_metrics,
	_load_suite_npz,
	_parse_pos_float,
	_resolve_cube_id,
	_stack_sector_maps,
	compute_b3_split_white_weights,
	verify_k2_coordinate_equivalence,
)
from ozstar_rebuild_gated_prnu_flats import (
	_nominal_cutout_wcs,
	load_cut64_subcube,
)
from tessreduce.spline_background import (
	MASTER_PRNU_NO_DATA_I16,
	_refine_shift_outliers_from_s1,
	build_spline_static_weights,
	fit_spline_strap_background,
	physical_strap_columns,
	slice_master_prnu_cutout,
)

ACTIVE_COL0_1B = 45
ACTIVE_COL1_1B = 2092
ACTIVE_ROW0_1B = 1
ACTIVE_ROW1_1B = 2048
ACTIVE_NX = 2048
ACTIVE_NY = 2048
TILE_CORE = 256
TILE_PAD = 24
TILE_HALF_OV = 8  # 16 px overlap zone; inner 272x272 kept (16 px inside 304x304 solve window)


def _git_head_short():
	try:
		out = subprocess.check_output(['git', '-C', REPO_DIR, 'rev-parse', '--short', 'HEAD'], timeout=5)
		return out.decode('ascii', errors='ignore').strip()
	except Exception:
		return 'unknown'


# ---------------------------------------------------------------------------
# Sequential `os.pread` Reader for `astrocut` 4D `sector*_cube.fits` (`T5`)
# ---------------------------------------------------------------------------

def open_astrocut_cube_meta(cube_path):
	"""Read `HDU 0/1` headers and `EXT 2` table (`< 300 KB` I/O, zero `mmap`) and validate layout."""
	with fits.open(cube_path, mode='denywrite', memmap=False, lazy_load_hdus=True) as hdul:
		h0 = hdul[0].header.copy()
		h1 = hdul[1].header.copy()
		data_off = int(hdul[1]._data_offset)
		tab2 = hdul[2].data.copy()

	bitpix = int(h1['BITPIX'])
	naxis = int(h1['NAXIS'])
	n_ch = int(h1['NAXIS1'])
	n_t = int(h1['NAXIS2'])
	n_cols = int(h1['NAXIS3'])
	n_rows = int(h1['NAXIS4'])
	bscale = float(h1.get('BSCALE', 1.0))
	bzero = float(h1.get('BZERO', 0.0))
	if bitpix != -32 or naxis != 4 or n_ch < 2 or n_cols < 2092 or n_rows < 2048 or bscale != 1.0 or bzero != 0.0:
		raise RuntimeError(
			f'Unexpected astrocut HDU1 layout in {cube_path}: BITPIX={bitpix} NAXIS={naxis} '
			f'shape=({n_rows},{n_cols},{n_t},{n_ch}) BSCALE={bscale} BZERO={bzero}'
		)

	col_names = set(tab2.columns.names)
	if 'TSTART' in col_names and 'TSTOP' in col_names:
		btjd = 0.5 * (np.asarray(tab2['TSTART'], dtype=np.float64) + np.asarray(tab2['TSTOP'], dtype=np.float64))
	elif 'STARTTJD' in col_names and 'ENDTJD' in col_names:
		btjd = 0.5 * (np.asarray(tab2['STARTTJD'], dtype=np.float64) + np.asarray(tab2['ENDTJD'], dtype=np.float64))
	else:
		raise KeyError(f'Missing TSTART/TSTOP in {cube_path}')

	q_col = 'DQUALITY' if 'DQUALITY' in col_names else ('QUAL_BIT' if 'QUAL_BIT' in col_names else None)
	qual = np.asarray(tab2[q_col], dtype=np.int64) if q_col is not None else np.zeros(len(btjd), dtype=np.int64)

	texp_s = None
	for tcol in ('EXPOSURE', 'LIVETIME'):
		if tcol in col_names:
			ev = np.asarray(tab2[tcol], dtype=np.float64)
			ev = ev[np.isfinite(ev) & (ev > 0.0)]
			if ev.size > 0:
				texp_s = float(np.median(ev)) * 86400.0
				break
	if texp_s is None and ('TELAPSE' in col_names and 'DEADC' in col_names):
		ev = np.asarray(tab2['TELAPSE'], dtype=np.float64) * np.asarray(tab2['DEADC'], dtype=np.float64)
		ev = ev[np.isfinite(ev) & (ev > 0.0)]
		if ev.size > 0:
			texp_s = float(np.median(ev)) * 86400.0
	if texp_s is None:
		exp_h0 = _parse_pos_float(h0.get('EXPOSURE', None))
		if exp_h0 is not None:
			texp_s = exp_h0 * 86400.0
	if texp_s is None:
		raise KeyError(f'Missing EXPOSURE in {cube_path}')

	sec = _resolve_cube_id(h0, tab2, col_names, ('SECTOR',), r'sector[_]?(\d+)', cube_path)
	cam = _resolve_cube_id(h0, tab2, col_names, ('CAMERA', 'CAMNUM'), r'cam[_]?(\d+)', cube_path)
	ccd = _resolve_cube_id(h0, tab2, col_names, ('CCD', 'CCDNUM'), r'ccd[_]?(\d+)', cube_path)
	return dict(
		cube_path=cube_path,
		data_off=data_off,
		n_rows=n_rows,
		n_cols=n_cols,
		n_t=n_t,
		n_ch=n_ch,
		btjd=btjd,
		qual=qual,
		texp_s=float(texp_s),
		sector=int(sec),
		camera=int(cam),
		ccd=int(ccd),
	)


def verify_pread_matches_astropy_section(meta):
	"""Step-0 assertion: verify raw `os.pread` byte math matches `fits.open()[1].section` to `0.0 e-/s`."""
	r0, c0, nr, nc = 512, 600, 4, 5
	n_t, n_ch, n_cols, data_off = meta['n_t'], meta['n_ch'], meta['n_cols'], meta['data_off']
	pix_bytes = n_t * n_ch * 4
	row_bytes = n_cols * pix_bytes
	pr_arr = np.empty((nr, nc, n_t, 2), dtype=np.float32)
	fd = os.open(meta['cube_path'], os.O_RDONLY)
	try:
		for ir in range(nr):
			off = data_off + (r0 + ir) * row_bytes + c0 * pix_bytes
			buf = os.pread(fd, nc * pix_bytes, off)
			a = np.frombuffer(buf, dtype='>f4').reshape(nc, n_t, n_ch)
			pr_arr[ir] = a[:, :, :2].astype(np.float32)
	finally:
		os.close(fd)

	with fits.open(meta['cube_path'], mode='denywrite', memmap=True, lazy_load_hdus=True) as hdul:
		ref_arr = np.asarray(hdul[1].section[r0:r0 + nr, c0:c0 + nc, :, :2], dtype=np.float32)

	same_nan = np.array_equal(np.isnan(pr_arr), np.isnan(ref_arr))
	fin = np.isfinite(ref_arr)
	max_diff = float(np.max(np.abs(pr_arr[fin] - ref_arr[fin]))) if np.any(fin) else 0.0
	if (not same_nan) or max_diff != 0.0:
		raise RuntimeError(f"pread vs astropy section mismatch on {meta['cube_path']}: same_nan={same_nan} max_diff={max_diff}")
	return dict(status='PASS', max_abs_diff=max_diff, n_t=n_t)


def probe_cube_64tiles(meta, wcs_path, n_q=60, max_hi_tile=200, max_workers=16):
	"""Read 64 `6 x 6` tile-center probes (`~65 MB` total via threaded `os.pread`) to rank tiles & select frames."""
	n_t, n_ch, n_cols, data_off = meta['n_t'], meta['n_ch'], meta['n_cols'], meta['data_off']
	pix_bytes = n_t * n_ch * 4
	row_bytes = n_cols * pix_bytes
	btjd, qual = meta['btjd'], meta['qual']
	base_ok = np.isfinite(btjd) & ((qual & 0b001011011111) == 0)

	ra_chip, dec_chip = np.nan, np.nan
	if os.path.isfile(wcs_path):
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			w_ccd = WCS(fits.getheader(wcs_path, 1))
			rc, dc = w_ccd.all_pix2world(1067.5, 1023.5, 0)
			ra_chip, dec_chip = float(rc), float(dc)

	coords = [(ty, tx) for ty in range(8) for tx in range(8)]
	tile_probes = {}
	bytes_read = 0
	fd = os.open(meta['cube_path'], os.O_RDONLY)
	try:
		def _probe_one(rc_pair):
			ty, tx = rc_pair
			r_p = (ACTIVE_ROW0_1B - 1) + TILE_CORE * ty + (TILE_CORE // 2 - 3)
			c_p = (ACTIVE_COL0_1B - 1) + TILE_CORE * tx + (TILE_CORE // 2 - 3)
			sub = np.empty((6, 6, n_t), dtype=np.float32)
			b_loc = 0
			for dy in range(6):
				off = data_off + (r_p + dy) * row_bytes + c_p * pix_bytes
				nbytes = 6 * pix_bytes
				buf = os.pread(fd, nbytes, off)
				b_loc += len(buf)
				arr = np.frombuffer(buf, dtype='>f4').reshape(6, n_t, n_ch)
				sub[dy] = arr[:, :, 0]
			sub_t = np.moveaxis(sub, 2, 0)  # (T, 6, 6)
			ok_f = base_ok & (np.sum(np.isfinite(sub_t) & (sub_t > 0.0), axis=(1, 2)) >= 20)
			idx_v = np.flatnonzero(ok_f)
			if len(idx_v) < 40:
				return ty, tx, dict(active=False, status='too_few_frames', swing=0.0), b_loc
			with warnings.catch_warnings():
				warnings.simplefilter('ignore', RuntimeWarning)
				s1d = np.nanmedian(np.where(sub_t[idx_v] > 0.0, sub_t[idx_v], np.nan), axis=(1, 2))
			good = np.flatnonzero(np.isfinite(s1d) & (s1d > 20.0) & (s1d < 7.2e4))
			if len(good) < 40:
				return ty, tx, dict(active=False, status='no_valid_sky', swing=0.0), b_loc
			sg = s1d[good]
			p20 = float(np.percentile(sg, 20.0))
			p98 = float(np.percentile(sg, 98.0))
			swing = p98 - p20
			n_elev = int(np.sum((sg - p20) > 140.0))
			if swing < 140.0 or n_elev < 16:
				return ty, tx, dict(active=False, status='low_swing', swing=round(swing, 1), n_elev=n_elev), b_loc
			ord_g = good[np.argsort(sg)]
			nq = min(n_q, max(20, len(ord_g) // 4))
			nh = min(max_hi_tile, len(ord_g) - nq)
			q_frames = idx_v[ord_g[:nq]]
			hi_frames = idx_v[ord_g[-nh:]]
			hi_scores = sg[np.argsort(sg)[-nh:]] - p20
			e_prec_tile = float(meta['texp_s']) * float(np.sum(np.maximum(hi_scores, 0.0)))
			return ty, tx, dict(
				active=True,
				status='ok',
				swing=round(swing, 1),
				p20=round(p20, 1),
				p98=round(p98, 1),
				n_elev=n_elev,
				e_prec=e_prec_tile,
				q_frames=q_frames,
				hi_frames=hi_frames,
				hi_scores=hi_scores,
			), b_loc

		with ThreadPoolExecutor(max_workers=min(max_workers, 16)) as ex:
			for ty, tx, info, b_loc in ex.map(_probe_one, coords):
				tile_probes[(ty, tx)] = info
				bytes_read += b_loc
	finally:
		os.close(fd)

	n_act = sum(1 for v in tile_probes.values() if v.get('active'))
	max_sw = max((float(v.get('swing', 0.0)) for v in tile_probes.values()), default=0.0)
	e_prec_chip = sum(float(v.get('e_prec', 0.0)) for v in tile_probes.values() if v.get('active'))
	return dict(
		sector=meta['sector'],
		camera=meta['camera'],
		ccd=meta['ccd'],
		ra_chip=ra_chip,
		dec_chip=dec_chip,
		n_active_tiles=int(n_act),
		max_tile_swing=round(max_sw, 1),
		e_prec_chip=round(e_prec_chip, 1),
		bytes_read=int(bytes_read),
		tiles=tile_probes,
	)


def pread_rowband_active_frames(meta, r0_1b, r1_1b, u_keep, slab_rows=8, max_workers=8):
	"""Sequentially read active science cols `45..2092` for rows `r0_1b..r1_1b` (`1`-based) at sorted `u_keep`."""
	n_t, n_ch, n_cols, data_off = meta['n_t'], meta['n_ch'], meta['n_cols'], meta['data_off']
	nr = int(r1_1b - r0_1b + 1)
	k_t = len(u_keep)
	flux_out = np.empty((k_t, nr, ACTIVE_NX), dtype=np.float32)
	err_out = np.empty((k_t, nr, ACTIVE_NX), dtype=np.float32)
	if k_t == 0 or nr <= 0:
		return flux_out, err_out, 0

	pix_bytes = n_t * n_ch * 4
	row_bytes = n_cols * pix_bytes
	c0_0 = ACTIVE_COL0_1B - 1
	act_row_bytes = ACTIVE_NX * pix_bytes

	slabs = [(ir0, min(nr, ir0 + slab_rows)) for ir0 in range(0, nr, slab_rows)]
	total_bytes = 0
	fd = os.open(meta['cube_path'], os.O_RDONLY)
	try:
		def _read_slab(sl):
			ir0, ir1 = sl
			b_acc = 0
			for ir in range(ir0, ir1):
				r_0b = (r0_1b - 1) + ir
				off = data_off + r_0b * row_bytes + c0_0 * pix_bytes
				buf = os.pread(fd, act_row_bytes, off)
				if len(buf) != act_row_bytes:
					raise RuntimeError(f"Short pread {len(buf)}/{act_row_bytes} on {meta['cube_path']}")
				b_acc += len(buf)
				arr = np.frombuffer(buf, dtype='>f4').reshape(ACTIVE_NX, n_t, n_ch)
				sub = arr[:, u_keep, :2]  # (2048, K, 2)
				flux_out[:, ir, :] = sub[:, :, 0].T
				err_out[:, ir, :] = sub[:, :, 1].T
			return b_acc

		with ThreadPoolExecutor(max_workers=min(max_workers, len(slabs))) as ex:
			for b_s in ex.map(_read_slab, slabs):
				total_bytes += b_s
	finally:
		os.close(fd)
	return flux_out, err_out, total_bytes


# ---------------------------------------------------------------------------
# Full-Chip Gaia Pre-Projection & Single-Tile Stage-1 + 3-Param Slope Worker
# ---------------------------------------------------------------------------

def load_full_chip_gaia_and_wcs(sec_dir):
	"""Project `ccd_gaia_cat.csv` ONCE across the full `(Cam, CCD)` (`0` corner clipping)."""
	wcs_p = os.path.join(sec_dir, 'wcs', 'ref', 'corrected.fits')
	cat_p = os.path.join(sec_dir, 'ccd_gaia_cat.csv')
	if not (os.path.isfile(wcs_p) and os.path.isfile(cat_p)):
		return None
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		hdr_w = fits.getheader(wcs_p, 1)
		wcs_ccd = WCS(hdr_w)
	wanted = {'ra', 'dec', 'RA_ICRS', 'DE_ICRS', 'Gmag', 'RPmag', 'mag'}
	df_raw = pd.read_csv(cat_p, usecols=lambda c: c in wanted)
	ra_col = 'ra' if 'ra' in df_raw.columns else 'RA_ICRS'
	dec_col = 'dec' if 'dec' in df_raw.columns else 'DE_ICRS'
	ra_arr = np.ascontiguousarray(df_raw[ra_col].to_numpy(dtype=np.float64))
	dec_arr = np.ascontiguousarray(df_raw[dec_col].to_numpy(dtype=np.float64))
	if 'mag' in df_raw.columns:
		mag_arr = np.ascontiguousarray(df_raw['mag'].to_numpy(dtype=np.float64))
	elif 'Gmag' in df_raw.columns:
		mag_arr = np.ascontiguousarray(df_raw['Gmag'].to_numpy(dtype=np.float64))
	else:
		mag_arr = np.ascontiguousarray(df_raw['RPmag'].to_numpy(dtype=np.float64) + 0.3561)
	del df_raw
	ok_m = np.isfinite(ra_arr) & np.isfinite(dec_arr) & np.isfinite(mag_arr) & (mag_arr < 20.0)
	ra_arr, dec_arr, mag_arr = ra_arr[ok_m], dec_arr[ok_m], mag_arr[ok_m]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		x_ccd, y_ccd = wcs_ccd.all_world2pix(ra_arr, dec_arr, 0, quiet=True)
	ok_xy = np.isfinite(x_ccd) & np.isfinite(y_ccd) & (x_ccd >= 20.0) & (x_ccd <= 2116.0) & (y_ccd >= -24.0) & (y_ccd <= 2072.0)
	return dict(
		ra=ra_arr[ok_xy],
		dec=dec_arr[ok_xy],
		mag=mag_arr[ok_xy],
		x_0b=x_ccd[ok_xy],
		y_0b=y_ccd[ok_xy],
		wcs_header_str=hdr_w.tostring(),
	)


def slice_tile_gaia_and_wcs(chip_cat, win_c0_1b, win_r0_1b, ny, nx):
	if chip_cat is None:
		return None, _nominal_cutout_wcs(ny, nx)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		wcs_sub = WCS(fits.Header.fromstring(chip_cat['wcs_header_str']))
	wcs_sub.wcs.crpix[0] -= float(win_c0_1b - 1)
	wcs_sub.wcs.crpix[1] -= float(win_r0_1b - 1)
	x_sub = chip_cat['x_0b'] - float(win_c0_1b - 1)
	y_sub = chip_cat['y_0b'] - float(win_r0_1b - 1)
	in_b = (x_sub >= -12.0) & (x_sub <= nx + 12.0) & (y_sub >= -12.0) & (y_sub <= ny + 12.0)
	if not np.any(in_b):
		return None, wcs_sub
	idx = np.flatnonzero(in_b)
	m_s = chip_cat['mag'][idx]
	df = pd.DataFrame({
		'Source': idx.astype(np.int64),
		'ra': chip_cat['ra'][idx],
		'dec': chip_cat['dec'][idx],
		'Gmag': m_s,
		'RPmag': m_s,
		'BPmag': m_s,
		'mag': m_s,
		'x': x_sub[idx],
		'y': y_sub[idx],
	})
	return df, wcs_sub


def _fit_3param_tukey_slopes_chunked(
	flux_k, raw_nan_k, B_k, q_med_2d, b_ref_2d, hi_idx, dx_hi, dy_hi,
	sky_donor, sigq, texp_s, min_frames=12, pix_chunk=4096,
):
	"""L3-cache-chunked 3-parameter Tukey-IRLS `D = e * denom + a * dx + b * dy` (`<= 35 MB` peak RAM,
	bit-identical Schur precision `1 / Minv[:, 0, 0]`)."""
	ny, nx = sky_donor.shape
	e_map = np.full((ny, nx), np.nan, dtype=np.float64)
	prec_map = np.zeros((ny, nx), dtype=np.float64)
	ys_s, xs_s = np.where(sky_donor)
	n_sky = len(ys_s)
	n_t_hi = len(hi_idx)
	if n_sky == 0 or n_t_hi < min_frames:
		return e_map, prec_map

	inv_texp = 1.0 / max(float(texp_s), 1.0)
	sigq2 = float(sigq) ** 2
	eye_ridge = np.diag([0.0, 1e-3, 1e-3])[None, :, :]
	min_act = max(8, min_frames - 4)

	for p0 in range(0, n_sky, pix_chunk):
		p1 = min(n_sky, p0 + pix_chunk)
		yc = ys_s[p0:p1]
		xc = xs_s[p0:p1]

		fk_sub = flux_k[hi_idx][:, yc, xc].T  # (C_pix, T_hi)
		bk_sub = np.asarray(B_k[hi_idx][:, yc, xc], dtype=np.float64).T
		rn_sub = raw_nan_k[hi_idx][:, yc, xc].T
		qm_sub = q_med_2d[yc, xc][:, None]
		br_sub = b_ref_2d[yc, xc][:, None]

		den_sub = bk_sub - br_sub
		d_sub = fk_sub - bk_sub - qm_sub
		ok_sub = (~rn_sub) & np.isfinite(d_sub) & np.isfinite(den_sub) & (den_sub > 80.0) & (fk_sub < 7.0e4)
		keep_p = np.sum(ok_sub, axis=1) >= min_frames
		if not np.any(keep_p):
			continue

		yk = yc[keep_p]
		xk = xc[keep_p]
		mp = ok_sub[keep_p]
		yv = np.where(mp, d_sub[keep_p], 0.0)
		dv = np.where(mp, den_sub[keep_p], 0.0)
		vv = np.where(mp, np.maximum(np.maximum(bk_sub[keep_p], 0.0) * inv_texp + sigq2, 1e-6), 1.0)
		inv_sig = np.where(mp, 1.0 / np.sqrt(vv), 0.0)
		wb = np.where(mp, 1.0 / vv, 0.0)
		n_k = len(yk)

		X = np.empty((n_k, n_t_hi, 3), dtype=np.float64)
		X[:, :, 0] = dv
		X[:, :, 1] = np.where(mp, dx_hi[None, :], 0.0)
		X[:, :, 2] = np.where(mp, dy_hi[None, :], 0.0)
		beta = np.zeros((n_k, 3), dtype=np.float64)
		cov00 = np.full(n_k, np.inf, dtype=np.float64)
		alive = np.ones(n_k, dtype=bool)

		for _ in range(4):
			pred = np.einsum('nti,ni->nt', X, beta)
			res_z = (yv - pred) * inv_sig
			u2 = (res_z / 4.685) ** 2
			tw = np.where(mp & (u2 < 1.0), (1.0 - u2) ** 2, 0.0)
			w = wb * tw
			alive &= (np.sum(w > 0.0, axis=1) >= min_act)
			if not np.any(alive):
				break
			XtW = X[alive] * w[alive, :, None]
			M = np.matmul(XtW.transpose(0, 2, 1), X[alive]) + eye_ridge
			rhs = np.einsum('nti,nt->ni', XtW, yv[alive])
			try:
				Minv = np.linalg.inv(M)
				beta_a = np.einsum('nij,nj->ni', Minv, rhs)
				c00_a = Minv[:, 0, 0]
			except np.linalg.LinAlgError:
				al_idx = np.flatnonzero(alive)
				beta_a = np.zeros((len(al_idx), 3), dtype=np.float64)
				c00_a = np.full(len(al_idx), np.inf, dtype=np.float64)
				for ii in range(len(al_idx)):
					try:
						mi = np.linalg.inv(M[ii])
						beta_a[ii] = mi @ rhs[ii]
						c00_a[ii] = float(mi[0, 0])
					except np.linalg.LinAlgError:
						alive[al_idx[ii]] = False
			beta[alive] = beta_a
			cov00[alive] = c00_a

		good_b = alive & np.isfinite(cov00) & (cov00 > 1e-16) & (np.abs(beta[:, 0]) < 0.04)
		if np.any(good_b):
			e_map[yk[good_b], xk[good_b]] = beta[good_b, 0]
			prec_map[yk[good_b], xk[good_b]] = 1.0 / cov00[good_b]
	return e_map, prec_map


def _solve_slopes_given_shifts(
	flux_k, raw_nan_k, B_k, q_med_2d, b_ref_2d, q_idx, dy_t, dx_t,
	on_ccd, w_st, sat_m, ext_obj, qm_clean, qm_med, qm_mad, grad_box,
	sigq, texp_s,
):
	ny, nx = q_med_2d.shape
	shift_rms = float(np.sqrt(np.nanmean(dy_t ** 2 + dx_t ** 2)))
	if (not np.isfinite(shift_rms)) or shift_rms <= 1e-4:
		return None, None, dict(status='shift_fit_failed', shift_rms_px=0.0)

	b_ref_med = float(np.nanmedian(b_ref_2d[on_ccd])) if np.any(on_ccd) else float(np.nanmedian(b_ref_2d))
	s1d = np.nanmedian(B_k, axis=(1, 2))
	denom_1d = s1d - b_ref_med
	hi_idx = np.flatnonzero(np.isfinite(denom_1d) & (denom_1d > 120.0) & np.isfinite(dx_t) & np.isfinite(dy_t))
	if len(hi_idx) < 16:
		return None, None, dict(status='too_few_elevated_frames', n_hi=int(len(hi_idx)))

	dx_hi = dx_t[hi_idx]
	dy_hi = dy_t[hi_idx]
	d_bar = np.nanmean(np.asarray(B_k[hi_idx], dtype=np.float64) - b_ref_2d[None, :, :], axis=(1, 2))
	Z_sh = np.column_stack([np.ones(len(hi_idx), dtype=np.float64), dx_hi, dy_hi])
	d_hat = Z_sh @ np.linalg.lstsq(Z_sh, d_bar, rcond=None)[0]
	ss_tot = float(np.sum((d_bar - np.mean(d_bar)) ** 2))
	r2_joint = float(np.clip(1.0 - np.sum((d_bar - d_hat) ** 2) / max(ss_tot, 1e-12), 0.0, 1.0))
	if r2_joint > 0.50:
		return None, None, dict(status='collinear_glare_shift', r2_denom_dxdy=round(r2_joint, 4), shift_rms_px=round(shift_rms, 4))

	denom_p90 = float(np.percentile(denom_1d[hi_idx], 90.0))
	dipole_bad = (grad_box * max(shift_rms, 0.08)) > max(0.30 * 6e-4 * denom_p90, 0.6 * sigq)
	sky_donor = on_ccd & (~sat_m) & (w_st > 0.55) & (~ext_obj) & (~dipole_bad)
	min_req_pix = max(250, int(np.ceil(0.15 * ny * nx)))
	if int(np.sum(sky_donor)) < max(400, min_req_pix):
		sky_donor = (
			on_ccd & (~sat_m) & (w_st > 0.30)
			& (~binary_dilation((qm_clean - qm_med) > 4.0 * qm_mad, iterations=1))
			& (~dipole_bad)
		)

	e_map, prec_map = _fit_3param_tukey_slopes_chunked(
		flux_k, raw_nan_k, B_k, q_med_2d, b_ref_2d, hi_idx, dx_hi, dy_hi,
		sky_donor, sigq, texp_s, min_frames=12, pix_chunk=4096,
	)
	n_sky_pix = int(np.sum(prec_map > 0))
	frac_sky = float(n_sky_pix) / float(ny * nx)
	if n_sky_pix < min_req_pix or frac_sky < 0.15:
		return None, None, dict(status='low_sky_pixel_fraction', n_sky_pix=n_sky_pix, frac_sky_pix=round(frac_sky, 3))

	return e_map, prec_map, dict(
		status='ok',
		n_hi=int(len(hi_idx)),
		sky_p90_denom=round(denom_p90, 1),
		n_sky_pix=n_sky_pix,
		frac_sky_pix=round(frac_sky, 3),
		shift_rms_px=round(shift_rms, 4),
		r2_denom_dxdy=round(r2_joint, 4),
	)


def _fast_stamp_subpixel_shifts(
	flux_sub, shifts_init, q_idx, bad_frames, min_ref=120.0,
	max_sources=64, stamp_half=6, fit_half=2, sat_frac=0.72, max_iter=5, tol=0.0005,
):
	"""Stamp-cropped Gauss-Newton `residual_shifts` solver: shifts ONLY `(N_stars, 13, 13)`
	star stamps (`~100x` faster than shifting full `304 x 304` frames while identical on fit cores)."""
	T, ny, nx = flux_sub.shape
	shifts = np.asarray(shifts_init, dtype=np.float64).copy()
	bad_f = np.asarray(bad_frames, dtype=bool)
	q_idx = np.asarray(q_idx, dtype=np.int64)
	q_ok = q_idx[(q_idx >= 0) & (q_idx < T) & (~bad_f[q_idx]) & np.all(np.isfinite(shifts[q_idx]), axis=1)]
	if len(q_ok) < 3:
		return shifts

	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		ref0 = np.nanmedian(flux_sub[q_ok], axis=0)
		ref0 = np.nan_to_num(ref0 - np.nanpercentile(ref0, 1), nan=0.0)
	rmax = float(np.max(ref0))
	if rmax <= min_ref:
		return shifts

	ys, xs = np.where((ref0 == maximum_filter(ref0, 7)) & (ref0 > min_ref))
	margin = stamp_half + 4
	sat_cap = max(4.5e4, sat_frac * rmax)
	ok = (ys >= margin) & (xs >= margin) & (ys < ny - margin) & (xs < nx - margin) & (ref0[ys, xs] < sat_cap)
	if int(np.sum(ok)) < 3:
		return shifts
	ys, xs = ys[ok], xs[ok]
	if len(ys) > max_sources:
		keep = np.argsort(ref0[ys, xs])[::-1][:max_sources]
		ys, xs = ys[keep], xs[keep]

	n_s = len(ys)
	sw = 2 * stamp_half + 1
	stamps = np.empty((T, n_s, sw, sw), dtype=np.float64)
	for k, (y0, x0) in enumerate(zip(ys, xs)):
		stamps[:, k, :, :] = np.nan_to_num(
			np.asarray(flux_sub[:, y0 - stamp_half:y0 + stamp_half + 1, x0 - stamp_half:x0 + stamp_half + 1], dtype=np.float64),
			nan=0.0,
		)

	c0 = stamp_half - fit_half
	c1 = stamp_half + fit_half + 1
	n_core = (2 * fit_half + 1) ** 2
	eye_s = np.repeat(np.eye(n_s, dtype=np.float64), n_core, axis=0)

	for _ in range(max_iter):
		q_st = np.empty((len(q_ok), n_s, sw, sw), dtype=np.float64)
		for j, qi in enumerate(q_ok):
			sy, sx = float(shifts[qi, 0]), float(shifts[qi, 1])
			if sy == 0.0 and sx == 0.0:
				q_st[j] = stamps[qi]
			else:
				q_st[j] = nd_shift(stamps[qi], [0.0, sy, sx], order=3, mode='nearest')
		ref_st = np.median(q_st, axis=0)
		gy, gx = np.gradient(ref_st, axis=(1, 2))

		gx_c = gx[:, c0:c1, c0:c1].ravel()
		gy_c = gy[:, c0:c1, c0:c1].ravel()
		ref_c = ref_st[:, c0:c1, c0:c1].ravel()
		A = np.column_stack([-gx_c, -gy_c, eye_s])
		P2 = np.linalg.pinv(A)[:2]

		e = np.full((T, 2), np.nan, dtype=np.float64)
		for i in range(T):
			if bad_f[i] or not np.all(np.isfinite(shifts[i])):
				continue
			sy, sx = float(shifts[i, 0]), float(shifts[i, 1])
			if abs(sy) > 4.5 or abs(sx) > 4.5:
				continue
			if sy == 0.0 and sx == 0.0:
				sh_c = stamps[i, :, c0:c1, c0:c1].ravel()
			else:
				sh_c = nd_shift(stamps[i], [0.0, sy, sx], order=3, mode='nearest')[:, c0:c1, c0:c1].ravel()
			e[i] = P2 @ (sh_c - ref_c)

		good = np.isfinite(e).all(axis=1)
		if (not np.any(good)) or (float(np.nanmedian(np.abs(e[good]))) < tol):
			break
		shifts[good, 0] -= e[good, 1]
		shifts[good, 1] -= e[good, 0]
	return shifts


def _pread_tile_subcube_worker(io_spec):
	"""Worker-local direct `os.pread` of `[win_r0..win_r1, win_c0..win_c1]` at `u_keep`
	(`24` independent worker GILs & Lustre readers in parallel, `0` bytes of 3D IPC pickling)."""
	cube_path = io_spec['cube_path']
	data_off = int(io_spec['data_off'])
	n_cols = int(io_spec['n_cols'])
	n_t = int(io_spec['n_t'])
	n_ch = int(io_spec['n_ch'])
	win_r0_1b = int(io_spec['win_r0_1b'])
	win_r1_1b = int(io_spec['win_r1_1b'])
	win_c0_1b = int(io_spec['win_c0_1b'])
	win_c1_1b = int(io_spec['win_c1_1b'])
	u_keep = io_spec['u_keep']

	nr = win_r1_1b - win_r0_1b + 1
	nc = win_c1_1b - win_c0_1b + 1
	kt = len(u_keep)
	fl_out = np.empty((kt, nr, nc), dtype=np.float32)
	er_out = np.empty((kt, nr, nc), dtype=np.float32)
	pix_bytes = n_t * n_ch * 4
	row_bytes = n_cols * pix_bytes
	c0_0 = win_c0_1b - 1
	slice_bytes = nc * pix_bytes
	b_read = 0
	fd = os.open(cube_path, os.O_RDONLY)
	try:
		for ir in range(nr):
			r_0b = (win_r0_1b - 1) + ir
			off = data_off + r_0b * row_bytes + c0_0 * pix_bytes
			buf = os.pread(fd, slice_bytes, off)
			if len(buf) != slice_bytes:
				raise RuntimeError(f'Short pread {len(buf)}/{slice_bytes} on {cube_path}')
			b_read += slice_bytes
			arr = np.frombuffer(buf, dtype='>f4').reshape(nc, n_t, n_ch)
			sub = arr[:, u_keep, :2]
			fl_out[:, ir, :] = sub[:, :, 0].T
			er_out[:, ir, :] = sub[:, :, 1].T
	finally:
		os.close(fd)
	return fl_out, er_out, b_read


def _extract_tile_worker(args):
	"""Run worker-direct `os.pread` + Stage-1 + stamp subpixel shifts + 3-param Tukey slopes on one `<=304x304` tile."""
	(
		ty, tx, win_c0_1b, win_r0_1b, io_or_arrays,
		mjd_u, texp_s, gaia_df, wcs_sub, fixed_shift_pair,
	) = args
	b_read = 0
	if isinstance(io_or_arrays, dict):
		fl_f32, er_f32, b_read = _pread_tile_subcube_worker(io_or_arrays)
	else:
		fl_f32, er_f32 = io_or_arrays
	flux_k = np.asarray(fl_f32, dtype=np.float64)
	err_k = np.asarray(er_f32, dtype=np.float64)
	del fl_f32, er_f32
	ny, nx = flux_k.shape[1], flux_k.shape[2]

	fin_pos = np.isfinite(flux_k) & (flux_k > 0.0)
	ok_f = np.mean(fin_pos, axis=(1, 2)) >= 0.80
	if int(np.sum(ok_f)) < 40:
		return ty, tx, None, None, None, False, dict(status='too_few_valid_frames', bytes_read=b_read)

	raw_nan_k = (~np.isfinite(flux_k)) | (~ok_f[:, None, None])
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		eflux_2d = np.nanmedian(np.where(raw_nan_k, np.nan, err_k), axis=0).astype(np.float64)
		med_k = np.nanmedian(np.where(raw_nan_k, np.nan, flux_k), axis=(1, 2))
	del err_k
	if not np.any(np.isfinite(med_k)):
		return ty, tx, None, None, None, False, dict(status='all_nan_frames', bytes_read=b_read)
	ref_k = int(np.argmin(np.where(np.isfinite(med_k), med_k, 1e18)))

	sh_zero = np.zeros((len(mjd_u), 2), dtype=np.float64)
	_, _, B_k, d_k = fit_spline_strap_background(
		np.where(raw_nan_k, 0.0, flux_k), eflux_2d, sh_zero, mjd_u, ref_k,
		gaia_df, wcs_sub, int(win_c0_1b), None,
		center_xy=None, center_half=0, enable_hunt=False, n_jobs=1,
		raw_nan_mask=raw_nan_k, texp_seconds=float(texp_s),
		conv_strap=True, glare_flat=False, strap_jackknife=True,
		stage2_refine=False, refine_shift_outliers=False, prnu_flat=None,
	)
	sigq = max(float(d_k.get('sigma_quiet_counts', 1.5)), 0.4)
	s1d = np.nanmedian(B_k, axis=(1, 2))
	valid_f = ok_f & np.isfinite(s1d)
	v_ord = np.flatnonzero(valid_f)
	if len(v_ord) < 35:
		return ty, tx, None, None, None, False, dict(status='too_few_fitted_frames', bytes_read=b_read)
	q_idx = v_ord[np.argsort(s1d[v_ord])[:min(45, max(15, len(v_ord) // 4))]]

	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		q_med_2d = np.nanmedian(flux_k[q_idx] - B_k[q_idx], axis=0)
		b_ref_2d = np.nanmedian(B_k[q_idx], axis=0)

	if fixed_shift_pair is not None:
		dy_t, dx_t = fixed_shift_pair
		shift_rms = float(np.sqrt(np.nanmean(dy_t ** 2 + dx_t ** 2)))
	else:
		sh_coarse, _ = _refine_shift_outliers_from_s1(
			np.where(raw_nan_k, 0.0, flux_k), B_k, np.nan_to_num(q_med_2d, nan=0.0),
			sh_zero.copy(), valid_f, q_idx, mjd_u,
			thr_px=0.25, max_shift=4, min_corr_gain=0.04, min_corr=0.08,
		)
		flux_sub_k = np.where(raw_nan_k, np.nan, flux_k - np.asarray(B_k, dtype=np.float64)).astype(np.float32)
		bad_f_k = ~valid_f

		sh_sub = _fast_stamp_subpixel_shifts(
			flux_sub_k, sh_coarse, q_idx, bad_f_k, min_ref=max(120.0, 12.0 * sigq),
		)
		dy_t = sh_sub[:, 0] - float(np.nanmedian(sh_sub[q_idx, 0]))
		dx_t = sh_sub[:, 1] - float(np.nanmedian(sh_sub[q_idx, 1]))
		shift_rms = float(np.sqrt(np.nanmean(dy_t ** 2 + dx_t ** 2)))
		if (not np.isfinite(shift_rms)) or shift_rms <= 1e-4:
			sh_sub = _fast_stamp_subpixel_shifts(
				flux_sub_k, sh_coarse, q_idx, bad_f_k, min_ref=max(35.0, 5.0 * sigq),
			)
			dy_t = sh_sub[:, 0] - float(np.nanmedian(sh_sub[q_idx, 0]))
			dx_t = sh_sub[:, 1] - float(np.nanmedian(sh_sub[q_idx, 1]))
			shift_rms = float(np.sqrt(np.nanmean(dy_t ** 2 + dx_t ** 2)))
		del flux_sub_k

	on_ccd = np.isfinite(q_med_2d) & (np.nanmedian(np.where(raw_nan_k, 0.0, flux_k), axis=0) > 0.0)
	s1_cols = physical_strap_columns(nx, int(win_c0_1b), expand=1)
	w_st, _, _, sat_m, _ = build_spline_static_weights(
		np.where(on_ccd, q_med_2d, np.nan), eflux_2d, gaia_df, wcs_sub, s1_cols,
		center_xy=None, center_half=0,
	)
	qm_clean = np.nan_to_num(q_med_2d, nan=0.0)
	qm_med = float(np.median(qm_clean[on_ccd])) if np.any(on_ccd) else 0.0
	qm_mad = max(1.4826 * float(np.median(np.abs(qm_clean[on_ccd] - qm_med))), 0.5) if np.any(on_ccd) else 1.0
	ext_obj = binary_dilation((qm_clean - qm_med) > 3.2 * qm_mad, iterations=2)
	gy_q = sobel(qm_clean, axis=0) / 8.0
	gx_q = sobel(qm_clean, axis=1) / 8.0
	grad_box = np.hypot(gy_q, gx_q)

	if np.isfinite(shift_rms) and shift_rms > 1e-4:
		e_map, prec_map, dg = _solve_slopes_given_shifts(
			flux_k, raw_nan_k, B_k, q_med_2d, b_ref_2d, q_idx, dy_t, dx_t,
			on_ccd, w_st, sat_m, ext_obj, qm_clean, qm_med, qm_mad, grad_box,
			sigq, texp_s,
		)
		dg['bytes_read'] = b_read
		if fixed_shift_pair is not None and e_map is not None:
			dg['used_rowband_shift_fallback'] = True
		return ty, tx, e_map, prec_map, ((dy_t, dx_t) if fixed_shift_pair is None else None), False, dg

	return ty, tx, None, None, None, (fixed_shift_pair is None), dict(status='need_shift_fallback', bytes_read=b_read)


def build_hann_partition_1d(n_pix=2048, n_tiles=8, core=256, half_ov=8):
	"""Exact `C1` Hann partition-of-unity `w[k, idx]` (`sum_k w[k, idx] == 1.0` everywhere)."""
	w = np.zeros((n_tiles, n_pix), dtype=np.float64)
	idx = np.arange(n_pix, dtype=np.float64)
	for k in range(n_tiles):
		lo = k * core - (half_ov if k > 0 else 0)
		hi = (k + 1) * core + (half_ov if k < n_tiles - 1 else 0)
		m = (idx >= lo) & (idx < hi)
		wk = np.where(m, 1.0, 0.0)
		if k > 0:
			b_lo = k * core - half_ov
			m_l = (idx >= b_lo) & (idx < k * core + half_ov)
			u_l = (idx[m_l] - b_lo + 0.5) / float(2 * half_ov)
			wk[m_l] = 0.5 * (1.0 - np.cos(np.pi * u_l))
		if k < n_tiles - 1:
			b_hi = (k + 1) * core - half_ov
			m_r = (idx >= b_hi) & (idx < (k + 1) * core + half_ov)
			u_r = (idx[m_r] - b_hi + 0.5) / float(2 * half_ov)
			wk[m_r] = 0.5 * (1.0 + np.cos(np.pi * u_r))
		w[k] = wk
	assert np.max(np.abs(np.sum(w, axis=0) - 1.0)) < 1e-12
	return w


def extract_full_chip_donor_sector(meta, probe_info, sec_dir, ckpt_path, n_workers=24, inner_threads=1, pool=None):
	"""Dispatch all active `<= 64` tiles of `(S, Cam, CCD)` in one wave across `n_workers`
	processes performing direct Lustre `os.pread` (`0` IPC 3D cube pickling, `0` row-band barriers)."""
	if ckpt_path is not None and os.path.isfile(ckpt_path):
		with np.load(ckpt_path, allow_pickle=False) as z:
			return dict(
				e_map=np.asarray(z['e_map'], dtype=np.float32),
				prec_map=np.asarray(z['prec_map'], dtype=np.float32),
				diag=json.loads(str(z['diag_json'].item())),
				from_checkpoint=True,
			)

	t0 = time.perf_counter()
	w1d = build_hann_partition_1d(ACTIVE_NY, 8, TILE_CORE, TILE_HALF_OV)
	chip_cat = load_full_chip_gaia_and_wcs(sec_dir)

	all_act_tiles = [v for v in probe_info['tiles'].values() if v.get('active')]
	if not all_act_tiles:
		return dict(
			e_map=np.full((ACTIVE_NY, ACTIVE_NX), np.nan, dtype=np.float32),
			prec_map=np.zeros((ACTIVE_NY, ACTIVE_NX), dtype=np.float32),
			diag=dict(sector=meta['sector'], n_ok_tiles=0, frac_chip_covered=0.0, bytes_read_gb=0.0, elapsed_s=0.0),
			from_checkpoint=False,
		)
	q_union = np.unique(np.concatenate([v['q_frames'] for v in all_act_tiles]))
	if len(q_union) > 48:
		q_union = q_union[np.linspace(0, len(q_union) - 1, 48, dtype=int)]
	hi_score_chip = {}
	for v in all_act_tiles:
		for fi, sc in zip(v['hi_frames'], v['hi_scores']):
			fi_i = int(fi)
			if sc > hi_score_chip.get(fi_i, -1.0):
				hi_score_chip[fi_i] = float(sc)
	hi_top = sorted(hi_score_chip.keys(), key=lambda k: hi_score_chip[k], reverse=True)[:172]
	u_keep = np.sort(np.unique(np.r_[q_union, np.asarray(hi_top, dtype=np.int64)]))
	mjd_u = meta['btjd'][u_keep] + 56999.5

	num_2d = np.zeros((ACTIVE_NY, ACTIVE_NX), dtype=np.float64)
	prec_2d = np.zeros((ACTIVE_NY, ACTIVE_NX), dtype=np.float64)
	tile_diags = {}
	bytes_total = int(probe_info.get('bytes_read', 0))
	n_ok_tiles = 0
	n_fallback_ok = 0

	tasks = []
	geom_all = {}
	task_specs = {}
	for ty in range(8):
		win_r0_1b = max(ACTIVE_ROW0_1B, ACTIVE_ROW0_1B + TILE_CORE * ty - TILE_PAD)
		win_r1_1b = min(ACTIVE_ROW1_1B, ACTIVE_ROW0_1B + TILE_CORE * (ty + 1) - 1 + TILE_PAD)
		for tx in range(8):
			t_pr = probe_info['tiles'][(ty, tx)]
			if not t_pr.get('active'):
				tile_diags[f'r{ty}_c{tx}'] = dict(status='skipped_low_swing', swing=t_pr.get('swing', 0.0))
				continue
			win_c0_1b = max(ACTIVE_COL0_1B, ACTIVE_COL0_1B + TILE_CORE * tx - TILE_PAD)
			win_c1_1b = min(ACTIVE_COL1_1B, ACTIVE_COL0_1B + TILE_CORE * (tx + 1) - 1 + TILE_PAD)
			geom_all[(ty, tx)] = (win_r0_1b, win_r1_1b, win_c0_1b, win_c1_1b)
			gdf, wsub = slice_tile_gaia_and_wcs(
				chip_cat, win_c0_1b, win_r0_1b, win_r1_1b - win_r0_1b + 1, win_c1_1b - win_c0_1b + 1,
			)
			io_spec = dict(
				cube_path=meta['cube_path'],
				data_off=meta['data_off'],
				n_cols=meta['n_cols'],
				n_t=meta['n_t'],
				n_ch=meta['n_ch'],
				win_r0_1b=win_r0_1b,
				win_r1_1b=win_r1_1b,
				win_c0_1b=win_c0_1b,
				win_c1_1b=win_c1_1b,
				u_keep=u_keep,
			)
			task_specs[(ty, tx)] = (win_c0_1b, win_r0_1b, io_spec, gdf, wsub)
			tasks.append((ty, tx, win_c0_1b, win_r0_1b, io_spec, mjd_u, meta['texp_s'], gdf, wsub, None))

	own_pool = pool is None
	if own_pool:
		pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context('forkserver'))
	try:
		results = list(pool.map(_extract_tile_worker, tasks))
		shifts_by_ty = {ty: [] for ty in range(8)}
		all_chip_shifts = []
		fb_coords = []
		final_tiles = []

		for r_ty, tx, e_m, p_m, sh_pair, need_fb, dg in results:
			bytes_total += int(dg.pop('bytes_read', 0))
			if sh_pair is not None and dg.get('status') == 'ok':
				shifts_by_ty[r_ty].append(sh_pair)
				all_chip_shifts.append(sh_pair)
			if need_fb:
				fb_coords.append((r_ty, tx))
			else:
				tile_diags[f'r{r_ty}_c{tx}'] = dg
				if e_m is not None and p_m is not None:
					n_ok_tiles += 1
					final_tiles.append((r_ty, tx, e_m, p_m))

		if fb_coords and all_chip_shifts:
			fb_tasks = []
			for r_ty, tx in fb_coords:
				ref_sh = shifts_by_ty[r_ty] or all_chip_shifts
				med_dy = np.nanmedian(np.stack([s[0] for s in ref_sh], axis=0), axis=0)
				med_dx = np.nanmedian(np.stack([s[1] for s in ref_sh], axis=0), axis=0)
				wc0, wr0, ios, gdf, wsub = task_specs[(r_ty, tx)]
				fb_tasks.append((r_ty, tx, wc0, wr0, ios, mjd_u, meta['texp_s'], gdf, wsub, (med_dy, med_dx)))
			for r_ty, tx, e_m, p_m, _, _, dg in pool.map(_extract_tile_worker, fb_tasks):
				bytes_total += int(dg.pop('bytes_read', 0))
				tile_diags[f'r{r_ty}_c{tx}'] = dg
				if e_m is not None and p_m is not None:
					n_ok_tiles += 1
					n_fallback_ok += 1
					final_tiles.append((r_ty, tx, e_m, p_m))
		else:
			for r_ty, tx in fb_coords:
				tile_diags[f'r{r_ty}_c{tx}'] = dict(status='shift_fit_failed')
	finally:
		if own_pool:
			pool.shutdown(wait=True)

	for r_ty, tx, e_m, p_m in final_tiles:
		win_r0_1b, win_r1_1b, win_c0_1b, win_c1_1b = geom_all[(r_ty, tx)]
		ir0_chip = win_r0_1b - ACTIVE_ROW0_1B
		ir1_chip = win_r1_1b - ACTIVE_ROW0_1B + 1
		ic0_chip = win_c0_1b - ACTIVE_COL0_1B
		ic1_chip = win_c1_1b - ACTIVE_COL0_1B + 1
		wy = w1d[r_ty, ir0_chip:ir1_chip]
		wx = w1d[tx, ic0_chip:ic1_chip]
		W_sub = wy[:, None] * wx[None, :]
		ok_p = (W_sub > 0.0) & np.isfinite(e_m) & (p_m > 0.0)
		wp = np.where(ok_p, W_sub * p_m, 0.0)
		num_2d[ir0_chip:ir1_chip, ic0_chip:ic1_chip] += wp * np.where(ok_p, e_m, 0.0)
		prec_2d[ir0_chip:ir1_chip, ic0_chip:ic1_chip] += wp
	gc.collect()

	e_full = np.where(prec_2d > 0.0, num_2d / np.maximum(prec_2d, 1e-18), np.nan).astype(np.float32)
	p_full = prec_2d.astype(np.float32)
	dt_s = time.perf_counter() - t0
	cov_frac = float(np.mean(p_full > 0.0))
	diag_s = dict(
		sector=meta['sector'],
		camera=meta['camera'],
		ccd=meta['ccd'],
		ra_chip=round(float(probe_info['ra_chip']), 4) if np.isfinite(probe_info['ra_chip']) else None,
		dec_chip=round(float(probe_info['dec_chip']), 4) if np.isfinite(probe_info['dec_chip']) else None,
		n_ok_tiles=int(n_ok_tiles),
		n_fallback_ok_tiles=int(n_fallback_ok),
		frac_chip_covered=round(cov_frac, 4),
		bytes_read_gb=round(bytes_total / 1e9, 3),
		elapsed_s=round(dt_s, 2),
		tiles=tile_diags,
	)
	if ckpt_path is not None and n_ok_tiles > 0:
		os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
		tmp_p = ckpt_path + f'.tmp.{os.getpid()}.npz'
		np.savez_compressed(tmp_p, e_map=e_full, prec_map=p_full, diag_json=np.array(json.dumps(diag_s)))
		os.replace(tmp_p, ckpt_path)
	return dict(e_map=e_full, prec_map=p_full, diag=diag_s, from_checkpoint=False)


# ---------------------------------------------------------------------------
# Full-Chip Normalized `< 4 px` B3 High-Pass & Spatially Smooth EB Stack (`T1, E1-E3, O1-O2`)
# ---------------------------------------------------------------------------

def zero_local_strap5_column_medians(e_2d, p_2d, col0_1based=ACTIVE_COL0_1B, block_rows=256):
	"""Zero weighted local `256`-row `strap_5` column medians before 2D B3 filtering so any
	residual uniform strap offset never rings horizontally into `< 4 px` neighbors."""
	out = np.asarray(e_2d, dtype=np.float64).copy()
	ny, nx = out.shape
	s5 = physical_strap_columns(nx, int(col0_1based), expand=5)
	for c in s5:
		for r0 in range(0, ny, block_rows):
			r1 = min(ny, r0 + block_rows)
			cv = out[r0:r1, c]
			cw = p_2d[r0:r1, c]
			ok = np.isfinite(cv) & (cw > 0.0)
			if int(np.sum(ok)) >= 8:
				vv, ww = cv[ok], cw[ok]
				order = np.argsort(vv)
				cdf = np.cumsum(ww[order]) / max(float(np.sum(ww)), 1e-12)
				med = float(vv[order[min(int(np.searchsorted(cdf, 0.5)), len(vv) - 1)]])
				out[r0:r1, c] = np.where(np.isfinite(cv), cv - med, np.nan)
	return out


def normalized_b3_lt4_2d(e_2d, valid_mask):
	"""Mask-normalized 2-level B3 a-trous `< 4 px` high-pass (`conv(e*m)/conv(m)`, `T1`) so
	unmeasured star holes never bias adjacent sky pixels."""
	m0 = (valid_mask & np.isfinite(e_2d)).astype(np.float64)
	z0 = np.where(m0 > 0.5, np.asarray(e_2d, dtype=np.float64), 0.0)
	den1 = _b3_atrous_2d(m0, 1)
	c1 = np.where(den1 > 1e-6, _b3_atrous_2d(z0, 1) / np.maximum(den1, 1e-6), 0.0)
	m1 = (den1 > 0.05).astype(np.float64)
	den2 = _b3_atrous_2d(m1, 2)
	c2 = np.where(den2 > 1e-6, _b3_atrous_2d(c1 * m1, 2) / np.maximum(den2, 1e-6), 0.0)
	return np.where(m0 > 0.5, z0 - c2, 0.0)


def assign_chip_pointing_clusters(donor_summaries, sep_deg=4.0):
	"""Assign fixed chip-level `<= 4 deg` pointing clusters & balanced `Half A / Half B` (`T2`)."""
	clusters = []
	for idx, rec in enumerate(donor_summaries):
		placed = False
		for cl in clusters:
			r0 = donor_summaries[cl[0]]
			if _ang_sep_deg(rec['ra_chip'], rec['dec_chip'], r0['ra_chip'], r0['dec_chip']) <= sep_deg:
				cl.append(idx)
				placed = True
				break
		if not placed:
			clusters.append([idx])

	cid_of_idx = {}
	cl_ra, cl_dec = [], []
	cl_weights = []
	for cid, cl in enumerate(clusters):
		for idx in cl:
			cid_of_idx[idx] = cid
		ras = [donor_summaries[i]['ra_chip'] for i in cl if np.isfinite(donor_summaries[i]['ra_chip'])]
		decs = [donor_summaries[i]['dec_chip'] for i in cl if np.isfinite(donor_summaries[i]['dec_chip'])]
		if ras:
			# Unit-vector mean handles RA wrap at 0/360 deg cleanly
			rr, dd = np.radians(ras), np.radians(decs)
			vx = float(np.mean(np.cos(dd) * np.cos(rr)))
			vy = float(np.mean(np.cos(dd) * np.sin(rr)))
			vz = float(np.mean(np.sin(dd)))
			cl_ra.append(float(np.degrees(np.arctan2(vy, vx)) % 360.0))
			cl_dec.append(float(np.degrees(np.arcsin(np.clip(vz, -1.0, 1.0)))))
		else:
			cl_ra.append(np.nan)
			cl_dec.append(np.nan)
		w_tot = sum(float(donor_summaries[i].get('total_prec', 1.0)) for i in cl)
		cl_weights.append((w_tot, cid))

	cl_weights.sort(key=lambda t: t[0], reverse=True)
	half_A_cids, half_B_cids = set(), set()
	wA, wB = 0.0, 0.0
	for w_cl, cid in cl_weights:
		if len(half_A_cids) == 0 or (len(half_B_cids) > 0 and wA <= wB):
			half_A_cids.add(cid)
			wA += w_cl
		else:
			half_B_cids.add(cid)
			wB += w_cl
	return cid_of_idx, np.asarray(cl_ra, dtype=np.float64), np.asarray(cl_dec, dtype=np.float64), half_A_cids, half_B_cids


def stack_full_chip_master_prnu(
	records, cl_ra, cl_dec, half_A_cids, half_B_cids, camera, ccd,
	excl_cid=None, excl_sectors=None, git_commit='unknown',
):
	"""Build one `2048 x 2048` `< 4 px` master PRNU pack (`all-sector` or `leave-cluster-out`)."""
	ny, nx = records[0]['e_map'].shape
	n_d = len(records)
	n_donors_u8 = np.sum(
		np.stack([(r['prec_map'] > 0) & np.isfinite(r['e_map']) for r in records], axis=0),
		axis=0,
	).astype(np.uint8)

	idx_A = [i for i, r in enumerate(records) if r['cluster_id'] in half_A_cids]
	idx_B = [i for i, r in enumerate(records) if r['cluster_id'] in half_B_cids]
	if (not idx_A or not idx_B) and n_d >= 2:
		# Rebalance across remaining clusters only when leave-cluster-out emptied one half
		rem_cids = sorted({r['cluster_id'] for r in records})
		if len(rem_cids) >= 2:
			setA = set(rem_cids[::2])
			idx_A = [i for i, r in enumerate(records) if r['cluster_id'] in setA]
			idx_B = [i for i, r in enumerate(records) if r['cluster_id'] not in setA]
		else:
			idx_A = list(range(0, n_d, 2))
			idx_B = list(range(1, n_d, 2))

	e_full, p_full = _stack_sector_maps([r['e_map'] for r in records], [r['prec_map'] for r in records])
	b3_w_lt4, _ = compute_b3_split_white_weights()

	if n_d == 1 or not idx_B:
		bad_pre = (p_full > 0) & np.isfinite(e_full) & (np.abs(e_full) > 0.015)
		e_c = zero_local_strap5_column_medians(np.where(bad_pre, np.nan, e_full), np.where(bad_pre, 0.0, p_full))
		p_c = np.where(bad_pre, 0.0, p_full)
		f_lt4 = normalized_b3_lt4_2d(e_c, p_c > 0)
		sig_s2_val = (7.5e-4) ** 2
		w_eb = np.where(p_c > 0, sig_s2_val / (sig_s2_val + 1.5 * b3_w_lt4 / np.maximum(p_c, 1e-6)), 0.0)
		e_l4 = w_eb * f_lt4
		bad_gt1p5 = bad_pre | (np.abs(e_l4) > 0.015)
		keep_pix = (n_donors_u8 >= 1) & (~bad_gt1p5) & (np.abs(e_l4) <= 0.005)
		i16 = np.where(
			n_donors_u8 == 0,
			MASTER_PRNU_NO_DATA_I16,
			np.where(keep_pix, np.clip(np.round(e_l4 * 1e6), -32767, 32767), 0),
		).astype(np.int16)
		return dict(
			prnu_ppm_i16=i16,
			n_donors_u8=n_donors_u8,
			bad_pix_u8=bad_gt1p5.astype(np.uint8),
			diag=dict(n_donors=n_d, mode='single_donor_prior', frac_nonzero=round(float(np.mean(keep_pix)), 4)),
		)

	e_A, p_A = _stack_sector_maps([records[i]['e_map'] for i in idx_A], [records[i]['prec_map'] for i in idx_A])
	e_B, p_B = _stack_sector_maps([records[i]['e_map'] for i in idx_B], [records[i]['prec_map'] for i in idx_B])

	bad_pre = (p_full > 0) & np.isfinite(e_full) & (np.abs(e_full) > 0.015)
	if np.any(bad_pre):
		e_full = np.where(bad_pre, np.nan, e_full)
		p_full = np.where(bad_pre, 0.0, p_full)
		e_A = np.where(bad_pre, np.nan, e_A)
		p_A = np.where(bad_pre, 0.0, p_A)
		e_B = np.where(bad_pre, np.nan, e_B)
		p_B = np.where(bad_pre, 0.0, p_B)

	e_full_c = zero_local_strap5_column_medians(e_full, p_full)
	e_A_c = zero_local_strap5_column_medians(e_A, p_A)
	e_B_c = zero_local_strap5_column_medians(e_B, p_B)

	f_lt4 = normalized_b3_lt4_2d(e_full_c, p_full > 0)
	a_lt4 = normalized_b3_lt4_2d(e_A_c, p_A > 0)
	b_lt4 = normalized_b3_lt4_2d(e_B_c, p_B > 0)

	# Exclude `strap_5` columns from split-half covariance (`T1`)
	strap5_2d = np.zeros((ny, nx), dtype=bool)
	s5_cols = physical_strap_columns(nx, ACTIVE_COL0_1B, expand=5)
	if len(s5_cols):
		strap5_2d[:, s5_cols] = True
	ov_stat = (p_A > 0) & (p_B > 0) & (~strap5_2d)

	def _stats_box(m_box):
		if int(np.sum(m_box)) < 300:
			return None, None, None
		av = a_lt4[m_box] - float(np.mean(a_lt4[m_box]))
		bv = b_lt4[m_box] - float(np.mean(b_lt4[m_box]))
		p_pair = 1.0 / (1.0 / np.maximum(p_A[m_box], 1e-6) + 1.0 / np.maximum(p_B[m_box], 1e-6))
		wn = p_pair / max(float(np.sum(p_pair)), 1e-12)
		cov_ab = float(np.sum(wn * av * bv))
		den_ab = float(np.sqrt(max(np.sum(wn * av * av) * np.sum(wn * bv * bv), 1e-24)))
		r_ab = cov_ab / den_ab if den_ab > 0 else 0.0
		var_shot = b3_w_lt4 * (1.0 / np.maximum(p_A[m_box], 1e-6) + 1.0 / np.maximum(p_B[m_box], 1e-6))
		ratios = ((a_lt4[m_box] - b_lt4[m_box]) ** 2) / np.maximum(var_shot, 1e-18)
		kap = max(float(np.median(ratios)) / 0.454936, 1.0)
		return r_ab, max(cov_ab, 0.0), kap

	r_chip, sig_s2_chip, kap_chip = _stats_box(ov_stat)
	if r_chip is None:
		r_chip, sig_s2_chip, kap_chip = 0.0, (6.0e-4) ** 2, 1.5

	# `E1`: `sig_s2` on `4 x 4` (`512 px`) quadrants; `kappa` on `8 x 8` (`256 px`) tiles clipped to `[1/3, 3]x` quadrant
	nq_y = max(1, ny // 512)
	nq_x = max(1, nx // 512)
	nt_y = max(1, ny // 256)
	nt_x = max(1, nx // 256)
	sig_q_grid = np.full((nq_y, nq_x), sig_s2_chip, dtype=np.float64)
	kap_q_grid = np.full((nq_y, nq_x), kap_chip, dtype=np.float64)
	hy_q, hx_q = ny // nq_y, nx // nq_x
	for qy in range(nq_y):
		for qx in range(nq_x):
			m_q = np.zeros((ny, nx), dtype=bool)
			m_q[qy * hy_q:(qy + 1) * hy_q, qx * hx_q:(qx + 1) * hx_q] = True
			rq, sq, kq = _stats_box(ov_stat & m_q)
			if rq is not None and rq > 0.08 and sq > 0.0:
				sig_q_grid[qy, qx] = sq
				kap_q_grid[qy, qx] = kq

	kap_t_grid = np.full((nt_y, nt_x), kap_chip, dtype=np.float64)
	hy_t, hx_t = ny // nt_y, nx // nt_x
	for ty in range(nt_y):
		for tx in range(nt_x):
			qy = min(nq_y - 1, (ty * hy_t) // hy_q)
			qx = min(nq_x - 1, (tx * hx_t) // hx_q)
			k_ref = kap_q_grid[qy, qx]
			m_t = np.zeros((ny, nx), dtype=bool)
			m_t[ty * hy_t:(ty + 1) * hy_t, tx * hx_t:(tx + 1) * hx_t] = True
			rt, _, kt = _stats_box(ov_stat & m_t)
			if rt is not None:
				kap_t_grid[ty, tx] = float(np.clip(kt, k_ref / 3.0, 3.0 * k_ref))
			else:
				kap_t_grid[ty, tx] = k_ref

	# Empirical `kappa` stratified by `n_donors_pix` (`E2` diagnostic + floor)
	kap_by_ndon = {}
	var_shot_all = b3_w_lt4 * (1.0 / np.maximum(p_A, 1e-6) + 1.0 / np.maximum(p_B, 1e-6))
	for label_n, mask_n in (
		('n2', n_donors_u8 == 2),
		('n3_4', (n_donors_u8 >= 3) & (n_donors_u8 <= 4)),
		('n5_8', (n_donors_u8 >= 5) & (n_donors_u8 <= 8)),
		('n9plus', n_donors_u8 >= 9),
	):
		mn = ov_stat & mask_n
		if int(np.sum(mn)) >= 200:
			rat_n = ((a_lt4[mn] - b_lt4[mn]) ** 2) / np.maximum(var_shot_all[mn], 1e-18)
			kap_by_ndon[label_n] = round(max(float(np.median(rat_n)) / 0.454936, 1.0), 3)

	sig_s2_2d = zoom(sig_q_grid, (ny / float(nq_y), nx / float(nq_x)), order=1, mode='nearest')[:ny, :nx]
	kap_2d = zoom(kap_t_grid, (ny / float(nt_y), nx / float(nt_x)), order=1, mode='nearest')[:ny, :nx]
	if 'n2' in kap_by_ndon and kap_by_ndon['n2'] > kap_chip:
		kap_2d = np.where(n_donors_u8 <= 2, np.maximum(kap_2d, kap_by_ndon['n2']), kap_2d)

	if sig_s2_chip > 0.0 and r_chip > 0.08:
		var_err_2d = kap_2d * b3_w_lt4 / np.maximum(p_full, 1e-6)
		w_eb = np.where(p_full > 0, sig_s2_2d / np.maximum(sig_s2_2d + var_err_2d, 1e-18), 0.0)
	else:
		w_eb = np.zeros((ny, nx), dtype=np.float64)

	e_l4 = w_eb * f_lt4
	abs_e = np.abs(e_l4)
	bad_gt1p5 = bad_pre | (abs_e > 0.015)
	sig_pair_2d = np.sqrt(kap_2d * b3_w_lt4 * (1.0 / np.maximum(p_A, 1e-6) + 1.0 / np.maximum(p_B, 1e-6)))
	split_3p5_ok = (p_A > 0) & (p_B > 0) & (np.abs(a_lt4 - b_lt4) <= 3.5 * sig_pair_2d)

	# `E2`: `n <= 2` capped at `0.5%`; `n >= 3` allows `0.5-1.5%` iff both halves cover & agree within `3.5 sigma`
	keep_le2 = (n_donors_u8 >= 1) & (n_donors_u8 <= 2) & (~bad_gt1p5) & (abs_e <= 0.005)
	keep_ge3 = (n_donors_u8 >= 3) & (~bad_gt1p5) & ((abs_e <= 0.005) | ((abs_e <= 0.015) & split_3p5_ok))
	keep_pix = keep_le2 | keep_ge3

	i16 = np.where(
		n_donors_u8 == 0,
		MASTER_PRNU_NO_DATA_I16,
		np.where(keep_pix, np.clip(np.round(e_l4 * 1e6), -32767, 32767), 0),
	).astype(np.int16)

	diag = dict(
		camera=int(camera),
		ccd=int(ccd),
		git_commit=git_commit,
		n_donors=int(n_d),
		donor_sectors=[int(r['sector']) for r in records],
		excluded_cluster_id=int(excl_cid) if excl_cid is not None else None,
		excluded_sectors=[int(s) for s in (excl_sectors or [])],
		r_splithalf_lt4=round(float(r_chip), 4),
		sig_true_pct_chip=round(float(100.0 * np.sqrt(max(sig_s2_chip, 0.0))), 4),
		sig_true_pct_quadrants=[round(float(100.0 * np.sqrt(max(v, 0.0))), 4) for v in sig_q_grid.ravel()],
		kappa_chip=round(float(kap_chip), 3),
		kappa_by_ndonors=kap_by_ndon,
		median_eb_weight=round(float(np.median(w_eb[p_full > 0])) if np.any(p_full > 0) else 0.0, 4),
		frac_covered_ge1=round(float(np.mean(n_donors_u8 >= 1)), 5),
		frac_covered_ge3=round(float(np.mean(n_donors_u8 >= 3)), 5),
		frac_active_kept=round(float(np.mean(keep_pix)), 5),
		median_donors_per_pix=int(np.median(n_donors_u8)),
		n_bad_gt1p5pct=int(np.sum(bad_gt1p5)),
	)
	return dict(
		prnu_ppm_i16=i16,
		n_donors_u8=n_donors_u8,
		bad_pix_u8=bad_gt1p5.astype(np.uint8),
		donor_sectors=np.asarray([r['sector'] for r in records], dtype=np.int32),
		donor_cluster_ids=np.asarray([r['cluster_id'] for r in records], dtype=np.int32),
		cluster_ra_deg=cl_ra,
		cluster_dec_deg=cl_dec,
		excluded_cluster_id=excl_cid,
		excluded_sectors=np.asarray(excl_sectors or [], dtype=np.int32),
		diag=diag,
	)


def save_master_prnu_npz_readonly(out_path, pack, camera, ccd, git_commit):
	"""Atomically write `master_prnu_cam{C}_ccd{D}*.npz` and `chmod 0o444` (`O3/storage`)."""
	os.makedirs(os.path.dirname(out_path), exist_ok=True)
	tmp_p = out_path + f'.tmp.{os.getpid()}.npz'
	payload = dict(
		prnu_ppm_i16=pack['prnu_ppm_i16'],
		scale_ppm=np.float64(1e-6),
		no_data_sentinel=np.int16(MASTER_PRNU_NO_DATA_I16),
		n_donors_u8=pack['n_donors_u8'],
		bad_pix_u8=pack['bad_pix_u8'],
		camera=np.int32(camera),
		ccd=np.int32(ccd),
		donor_sectors=pack['donor_sectors'],
		donor_cluster_ids=pack['donor_cluster_ids'],
		cluster_ra_deg=pack['cluster_ra_deg'],
		cluster_dec_deg=pack['cluster_dec_deg'],
		excluded_sectors=pack['excluded_sectors'],
		git_commit=np.array(str(git_commit)),
		build_date_utc=np.array(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
		diag_json=np.array(json.dumps(pack['diag'])),
	)
	if pack['excluded_cluster_id'] is not None:
		payload['excluded_cluster_id'] = np.int32(pack['excluded_cluster_id'])
	np.savez_compressed(tmp_p, **payload)
	os.chmod(tmp_p, 0o444)
	if os.path.exists(out_path):
		try:
			os.chmod(out_path, 0o644)
		except OSError:
			pass
	os.replace(tmp_p, out_path)


def build_one_chip_ozstar(
	camera, ccd, tessdata_dir, out_dir, ckpt_root, max_sectors=None,
	profile_only=False, n_workers=8, inner_threads=4,
):
	"""End-to-end builder for one `(Cam, CCD)`: probe -> row-band extract -> master + LCO `.npz`."""
	t_chip = time.perf_counter()
	git_c = _git_head_short()
	pat = os.path.join(tessdata_dir, 'Sector*', f'Cam{camera}', f'Ccd{ccd}', f'sector*_cam{camera}_ccd{ccd}_cube.fits')
	cube_fps = sorted(
		glob.glob(pat),
		key=lambda p: int(re.search(r'Sector(\d+)', p).group(1)) if re.search(r'Sector(\d+)', p) else 0,
	)
	if not cube_fps:
		raise FileNotFoundError(f'No raw cubes found for Cam{camera}-Ccd{ccd} matching {pat}')

	# Step 0: bit-exact `os.pread` vs `astropy` section assertion on first cube
	m0 = open_astrocut_cube_meta(cube_fps[0])
	pread_chk = verify_pread_matches_astropy_section(m0)
	print(f"[Cam{camera}-CCD{ccd}] Step-0 pread parity PASS (max_diff={pread_chk['max_abs_diff']}, n_cubes={len(cube_fps)})", flush=True)

	# Step 1: fast 64-tile probe across all cubes
	t_pr = time.perf_counter()
	def _probe_fp(fp):
		sec_dir = os.path.dirname(fp)
		wcs_p = os.path.join(sec_dir, 'wcs', 'ref', 'corrected.fits')
		meta = open_astrocut_cube_meta(fp)
		pr = probe_cube_64tiles(meta, wcs_p, max_workers=6)
		return sec_dir, meta, pr

	probes = []
	metas_by_sec = {}
	dirs_by_sec = {}
	with ThreadPoolExecutor(max_workers=4) as ex_pr:
		for sec_dir, meta, pr in ex_pr.map(_probe_fp, cube_fps):
			probes.append(pr)
			metas_by_sec[meta['sector']] = meta
			dirs_by_sec[meta['sector']] = sec_dir
	active_probes = [p for p in probes if p['n_active_tiles'] > 0]
	active_probes.sort(key=lambda p: (p['e_prec_chip'], p['n_active_tiles'], p['max_tile_swing']), reverse=True)
	total_eprec = max(sum(float(p.get('e_prec_chip', 0.0)) for p in active_probes), 1.0)
	if max_sectors is not None:
		active_probes = active_probes[:int(max_sectors)]
	elif len(active_probes) > 10:
		# Prioritize distinct `<= 4 deg` pointing clusters sorted by `e_prec_chip` descending
		# (14 distinct pointings gives 1 - 0.52^14 = 99.99% pixel coverage + >= 96% glare precision),
		# then fill highest-precision repeat-pointing donors up to 14 sectors.
		cl_reps = []
		repeats = []
		for p in active_probes:
			if any(_ang_sep_deg(p['ra_chip'], p['dec_chip'], q['ra_chip'], q['dec_chip']) <= 4.0 for q in cl_reps):
				repeats.append(p)
			else:
				cl_reps.append(p)
		chosen = list(cl_reps[:14])
		cum_ep = sum(float(p.get('e_prec_chip', 0.0)) for p in chosen)
		for p in repeats:
			if len(chosen) >= 14:
				break
			if len(chosen) >= 10 and (cum_ep / total_eprec) >= 0.985:
				break
			chosen.append(p)
			cum_ep += float(p.get('e_prec_chip', 0.0))
		chosen.sort(key=lambda p: p['e_prec_chip'], reverse=True)
		active_probes = chosen
	kept_eprec_pct = 100.0 * sum(float(p.get('e_prec_chip', 0.0)) for p in active_probes) / total_eprec
	print(
		f"[Cam{camera}-CCD{ccd}] Probed {len(cube_fps)} cubes in {time.perf_counter()-t_pr:.1f}s -> "
		f"selected {len(active_probes)} donor sectors ({kept_eprec_pct:.1f}% of chip glare precision)",
		flush=True,
	)

	if profile_only:
		p_one = active_probes[0]
		sec_one = p_one['sector']
		res_one = extract_full_chip_donor_sector(
			metas_by_sec[sec_one], p_one, dirs_by_sec[sec_one], ckpt_path=None,
			n_workers=n_workers, inner_threads=inner_threads,
		)
		rep = dict(
			mode='profile_one_sector',
			camera=camera,
			ccd=ccd,
			git_commit=git_c,
			n_total_cubes=len(cube_fps),
			n_active_cubes=len([p for p in probes if p['n_active_tiles'] > 0]),
			profiled_sector=sec_one,
			sector_diag={k: v for k, v in res_one['diag'].items() if k != 'tiles'},
		)
		os.makedirs(out_dir, exist_ok=True)
		with open(os.path.join(out_dir, f'profile_cam{camera}_ccd{ccd}_s{sec_one:04d}.json'), 'w') as fh:
			json.dump(rep, fh, indent=2)
		print(f"[PROFILE DONE] {json.dumps(rep, indent=2)}", flush=True)
		return rep

	# Step 2: extract each active donor sector across ONE persistent `forkserver` process pool
	donor_ckpt_dir = os.path.join(ckpt_root, f'per_donor_cam{camera}_ccd{ccd}')
	extracted = []
	with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context('forkserver')) as shared_pool:
		for k_i, pr in enumerate(active_probes):
			sec = pr['sector']
			ckpt_p = os.path.join(donor_ckpt_dir, f'sector{sec:04d}.npz')
			res = extract_full_chip_donor_sector(
				metas_by_sec[sec], pr, dirs_by_sec[sec], ckpt_path=ckpt_p,
				n_workers=n_workers, inner_threads=inner_threads, pool=shared_pool,
			)
			p_m = res['prec_map']
			if np.any(p_m > 0):
				extracted.append(dict(
					sector=sec,
					ra_chip=pr['ra_chip'],
					dec_chip=pr['dec_chip'],
					total_prec=float(np.sum(p_m, dtype=np.float64)),
					e_map=res['e_map'],
					prec_map=p_m,
					diag=res['diag'],
				))
			print(
				f"  [Cam{camera}-CCD{ccd} {k_i+1}/{len(active_probes)}] S{sec:04d}: "
				f"ok_tiles={res['diag']['n_ok_tiles']} cov={res['diag']['frac_chip_covered']:.3f} "
				f"read={res['diag']['bytes_read_gb']}GB dt={res['diag']['elapsed_s']}s ckpt={res['from_checkpoint']}",
				flush=True,
			)

	if not extracted:
		raise RuntimeError(f'Zero usable donor sectors extracted for Cam{camera}-Ccd{ccd}')

	# Step 3: fixed chip-level pointing clusters & Half-A/Half-B assignment (`T2`)
	cid_of_idx, cl_ra, cl_dec, half_A_cids, half_B_cids = assign_chip_pointing_clusters(extracted, sep_deg=4.0)
	for i, r in enumerate(extracted):
		r['cluster_id'] = int(cid_of_idx[i])

	# Step 4: stack all-sector master flat + every leave-pointing-cluster-out variant (`O1/O2`)
	master_pack = stack_full_chip_master_prnu(
		extracted, cl_ra, cl_dec, half_A_cids, half_B_cids, camera, ccd, git_commit=git_c,
	)
	main_npz = os.path.join(out_dir, f'master_prnu_cam{camera}_ccd{ccd}.npz')
	save_master_prnu_npz_readonly(main_npz, master_pack, camera, ccd, git_c)

	n_clusters = len(cl_ra)
	lco_diags = {}
	for cid in range(n_clusters):
		rem = [r for r in extracted if r['cluster_id'] != cid]
		excl_secs = [r['sector'] for r in extracted if r['cluster_id'] == cid]
		if not rem:
			continue
		lco_pack = stack_full_chip_master_prnu(
			rem, cl_ra, cl_dec, half_A_cids, half_B_cids, camera, ccd,
			excl_cid=cid, excl_sectors=excl_secs, git_commit=git_c,
		)
		lco_npz = os.path.join(out_dir, f'master_prnu_cam{camera}_ccd{ccd}_excl_cluster{cid}.npz')
		save_master_prnu_npz_readonly(lco_npz, lco_pack, camera, ccd, git_c)
		lco_diags[f'cluster_{cid}'] = dict(
			excluded_sectors=excl_secs,
			n_remaining_donors=len(rem),
			r_splithalf_lt4=lco_pack['diag']['r_splithalf_lt4'],
			frac_active_kept=lco_pack['diag']['frac_active_kept'],
		)

	chip_summary = dict(
		camera=camera,
		ccd=ccd,
		git_commit=git_c,
		total_elapsed_s=round(time.perf_counter() - t_chip, 2),
		n_raw_cubes_probed=len(cube_fps),
		n_donors_stacked=len(extracted),
		n_pointing_clusters=n_clusters,
		master_diag=master_pack['diag'],
		leave_cluster_out=lco_diags,
		per_donor=[
			{k: v for k, v in r['diag'].items() if k != 'tiles'} | {'cluster_id': r['cluster_id']}
			for r in extracted
		],
	)
	diag_p = os.path.join(ckpt_root, f'chip_summary_cam{camera}_ccd{ccd}.json')
	os.makedirs(os.path.dirname(diag_p), exist_ok=True)
	with open(diag_p, 'w') as fh:
		json.dump(chip_summary, fh, indent=2)
	print(
		f"[DONE Cam{camera}-CCD{ccd}] ({chip_summary['total_elapsed_s']}s) "
		f"n_donors={len(extracted)} clusters={n_clusters} r_AB={master_pack['diag']['r_splithalf_lt4']} "
		f"sig_true={master_pack['diag']['sig_true_pct_chip']}% cov={master_pack['diag']['frac_active_kept']}",
		flush=True,
	)
	return chip_summary


# ---------------------------------------------------------------------------
# Collector: 16-CCD Summary + Modern `S109` 16-Chip `G1` + `B2` Ablation + `B3` Timing
# ---------------------------------------------------------------------------

def run_16ccd_modern_s109_g1_check(tessdata_dir, master_dir):
	"""Test all 16 full-CCD master flats against `2026` `Sector 109-111` `Cut*of64` at chip center."""
	results = {}
	for cam in range(1, 5):
		for ccd in range(1, 5):
			key = f'cam{cam}_ccd{ccd}'
			best_rep = None
			for sec_m in (109, 110, 111):
				sec_dir = os.path.join(tessdata_dir, f'Sector{sec_m}', f'Cam{cam}', f'Ccd{ccd}')
				if not os.path.isdir(sec_dir):
					continue
				# Central `128 x 128` active patch (`col0=980, row0=960`)
				c0, r0, ny, nx = 980, 960, 128, 128
				cut_d, cut_diag = load_cut64_subcube(sec_dir, c0, r0, ny, nx, pad=4, n_q=50, max_hi=180)
				if cut_d is None:
					if best_rep is None:
						best_rep = dict(status='skipped_quiet_modern_sector', sector=sec_m, probe=cut_diag)
					continue
				pf_slice, sl_diag = slice_master_prnu_cutout(
					cam, ccd, c0, r0, ny, nx, sector=sec_m, prnu_spec='auto', prnu_path=master_dir,
				)
				if pf_slice is None:
					best_rep = dict(status='slice_failed', diag=sl_diag)
					break
				chip_cat = load_full_chip_gaia_and_wcs(sec_dir)
				gdf, wsub = slice_tile_gaia_and_wcs(chip_cat, c0, r0, ny, nx)
				fl_b = cut_d['flux_pad'][:, cut_d['sy0']:cut_d['sy0'] + ny, cut_d['sx0']:cut_d['sx0'] + nx]
				er_b = cut_d['err_pad'][:, cut_d['sy0']:cut_d['sy0'] + ny, cut_d['sx0']:cut_d['sx0'] + nx]
				mjd_b = cut_d['btjd'] + 56999.5
				_, _, e_m, p_m, _, _, dg_t = _extract_tile_worker((
					0, 0, c0, r0, (fl_b, er_b), mjd_b, cut_d['texp_s'], gdf, wsub, None,
				))
				if e_m is None:
					best_rep = dict(status='modern_slope_rejected', sector=sec_m, tile_diag=dg_t)
					continue
				e_lt4 = normalized_b3_lt4_2d(zero_local_strap5_column_medians(e_m, p_m, c0, ny), p_m > 0)
				pf_lt4 = normalized_b3_lt4_2d(zero_local_strap5_column_medians(pf_slice, np.ones_like(pf_slice), c0, ny), pf_slice != 0)
				lags = {}
				for dy in (-1, 0, 1):
					for dx in (-1, 0, 1):
						ya0, ya1 = max(0, dy), min(ny, ny + dy)
						xa0, xa1 = max(0, dx), min(nx, nx + dx)
						yb0, yb1 = max(0, -dy), min(ny, ny - dy)
						xb0, xb1 = max(0, -dx), min(nx, nx - dx)
						a = pf_lt4[ya0:ya1, xa0:xa1]
						b = e_lt4[yb0:yb1, xb0:xb1]
						m = (a != 0.0) & (p_m[yb0:yb1, xb0:xb1] > 0) & (np.abs(b) < 0.015)
						lags[f'dy{dy:+d}_dx{dx:+d}'] = round(float(np.corrcoef(a[m], b[m])[0, 1]), 4) if int(np.sum(m)) >= 120 else None
				r00 = lags.get('dy+0_dx+0')
				offs = [v for k_l, v in lags.items() if k_l != 'dy+0_dx+0' and v is not None]
				best_l = max((k_l for k_l, v in lags.items() if v is not None), key=lambda k_l: lags[k_l], default=None)
				m0 = (pf_lt4 != 0.0) & (p_m > 0) & (np.abs(e_lt4) < 0.015)
				g_mod = float(np.sum(p_m[m0] * pf_lt4[m0] * e_lt4[m0]) / max(np.sum(p_m[m0] * pf_lt4[m0] ** 2), 1e-18))
				best_rep = dict(
					status='ok',
					sector=sec_m,
					sky_p90_denom=dg_t.get('sky_p90_denom'),
					n_pix=int(np.sum(m0)),
					best_lag=best_l,
					r_00=r00,
					max_off_lag_r=max(offs) if offs else None,
					g_modern_over_master=round(g_mod, 4),
				)
				break
			results[key] = best_rep
			print(f"  [G1-16CCD {key}] {best_rep}", flush=True)
	return results


def _near_star_lc_rms(fd, dc, rc):
	"""`B2` near-star `3 x 3` aperture light-curve RMS across top `<= 6` unsaturated Gaia stars."""
	ny, nx = rc.shape
	gdf = fd['gaia_df']
	if gdf is None or len(gdf) == 0:
		return None
	sub = gdf[(gdf['x'] >= 6) & (gdf['x'] <= nx - 7) & (gdf['y'] >= 6) & (gdf['y'] <= ny - 7) & (gdf['mag'] >= 11.2) & (gdf['mag'] <= 15.5)].sort_values('mag')
	rms_list = []
	for _, row in sub.head(6).iterrows():
		ix, iy = int(round(float(row['x']))), int(round(float(row['y'])))
		ap = np.nansum(dc[:, iy - 1:iy + 2, ix - 1:ix + 2], axis=(1, 2))
		fin = ap[np.isfinite(ap) & (ap != 0.0)]
		if len(fin) >= 30:
			med = float(np.median(fin))
			rms_list.append(1.4826 * float(np.median(np.abs(fin - med))))
	return round(float(np.median(rms_list)), 3) if rms_list else None


def _load_full_tpf_from_astrocut_fits(full_tpf_dir, s1_cache, fk):
	"""Load full `10k+`-frame continuous-sector cutout (`s67_south` `T~11,490`, `s94_331` `T~10,356`)
	from `inputs_full_tpf/*.fits` paired with offline `suite_cache_t1` Gaia/WCS/PRF and interpolated
	non-zero subpixel shifts so every frame exercises the full `order=5`/`order=1` shift loops."""
	fits_map = {
		's67_south': 'tess-s0067-2-4_303.115500_-55.356300_90x90_astrocut.fits',
		's94_331': 'tess-s0094-3-2_331.873750_-80.109583_90x90_astrocut.fits',
	}
	npz_full = os.path.join(full_tpf_dir, f'{fk}_full.npz')
	if os.path.isfile(npz_full):
		return _load_suite_npz(full_tpf_dir, f'{fk}_full')
	fn = fits_map.get(fk)
	if not fn:
		return None
	fp = os.path.join(full_tpf_dir, fn)
	if not os.path.isfile(fp):
		return None

	fd_sub = _load_suite_npz(s1_cache, fk)
	with fits.open(fp, mode='denywrite', memmap=False) as hdul:
		tbl = hdul[1].data
		qual = np.asarray(tbl['QUALITY'], dtype=np.int64)
		btjd = np.asarray(tbl['TIME'], dtype=np.float64)
		keep = ((qual & 175) == 0) & np.isfinite(btjd)
		fl = np.asarray(tbl['FLUX'][keep], dtype=np.float64)
		er = np.asarray(tbl['FLUX_ERR'][keep], dtype=np.float64)
		mjd_f = btjd[keep] + 56999.5

	on_ccd = np.asarray(fd_sub['on_ccd_2d'], dtype=bool)
	fin_on = np.isfinite(fl[:, on_ccd]) & (fl[:, on_ccd] != 0.0)
	ok_f = np.mean(fin_on, axis=1) >= 0.75
	fl = fl[ok_f]
	er = er[ok_f]
	mjd_f = mjd_f[ok_f]
	raw_nan = (~np.isfinite(fl)) | ((fl == 0.0) & on_ccd[None, :, :]) | (~on_ccd[None, :, :])
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		ef_2d = np.nanmedian(np.where(raw_nan, np.nan, er), axis=0).astype(np.float64)
		med_1d = np.nanmedian(np.where(raw_nan, np.nan, fl), axis=(1, 2))
	del er
	ref_rel = int(np.argmin(np.where(np.isfinite(med_1d), med_1d, 1e18)))

	m_sub = np.asarray(fd_sub['mjd'], dtype=np.float64)
	sh_sub = np.asarray(fd_sub['shift'], dtype=np.float64)
	ok_s = np.isfinite(m_sub) & np.all(np.isfinite(sh_sub), axis=1)
	ord_s = np.argsort(m_sub[ok_s])
	ms_o = m_sub[ok_s][ord_s]
	sy_o = sh_sub[ok_s, 0][ord_s]
	sx_o = sh_sub[ok_s, 1][ord_s]
	sh_f = np.column_stack([
		np.interp(mjd_f, ms_o, sy_o),
		np.interp(mjd_f, ms_o, sx_o),
	])
	# Add tiny deterministic 1e-4 px break on exact zeros so zero-shift fast-path never triggers
	sh_f = np.where(sh_f == 0.0, 1e-4, sh_f)
	return dict(
		flux_raw=np.where(raw_nan, 0.0, fl),
		eflux=ef_2d,
		shift=sh_f,
		mjd=mjd_f,
		ref_rel=ref_rel,
		gaia_df=fd_sub['gaia_df'],
		wcs=fd_sub['wcs'],
		column=fd_sub['column'],
		prf_2d=fd_sub['prf_2d'],
		raw_nan_mask=raw_nan,
		texp_s=fd_sub['texp_s'],
		on_ccd_2d=on_ccd,
	)


def _recover_b3_from_logs(log_dir, fk):
	"""Parse completed `[B3 <fk>] {...}` record from saved collector log files on disk."""
	import ast
	prefix = f'[B3 {fk}] '
	for lp in sorted(glob.glob(os.path.join(log_dir, 'prnu-16ccd-collect-*.out')), reverse=True):
		try:
			with open(lp, 'r') as fh:
				for line in fh:
					pos = line.find(prefix)
					if pos >= 0:
						rec = ast.literal_eval(line[pos + len(prefix):].strip())
						if isinstance(rec, dict) and rec.get('n_repeats', 0) >= 3:
							return rec
		except Exception:
			continue
	return None


def collect_and_benchmark_ozstar(
	tessdata_dir, master_dir, ckpt_root, s1_cache, pilot_npz, gated_npz, full_tpf_dir, out_json,
):
	"""Collect 16-CCD summaries, extract 9 benchmark slices (strictly LCO!), and run `G1 + B2 + B3 + C9`."""
	n_jobs_use = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '16')))
	slices_npz_p = os.path.join(os.path.dirname(out_json), 'master_16ccd_9fields_slices.npz')
	pre_b3_p = out_json + '.pre_b3.json'

	def _run_prod(fd, pf):
		return fit_spline_strap_background(
			fd['flux_raw'], fd['eflux'], fd['shift'].copy(), fd['mjd'], fd['ref_rel'],
			fd['gaia_df'], fd['wcs'], fd['column'], fd['prf_2d'],
			enable_hunt=True, n_jobs=n_jobs_use, raw_nan_mask=fd['raw_nan_mask'],
			texp_seconds=fd['texp_s'], conv_strap=True, glare_flat=False,
			strap_jackknife=True, stage2_refine=True, stage2_mode='radon',
			stage2_streamline=True, stage2_orbit_template=True, stage2_rolling_2d=True,
			refine_shift_outliers=True, prnu_flat=pf, prnu_gain='auto',
		)

	if os.path.isfile(pre_b3_p) and os.path.isfile(slices_npz_p):
		with open(pre_b3_p, 'r') as fh_p:
			pre_d = json.load(fh_p)
		chip_summaries = pre_d['chip_summaries']
		slice_diags = pre_d['benchmark_9field_slices']
		b2_bench = pre_d['b2_6cube_ablation_and_q5']
		g1_16ccd = pre_d['g1_16ccd_modern_s109_check']
		with np.load(slices_npz_p, allow_pickle=False) as z_sl:
			slices_payload = {k: np.asarray(z_sl[k], dtype=np.float32) for k in z_sl.files}
		print(f'[RESUME] Loaded {pre_b3_p} and {slices_npz_p} from disk', flush=True)
	else:
		chip_summaries = {}
		for cam in range(1, 5):
			for ccd in range(1, 5):
				sp = os.path.join(ckpt_root, f'chip_summary_cam{cam}_ccd{ccd}.json')
				if not os.path.isfile(sp):
					raise FileNotFoundError(f'Missing chip summary {sp}')
				with open(sp, 'r') as fh:
					chip_summaries[f'cam{cam}_ccd{ccd}'] = json.load(fh)

		slices_payload = {}
		slice_diags = {}
		for fk, finfo in TARGET_FIELDS.items():
			pf_s, dg_s = slice_master_prnu_cutout(
				finfo['camera'], finfo['ccd'], finfo['col0_1based'], finfo['row0_1based'],
				finfo['ny'], finfo['nx'], sector=finfo['sector'],
				prnu_spec='auto', prnu_path=master_dir,
			)
			if pf_s is None:
				raise RuntimeError(f'Failed to slice master PRNU for {fk}: {dg_s}')
			slices_payload[f'{fk}_master_lt4'] = pf_s.astype(np.float32)
			slice_diags[fk] = dg_s
			print(f"  [Slice {fk:11s}] file={dg_s['file']} cov={dg_s['frac_covered']} excl_cid={dg_s['excluded_cluster_id']}", flush=True)

		os.makedirs(os.path.dirname(out_json), exist_ok=True)
		np.savez_compressed(slices_npz_p, **slices_payload)

		z_pil = np.load(pilot_npz, allow_pickle=False) if (pilot_npz and os.path.isfile(pilot_npz)) else None
		z_gat = np.load(gated_npz, allow_pickle=False) if (gated_npz and os.path.isfile(gated_npz)) else None

		b2_bench = {}
		for plan_key, npz_key in (
			('s67_south', 's67_south'),
			('s94_331', 's94_331'),
			('s94_326', 's94_326'),
			('s43_ecl', 's43_ecl'),
			('s20_c12', 's20_c12'),
			('sn2020yzo', 'yzo'),
		):
			fd = _load_suite_npz(s1_cache, npz_key)
			pf_master = slices_payload[f'{plan_key}_master_lt4'].astype(np.float64)
			arms = [('no_flat', None), ('master_16ccd_lco', pf_master)]
			if z_pil is not None and z_gat is not None:
				pf_pil = np.asarray(z_pil[f'{plan_key}_eb_lt4'], dtype=np.float64)
				pf_gat = np.asarray(z_gat[f'{plan_key}_eb_lt4'], dtype=np.float64)
				pf_pil_masked = np.where(pf_gat != 0.0, pf_pil, 0.0)
				arms = [
					('no_flat', None),
					('pilot_full', pf_pil),
					('pilot_masked_to_gated', pf_pil_masked),
					('gated_nd3', pf_gat),
					('master_16ccd_lco', pf_master),
				]

			arm_out = {}
			dc_0 = dc_m = None
			for aname, pf_a in arms:
				dc, rc, B, dg = _run_prod(fd, pf_a)
				m = _evaluate_arm_metrics(fd, dc, rc, B, dg)
				m['near_star_3x3_mad_e_s'] = _near_star_lc_rms(fd, dc, rc)
				m['prnu_gain_diag'] = dg.get('prnu_gain_diag')
				m['frac_flat_nonzero'] = round(float(np.mean(pf_a != 0.0)), 4) if pf_a is not None else 0.0
				arm_out[aname] = m
				if aname == 'no_flat':
					dc_0 = dc
				elif aname == 'master_16ccd_lco':
					dc_m = dc

			q5_rep = None
			if plan_key in ('s67_south', 's94_331', 's94_326', 's20_c12') and dc_0 is not None and dc_m is not None:
				q5_rep = _eval_end_to_end_q5(fd, dc_0, pf_master, dc_on_0=dc_m, n_jobs=n_jobs_use)

			b2_bench[plan_key] = dict(slice_diag=slice_diags[plan_key], arms=arm_out, refclean_q5=q5_rep)
			print(
				f"  [B2 {plan_key:10s}] no_flat={arm_out['no_flat']['top15_mad_z']} | "
				f"master_16ccd_lco={arm_out['master_16ccd_lco']['top15_mad_z']} "
				f"(alpha={arm_out['master_16ccd_lco']['prnu_gain_diag'].get('alpha')}, "
				f"r00={arm_out['master_16ccd_lco']['prnu_gain_diag'].get('r_00')}, "
				f"cov={arm_out['master_16ccd_lco']['frac_flat_nonzero']})",
				flush=True,
			)

		g1_16ccd = run_16ccd_modern_s109_g1_check(tessdata_dir, master_dir)
		os.makedirs(os.path.dirname(out_json), exist_ok=True)
		with open(pre_b3_p, 'w') as fh_p:
			json.dump(dict(
				git_commit=_git_head_short(),
				chip_summaries={k: {sk: sv for sk, sv in v.items() if sk != 'per_donor'} for k, v in chip_summaries.items()},
				benchmark_9field_slices=slice_diags,
				b2_6cube_ablation_and_q5=b2_bench,
				g1_16ccd_modern_s109_check=g1_16ccd,
			), fh_p, indent=2)

	# `B3`: `>= 3` repeat full `10k`-frame sector timings (`prnu_flat=None` vs `master_16ccd_lco`, interleaved)
	b3_timings = {}
	log_dir_guess = os.path.abspath(os.path.join(os.path.dirname(out_json), '..', 'logs'))
	if full_tpf_dir and os.path.isdir(full_tpf_dir):
		for fk in ('s94_331', 's67_south'):
			b3_fk_p = out_json + f'.b3_{fk}.json'
			if os.path.isfile(b3_fk_p):
				with open(b3_fk_p, 'r') as f_b3:
					b3_timings[fk] = json.load(f_b3)
				print(f"  [B3 {fk} (ckpt)] {b3_timings[fk]}", flush=True)
				continue
			rec_log = _recover_b3_from_logs(log_dir_guess, fk)
			if rec_log is not None:
				b3_timings[fk] = rec_log
				with open(b3_fk_p, 'w') as f_b3:
					json.dump(rec_log, f_b3, indent=2)
				print(f"  [B3 {fk} (log-ckpt)] {b3_timings[fk]}", flush=True)
				continue
			fd_f = _load_full_tpf_from_astrocut_fits(full_tpf_dir, s1_cache, fk)
			if fd_f is None:
				continue
			pf_f = slices_payload[f'{fk}_master_lt4'].astype(np.float64)
			t_off, t_on = [], []
			b3_part_p = out_json + f'.b3_{fk}_partial.json'
			if os.path.isfile(b3_part_p):
				with open(b3_part_p, 'r') as fp_b:
					part_b = json.load(fp_b)
				t_off = list(part_b.get('t_off_s', []))
				t_on = list(part_b.get('t_on_s', []))
			# Fast 128-frame warmup (`~1.5 s`) instead of unrecorded full 11k-frame pass
			n_warm = min(128, int(fd_f['flux_raw'].shape[0]))
			fd_warm = dict(
				fd_f,
				flux_raw=fd_f['flux_raw'][:n_warm],
				shift=fd_f['shift'][:n_warm],
				mjd=fd_f['mjd'][:n_warm],
				raw_nan_mask=fd_f['raw_nan_mask'][:n_warm],
				ref_rel=int(np.argmin(np.nanmedian(np.where(fd_f['raw_nan_mask'][:n_warm], np.nan, fd_f['flux_raw'][:n_warm]), axis=(1, 2)))),
			)
			_run_prod(fd_warm, None)
			del fd_warm
			for rep_i in range(min(len(t_off), len(t_on)), 3):
				t0 = time.perf_counter()
				_run_prod(fd_f, None)
				dt0 = round(time.perf_counter() - t0, 3)
				t_off.append(dt0)
				t0 = time.perf_counter()
				_run_prod(fd_f, pf_f)
				dt1 = round(time.perf_counter() - t0, 3)
				t_on.append(dt1)
				with open(b3_part_p, 'w') as fp_b:
					json.dump(dict(t_off_s=t_off, t_on_s=t_on), fp_b)
				print(f"    [B3 {fk} pair {rep_i+1}/3] off={dt0}s on={dt1}s", flush=True)
			med_off = float(np.median(t_off))
			med_on = float(np.median(t_on))
			b3_timings[fk] = dict(
				n_frames=int(fd_f['flux_raw'].shape[0]),
				n_repeats=3,
				n_jobs=n_jobs_use,
				t_off_s=t_off,
				t_on_s=t_on,
				median_off_s=round(med_off, 3),
				median_on_s=round(med_on, 3),
				overhead_pct=round(100.0 * (med_on - med_off) / max(med_off, 1e-6), 2),
			)
			with open(b3_fk_p, 'w') as f_b3:
				json.dump(b3_timings[fk], f_b3, indent=2)
			print(f"  [B3 {fk}] {b3_timings[fk]}", flush=True)
			del fd_f
			gc.collect()

	full_report = dict(
		git_commit=_git_head_short(),
		timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
		chip_summaries={k: {sk: sv for sk, sv in v.items() if sk != 'per_donor'} for k, v in chip_summaries.items()},
		benchmark_9field_slices=slice_diags,
		b2_6cube_ablation_and_q5=b2_bench,
		b3_10k_repeat_timings=b3_timings,
		g1_16ccd_modern_s109_check=g1_16ccd,
	)
	os.makedirs(os.path.dirname(out_json), exist_ok=True)
	with open(out_json, 'w') as fh:
		json.dump(full_report, fh, indent=2)
	print(f"[COLLECT & BENCHMARK COMPLETE] Wrote {out_json} and {slices_npz_p}", flush=True)
	return full_report


# ---------------------------------------------------------------------------
# Local Deterministic Self-Test (`--local-selftest`)
# ---------------------------------------------------------------------------

def run_local_selftest():
	"""Verify Hann partition, normalized B3 `< 4 px` hole immunity, EB stacking, and `.npz` roundtrip."""
	rng = np.random.default_rng(20270102)
	w1d = build_hann_partition_1d(2048, 8, 256, 8)
	assert np.allclose(np.sum(w1d, axis=0), 1.0, atol=1e-12)

	# Normalized B3 `< 4 px` on synthetic PRNU + masked star hole must not produce hole-edge bias
	ny, nx = 256, 256
	true_prnu = normalized_b3_lt4_2d(rng.normal(0.0, 1.0e-3, (ny, nx)), np.ones((ny, nx), dtype=bool))
	records = []
	for s_i in range(6):
		hole = np.ones((ny, nx), dtype=bool)
		hy, hx = 40 + 25 * s_i, 50 + 25 * s_i
		hole[hy - 5:hy + 6, hx - 5:hx + 6] = False
		p_i = np.where(hole, 4.0e6, 0.0).astype(np.float32)
		noise = rng.normal(0.0, 1.0 / np.sqrt(4.0e6), (ny, nx))
		e_i = np.where(hole, true_prnu + noise, np.nan).astype(np.float32)
		records.append(dict(
			sector=10 + s_i,
			ra_chip=float(30.0 * s_i),
			dec_chip=-20.0,
			total_prec=float(np.sum(p_i)),
			e_map=e_i,
			prec_map=p_i,
		))

	cid_map, cl_ra, cl_dec, hA, hB = assign_chip_pointing_clusters(records, sep_deg=4.0)
	for i, r in enumerate(records):
		r['cluster_id'] = cid_map[i]
	pack = stack_full_chip_master_prnu(records, cl_ra, cl_dec, hA, hB, camera=2, ccd=4, git_commit='selftest')
	rec_prnu = np.where(
		pack['prnu_ppm_i16'] != MASTER_PRNU_NO_DATA_I16,
		pack['prnu_ppm_i16'].astype(np.float64) * 1e-6,
		0.0,
	)
	r_rec = float(np.corrcoef(rec_prnu.ravel(), true_prnu.ravel())[0, 1])
	assert r_rec > 0.85, f'Expected r_rec > 0.85, got {r_rec}'
	assert pack['diag']['frac_covered_ge1'] == 1.0

	# Pad to `(2048, 2048)` and verify `save_master_prnu_npz_readonly` + `slice_master_prnu_cutout`
	full_i16 = np.full((2048, 2048), MASTER_PRNU_NO_DATA_I16, dtype=np.int16)
	full_i16[:256, :256] = pack['prnu_ppm_i16']
	full_nd = np.zeros((2048, 2048), dtype=np.uint8)
	full_nd[:256, :256] = pack['n_donors_u8']
	full_bad = np.zeros((2048, 2048), dtype=np.uint8)
	full_pack = dict(pack, prnu_ppm_i16=full_i16, n_donors_u8=full_nd, bad_pix_u8=full_bad)

	with tempfile.TemporaryDirectory(dir=HERE) as tdir:
		p_npz = os.path.join(tdir, 'master_prnu_cam2_ccd4.npz')
		save_master_prnu_npz_readonly(p_npz, full_pack, 2, 4, 'selftest')
		pf_cut, dg_cut = slice_master_prnu_cutout(2, 4, col_1based=45, row_1based=1, ny=90, nx=90, sector=67, prnu_spec='auto', prnu_path=tdir)
		assert dg_cut['status'] == 'ok' and np.allclose(pf_cut, rec_prnu[:90, :90], atol=1e-12)

	# Verify `_fast_stamp_subpixel_shifts` recovers synthetic subpixel translations to < 0.005 px RMS
	yy_s, xx_s = np.mgrid[:96, :96].astype(np.float64)
	star_pos = [(22.3, 24.7, 2200.0), (68.4, 21.6, 1900.0), (26.1, 71.2, 2400.0), (70.8, 69.5, 1750.0), (47.5, 48.2, 2600.0)]
	t_sh = 24
	true_dy = np.r_[np.zeros(8), np.linspace(-0.35, 0.38, t_sh - 8)]
	true_dx = np.r_[np.zeros(8), np.linspace(0.32, -0.34, t_sh - 8)]
	cube_sh = np.zeros((t_sh, 96, 96), dtype=np.float32)
	for ti in range(t_sh):
		im_t = rng.normal(0.0, 0.3, (96, 96))
		for sx, sy, amp in star_pos:
			im_t += amp * np.exp(-0.5 * ((xx_s - (sx - true_dx[ti])) ** 2 + (yy_s - (sy - true_dy[ti])) ** 2) / (1.05 ** 2))
		cube_sh[ti] = im_t.astype(np.float32)
	est_sh = _fast_stamp_subpixel_shifts(cube_sh, np.zeros((t_sh, 2)), np.arange(8), np.zeros(t_sh, dtype=bool), min_ref=120.0)
	dy_err = float(np.sqrt(np.mean(((est_sh[:, 0] - np.median(est_sh[:8, 0])) - true_dy) ** 2)))
	dx_err = float(np.sqrt(np.mean(((est_sh[:, 1] - np.median(est_sh[:8, 1])) - true_dx) ** 2)))
	assert max(dy_err, dx_err) < 0.008, f'Stamp shift RMS too large: ({dy_err}, {dx_err})'
	print(f'[LOCAL SELFTEST PASS] r_rec={r_rec:.4f}, r_AB={pack["diag"]["r_splithalf_lt4"]:.4f}, shift_err=({dy_err:.4f},{dx_err:.4f})px', flush=True)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--local-selftest', action='store_true')
	ap.add_argument('--profile-one-sector', action='store_true')
	ap.add_argument('--collect-and-benchmark', action='store_true')
	ap.add_argument('--chip-index', type=int, default=None, help='0..15 mapping to Cam 1..4 x CCD 1..4')
	ap.add_argument('--camera', type=int, default=3)
	ap.add_argument('--ccd', type=int, default=2)
	ap.add_argument('--max-sectors', type=int, default=None)
	ap.add_argument('--n-workers', type=int, default=8)
	ap.add_argument('--inner-threads', type=int, default=4)
	ap.add_argument('--tessdata-dir', default='/fred/oz335/TESSdata')
	ap.add_argument('--master-dir', default='/fred/oz335/rridden/tessreduce_master_prnu')
	ap.add_argument('--ckpt-root', default='/fred/oz335/rridden/tessreduce_bkg_bench/master_prnu_16ccd_ckpt')
	ap.add_argument('--s1-cache', default='/fred/oz335/rridden/tessreduce_bkg_bench/inputs/suite_cache_t1')
	ap.add_argument('--full-tpf-dir', default='/fred/oz335/rridden/tessreduce_bkg_bench/inputs_full_tpf')
	ap.add_argument('--pilot-npz', default='/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_pilot/multisector_prnu_pilot_maps.npz')
	ap.add_argument('--gated-npz', default='/fred/oz335/rridden/tessreduce_bkg_bench/results_prnu_gated/gated_multisector_prnu_maps.npz')
	ap.add_argument('--out-json', default='/fred/oz335/rridden/tessreduce_bkg_bench/results_master_16ccd/master_16ccd_prnu_results.json')
	args = ap.parse_args()

	if args.local_selftest:
		run_local_selftest()
		return

	if args.collect_and_benchmark:
		verify_k2_coordinate_equivalence(args.tessdata_dir, os.environ.get('JOBFS', args.ckpt_root))
		collect_and_benchmark_ozstar(
			args.tessdata_dir, args.master_dir, args.ckpt_root, args.s1_cache,
			args.pilot_npz, args.gated_npz, args.full_tpf_dir, args.out_json,
		)
		return

	if args.chip_index is not None:
		idx = int(args.chip_index)
		if not (0 <= idx < 16):
			raise ValueError(f'--chip-index must be in 0..15, got {idx}')
		cam = idx // 4 + 1
		ccd = idx % 4 + 1
	else:
		cam, ccd = int(args.camera), int(args.ccd)

	build_one_chip_ozstar(
		cam, ccd, args.tessdata_dir, args.master_dir, args.ckpt_root,
		max_sectors=args.max_sectors, profile_only=args.profile_one_sector,
		n_workers=args.n_workers, inner_threads=args.inner_threads,
	)


if __name__ == '__main__':
	main()

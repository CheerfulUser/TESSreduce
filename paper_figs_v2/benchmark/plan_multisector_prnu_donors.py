"""Map all 9 benchmark & video fields (`s94_326`, `s94_331`, `s67_south`, `s43_ecl`, `s20_c12`,
`sn2020fqv`, `sn2020ghq`, `ftl`, `sn2020yzo`) to exact 1-based FFI `(camera, ccd, col0, row0, ny, nx)`,
TESSELLATE `Cut{K}of64` tile overlaps (`n = 8, overlap = 10` on `col = 44..2091, row = 0..2047`),
and rank available OzSTAR `/fred/oz335/TESSdata/` donor sectors per camera by Earthshine glare frames
(`Earth_Camera_Angle < 25, 35, 45 deg` from local `TESSVectors`).

Writes: `../data/benchmark/bkg_review/multisector_prnu_donor_plan.json`
"""
import glob
import json
import os
import re
import sys

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import pandas as pd
import tesswcs

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.abspath(os.path.join(HERE, '..'))
BKG_DIR = os.path.join(FIGS_DIR, 'data', 'benchmark', 'bkg_review')
OUT_JSON = os.path.join(BKG_DIR, 'multisector_prnu_donor_plan.json')
VEC_DIR = '/Users/rridden/Documents/work/data/tess/TESSVectors'
TESSCUT_DIR = os.path.expanduser('~/.lightkurve/cache/tesscut')

OZSTAR_SECTORS = [
	1, 3, 5, 12, 15, 17, 18, 22, 23,
	27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
	44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
	60, 66, 72, 73, 78, 87, 92, 93, 98, 104, 109, 110, 111,
]


def tessellate_cut_corners_0based(n=8, overlap=10):
	"""Exact replica of `TESSELLATE/tessellate/dataprocessor.py:_cut_properties` corners (`0-based` FFI `(x0, y0)`)."""
	intervals = 2048.0 / float(n)
	cx = [44.0 + i * intervals for i in range(n)]
	cy = [i * intervals for i in range(n)]
	gx, gy = np.meshgrid(cx, cy)
	corners = np.floor(np.stack((gx, gy), axis=2).reshape(n * n, 2)).astype(np.int64)
	idx = np.arange(n * n)
	cols = idx % n
	rows = idx // n
	corners[cols == n - 1, 0] -= overlap
	corners[(cols != 0) & (cols != n - 1), 0] -= overlap // 2
	corners[rows == n - 1, 1] -= overlap
	corners[(rows != 0) & (rows != n - 1), 1] -= overlap // 2
	size = 2 * int(np.ceil(np.ceil(intervals) / 2.0) + overlap // 2)
	return corners, size  # corners[k-1] = (x0_0based, y0_0based), size = 266


def extract_tpf_detector_origin(tpf_path):
	"""Extract `(sector, camera, ccd, col0_1based, row0_1based, ny, nx)` with `tesswcs` fallback."""
	with fits.open(tpf_path, memmap=True) as hdul:
		h0 = hdul[0].header
		h1 = hdul[1].header
		h2 = hdul[2].header if len(hdul) > 2 else h1
		sec = int(h0.get('SECTOR', 0))
		cam = int(h0.get('CAMERA', h1.get('CAMERA', 0)))
		ccd = int(h0.get('CCD', h1.get('CCD', 0)))
		ny = int(h2.get('NAXIS2', hdul[1].data['FLUX'].shape[1]))
		nx = int(h2.get('NAXIS1', hdul[1].data['FLUX'].shape[2]))
		c0 = h2.get('1CRV4P', h2.get('1CRV5P', h1.get('1CRV4P', None)))
		r0 = h2.get('2CRV4P', h2.get('2CRV5P', h1.get('2CRV4P', None)))
		wcs_cut = WCS(h2)
		if c0 is None or r0 is None or int(c0) == 0:
			ra0, dec0 = wcs_cut.all_pix2world(0, 0, 0)
			tw = tesswcs.WCS.from_sector(sec, cam, ccd)
			x0, y0 = tw.world_to_pixel(SkyCoord(float(ra0), float(dec0), unit='deg'))
			c0 = int(np.round(float(x0))) + 1
			r0 = int(np.round(float(y0))) + 1
		return dict(
			sector=sec,
			camera=cam,
			ccd=ccd,
			col0_1based=int(c0),
			row0_1based=int(r0),
			x0_0based=int(c0) - 1,
			y0_0based=int(r0) - 1,
			ny=ny,
			nx=nx,
		)


def rank_ozstar_donors_for_camera(camera):
	oz_set = set(OZSTAR_SECTORS)
	rows = []
	for fp in sorted(glob.glob(os.path.join(VEC_DIR, f'TessVectors_S*_C{int(camera)}_FFI.csv'))):
		m = re.search(r'S(\d+)_C(\d+)', os.path.basename(fp))
		if not m:
			continue
		sec = int(m.group(1))
		if sec not in oz_set:
			continue
		df = pd.read_csv(fp, comment='#', usecols=['Earth_Camera_Angle', 'Moon_Camera_Angle'], index_col=False)
		ea = df['Earth_Camera_Angle'].to_numpy(dtype=np.float64)
		ma = df['Moon_Camera_Angle'].to_numpy(dtype=np.float64)
		ea = ea[np.isfinite(ea)]
		ma = ma[np.isfinite(ma)]
		if len(ea) < 20:
			continue
		n25 = int(np.sum(ea < 25.0))
		n35 = int(np.sum(ea < 35.0))
		n45 = int(np.sum(ea < 45.0))
		m25 = int(np.sum(ma < 25.0)) if len(ma) else 0
		rows.append(dict(
			sector=sec,
			n_frames=int(len(ea)),
			min_earth_deg=round(float(np.min(ea)), 1),
			n_earth_lt25=n25,
			n_earth_lt35=n35,
			n_earth_lt45=n45,
			n_moon_lt25=m25,
		))
	rows.sort(key=lambda r: (r['n_earth_lt25'], r['n_earth_lt35'], r['n_earth_lt45'], -r['min_earth_deg']), reverse=True)
	return rows


def main():
	tpf_map = {
		's94_331': os.path.join(TESSCUT_DIR, 'tess-s0094-3-2_331.873750_-80.109583_90x90_astrocut.fits'),
		's94_326': os.path.join(TESSCUT_DIR, 'tess-s0094-3-2_326.659583_-81.077222_90x90_astrocut.fits'),
		's67_south': os.path.join(TESSCUT_DIR, 'tess-s0067-2-4_303.115500_-55.356300_90x90_astrocut.fits'),
		's43_ecl': os.path.join(TESSCUT_DIR, 'tess-s0043-1-3_7.287433_4.721151_90x90_astrocut.fits'),
		's20_c12': os.path.join(TESSCUT_DIR, 'tess-s0020-1-2_102.686500_45.070800_90x90_astrocut.fits'),
		'sn2020ghq': os.path.join(FIGS_DIR, 'data', 'v1_tpf', 'sn2020ghq.fits'),
		'sn2020fqv': '/Users/rridden/Documents/work/data/tess/2020fqv.fits',
		'ftl': os.path.join(TESSCUT_DIR, 'tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'),
		'sn2020yzo': os.path.join(TESSCUT_DIR, 'tess-s0031-4-3_100.883958_-72.590369_90x90_astrocut.fits'),
	}

	corners, csize = tessellate_cut_corners_0based(n=8, overlap=10)
	fields_out = {}
	chips = set()
	for key, fp in tpf_map.items():
		info = extract_tpf_detector_origin(fp)
		x0, x1 = info['x0_0based'], info['x0_0based'] + info['nx']
		y0, y1 = info['y0_0based'], info['y0_0based'] + info['ny']
		ov_cuts = []
		for idx0 in range(len(corners)):
			cx0, cy0 = int(corners[idx0, 0]), int(corners[idx0, 1])
			ox = max(0, min(x1, cx0 + csize) - max(x0, cx0))
			oy = max(0, min(y1, cy0 + csize) - max(y0, cy0))
			if ox > 0 and oy > 0:
				ov_cuts.append(dict(cut_1based=idx0 + 1, corner_0based=[cx0, cy0], overlap_px=int(ox * oy), ox=int(ox), oy=int(oy)))
		ov_cuts.sort(key=lambda d: d['overlap_px'], reverse=True)
		info['overlapping_cuts_of64'] = ov_cuts
		fields_out[key] = info
		chips.add((info['camera'], info['ccd']))
		cut_str = ', '.join(f"Cut{c['cut_1based']}({c['ox']}x{c['oy']})" for c in ov_cuts)
		print(
			f"{key:10s} | S{info['sector']:03d} Cam{info['camera']}-CCD{info['ccd']} "
			f"0based_x=[{x0:4d},{x1:4d}) y=[{y0:4d},{y1:4d}) | {cut_str}",
			flush=True,
		)

	cam_donors = {}
	for cam in sorted({c[0] for c in chips}):
		ranked = rank_ozstar_donors_for_camera(cam)
		cam_donors[f'cam{cam}'] = ranked
		top_s = ', '.join(f"S{r['sector']:02d}(<25:{r['n_earth_lt25']},<35:{r['n_earth_lt35']},min:{r['min_earth_deg']}d)" for r in ranked[:10])
		print(f"\nCam {cam} top OzSTAR donors ({len(ranked)} sectors total): {top_s}", flush=True)

	out = dict(
		ozstar_sectors=OZSTAR_SECTORS,
		unique_chips=[list(c) for c in sorted(chips)],
		fields=fields_out,
		camera_donors=cam_donors,
	)
	with open(OUT_JSON, 'w') as fh:
		json.dump(out, fh, indent=2)
	print(f"\nsaved={OUT_JSON}", flush=True)


if __name__ == '__main__':
	main()

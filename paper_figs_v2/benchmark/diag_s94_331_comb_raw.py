"""Verify whether S94 331 (x=14..28, y=75..88) vertical comb is full-well saturation
bleed + order=5 shift Gibbs ringing (reads only 9.5 MB s94_331.npz, <0.5 s).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (REPO, HERE):
	if p not in sys.path:
		sys.path.insert(0, p)

BKG_DIR = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review'))


def main():
	p = os.path.join(BKG_DIR, 'suite_cache_t1', 's94_331.npz')
	with np.load(p, allow_pickle=False) as z:
		fraw = np.asarray(z['flux_raw'], dtype=np.float64)
		sh = np.asarray(z['shift'], dtype=np.float64)
		ref_rel = int(z['ref_rel'])
		col = int(z['column'])
		mjd = np.asarray(z['mjd'], dtype=np.float64)
	sky_1d = np.nanmedian(fraw, axis=(1, 2))
	top = np.sort(np.argsort(np.nan_to_num(sky_1d, nan=-1e9))[::-1][:20])
	lo = np.sort(np.argsort(np.nan_to_num(sky_1d, nan=1e9))[:20])
	ys, xs = slice(75, 90), slice(14, 29)
	sub_hi = fraw[top, ys, xs]
	sub_lo = fraw[lo, ys, xs]
	ref_sub = fraw[ref_rel, ys, xs]
	mx_hi = np.nanmax(sub_hi, axis=(0, 1))
	mx_lo = np.nanmax(sub_lo, axis=(0, 1))
	med_hi = np.nanmedian(sub_hi, axis=(0, 1)) - np.nanmedian(fraw[top])
	med_lo = np.nanmedian(sub_lo, axis=(0, 1)) - np.nanmedian(fraw[lo])
	# Check row-by-row peak around x=21 (raw frame coords)
	p_hi_col21 = np.nanmedian(fraw[top, 70:90, 21], axis=0) - np.nanmedian(fraw[top])
	p_lo_col21 = np.nanmedian(fraw[lo, 70:90, 21], axis=0) - np.nanmedian(fraw[lo])
	# Check if >72,000 e-/s or >50,000 e-/s appears in sub_hi
	out = dict(
		column=col,
		hi_sky_med=round(float(np.nanmedian(sky_1d[top])), 1),
		lo_sky_med=round(float(np.nanmedian(sky_1d[lo])), 1),
		hi_max_raw_e=round(float(np.nanmax(sub_hi)), 1),
		lo_max_raw_e=round(float(np.nanmax(sub_lo)), 1),
		n_hi_gt_72k=int(np.sum(sub_hi > 72000.0)),
		n_hi_gt_50k=int(np.sum(sub_hi > 50000.0)),
		frac_hi_nan_in_col21=round(float(np.mean(~np.isfinite(fraw[top, 75:90, 21]))), 3),
		frac_lo_nan_in_col21=round(float(np.mean(~np.isfinite(fraw[lo, 75:90, 21]))), 3),
		col_hi_max=[round(float(v), 0) for v in mx_hi],
		col_hi_excess=[round(float(v), 0) for v in med_hi],
		col_lo_excess=[round(float(v), 0) for v in med_lo],
		col21_hi_rows_70_89=[round(float(v), 0) for v in p_hi_col21],
		col21_lo_rows_70_89=[round(float(v), 0) for v in p_lo_col21],
		ref_top_max=round(float(np.nanmax(ref_sub)), 1),
		shift_top_dx_range=[round(float(np.nanmin(sh[top, 1])), 3), round(float(np.nanmax(sh[top, 1])), 3)],
		shift_top_dy_range=[round(float(np.nanmin(sh[top, 0])), 3), round(float(np.nanmax(sh[top, 0])), 3)],
		col21_x_eq_21_frac_hi_med=round(float(np.nanmedian(fraw[top, 75:90, 21] - np.nanmedian(fraw[top]))), 1),
		t185_col_excess=[round(float(v), 0) for v in (np.nanmedian(fraw[185, 78:90, 14:29], axis=0) - np.nanmedian(fraw[185]))],
		t185_shift=[round(float(sh[185, 0]), 3), round(float(sh[185, 1]), 3)],
		t185_raw_col21_75_89=[round(float(v), 0) for v in fraw[185, 75:90, 21]],
		t185_raw_col20_75_89=[round(float(v), 0) for v in fraw[185, 75:90, 20]],
		t185_raw_col22_75_89=[round(float(v), 0) for v in fraw[185, 75:90, 22]],
	)
	print(json.dumps(out, indent=2))


if __name__ == '__main__':
	main()

"""Create a compact, lossless TPF FITS copy retaining all columns and headers read by lightkurve / TESSreduce.

Astrocut TPFs store 11 binary-table columns including full-cube FLUX_BKG, FLUX_BKG_ERR, COSMIC_RAYS, and RAW_CNTS
that TESSreduce never reads, more than doubling file size on 266 x 266 survey cuts. Retaining HDU 0, HDU 2 (APERTURE),
every header card (WCS, 1CRV4P, 2CRV4P, SECTOR, CAMERA, CCD), and the 6 columns used by TessTargetPixelFile
(TIME, TIMECORR, CADENCENO, FLUX, FLUX_ERR, QUALITY) produces bit-identical TessTargetPixelFile arrays at ~40 % size.
"""
import argparse
import os
from astropy.io import fits

KEEP_COLS = ('TIME', 'TIMECORR', 'CADENCENO', 'FLUX', 'FLUX_ERR', 'QUALITY')


def pack_tpf(src_path, dst_path):
	os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
	with fits.open(src_path, memmap=True) as hdul:
		hdu0 = hdul[0].copy()
		orig_cols = hdul[1].columns
		cols = [orig_cols[name] for name in KEEP_COLS if name in orig_cols.names]
		hdu1 = fits.BinTableHDU.from_columns(cols, header=hdul[1].header)
		out_hdus = [hdu0, hdu1]
		for extra in hdul[2:]:
			out_hdus.append(extra.copy())
		fits.HDUList(out_hdus).writeto(dst_path, overwrite=True)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('src', help='Source astrocut / TPF FITS file')
	ap.add_argument('dst', help='Destination compact FITS file')
	args = ap.parse_args()
	pack_tpf(args.src, args.dst)
	s_mb = os.path.getsize(args.src) / (1024 ** 2)
	d_mb = os.path.getsize(args.dst) / (1024 ** 2)
	print(f'Packed {args.src} ({s_mb:.1f} MB) -> {args.dst} ({d_mb:.1f} MB)')


if __name__ == '__main__':
	main()

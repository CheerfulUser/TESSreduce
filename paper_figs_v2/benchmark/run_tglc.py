"""Run TGLC (Han & Brandt 2023) on the field of a TESSreduce cutout: a 90x90 cut centred on the TIC star nearest the
cutout centre, all light curves in the cut (get_all_lc), one sector. Run with the tglc venv:
  ~/venvs/tglc/bin/python run_tglc.py <ra> <dec> <sector> <out_dir>
"""
import sys
import time
import numpy as np
from astroquery.mast import Catalogs
from tglc.quick_lc import tglc_lc

ra, dec, sector, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cat = Catalogs.query_region(f'{ra} {dec}', radius=0.05, catalog='TIC')
cat = cat[(cat['Tmag'] < 13) & (cat['objType'] == 'STAR')]
d = np.hypot((np.asarray(cat['ra'], float) - ra) * np.cos(np.radians(dec)), np.asarray(cat['dec'], float) - dec)
tic = int(cat['ID'][np.argmin(d)])
print(f'centre TIC {tic} (Tmag {float(cat["Tmag"][np.argmin(d)]):.2f}, {d.min() * 3600:.0f} arcsec from the cutout centre)', flush=True)
t0 = time.perf_counter()
paths = tglc_lc(target=f'TIC {tic}', local_directory=out, size=90, save_aper=True, limit_mag=16, get_all_lc=True, sector=sector)
print(f'TGLC done in {time.perf_counter() - t0:.0f}s; {len(paths) if paths else 0} light curves', flush=True)

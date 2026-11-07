"""TIC stars (Tmag < 16.5, objType STAR) inside one TESSELLATE cut, for precision_cut.py. One MAST cone query
around the cut centre, then the cut WCS keeps sources inside the cut. Run on the ozstar login node.

Run: python make_tic_cut.py SECTOR CAM CCD CUT OUT_CSV"""
import sys
import numpy as np
from astroquery.mast import Catalogs
sys.path.insert(0, '/home/rridden/code/TESSELLATE/tessellate')
from localisation import CutWCS

DATA = '/fred/oz335/TESSdata'
sector, cam, ccd, cut = map(int, sys.argv[1:5])
out = sys.argv[5]
stem = f'{DATA}/Sector{sector}/Cam{cam}/Ccd{ccd}/Cut{cut}of64/sector{sector}_cam{cam}_ccd{ccd}_cut{cut}_of64'
ny, nx = np.load(f'{stem}_Ref.npy', mmap_mode='r').shape
w = CutWCS(DATA, sector, cam, ccd, cut=cut, n=8)
ra0, dec0 = w.all_pix2world(nx / 2, ny / 2, 0)
cat = Catalogs.query_region(f'{float(ra0)} {float(dec0)}', radius=0.75 * max(nx, ny) * 21 / 3600, catalog='TIC')
cat = cat[(cat['Tmag'] < 16.5) & (cat['objType'] == 'STAR')].to_pandas()
x, y = w.all_world2pix(cat.ra.values, cat.dec.values, 0)
cat = cat[(x >= 0) & (y >= 0) & (x < nx) & (y < ny)][['ID', 'ra', 'dec', 'Tmag']]
cat.to_csv(out, index=False)
print(f'cut {cut}: {len(cat)} TIC stars', flush=True)

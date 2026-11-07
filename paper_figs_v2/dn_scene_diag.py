"""Diagnose the diverged scene light curve of SDSS J122740.83+513925.0 (Sector 15): scene photometry with the automatic
neighbour/background selection against aperture photometry, the neighbours kept and their separations."""
import numpy as np
import tessreduce as tr
from neighbour_regression import gaia_csv

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
ra, dec = 186.9201047, 51.6569499
r = tr.tessreduce(ra=ra, dec=dec, sector=15, plot=False, verbose=0, calibrate=False,
                  catalogue_path=gaia_csv('dn_sdssj1227', ra, dec), vector_path=VEC)
x, y = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(ra, dec, 0)]
f_ap = r.diff_lc(phot_method='aperture', plot=False)[0][1]
f_sc, e_sc = r.scene_photometry(x, y, diff=True, snap='fixed')
print('target pixel (%.2f, %.2f); background order %d; %d neighbours kept' % (x, y, r._scene_bkg_order, len(r._scene_neighbours)))
for dx, dy in r._scene_neighbours:
    print('  neighbour at (%+.2f, %+.2f) px from the stamp centre, %.2f px from the target' % (
        dx, dy, np.hypot(dx - (x - round(x)), dy - (y - round(y)))))
for lab, f in (('aperture', f_ap), ('scene', f_sc)):
    print('%-8s median %9.1f e/s, 1-99%% %9.1f .. %9.1f' % (lab, np.nanmedian(f), *np.nanpercentile(f, [1, 99])))
f_nn, _ = r.scene_photometry(x, y, diff=True, snap='fixed', neighbours=False)
print('scene without neighbours: median %.1f, 1-99%% %.1f .. %.1f' % (np.nanmedian(f_nn), *np.nanpercentile(f_nn, [1, 99])))
cat = r._scene_neighbour_cat()
d = np.hypot(cat['x'].values - x, cat['y'].values - y)
o = np.argsort(d)[:6]
print('nearest catalogue sources (px, mag):', [(round(float(d[i]), 2), round(float(cat['mag'].values[i]), 2)) for i in o])

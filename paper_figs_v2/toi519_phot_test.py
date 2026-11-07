"""TOI-519 sector 61: where does TESSreduce lose transit depth and gain correlated noise relative to SPOC?
One reduction, several extractions with the reference added back, scored with the same depth/scatter
statistics as exoplanet_toi519.py."""
import json
import numpy as np
import tessreduce as tr
from exoplanet_toi519 import stats, TIC
from neighbour_regression import gaia_csv
from astroquery.mast import Catalogs

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'

if __name__ == '__main__':
    d = json.load(open('data/toi519_s61_stats.json'))
    P, t0, dur = d['period'], d['t0'], d['duration']
    ra, dec = d['ra'], d['dec']
    r = tr.tessreduce(ra=ra, dec=dec, sector=61, plot=False, verbose=0, calibrate=False,
                      catalogue_path=gaia_csv('toi519', ra, dec), vector_path=VEC, quality_bitmask='default')
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    n = r._scene_neighbour_cat()
    near = (np.abs(n.x - xi) <= 4) & (np.abs(n.y - yi) <= 4)
    print('target at %.2f %.2f; catalogue sources in 9x9 stamp: %d' % (xf, yf, near.sum()))
    for x_, y_, m_ in zip(n.x[near], n.y[near], n.mag[near]):
        print('   sep %.2f px  mag %.1f' % (np.hypot(x_ - xf, y_ - yf), m_))
    np.set_printoptions(linewidth=200, precision=0, suppress=True)
    print('ref 9x9:\n', r.ref[yi - 4:yi + 5, xi - 4:xi + 5])
    out = {}

    def report(lab, f):
        ok = np.isfinite(f)
        tt, ff = t[ok], f[ok] / np.nanmedian(f[ok])
        s = stats(tt, ff, P, t0, dur)
        out[lab] = s
        print('%-34s depth %.4f  rms %.4f  rms_1h %.4f  n_in %d' % (lab, s['depth'], s['rms'], s['rms_1h'], s['n_in']), flush=True)

    f, _ = r.scene_photometry(xf, yf, diff=False, snap='fixed')
    report('scene, ref added, all neighbours', f)
    f, _ = r.scene_photometry(xf, yf, diff=False, snap='fixed', neighbours=False)
    report('scene, ref added, no neighbours', f)
    fd, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    fr, _ = r.scene_photometry(xf, yf, diff=False, snap='fixed')
    report('scene diff + median static flux', fd + np.nanmedian(fr - fd))
    for ap in (3, 5):
        lc, _ = r.diff_lc(phot_method='aperture', diff=False, tar_ap=ap, plot=False)
        report('aperture %dx%d, ref added' % (ap, ap), lc[1])
    json.dump(out, open('data/toi519_s61_phot_test.json', 'w'), indent=1)

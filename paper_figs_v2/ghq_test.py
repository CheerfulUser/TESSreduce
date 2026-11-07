"""SN 2020ghq (sector 23): does the current TESSreduce fix the light curve? Current defaults ('default' quality mask,
refined shifts, control-selected neighbours) against the pre-session configuration, both against ISIS, in e/s."""
import os
import numpy as np
import lightkurve as lk
import tessreduce as tr
from neighbour_regression import gaia_csv

RA, DEC, SECTOR = 221.335125, 38.738419, 23
VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
TPF = 'data/v1_tpf/sn2020ghq.fits'
OUT = 'data/compare_v2'

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(TPF):
        lk.search_tesscut('%f %f' % (RA, DEC), sector=SECTOR).download(cutout_size=90, quality_bitmask='none').to_fits(TPF, overwrite=True)
    cat = gaia_csv('sn2020ghq', RA, DEC)
    res = {}
    for lab, kw, nbr in [('current', dict(quality_bitmask='default'), True),
                         ('pre-session', dict(quality_bitmask='hard', refine_shifts=False), False)]:
        r = tr.tessreduce(tpf=TPF, catalogue_path=cat, calibrate=False, plot=False, verbose=0, vector_path=VEC, **kw)
        xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
        f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed', neighbours=nbr)
        res[lab] = (r.mjd, f)
        print(lab, 'neighbours:', getattr(r, '_scene_neighbours', None) if nbr else 'off', flush=True)
        if lab == 'current':
            xi, yi = int(round(xf)), int(round(yf))
            np.savez(os.path.join(OUT, 'sn2020ghq_diag.npz'), t=r.mjd, f=f, bkg=np.nanmedian(r.bkg[:, yi - 4:yi + 5, xi - 4:xi + 5], (1, 2)),
                     shift=r.shift, e=r.residual_shifts(), ref=r.ref[yi - 6:yi + 7, xi - 6:xi + 7], xy=(xf, yf))
    np.savez(os.path.join(OUT, 'sn2020ghq.npz'), lc=np.array([res['current'][0], res['current'][1]]),
             lc_pre=np.array([res['pre-session'][0], res['pre-session'][1]]))
    print('saved')

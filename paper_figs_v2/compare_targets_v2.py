"""Current TESSreduce on the pipeline-comparison supernovae (offline Gaia, TESSVectors, 'default' quality mask).

Saves each light curve (with and without the background-leak correction) to data/compare_v2/<name>.npz and
prints pre-explosion scatter and slope in e/s.
"""
import os
import sys
import numpy as np
import tessreduce as tr
from pipeline_figs import BASELINE, SN_PANELS
from neighbour_regression import gaia_csv
from ref_gradient_test import TPF, CAT

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'compare_v2')
VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'


def stats(t, f, lo, hi):
    q = (t > lo) & (t < hi) & np.isfinite(f)
    p = np.polyfit(t[q], f[q], 1)
    return np.std(f[q]), np.std(f[q] - np.polyval(p, t[q])), p[0]


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name in sys.argv[1:] or [n for n, _ in SN_PANELS]:
        kw = dict(calibrate=False, plot=False, verbose=0, vector_path=VEC, quality_bitmask='default')
        if name == 'sn2020fqv':
            r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, **kw)
        else:
            d = np.load(os.path.join(HERE, 'data', name + '.npz'), allow_pickle=True)
            ra, dec, sector = float(d['ra']), float(d['dec']), int(d['sector'])
            r = tr.tessreduce(ra=ra, dec=dec, sector=sector, catalogue_path=gaia_csv(name, ra, dec), **kw)
        lc, _ = r.diff_lc(plot=False)
        lc_leak, _ = r.diff_lc(plot=False, bkg_leak=True)
        beta = r.bkg_leak_beta
        np.savez(os.path.join(OUT, name + '.npz'), lc=lc, lc_leak=lc_leak, beta=beta, shift=r.shift)
        lo, hi = BASELINE[name]
        a, b = stats(lc[0], lc[1], lo, hi), stats(lc_leak[0], lc_leak[1], lo, hi)
        print('neighbours selected:', [(round(a, 2), round(b, 2)) for a, b in getattr(r, '_scene_neighbours', [])])
        print('%-10s %4d finite | leak beta %+.4f +- %.4f | pre rms %.2f (detrended %.2f), slope %+.2f | with leak corr: %.2f (%.2f), %+.2f' % (
            name, np.isfinite(lc[1]).sum(), beta[0], beta[1], *a, *b), flush=True)

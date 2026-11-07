"""Which scene-neighbour rule fixes SN 2020yzo (bright star misfit spreading through 16 free neighbours) while
keeping SN 2020fqv's variable host nucleus deblended? Metrics: the known defects of each, against ISIS-flat
behaviour (zero), plus pre-explosion scatter."""
import sys
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from neighbour_regression import gaia_csv
from ref_gradient_test import TPF as FQV_TPF, CAT as FQV_CAT
from pipeline_figs import BASELINE

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'


def m(t, f, a, b):
    return np.nanmedian(f[(t > a) & (t < b)])


DEFECTS = {
    'sn2020yzo': lambda t, f: {'jump': m(t, f, 59164.9, 59165.6) - m(t, f, 59164.0, 59164.8),
                               'dip': m(t, f, 59149.4, 59150.3) - 0.5 * (m(t, f, 59148.5, 59149.3) + m(t, f, 59150.4, 59151.2))},
    'sn2020cdj': lambda t, f: {'slope': np.polyfit(t[(t > 58869) & (t < 58881) & np.isfinite(f)], f[(t > 58869) & (t < 58881) & np.isfinite(f)], 1)[0]},
    'sn2020adw': lambda t, f: {'slope': np.polyfit(t[(t > 58841) & (t < 58850) & np.isfinite(f)], f[(t > 58841) & (t < 58850) & np.isfinite(f)], 1)[0]},
    'sn2020fqv': lambda t, f: {'step': m(t, f, 58935.75, 58936.5) - m(t, f, 58934.6, 58935.45),
                               'o1slope': np.polyfit(t[(t > 58930) & (t < 58937) & np.isfinite(f)], f[(t > 58930) & (t < 58937) & np.isfinite(f)], 1)[0]},
}


def setup(name):
    kw = dict(calibrate=False, plot=False, verbose=0, vector_path=VEC, quality_bitmask='default')
    if name == 'sn2020fqv':
        return tr.tessreduce(tpf=FQV_TPF, catalogue_path=FQV_CAT, **kw)
    d = np.load('data/%s.npz' % name, allow_pickle=True)
    return tr.tessreduce(tpf='data/v1_tpf/%s.fits' % name, catalogue_path=gaia_csv(name, float(d['ra']), float(d['dec'])), **kw)


if __name__ == '__main__':
    name = sys.argv[1]
    r = setup(name)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    n = r._scene_neighbour_cat()
    sel = (np.abs(n.x - xi) <= 4) & (np.abs(n.y - yi) <= 4) & (np.hypot(n.x - xf, n.y - yf) > 0.5)
    nbx, nby, nbm = n.x[sel].values - xi, n.y[sel].values - yi, n.mag[sel].values
    cut = r.flux[:, yi - 4:yi + 5, xi - 4:xi + 5]
    core = np.zeros((9, 9), bool)
    core[3:6, 3:6] = True
    lo, hi = BASELINE[name]
    texp = np.nanmedian(np.diff(t)) * 86400 * 0.8

    def fit(nb_idx, size=9, weight=False):
        h = size // 2
        keep = (np.abs(nbx) <= h) & (np.abs(nby) <= h)
        nb_idx = np.asarray(nb_idx, int)
        nb_idx = nb_idx[keep[nb_idx]]
        nb = list(zip(nbx[nb_idx], nby[nb_idx]))
        A, info = sp.build_design_matrix(prf, (size - 1) / 2, (xf - xi, yf - yi), nb, size, poly_order=2)
        c = r.flux[:, yi - h:yi + h + 1, xi - h:xi + h + 1]
        D = c.reshape(len(t), -1)
        g = np.isfinite(D[np.isfinite(D).any(1)]).all(0)
        live = np.isfinite(D[:, g]).all(1)
        co = np.linalg.lstsq(A[g], D[live][:, g].T, rcond=None)[0]
        if not weight:
            f = np.full(len(t), np.nan)
            f[live] = co[0]
            return f
        R = D[live][:, g] - (A[g] @ co).T
        sig = 1.4826 * np.median(np.abs(R - np.median(R, 0)), 0)   # each pixel's own robust scatter in time
        w = 1 / sig
        co = np.linalg.lstsq(A[g] * w[:, None], (D[live][:, g] * w).T, rcond=None)[0]
        f = np.full(len(t), np.nan)
        f[live] = co[0]
        return f

    allnb = np.arange(len(nbx))
    sep = np.hypot(nbx - (xf - xi), nby - (yf - yi))
    variants = {}
    for wt in (False, True):
        for lab, idx in (('no neighbours', allnb[:0]), ('all free', allnb)):
            variants['9x9 %s%s' % (lab, ', empirical weights' if wt else '')] = dict(nb_idx=idx, weight=wt)
    print('%s: %d neighbours in stamp' % (name, len(nbx)))
    for k in np.argsort(sep):
        print('   sep %.2f px  mag %.1f  (dx %+.2f, dy %+.2f)' % (sep[k], nbm[k], nbx[k] - (xf - xi), nby[k] - (yf - yi)))
    for lab, kw in variants.items():
        f = fit(**kw)
        q = (t > lo) & (t < hi) & np.isfinite(f)
        dfx = DEFECTS[name](t, f)
        print('%-28s %s  pre rms %.2f  peak %.0f' % (lab, '  '.join('%s %+6.2f' % kv for kv in dfx.items()), np.std(f[q]),
                                                   np.nanpercentile(f, 99) - np.nanmedian(f[q])), flush=True)

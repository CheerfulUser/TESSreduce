"""Supernovae: does the TOI-519 winner (scene photometry, constant background, sky flat) carry over?

Per target: polynomial vs constant scene background, and the per-pixel sky flat (difference flux regressed on the
local sky change). The sky flat could absorb a slow SN rise that correlates with the sky trend, so a guarded version
removes from delta its projection onto the target PRF (and its derivatives), leaving the target's fitted flux
untouched to first order. Scored on pre-SN scatter/slope, known defects, and SN amplitude relative to ISIS."""
import os
import sys
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from neighbour_regression import gaia_csv
from ref_gradient_test import TPF as FQV_TPF, CAT as FQV_CAT
from pipeline_figs import BASELINE, isis_lc, pre_zero
from neighbour_rule_test import DEFECTS

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
COORD = {'sn2020ghq': (221.335125, 38.738419)}


def setup(name):
    kw = dict(calibrate=False, plot=False, verbose=0, vector_path=VEC, quality_bitmask='default')
    if name == 'sn2020fqv':
        r = tr.tessreduce(tpf=FQV_TPF, catalogue_path=FQV_CAT, **kw)
        r._tpf_path = FQV_TPF
        return r
    if name in COORD:
        ra, dec = COORD[name]
    else:
        d = np.load('data/%s.npz' % name, allow_pickle=True)
        ra, dec = float(d['ra']), float(d['dec'])
    path = 'data/v1_tpf/%s.fits' % name
    r = tr.tessreduce(tpf=path, catalogue_path=gaia_csv(name, ra, dec), **kw)
    r._tpf_path = path
    return r


def sky_flat(r, xi, yi, guard_cols=None):
    t = r.mjd
    B = np.nanmedian(r.bkg[:, yi - 7:yi + 8, xi - 7:xi + 8], (1, 2))
    dB = B - np.nanmedian(B[np.abs(t - t[r.ref_ind]) < r._ref_time_window])
    live = np.isfinite(dB) & np.isfinite(r.flux).all((1, 2))
    delta = np.einsum('t,tij->ij', dB[live], r.flux[live]) / np.sum(dB[live] ** 2)
    if guard_cols is not None:
        h = 4
        s = np.s_[yi - h:yi + h + 1, xi - h:xi + h + 1]
        G = guard_cols
        dv = delta[s].ravel()
        dv = dv - G @ np.linalg.lstsq(G, dv, rcond=None)[0]
        delta = delta.copy()
        delta[s] = dv.reshape(2 * h + 1, 2 * h + 1)
    return r.flux - dB[:, None, None] * delta[None]


if __name__ == '__main__':
    names = sys.argv[1:] or ['sn2020cdj', 'sn2020adw', 'sn2020yzo', 'sn2020fqv', 'sn2020ghq']
    for name in names:
        r = setup(name)
        t = r.mjd
        xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
        xi, yi = int(round(xf)), int(round(yf))
        col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
        row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
        prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
        A, _ = sp.build_design_matrix(prf, 4.0, (xf - xi, yf - yi), [], 9, poly_order=0)
        guard = A[:, :3]          # target PRF and its x/y derivatives
        lo, hi = BASELINE[name]
        ti, fi = isis_lc(name)
        fi = pre_zero(ti, fi, lo, hi)
        amp_isis = np.nanpercentile(fi, 99)
        orig = r.flux
        variants = [('poly 2', orig, 2), ('constant', orig, 0), ('constant + sky flat', sky_flat(r, xi, yi), 0),
                    ('constant + guarded sky flat', sky_flat(r, xi, yi, guard), 0)]
        out = {}
        for lab, cube, po in variants:
            r.flux = cube
            f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed', bkg_poly_order=po)
            r.flux = orig
            f = pre_zero(t, f, lo, hi)
            q = (t > lo) & (t < hi) & np.isfinite(f)
            p = np.polyfit(t[q], f[q], 1)
            extra = DEFECTS.get(name, lambda *_: {})(t, f) if name in ('sn2020yzo', 'sn2020fqv') else {}
            print('%-10s %-28s pre rms %5.2f  slope %+5.2f  amp/ISIS %.3f  %s' % (
                name, lab, np.std(f[q] - np.polyval(p, t[q])), p[0], np.nanpercentile(f, 99) / amp_isis,
                '  '.join('%s %+6.2f' % kv for kv in extra.items())), flush=True)
            out[lab.replace(' ', '_').replace('+', 'and')] = f
        np.savez('data/compare_v2/%s_bkgvariants.npz' % name, t=t, **out)

"""Gaia three-band composite for the TESS band, in the form calibrimbore uses for PS1/SkyMapper:
    f_TESS = (a f_BP + b f_G + c f_RP) (f_BP / f_RP)^d,   fluxes on a zeropoint-25 AB scale,
fitted to synthetic photometry with 3-sigma clipping and compared with G_RP (AB) used alone.
calibrimbore's own Gaia system is disabled (gaia_bands is commented out in bill.py), so the synthetic photometry
and the fit are done here with the same bands (calibrimbore data/gaia_bands) and TESS response (examples/tess.dat).
Spectra: Calspec (mostly hot stars) and the 49 Castelli-Kurucz models shipped with calibrimbore (3500-39000 K),
which reach the red colours of typical TESS calibration stars."""
import os
import numpy as np
np.alltrue = np.all
np.sometrue = np.any
np.product = np.prod
np.trapz = getattr(np, 'trapz', np.trapezoid)
import pysynphot as S
from glob import glob
from scipy.optimize import minimize
from astropy.stats import sigma_clip

CB = '/Users/rridden/Documents/work/code/calibrimbore'
TESS = S.ArrayBandpass(*np.loadtxt(f'{CB}/examples/tess.dat')[:, :2].T)
BANDS = {k: S.ArrayBandpass(*np.loadtxt(f'{CB}/calibrimbore/data/gaia_bands/gaia3_{k}.dat')[:, :2].T) for k in 'bgr'}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'gaia_composite.npz')


def abmag(sp, band):
    return S.Observation(sp, band, binset=band.wave, force='extrap').effstim('abmag')


def library(folder):
    rows = []
    for f in sorted(glob(f'{folder}/*.dat')):
        w, fl = np.loadtxt(f, skiprows=1, usecols=(0, 1)).T
        ok = fl > 0
        if w[ok].min() > 3300 or w[ok].max() < TESS.wave.max():
            continue
        sp = S.ArraySpectrum(w[ok], fl[ok], fluxunits='flam')
        rows.append([abmag(sp, TESS), abmag(sp, BANDS['b']), abmag(sp, BANDS['g']), abmag(sp, BANDS['r'])])
    return np.array(rows)


def comp_mag(c, bp, g, rp):
    f = lambda m: 10 ** (-0.4 * (m - 25))
    return -2.5 * np.log10((c[0] * f(bp) + c[1] * f(g) + c[2] * f(rp)) * (f(bp) / f(rp)) ** c[3]) + 25


def fit(m):
    t, bp, g, rp = m.T
    keep = np.ones(len(t), bool)
    c = np.array([0.0, 0.0, 1.0, 0.0])
    for _ in range(5):
        res = minimize(lambda c: np.sum((t[keep] - comp_mag(c, bp[keep], g[keep], rp[keep])) ** 2), c,
                       bounds=[(0, 2), (0, 2), (0, 2), (-1, 1)])
        c = res.x
        new = ~sigma_clip(t - comp_mag(c, bp, g, rp), sigma=3).mask
        if (new == keep).all():
            break
        keep = new
    return c, keep


if __name__ == '__main__':
    cal = library(f'{CB}/calibrimbore/data/calspec')
    ck = library(f'{CB}/calibrimbore/data/ckmodel')
    m = np.vstack([cal, ck])
    src = np.r_[np.zeros(len(cal)), np.ones(len(ck))]
    t, bp, g, rp = m.T
    bprp = bp - rp
    c, keep = fit(m)
    res_comp = (t - comp_mag(c, bp, g, rp)) * 1e3
    res_rp = (t - rp) * 1e3
    print('spectra: %d Calspec + %d Castelli-Kurucz, BP-RP %.2f to %.2f; %d clipped' % (
        len(cal), len(ck), bprp.min(), bprp.max(), (~keep).sum()))
    print('composite: f_TESS = (%.4f f_BP + %.4f f_G + %.4f f_RP)(f_BP/f_RP)^%.4f' % tuple(c))
    for lab, r in (('composite', res_comp), ('G_RP alone', res_rp)):
        print('%-11s residual rms %.1f mmag (kept), median %+.1f' % (lab, np.std(r[keep]), np.median(r[keep])))
    for lo, hi in ((-1, 0.0), (0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.5)):
        q = keep & (bprp >= lo) & (bprp < hi)
        if q.sum():
            print('  BP-RP %+.1f to %+.1f: n=%3d  composite %+6.1f  G_RP %+6.1f mmag' % (
                lo, hi, q.sum(), np.median(res_comp[q]), np.median(res_rp[q])))
    np.savez(OUT, mags=m, src=src, coeff=c, keep=keep)

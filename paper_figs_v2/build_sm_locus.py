"""Build an empirical SkyMapper (r-i, g-r) stellar locus to replace the synthetic tessreduce/SMspline.txt.

Stars come from high-latitude, low-reddening southern fields (none of them used in
slr_dust_check.py, which validates the result). Each field is dereddened with SFD11
and the SkyMapper extinction vectors in tessreduce/R_load.py, then the locus is the
running median g-r in r-i bins. Blueward of the empirical range the old synthetic
spline is kept, offset to join continuously.
"""
import os
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, Angle
from astroquery.ipac.irsa.irsa_dust import IrsaDust
from scipy.signal import savgol_filter
from tessreduce.catalog_tools import _get_skymapper
from tessreduce.R_load import R_val

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'sm_locus')
OLD = '/Users/rridden/Documents/work/code/tess/tessreduce/tessreduce/SMspline.txt'
TRAIN = [(240, -60), (270, -50), (300, -60), (200, -55), (260, -35), (290, -40), (220, -45), (310, -45)]
RADIUS = 1.0  # deg
BIN = 0.025
MIN_N = 15


def field_stars(l, b):
    c = SkyCoord(l=l, b=b, unit='deg', frame='galactic').icrs
    path = os.path.join(OUT, f'sm_l{l}_b{b}.csv')
    if not os.path.exists(path):
        cat = _get_skymapper(c, Angle(RADIUS, 'deg'))
        cat.to_csv(path, index=False)
    cat = pd.read_csv(path)
    ebv = float(IrsaDust.get_query_table(c, section='ebv')['ext SandF mean'][0])
    good = ((cat.e_gmag < 0.03) & (cat.e_rmag < 0.03) & (cat.e_imag < 0.03)
            & (cat.rmag > 12) & (cat.rmag < 17.5) & np.isfinite(cat.gmag + cat.rmag + cat.imag))
    cat = cat[good]
    gr = (cat.gmag - cat.rmag).values
    R = {k: R_val(k, gr=gr, ext=ebv, system='skymapper')[0] for k in 'gri'}
    ri0 = (cat.rmag - cat.imag).values - ebv * (R['r'] - R['i'])
    gr0 = gr - ebv * (R['g'] - R['r'])
    print(f'l={l} b={b}: E(B-V)_SFD11={ebv:.3f}, {len(cat)} stars', flush=True)
    return ri0, gr0, ebv


def main():
    os.makedirs(OUT, exist_ok=True)
    ri, gr, ebvs = [], [], []
    for l, b in TRAIN:
        x, y, e = field_stars(l, b)
        ri.append(x); gr.append(y); ebvs.append(e)
    ri = np.concatenate(ri); gr = np.concatenate(gr)

    edges = np.arange(-0.5, 2.0 + BIN, BIN)
    centres, med, n = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (ri >= lo) & (ri < hi)
        if s.sum() >= MIN_N:
            centres.append(0.5 * (lo + hi)); med.append(np.median(gr[s])); n.append(s.sum())
    centres, med = np.array(centres), np.array(med)
    smooth = savgol_filter(med, 9, 2)

    old = np.loadtxt(OLD)
    x_new = np.linspace(centres[0], centres[-1], 400)
    y_new = np.interp(x_new, centres, smooth)
    blue = old[:, 0] < centres[0]
    offset = y_new[0] - np.interp(centres[0], old[:, 0], old[:, 1])
    locus = np.vstack([np.c_[old[blue, 0], old[blue, 1] + offset], np.c_[x_new, y_new]])

    np.savetxt(os.path.join(OUT, 'SMspline_empirical.txt'), locus)
    pd.DataFrame(dict(ri=centres, gr_median=med, gr_smooth=smooth, n=n)).to_csv(
        os.path.join(OUT, 'sm_locus_bins.csv'), index=False)
    np.savez(os.path.join(OUT, 'train_stars.npz'), ri=ri, gr=gr, ebv=np.array(ebvs))
    print(f'{len(ri)} stars; empirical locus r-i {centres[0]:.3f}..{centres[-1]:.3f}; '
          f'blue-end offset to old spline {offset:+.3f}')


if __name__ == '__main__':
    main()

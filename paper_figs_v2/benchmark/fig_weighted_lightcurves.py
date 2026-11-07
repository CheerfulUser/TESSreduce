"""Figure: example stellar light curves from the yzo field with the previous (unweighted) and the new (weighted)
scene fit and the 3x3 aperture: three isolated stars (bright, medium, faint), full sector and a 2-day zoom, points
only. usage: python3 -u fig_weighted_lightcurves.py <tpf.fits>
"""
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import shift as nd_shift

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
sys.path.insert(0, HERE)
from eval_reduction import precision, VEC  # noqa: E402
from e12_pipeline_scaling import aperture  # noqa: E402
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402
from tessreduce import scene_photom as sp  # noqa: E402
matplotlib.use('Agg', force=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'text.usetex': False})

tpf = sys.argv[1]
OUT = os.path.join(FIGS, 'data', 'benchmark', 'eval', 'yzo', 'figs')
tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv('yzo', float(tess.ra), float(tess.dec))
tess.reduce()
t = np.asarray(tess.mjd, float)
w = pd.read_csv(os.path.join(FIGS, 'data', 'benchmark', 'eval', 'yzo', 'speed1', 'e13_stars_ridge1_w.csv'))
picks = [w.iloc[(w.mag - m).abs().argmin()] for m in (9.0, 11.5, 13.5)]
S = np.asarray(tess.shift, float)
S[~np.isfinite(S)] = 0
raw = np.asarray(tess.flux_raw, float) / tess.qe
bkg_back = np.array([nd_shift(np.nan_to_num(tess.bkg[i]), [-S[i, 0], -S[i, 1]], mode='nearest', order=3) for i in range(len(t))])
sub = raw - bkg_back

fig, axes = plt.subplots(3, 2, figsize=(11, 8), gridspec_kw=dict(width_ratios=[2.2, 1]))
for row, st in zip(axes, picks):
    x, y = float(st.x), float(st.y)
    curves = {}
    for flag, name in ((False, 'unweighted (previous)'), (True, 'weighted (new)')):
        tess._scene_pixel_err = flag
        f, _ = tess.scene_photometry(x, y, diff=False, snap='fixed', neighbours=False, bkg_poly_order=2)
        curves[name] = np.asarray(f, float)
    tess._scene_pixel_err = True
    xr, yr = x - S[:, 1], y - S[:, 0]
    curves['3x3 aperture'] = np.array([aperture(sub[i:i + 1], xr[i], yr[i], 1)[0] for i in range(len(t))])
    offs = 0.0
    for (name, f), c in zip(curves.items(), ('grey', 'k', 'tab:orange')):
        fn = f / np.nanmedian(f)
        p = precision(t, f)
        for ax, zoom in zip(row, (False, True)):
            ax.plot(t - t[0], fn + offs, '.', ms=2 if not zoom else 4, color=c, label=f'{name}: {p:.0f} ppm/h' if not zoom else None)
        offs += 0.01 if st.mag < 12 else 0.05
    row[0].set_ylabel('Normalised flux (offset)')
    row[0].set_title(f'G_RP = {st.mag:.2f}', loc='left')
    row[0].legend(fontsize=7, loc='upper left', ncol=3)
    row[1].set_xlim(10, 12)
    row[1].set_title('2-day zoom', loc='left')
for ax in axes[-1]:
    ax.set_xlabel('Days since sector start')
fig.tight_layout()
path = os.path.join(OUT, 'weighted_lightcurves.png')
fig.savefig(path, dpi=150)
print('saved', path)
os.system(f'open {path}')

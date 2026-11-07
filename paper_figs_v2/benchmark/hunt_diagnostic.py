"""Why does the per-frame source hunt (helpers.par_psf_source_mask) miss injected 20-300 count sources?

Inject a constant 300-count source at a blank position, reduce, and run the hunt on the difference frames with the
pipeline's own inputs: report the clipped statistics and threshold, the peak of the injected source, what StarFinder
returns, and the same with NaNs replaced.

usage: python3 -u hunt_diagnostic.py <tpf.fits> <label>
"""
import io
import sys
import contextlib
from copy import deepcopy

import numpy as np
import pandas as pd
from astropy.stats import sigma_clipped_stats
from photutils.detection import StarFinder

sys.path.insert(0, '.')
from inject_uncatalogued import make_tess, prf_at, render, parse_kw  # noqa: E402
from eval_reduction import empty_positions  # noqa: E402
from tessreduce.helpers import par_psf_source_mask  # noqa: E402

tpf, label = sys.argv[1:3]
tess = make_tess(tpf, label, {})
gaia = pd.read_csv(tess._catalogue_path)
tess.get_ref()
pos = empty_positions(tess, gaia)
x, y = pos[len(pos) // 2]
ny, nx = tess.ref.shape
prf0 = prf_at(tess, nx / 2, ny / 2)
inj = make_tess(tpf, label, {})
add = np.zeros_like(inj.flux)
for t in range(len(add)):
    add[t] = 300.0 * render(prf0, x, y, (ny, nx))
inj.flux = inj.flux + add
inj.flux_raw = inj.flux_raw + add
with contextlib.redirect_stdout(io.StringIO()):
    inj.reduce()
print(f'injected 300 counts at ({x}, {y}); PRF peak fraction {render(prf0, x, y, (ny, ny)).max():.3f}')
data = inj._flux_aligned - inj.ref
prf = inj.prf
xi, yi = int(round(x)), int(round(y))
for t in (100, 1000, 2000, 3000):
    frame = data[t]
    mean, med, std = sigma_clipped_stats(frame, sigma=3.0)
    peak = np.nanmax(frame[yi - 1:yi + 2, xi - 1:xi + 2])
    print(f'frame {t}: NaNs {np.isnan(frame).sum()}, clipped med {med:.2f} std {std:.2f}; injected peak {peak:.1f} '
          f'= {(peak - med) / std:.1f} sigma')
    for sig in (5, 3):
        m = par_psf_source_mask(frame, prf, sig)
        finder = StarFinder(med + sig * std, kernel=prf, exclude_border=False)
        res = finder.find_stars(deepcopy(frame))
        n = 0 if res is None else len(res)
        near = 0
        if res is not None:
            near = int(np.sum(np.hypot(res['xcentroid'].value - x, res['ycentroid'].value - y) < 2))
        res0 = finder.find_stars(np.nan_to_num(frame))
        n0 = 0 if res0 is None else len(res0)
        near0 = 0 if res0 is None else int(np.sum(np.hypot(res0['xcentroid'].value - x, res0['ycentroid'].value - y) < 2))
        print(f'   sigma {sig}: StarFinder {n} sources ({near} at the injection), masked at injection: {m[yi, xi] == 0};'
              f' with NaN->0: {n0} sources ({near0} at the injection)')

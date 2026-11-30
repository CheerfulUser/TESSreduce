"""TOI-519: how much does each catalogue neighbour actually contribute to the target's PSF-weighted flux?

For a PRF-fit of the target, a neighbour's leak into the target amplitude (ignoring that it is modelled) is
F_n * sum(P_n P_t) / sum(P_t^2) with P the local TESS PRF at each source's sub-pixel position in the 9x9 stamp.
Reported as a fraction of the target's flux F_t, using the catalogue TESS-band magnitudes."""
import json
import numpy as np
import pandas as pd
import lightkurve as lk
from astropy.wcs import WCS
from tessreduce import scene_photom as sp
from tessreduce.catalog_tools import external_load_cat

if __name__ == '__main__':
    d = json.load(open('data/toi519_s61_stats.json'))
    tpf = lk.search_tesscut('%f %f' % (d['ra'], d['dec']), sector=61).download(cutout_size=90, quality_bitmask='none')
    w = tpf.wcs
    cat = external_load_cat('data/neighbour_regression/gaia_toi519.csv', 21)
    x, y = w.all_world2pix(cat.ra, cat.dec, 0)
    tx, ty = [float(np.ravel(v)[0]) for v in w.all_world2pix(d['ra'], d['dec'], 0)]
    xi, yi = int(round(tx)), int(round(ty))
    col = int(np.clip(tpf.column + xi, 45, 2090))
    row = int(np.clip(tpf.row + yi, 10, 2040))
    prf = sp._prf_cache(tpf.camera, tpf.ccd, 61, col, row, None)
    # PRFs on a 15x15 grid so sources up to 7 px away are inside it; overlap only over the 9x9 fit stamp
    size, fit = 15, 9
    inner = np.zeros((size, size), bool)
    inner[3:12, 3:12] = True
    inner = inner.ravel()
    pt = sp.prf_column(prf, 7.0, tx - xi, ty - yi, size)
    sep = np.hypot(x - tx, y - ty)
    tgt = np.argmin(sep)
    mt = cat.mag.values[tgt]
    # sanity: the PRF must be normalised the same way wherever the source sits on the grid
    print('PRF sums: target %.3f, source 3 px off %.3f, 6 px off %.3f' % (pt.sum(), sp.prf_column(prf, 7.0, 3.0, 0.0, size).sum(), sp.prf_column(prf, 7.0, 6.0, 0.0, size).sum()))
    rows = []
    for k in np.where((np.abs(x - xi) <= 7) & (np.abs(y - yi) <= 7) & (np.arange(len(x)) != tgt))[0]:
        pn = sp.prf_column(prf, 7.0, x[k] - xi, y[k] - yi, size)
        ratio = 10 ** (-0.4 * (cat.mag.values[k] - mt))
        leak = ratio * np.sum((pn * pt)[inner]) / np.sum((pt * pt)[inner])
        rows.append((sep[k], cat.mag.values[k], ratio, leak))
    df = pd.DataFrame(rows, columns=['sep_px', 'mag', 'flux_ratio', 'leak_frac']).sort_values('leak_frac', ascending=False)
    df['cumulative'] = df.leak_frac.cumsum()
    print('target mag %.2f (sep %.2f px from TIC position); %d neighbours within 7 px' % (mt, sep[tgt], len(df)))
    print('total leak into target amplitude: %.3f of target flux -> depth diluted by %.3f' % (df.leak_frac.sum(), 1 / (1 + df.leak_frac.sum())))
    print(df.head(15).round(4).to_string(index=False))
    for f in (0.01, 0.001):
        print('neighbours each leaking > %.1f%%: %d, together %.3f' % (100 * f, (df.leak_frac > f).sum(), df.leak_frac[df.leak_frac > f].sum()))
    df.to_csv('data/toi519_contamination.csv', index=False)

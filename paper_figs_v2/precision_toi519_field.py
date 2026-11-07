"""Photometric precision vs TESS magnitude (the standard TESS pipeline-paper figure) for the TOI-519 sector 61
cutout: every TIC star in the cutout extracted with TESSreduce exactly as TOI-519 (diff_lc(diff=False), catalogue
scene model), plus the TESS-SPOC and QLP light curves of the same stars where published.

Precision = robust (1.4826 MAD) scatter of the 1-h binned light curve after dividing by a 12-h running median,
in ppm, computed identically for every light curve."""
import json
import os
import numpy as np
import lightkurve as lk
import tessreduce as tr
from scipy.ndimage import median_filter
from astroquery.mast import Catalogs
from neighbour_regression import gaia_csv
from exoplanet_toi519 import VEC

SECTOR = 61
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
TMAG_MAX = 16.5
EDGE = 6
N_FAINT = 200


def precision(t, f):
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok] / np.nanmedian(f[ok])
    if len(t) < 100:
        return np.nan
    dt = np.median(np.diff(t))
    trend = median_filter(f, size=max(int(round(0.5 / dt)) | 1, 3), mode='nearest')
    r = f / trend
    edges = np.arange(t.min(), t.max() + 1 / 24, 1 / 24)
    i = np.digitize(t, edges)
    rb = np.array([np.mean(r[i == k]) for k in np.unique(i) if (i == k).sum() >= 0.5 / 24 / dt])
    return 1e6 * 1.4826 * np.median(np.abs(rb - np.median(rb)))


def published(tic, author):
    try:
        s = lk.search_lightcurve(f'TIC {tic}', author=author, sector=SECTOR)
        if len(s) == 0:
            return np.nan
        kw = dict(flux_column='pdcsap_flux', quality_bitmask='default') if author == 'TESS-SPOC' else {}
        lc = s[0].download(**kw).remove_nans()
        return precision(np.asarray(lc.time.value, float), np.asarray(lc.flux.value, float))
    except Exception as err:
        print('  %s TIC %s: %s' % (author, tic, str(err).splitlines()[0]), flush=True)
        return np.nan


if __name__ == '__main__':
    st = json.load(open(os.path.join(OUT, 'toi519_s61_stats.json')))
    ra0, dec0 = st['ra'], st['dec']
    r = tr.tessreduce(ra=ra0, dec=dec0, sector=SECTOR, plot=False, verbose=0, calibrate=False,
                      catalogue_path=gaia_csv('toi519', ra0, dec0), vector_path=VEC, quality_bitmask='default')
    ny, nx = r.ref.shape
    cat = Catalogs.query_region(f'{ra0} {dec0}', radius=0.75 * nx * 21 / 3600, catalog='TIC')
    cat = cat[(cat['Tmag'] < TMAG_MAX) & (cat['objType'] == 'STAR')]
    x, y = r.wcs.all_world2pix(np.asarray(cat['ra'], float), np.asarray(cat['dec'], float), 0)
    inside = (x > EDGE) & (y > EDGE) & (x < nx - EDGE - 1) & (y < ny - EDGE - 1)
    cat, x, y = cat[inside], x[inside], y[inside]
    print('%d TIC stars with Tmag < %.1f inside the cutout' % (len(cat), TMAG_MAX), flush=True)
    # every star where published pipeline products exist (T < 13.5), plus N_FAINT fainter stars evenly spaced in
    # magnitude, processed brightest first; stars already measured are reused
    tm = np.asarray(cat['Tmag'], float)
    faint = np.where(tm >= 13.5)[0]
    faint = faint[np.argsort(tm[faint])][np.unique(np.linspace(0, len(faint) - 1, N_FAINT).round().astype(int))]
    keep = np.r_[np.where(tm < 13.5)[0], faint]
    keep = keep[np.argsort(tm[keep])]
    cat, x, y = cat[keep], x[keep], y[keep]
    print('%d stars selected (%d with T < 13.5)' % (len(cat), (tm < 13.5).sum()), flush=True)
    path = os.path.join(OUT, 'precision_toi519_s61.json')
    rows = json.load(open(path)) if os.path.exists(path) else []
    done = {r_['tic'] for r_ in rows}
    for j, c in enumerate(cat):
        if int(c['ID']) in done:
            continue
        try:
            lc, _ = r.diff_lc(diff=False, ra=float(c['ra']), dec=float(c['dec']), plot=False)
            p_tr = precision(np.asarray(lc[0], float), np.asarray(lc[1], float))
        except Exception as err:
            print('  TESSreduce TIC %s: %s' % (c['ID'], str(err).splitlines()[0]), flush=True)
            p_tr = np.nan
        row = dict(tic=int(c['ID']), tmag=float(c['Tmag']), x=float(x[j]), y=float(y[j]), tessreduce=p_tr,
                   tess_spoc=published(c['ID'], 'TESS-SPOC'), qlp=published(c['ID'], 'QLP'))
        rows.append(row)
        print('%3d/%d TIC %10d T=%5.2f  TESSreduce %8.0f  TESS-SPOC %8.0f  QLP %8.0f ppm' % (
            j + 1, len(cat), row['tic'], row['tmag'], row['tessreduce'], row['tess_spoc'], row['qlp']), flush=True)
        with open(path, 'w') as fh:
            json.dump(rows, fh, indent=1)

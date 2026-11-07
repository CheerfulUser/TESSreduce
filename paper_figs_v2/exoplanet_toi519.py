"""TOI-519 (TIC 218795833, T=14.4): TESSreduce FFI photometry vs SPOC 2-min and every published FFI light curve.

Full TESSreduce reduction, then the target is extracted with the reference added back
(diff_lc(diff=False)) so the light curve carries the stellar flux. Period and epoch come from
BLS on the SPOC 2-min light curve; depths and out-of-transit scatter are measured identically
for every light curve.
"""
import os
import sys
import json
import numpy as np
import lightkurve as lk
import tessreduce as tr
from astropy.timeseries import BoxLeastSquares
from astroquery.mast import Catalogs
from neighbour_regression import gaia_csv

TIC = 218795833
SECTOR = int(sys.argv[1]) if len(sys.argv) > 1 else 61
HLSP = ['TESS-SPOC', 'TGLC', 'GSFC-ELEANOR-LITE', 'QLP', 'T16']
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'


def published(author, exptime=None):
    r = lk.search_lightcurve(f'TIC {TIC}', author=author, sector=SECTOR, exptime=exptime)
    if len(r) == 0:
        return None
    # the SPOC readers take a quality mask; the generic HLSP reader does not
    kw = dict(flux_column='pdcsap_flux', quality_bitmask='default') if author in ('SPOC', 'TESS-SPOC') else {}
    lc = r[0].download(**kw).remove_nans()
    f = np.asarray(lc.flux.value, dtype=float)
    return np.asarray(lc.time.value, dtype=float) + 56999.5, f / np.nanmedian(f)


def bin_to(t, f, width):
    edges = np.arange(t.min(), t.max() + width, width)
    i = np.digitize(t, edges)
    tb = np.array([t[i == k].mean() for k in np.unique(i) if (i == k).sum() > 0])
    fb = np.array([np.nanmean(f[i == k]) for k in np.unique(i) if (i == k).sum() > 0])
    return tb, fb


def stats(t, f, period, t0, dur):
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    intr = np.abs(phase) < 0.3 * dur
    oot = np.abs(phase) > 1.5 * dur
    depth = 1 - np.nanmedian(f[intr]) / np.nanmedian(f[oot])
    rms = 1.4826 * np.nanmedian(np.abs(f[oot] - np.nanmedian(f[oot])))
    tb, fb = bin_to(t[oot], f[oot], 1 / 24)
    rms_1h = 1.4826 * np.nanmedian(np.abs(fb - np.nanmedian(fb)))
    return dict(depth=float(depth), rms=float(rms), rms_1h=float(rms_1h), n_in=int(intr.sum()))


if __name__ == '__main__':
    c = Catalogs.query_object(f'TIC {TIC}', catalog='TIC', radius=0.0005)[0]
    ra, dec = float(c['ra']), float(c['dec'])

    # offline Gaia (ESA archive); the light curve is normalised, so no flux calibration is needed
    tess = tr.tessreduce(ra=ra, dec=dec, sector=SECTOR, plot=False, verbose=1, calibrate=False,
                         catalogue_path=gaia_csv('toi519', ra, dec), vector_path=VEC, quality_bitmask='default')
    lc_tr, _ = tess.diff_lc(diff=False)
    t_tr, f_tr = lc_tr[0], lc_tr[1]
    good = np.isfinite(f_tr)
    t_tr, f_tr = t_tr[good], f_tr[good] / np.nanmedian(f_tr[good])

    t2, f2 = published('SPOC', 120)
    hlsp = {}
    for a in HLSP:
        try:
            hlsp[a] = published(a)
        except Exception as err:
            # e.g. the sector 7 T16 product, which lightkurve's generic reader cannot read
            print('skipping %s: %s' % (a, str(err).splitlines()[0]))
            hlsp[a] = None
    hlsp = {a: v for a, v in hlsp.items() if v is not None}

    bls = BoxLeastSquares(t2, f2)
    res = bls.power(np.linspace(0.5, 3.0, 20000), [0.02, 0.03, 0.04, 0.05])
    k = int(np.argmax(res.power))
    period, t0, dur = float(res.period[k]), float(res.transit_time[k]), float(res.duration[k])

    out = dict(period=period, t0=t0, duration=dur, sector=SECTOR, tic=TIC, ra=ra, dec=dec)
    cadence = np.median(np.diff(t_tr)) * 86400
    curves = dict(tessreduce=(t_tr, f_tr), spoc_2min=(t2, f2), spoc_2min_binned=bin_to(t2, f2, cadence / 86400), **hlsp)
    out['ffi_cadence_s'] = float(cadence)
    for name, (t, f) in curves.items():
        out[name] = stats(np.asarray(t), np.asarray(f), period, t0, dur)
    np.savez_compressed(os.path.join(OUT, f'toi519_s{SECTOR}.npz'), **{f't_{k}': np.asarray(v[0]) for k, v in curves.items()},
                        **{f'f_{k}': np.asarray(v[1]) for k, v in curves.items()})
    with open(os.path.join(OUT, f'toi519_s{SECTOR}_stats.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))

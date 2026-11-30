"""E9b: the fair pairs. The published pipelines ship raw and detrended columns (TESS-SPOC SAP / PDCSAP; QLP
SAP_FLUX / DET_FLUX), so compare raw TESSreduce with the raw columns and cotrended TESSreduce with the detrended
ones, on the stars of E9 (files already in the lightkurve cache).

usage: python3 e9b_columns.py <label> <variant> <sector>
"""
import os
import sys
import numpy as np
import pandas as pd
import lightkurve as lk

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from e9_noise_vs_timescale import curve, HOURS  # noqa: E402

label, variant, sector = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
stars = pd.read_csv(os.path.join(out, 'e9_stars.csv'))
cur = dict(np.load(os.path.join(out, 'e9_curves.npz')))
COLS = {'TESS-SPOC': (('sap_flux', 'SPOC SAP'), ('pdcsap_flux', 'SPOC PDCSAP')),
        'QLP': (('sap_flux', 'QLP SAP'), ('det_flux', 'QLP DET'))}
res = {}
for author, cols in COLS.items():
    tics = [int(r.tic) for r in stars.itertuples() if f'{author}_{r.tic}' in cur]
    for col, name in cols:
        res[name] = {}
        for tic in tics:
            try:
                s = lk.search_lightcurve(f'TIC {tic}', author=author, sector=sector)
                lc = s[0].download(flux_column=col, quality_bitmask='default').remove_nans()
                res[name][tic] = curve(np.asarray(lc.time.value, float), np.asarray(lc.flux.value, float))
            except Exception as err:
                print(f'  {name} TIC {tic}: {str(err).splitlines()[0][:80]}', flush=True)
    print(f'\n{author}: {len(tics)} stars; timescale (h): ' + '  '.join(f'{h:5.2f}' for h in HOURS))
    for col, name in cols:
        keys = list(res[name])
        ex = np.nanmedian([res[name][k][0] / res[name][k][1] for k in keys], axis=0)
        ab = np.nanmedian([res[name][k][0] for k in keys], axis=0)
        print(f'  {name:12s} excess/white: ' + '  '.join(f'{v:5.2f}' for v in ex) + ' | ppm: ' + ' '.join(f'{v:6.0f}' for v in ab))
    for name, row in (('TR raw', 0), ('TR cotrend', 2)):
        ex = np.nanmedian([cur[f'tr_{k}'][row] / cur[f'tr_{k}'][row + 1] for k in tics], axis=0)
        ab = np.nanmedian([cur[f'tr_{k}'][row] for k in tics], axis=0)
        print(f'  {name:12s} excess/white: ' + '  '.join(f'{v:5.2f}' for v in ex) + ' | ppm: ' + ' '.join(f'{v:6.0f}' for v in ab))
    # bright subset
    bright = [t for t in tics if float(stars.tmag[stars.tic == t].iloc[0]) < 11]
    if bright:
        print(f'  bright (T<11, n={len(bright)}) ppm at 1 frame / 1 h:')
        for col, name in cols:
            a = np.nanmedian([res[name][k][0] for k in bright if k in res[name]], axis=0)
            print(f'    {name:12s} {a[0]:6.0f} / {a[4]:6.0f}')
        for name, row in (('TR raw', 0), ('TR cotrend', 2)):
            a = np.nanmedian([cur[f'tr_{k}'][row] for k in bright], axis=0)
            print(f'    {name:12s} {a[0]:6.0f} / {a[4]:6.0f}')

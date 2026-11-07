"""Ground truth from ATLAS forced photometry for the Fausnaugh et al. (2023) re-test, covering the southern supernovae
without ZTF data. Forced photometry is queued on the ATLAS server (fallingstar-data.com/forcedphot, token from the
ATLAS_API_TOKEN environment variable, never printed) over each TESS sector window; each TESS light curve (ISIS and
current TESSreduce, 8-hour bins) is fitted to the ATLAS o-band flux (and c-band) with a scale and an offset, scored
by the rms of the ATLAS residuals relative to the ATLAS peak in the window. Points with flux error > 5x the median
are dropped; a band is only scored with at least 5 points."""
import io
import os
import time
import contextlib
import glob
import numpy as np
import pandas as pd
import requests
import tessreduce as tr
from fausnaugh_retest import bin8, OUT

BASE = 'https://fallingstar-data.com/forcedphot'
HEAD = {'Authorization': f"Token {os.environ['ATLAS_API_TOKEN']}", 'Accept': 'application/json'}


def atlas(name, ra, dec, mjd_min, mjd_max):
    path = os.path.join(OUT, f'{name}_atlas.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    while True:
        r = requests.post(f'{BASE}/queue/', headers=HEAD, timeout=60,
                          data=dict(ra=ra, dec=dec, mjd_min=mjd_min, mjd_max=mjd_max, send_email=False))
        if r.status_code == 201:
            task = r.json()['url']
            break
        if r.status_code == 429:  # throttled: wait as instructed
            time.sleep(10)
            continue
        raise RuntimeError(f'ATLAS queue failed: HTTP {r.status_code}')
    result = None
    while result is None:
        time.sleep(15)
        j = requests.get(task, headers=HEAD, timeout=60).json()
        if j.get('finishtimestamp'):
            result = j.get('result_url')
            if result is None:
                raise RuntimeError(f"ATLAS task finished without a result: {j.get('error_msg')}")
    txt = requests.get(result, headers=HEAD, timeout=60).text
    requests.delete(task, headers=HEAD, timeout=60)
    df = pd.read_csv(io.StringIO(txt.replace('###', '')), sep=r'\s+')
    df.to_csv(path, index=False)
    return df


rows = []
for f in sorted(glob.glob(os.path.join(OUT, 'SN*.npz'))):
    name = os.path.basename(f)[:-4]
    d = np.load(f)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obs = tr.sn_lookup(name.replace('SN', ''), time='disc')
    ra, dec = float(obs[0][0]), float(obs[0][1])
    t2, f2 = d['t_tr'], d['f_tr']
    ok = np.isfinite(f2)
    lo, hi = float(t2[ok].min()), float(t2[ok].max())
    row = dict(name=name)
    try:
        a = atlas(name, ra, dec, lo - 1, hi + 1)
    except Exception as err:
        row['note'] = str(err)[:150]
        rows.append(row)
        print(f'{name:10s} ATLAS failed: {row["note"]}', flush=True)
        continue
    for band in ('o', 'c'):
        s = a[(a.F == band) & (a.MJD > lo) & (a.MJD < hi)]
        s = s[s.duJy < 5 * np.median(s.duJy)] if len(s) else s
        row[f'n_{band}'] = len(s)
        if len(s) < 5:
            continue
        at, af = s.MJD.values, s.uJy.values
        for lab, (tt, ff) in (('isis', (d['t_isis'], d['f_isis'])), ('tr', (t2[ok], f2[ok]))):
            m = np.isfinite(ff) & (tt > lo) & (tt < hi)
            tb, fb = bin8(tt[m], ff[m])
            A = np.column_stack([np.interp(at, tb, fb), np.ones_like(at)])
            c = np.linalg.lstsq(A, af, rcond=None)[0]
            row[f'{lab}_{band}_resid'] = float(np.std(af - A @ c) / np.nanmax(af))
    rows.append(row)
    print('%-10s ATLAS o n=%-3s c n=%-3s | residual (frac of peak): o ISIS %s TR %s | c ISIS %s TR %s' % (
        name, row.get('n_o', 0), row.get('n_c', 0),
        *[('%.3f' % row[k]) if k in row else '  -  ' for k in ('isis_o_resid', 'tr_o_resid', 'isis_c_resid', 'tr_c_resid')]),
        flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'atlas_truth.csv'), index=False)

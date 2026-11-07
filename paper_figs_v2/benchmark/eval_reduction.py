"""Reduce one cached cutout and record everything needed to compare code variants: stage timings, hashes of the
background and difference cubes (bit-identity of refactors), the target light curve, and the quality metrics

  Q1  1-h precision (ppm) of every catalogue star brighter than MAG_MAX, extracted with diff_lc(diff=False) as the
      TOI-519 precision test does; for the TOI-519 S61 cutout the TIC stars of data/precision_toi519_s61.json are
      used so the TESS-SPOC and QLP values there can be compared directly
  Q2  false flux at empty positions of the difference cube: scene photometry (fixed position, no neighbours, linear
      background) on a grid of positions with no Gaia source within 3.5 px; the robust point-to-point scatter and
      the robust scatter of the 6-h running median (slow false flux) of each, in counts and mJy

usage: python3 -u eval_reduction.py <tpf.fits> <label> <variant> [key=value ...]
       extra key=value pairs are passed to tessreduce() (e.g. align=False)
writes data/benchmark/eval/<label>/<variant>/{summary.json, lc.npy, shift.npy, stars.csv, empty.npz, sub.npz}
"""
import hashlib
import json
import os
import sys
import time
import io
import contextlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.dirname(HERE)
sys.path.insert(0, FIGS)
from neighbour_regression import gaia_csv  # noqa: E402
import tessreduce as tr  # noqa: E402

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
MAG_MAX = 15.5
EDGE = 6
GRID = 5


def precision(t, f):
    """Robust scatter (ppm) of the 1-h binned light curve after dividing by a 12-h running median (precision_cut.py)."""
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


def robust_std(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def sha(a):
    return hashlib.sha1(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()[:16]


def parse_kw(args):
    kw = {}
    for a in args:
        k, v = a.split('=', 1)
        if v in ('True', 'False', 'None'):
            v = eval(v)
        else:
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
        kw[k] = v
    return kw


def star_list(tess, label):
    """(name, mag, x, y, spoc_ppm, qlp_ppm) per star."""
    ny, nx = tess.ref.shape
    if label == 'toi519':
        rows = json.load(open(os.path.join(FIGS, 'data', 'precision_toi519_s61.json')))
        out = [(str(r['tic']), r['tmag'], r['x'], r['y'], r['tess_spoc'], r['qlp']) for r in rows]
    else:
        cat = pd.read_csv(tess._catalogue_path)
        x, y = tess.wcs.all_world2pix(cat['ra'].values, cat['dec'].values, 0)
        mag = cat['RPmag'].values + 0.3561
        out = [(str(i), float(m), float(xx), float(yy), np.nan, np.nan)
               for i, (m, xx, yy) in enumerate(zip(mag, x, y)) if np.isfinite(m) and m < MAG_MAX]
    return [o for o in out if EDGE < o[2] < nx - EDGE - 1 and EDGE < o[3] < ny - EDGE - 1]


def one_star(tess, s):
    name, mag, x, y, spoc, qlp = s
    try:
        lc, _ = tess.diff_lc(diff=False, x=x, y=y, plot=False, cotrend=bool(os.environ.get('TR_EVAL_COTREND')), phot_method=os.environ.get('TR_EVAL_PHOT', None))
        p = precision(np.asarray(lc[0], float), np.asarray(lc[1], float))
        med_err = float(np.nanmedian(lc[2]) / np.nanmedian(lc[1]) * 1e6)
        f = np.asarray(lc[1], float)
        okf = np.isfinite(f) & (f > 0)
        dtf = np.nanmedian(np.diff(np.asarray(lc[0], float)[okf]))
        slow = median_filter(f[okf] / np.nanmedian(f[okf]), size=max(int(round(0.5 / dtf)) | 1, 3), mode='nearest')
        slow_ppm = float(1e6 * np.std(slow)) if okf.sum() > 100 else np.nan
    except Exception as err:
        p, med_err, slow_ppm, lc = np.nan, np.nan, np.nan, None
        print('  star %s: %s' % (name, str(err).splitlines()[0]), flush=True)
    return dict(name=name, mag=mag, x=x, y=y, precision_ppm=p, formal_err_ppm=med_err, spoc_ppm=spoc, qlp_ppm=qlp, slow_ppm=slow_ppm,
                _lc=np.asarray(lc[1], np.float32) if (lc is not None and np.isfinite(p)) else None)


def empty_positions(tess, gaia):
    """Grid positions away from the target, with no star brighter than G=16 within 3.5 px and none brighter
    than G=19.5 within 2 px; in a crowded field the faint limit is relaxed until at least 40 positions remain."""
    ny, nx = tess.ref.shape
    gx, gy = tess.wcs.all_world2pix(gaia['ra'].values, gaia['dec'].values, 0)
    g = gaia['Gmag'].values
    tx, ty = [float(np.ravel(v)[0]) for v in tess.wcs.all_world2pix(tess.ra, tess.dec, 0)]
    for faint, r_bright in ((19.5, 3.5), (18.5, 3.5), (17.5, 3.5), (16.5, 3.5), (16.5, 3.0), (15.5, 2.5)):
        pos = []
        for y in range(EDGE + 2, ny - EDGE - 2, 3):
            for x in range(EDGE + 2, nx - EDGE - 2, 3):
                d = np.hypot(gx - x, gy - y)
                if (np.min(d[g < 16]) > r_bright and np.min(d[g < faint]) > 2 and np.hypot(tx - x, ty - y) > 8):
                    pos.append((x + 0.3, y - 0.2))
        if len(pos) >= 40:
            break
    return pos


def one_empty(tess, xy, dt):
    try:
        f, e = tess.scene_photometry(xy[0], xy[1], diff=True, snap='fixed', neighbours=False, bkg_poly_order=1)
    except Exception as err:
        return np.nan, np.nan, np.nan
    f = np.asarray(f, float)
    ok = np.isfinite(f)
    slow = median_filter(f[ok], size=max(int(round(0.25 / dt)) | 1, 3), mode='nearest')
    return robust_std(f[ok]), robust_std(slow), float(np.nanmedian(e))


if __name__ == '__main__':
    tpf, label, variant = sys.argv[1:4]
    kw = parse_kw(sys.argv[4:])
    out = os.path.join(FIGS, 'data', 'benchmark', 'eval', label, variant)
    os.makedirs(out, exist_ok=True)

    t0 = time.perf_counter()
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=1, timing=True, phot_method='scene', quality_bitmask='default',
                         vector_path=VEC, reduce=False, **kw)
    tess._catalogue_path = gaia_csv(label, float(tess.ra), float(tess.dec))
    t_load = time.perf_counter() - t0
    buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        tess.reduce()
    t_reduce = time.perf_counter() - t0
    log = buf.getvalue()
    print(log)
    stages = {}
    import re
    for line in log.splitlines():
        m = re.match(r'\s*(.+?)\s+([\d.]+)s\s+\(\s*[\d.]+%\)', line)
        if m:
            stages.setdefault(m.group(1), []).append(float(m.group(2)))

    np.save(os.path.join(out, 'lc.npy'), np.asarray(tess.lc, float))
    np.save(os.path.join(out, 'shift.npy'), np.asarray(tess.shift, float))
    np.savez_compressed(os.path.join(out, 'sub.npz'), flux=tess.flux[::20].astype(np.float32),
                        bkg=tess.bkg[::20].astype(np.float32), ref=tess.ref, mask=tess.mask)
    hashes = dict(bkg=sha(tess.bkg), flux=sha(tess.flux), flux_nonan=sha(np.nan_to_num(np.asarray(tess.flux, float))),
                  flux_nan_count=int(np.isnan(tess.flux).sum()), ref=sha(tess.ref), shift=sha(tess.shift),
                  lc=sha(np.nan_to_num(np.asarray(tess.lc, float))), mask=sha(tess.mask))
    if os.environ.get('TR_EVAL_SAVE_FULL'):
        np.save(os.path.join(out, 'flux_full.npy'), np.asarray(tess.flux, np.float64))

    dt = float(np.nanmedian(np.diff(tess.mjd)))
    stars = star_list(tess, label)
    print(f'Q1: {len(stars)} stars', flush=True)
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=8, backend='threading')(delayed(one_star)(tess, s) for s in stars)
    t_q1 = time.perf_counter() - t0
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'stars.csv'), index=False)
    # keep every light curve (float32) so day-scale terms can be analysed without rerunning
    L = np.full((len(rows), len(tess.mjd)), np.nan, np.float32)
    for k, r in enumerate(rows):
        if r.get('_lc') is not None:
            L[k] = r['_lc']
    np.savez_compressed(os.path.join(out, 'lcs.npz'), t=np.asarray(tess.mjd, float), flux=L,
                        mag=df.mag.values, x=df.x.values, y=df.y.values, name=df.name.values.astype(str),
                        bkg_level=np.nanmedian(tess.bkg, axis=(1, 2)), shift=np.asarray(tess.shift, float))
    df = df.drop(columns=['_lc'], errors='ignore')

    gaia = pd.read_csv(tess._catalogue_path)
    pos = empty_positions(tess, gaia)
    print(f'Q2: {len(pos)} empty positions', flush=True)
    t0 = time.perf_counter()
    res = np.array(Parallel(n_jobs=8, backend='threading')(delayed(one_empty)(tess, xy, dt) for xy in pos))
    t_q2 = time.perf_counter() - t0
    scale = 3631e3 * 10 ** (-0.4 * float(tess.zp)) if np.isfinite(tess.zp) else np.nan
    np.savez(os.path.join(out, 'empty.npz'), pos=np.array(pos), fast=res[:, 0], slow=res[:, 1], err=res[:, 2])

    def q1(sel):
        return float(np.nanmedian(df.precision_ppm[sel])) if sel.sum() else np.nan
    summary = dict(tpf=tpf, label=label, variant=variant, kwargs=kw, n_frames=int(len(tess.flux)),
                   shape=list(tess.flux.shape[1:]), load_s=t_load, reduce_s=t_reduce, stages=stages,
                   hashes=hashes, zp=float(tess.zp), zp_e=float(tess.zp_e),
                   lc_robust_std=robust_std(np.asarray(tess.lc[1], float)),
                   q1=dict(n=int(np.isfinite(df.precision_ppm).sum()), time_s=t_q1,
                           median_ppm_mag_lt_11=q1(df.mag < 11), median_ppm_11_13=q1((df.mag >= 11) & (df.mag < 13)),
                           median_ppm_13_15=q1((df.mag >= 13) & (df.mag < 15.5)),
                           ratio_spoc=float(np.nanmedian(df.precision_ppm / df.spoc_ppm)),
                           ratio_qlp=float(np.nanmedian(df.precision_ppm / df.qlp_ppm)),
                           formal_over_measured=float(np.nanmedian(df.formal_err_ppm / df.precision_ppm))),
                   q2=dict(n=int(np.isfinite(res[:, 0]).sum()), time_s=t_q2,
                           fast_counts=float(np.nanmedian(res[:, 0])), slow_counts=float(np.nanmedian(res[:, 1])),
                           fast_mjy=float(np.nanmedian(res[:, 0]) * scale), slow_mjy=float(np.nanmedian(res[:, 1]) * scale),
                           formal_err_counts=float(np.nanmedian(res[:, 2]))))
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('stages',)}, indent=1))

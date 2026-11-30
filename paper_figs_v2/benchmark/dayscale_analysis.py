"""Day-scale stability across the field set, from the saved Q1 light curves (lcs.npz of a variant).

Per field: the field-common slow scale (median over stars of the 12-h running median of normalised flux), its rms
and correlation with the background level and the shifts; per star the slow rms before and after dividing by the
leave-one-out field scale (common vs star-specific), split by magnitude; and the correlation of each star's own
slow residual with the background level (additive background errors make faint stars wander with the sky).

usage: python3 dayscale_analysis.py <variant> [labels...]
"""
import os
import sys
import numpy as np
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fields import FIELDS  # noqa: E402

variant = sys.argv[1]
labels = [a for a in sys.argv[2:] if not a.startswith('--')] or list(FIELDS)
for lab in labels:
    p = os.path.join(os.path.dirname(HERE), 'data', 'benchmark', 'eval', lab, variant, 'lcs.npz')
    if not os.path.exists(p):
        print(f'== {lab}: no {p}')
        continue
    z = np.load(p)
    t, F, mag, bkg, sh = z['t'], z['flux'].astype(float), z['mag'], z['bkg_level'], z['shift']
    # exclude scattered-light frames: mission Straylight bits (2048 | 4096) or sky above 10x the sector median
    from astropy.io import fits
    h = fits.open(FIELDS[lab]['tpf'])
    tt = np.asarray(h[1].data['TIME'], float) + 56999.5
    q = np.asarray(h[1].data['QUALITY'])[np.abs(t[:, None] - tt[None, :]).argmin(axis=1)]
    bad = ((q & (2048 | 4096)) > 0) | (bkg > 10 * np.nanmedian(bkg))
    if '--keep' not in sys.argv:
        F = F[:, ~bad]
        t, bkg, sh = t[~bad], bkg[~bad], sh[~bad]
    print(f'== {lab}: {bad.sum()} of {len(bad)} frames are scattered-light frames' + (' (kept)' if '--keep' in sys.argv else ' (excluded)'))
    dt = np.nanmedian(np.diff(t))
    w = max(int(round(0.5 / dt)) | 1, 3)
    good = np.isfinite(F).sum(axis=1) > 0.8 * len(t)
    F, mag = F[good], mag[good]
    Fn = F / np.nanmedian(F, axis=1)[:, None]
    # per-star slow curve (interpolated over gaps for the filter)
    S = np.full_like(Fn, np.nan)
    for k in range(len(Fn)):
        ok = np.isfinite(Fn[k])
        S[k, ok] = median_filter(Fn[k][ok], size=w, mode='nearest')
    field = np.nanmedian(S[mag < 13], axis=0) if (mag < 13).sum() >= 5 else np.nanmedian(S, axis=0)
    okf = np.isfinite(field)
    print(f'== {lab}: {FIELDS[lab]["note"]}')
    print(f'   field-common slow scale (bright stars): rms {1e6 * np.nanstd(field[okf]):.0f} ppm; corr with background {np.corrcoef(field[okf], bkg[okf])[0, 1]:+.2f},'
          f' with dx {np.corrcoef(field[okf], np.nan_to_num(sh[okf, 1]))[0, 1]:+.2f}, dy {np.corrcoef(field[okf], np.nan_to_num(sh[okf, 0]))[0, 1]:+.2f}')
    print('   per-star slow rms (ppm), median per bin: raw -> after dividing by the leave-one-out field scale | corr(star slow residual, background)')
    for lo, hi in ((8, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15.5)):
        sel = np.flatnonzero((mag >= lo) & (mag < hi))
        if len(sel) == 0:
            continue
        raw, cor, cb = [], [], []
        for k in sel:
            others = np.setdiff1d(np.flatnonzero(mag < 13), [k])
            fs = np.nanmedian(S[others], axis=0) if len(others) >= 5 else field
            ok = np.isfinite(S[k]) & np.isfinite(fs)
            if ok.sum() < 100:
                continue
            raw.append(np.nanstd(S[k][ok]))
            r = S[k][ok] / fs[ok]
            cor.append(np.nanstd(r))
            cb.append(np.corrcoef(r, bkg[ok])[0, 1])
        if raw:
            print(f'     T {lo:4.1f}-{hi:4.1f} n={len(raw):3d}: {1e6 * np.median(raw):6.0f} -> {1e6 * np.median(cor):6.0f} | corr with bkg median {np.median(cb):+.2f} (|r|>0.5 for {np.mean(np.abs(cb) > 0.5) * 100:.0f} %)')

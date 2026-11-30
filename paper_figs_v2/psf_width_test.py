"""Per-frame PSF-width change measured from compact stars (like residual_shifts, with a width term), removed from
the difference images. Width basis: L = G_sigma * ref - ref. Shift columns are fitted jointly so translation is not
absorbed into width. Scored on SN 2020ghq's bump, SN 2020fqv's step, and the other targets' pre-SN statistics."""
import sys
import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from neighbour_rule_test import DEFECTS


def width_series(r, sigma=0.5, min_ref=500, half=2, exclude_radius=6):
    ref = np.nan_to_num(r.ref)
    gy, gx = np.gradient(ref)
    L = gaussian_filter(ref, sigma) - ref
    ys, xs = np.where((ref == maximum_filter(ref, 7)) & (ref > min_ref))
    tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    ok = ((ys > half + 2) & (xs > half + 2) & (ys < ref.shape[0] - half - 3) & (xs < ref.shape[1] - half - 3)
          & (np.hypot(xs - tx, ys - ty) > exclude_radius))
    pix = np.zeros(ref.shape, bool)
    lab = np.zeros(ref.shape, int)
    for k, (y, x) in enumerate(zip(ys[ok], xs[ok])):
        pix[y - half:y + half + 1, x - half:x + half + 1] = True
        lab[y - half:y + half + 1, x - half:x + half + 1] = k
    A = np.column_stack([L[pix], -gx[pix], -gy[pix], np.eye(ok.sum())[lab[pix]]])
    w = np.full(len(r.flux), np.nan)
    for i in range(len(r.flux)):
        d = r.flux[i][pix]
        f = np.isfinite(d)
        if f.sum() > 10 * ok.sum():
            w[i] = np.linalg.lstsq(A[f], d[f], rcond=None)[0][0]
    return w, L, ok.sum()


def bump(t, f):
    m = lambda a, b: np.nanmedian(f[(t > a) & (t < b)])
    return m(58933.2, 58935.0) - 0.5 * (m(58930.5, 58932.5) + m(58935.8, 58937.5))


if __name__ == '__main__':
    for name in sys.argv[1:] or ['sn2020ghq', 'sn2020fqv', 'sn2020cdj', 'sn2020adw', 'sn2020yzo']:
        r = setup(name)
        t = r.mjd
        xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
        lo, hi = BASELINE[name]
        w, L, nstar = width_series(r)
        from scipy.ndimage import median_filter
        win = max(int(round(0.25 / np.nanmedian(np.diff(t)))) | 1, 3)
        ws = np.full(len(w), np.nan)
        for seg in np.split(np.arange(len(t)), np.where(np.diff(t) > 0.5)[0] + 1):
            sg = seg[np.isfinite(w[seg])]
            if len(sg) > win:
                ws[sg] = median_filter(w[sg], win, mode='nearest')
        res = {}
        orig = r.flux
        for lab in ('no width correction', 'width correction', 'smoothed width correction'):
            r.flux = orig
            if lab == 'width correction':
                r.flux = orig - np.nan_to_num(w)[:, None, None] * L[None]
            elif lab == 'smoothed width correction':
                r.flux = orig - np.nan_to_num(ws)[:, None, None] * L[None]
            f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
            f = pre_zero(t, f, lo, hi)
            q = (t > lo) & (t < hi) & np.isfinite(f)
            p = np.polyfit(t[q], f[q], 1)
            extra = DEFECTS[name](t, f) if name in ('sn2020yzo', 'sn2020fqv') else {}
            if name == 'sn2020ghq':
                extra = {'bump': bump(t, f)}
            print('%-10s %-26s (%d stars) pre rms %.2f slope %+.2f peak %.0f  %s' % (
                name, lab, nstar, np.std(f[q] - np.polyval(p, t[q])), p[0], np.nanpercentile(f, 99),
                '  '.join('%s %+6.2f' % kv for kv in extra.items())), flush=True)
            res[lab] = f
        mw = lambda a, b: np.nanmedian(w[(t > a) & (t < b)])
        print('%-10s width coefficient: rms %.4f; 58933-58935 vs neighbours %+.4f' % (name, np.nanstd(w), mw(58933.2, 58935.0) - 0.5 * (mw(58930.5, 58932.5) + mw(58935.8, 58937.5))), flush=True)
        np.savez('data/compare_v2/%s_width.npz' % name, t=t, w=w, **{k.replace(' ', '_'): v for k, v in res.items()})

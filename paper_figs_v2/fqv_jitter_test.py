"""SN 2020fqv: remove the per-frame residual shift jitter left after refine_shifts (first order, measured on stars),
then test whether a background-level term explains the rest of the red noise."""
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_psfmatch_test import metrics

PRE = (58930, 58937)


def summary(t, f, lab):
    q = (t > PRE[0]) & (t < PRE[1]) & np.isfinite(f)
    res = f[q] - np.polyval(np.polyfit(t[q], f[q], 2), t[q])
    p2p = 1.4826 * np.median(np.abs(np.diff(res))) / np.sqrt(2)
    print('%-34s rms %.2f, pt-pt %.2f, lag-1 ac %+.2f, lag-8 ac %+.2f | step %+.2f, peak %.0f' % (
        lab, np.std(res), p2p, np.corrcoef(res[:-1], res[1:])[0, 1], np.corrcoef(res[:-8], res[8:])[0, 1],
        metrics(t, f)[0], metrics(t, f)[3]), flush=True)
    return res


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    f0, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    summary(t, f0, 'refined shifts')
    gy, gx = np.gradient(np.nan_to_num(r.ref))
    for it in range(3):
        e = r.residual_shifts()
        r.flux = r.flux + np.nan_to_num(e[:, 0])[:, None, None] * gx + np.nan_to_num(e[:, 1])[:, None, None] * gy * 1.0
        f1, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
        summary(t, f1, 'per-frame jitter removed (iter %d)' % (it + 1))
    np.save('data/fqv_variants/jitter.npy', np.array([t, f1]))
    blev = np.nanmedian(r.bkg[:, yi - 4:yi + 5, xi - 4:xi + 5], (1, 2))
    q = (t > PRE[0]) & (t < PRE[1]) & np.isfinite(f1)
    res = f1[q] - np.polyval(np.polyfit(t[q], f1[q], 2), t[q])
    bv = blev[q] - np.polyval(np.polyfit(t[q], blev[q], 2), t[q])
    e = r.residual_shifts()
    print('after jitter removal: corr(res, bkg level) %+.2f, corr(res, remaining ey) %+.2f, remaining per-frame e rms %.4f %.4f' % (
        np.corrcoef(res, bv)[0, 1], np.corrcoef(res, e[q, 1])[0, 1], np.nanstd(e[q, 0]), np.nanstd(e[q, 1])))

    from scipy.ndimage import median_filter

    def highpass(v, width=49):
        # ~1 day at 30-min cadence, computed per orbit so the gap is not bridged
        out = np.full_like(v, np.nan)
        gap = np.where(np.diff(t) > 0.5)[0]
        for seg in np.split(np.arange(len(t)), gap + 1):
            ok = np.isfinite(v[seg])
            if ok.sum() > width:
                s = seg[ok]
                out[s] = v[s] - median_filter(v[s], width, mode='nearest')
        return out

    feats = {'bkg level': blev}
    for a, lab in ((1, 'bkg grad y'), (2, 'bkg grad x')):
        feats[lab] = np.nanmean(np.gradient(r.bkg[:, yi - 6:yi + 7, xi - 6:xi + 7], axis=a), (1, 2))
    hf = highpass(f1)
    for keys in (['bkg level'], ['bkg level', 'bkg grad x', 'bkg grad y']):
        X = np.column_stack([highpass(feats[k]) for k in keys])
        ok = np.isfinite(hf) & np.isfinite(X).all(1)
        beta = np.linalg.lstsq(X[ok], hf[ok], rcond=None)[0]
        Xf = np.column_stack([feats[k] - np.nanmedian(feats[k]) for k in keys])
        f2 = f1 - Xf @ beta
        summary(t, f2, 'jitter + bkg (%s)' % ', '.join(keys))
        print('   beta', np.round(beta, 4))
    np.save('data/fqv_variants/jitter_bkg.npy', np.array([t, f2]))

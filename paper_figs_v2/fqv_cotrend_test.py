"""SN 2020fqv: cotrend the scene light curve against systematics shared by nearby control positions.

Control light curves come from the same scene fit at positions 6-25 px from the SN; their principal components
form a cotrending basis fitted to the target over the whole sector. The basis carries no target signal, so the
SN light curve can only leak into it through chance projection, checked by the peak and post-SN behaviour."""
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_psfmatch_test import metrics

PRE = (58930, 58937)
import sys
HOLDOUT = 'holdout' in sys.argv


def summary(t, f, lab):
    q = (t > PRE[0]) & (t < PRE[1]) & np.isfinite(f)
    res = f[q] - np.polyval(np.polyfit(t[q], f[q], 2), t[q])
    lin = f[q] - np.polyval(np.polyfit(t[q], f[q], 1), t[q])
    print('%-26s pre-SN rms about line %.2f (quadratic %.2f), pt-pt %.2f, lag-8 ac %+.2f | step %+.2f, slope %+.2f, peak %.0f' % (
        lab, np.std(lin), np.std(res), 1.4826 * np.median(np.abs(np.diff(res))) / np.sqrt(2),
        np.corrcoef(res[:-8], res[8:])[0, 1], metrics(t, f)[0], metrics(t, f)[1], metrics(t, f)[3]), flush=True)


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    summary(t, f, 'no cotrending')
    yy, xx = np.mgrid[:r.ref.shape[0], :r.ref.shape[1]]
    d = np.hypot(xx - xf, yy - yf)
    edge = (xx > 6) & (yy > 6) & (xx < r.ref.shape[1] - 7) & (yy < r.ref.shape[0] - 7)
    rng = np.random.default_rng(2)
    for lab, cond in [('sky controls', (d > 6) & (d < 25) & (r.ref < 30) & edge),
                      ('sky+source controls', (d > 6) & (d < 25) & edge)]:
        pts = np.argwhere(cond)
        pts = pts[rng.choice(len(pts), min(80, len(pts)), replace=False)]
        C = np.array([r.scene_photometry(x, y, diff=True, snap='fixed', neighbours=False)[0] for y, x in pts])
        good = np.isfinite(C).all(0) & np.isfinite(f)
        Cg = C[:, good]
        Cg = (Cg - np.median(Cg, 1, keepdims=True)) / (np.std(Cg, 1, keepdims=True) + 1e-9)
        U, S, Vt = np.linalg.svd(Cg, full_matrices=False)
        print('%s: %d positions, variance fraction of first 5 PCs %s' % (lab, len(pts), np.round(S[:5] ** 2 / np.sum(S ** 2), 3)))
        for k in (1, 2, 3, 5):
            X = np.column_stack([Vt[:k].T, np.ones(good.sum())])
            # coefficients from the quiescent window only: half of it for fitting, the rest held out
            tg = t[good]
            fitw = (tg > PRE[0]) & (tg < PRE[0] + 0.5 * (PRE[1] - PRE[0])) if HOLDOUT else (tg > PRE[0]) & (tg < PRE[1])
            beta = np.linalg.lstsq(X[fitw], f[good][fitw], rcond=None)[0]
            fc = np.full_like(f, np.nan)
            fc[good] = f[good] - X[:, :k] @ beta[:k]
            summary(t, fc, '%s, %d PCs%s' % (lab.split()[0], k, ' (half-fit)' if HOLDOUT else ''))
            if HOLDOUT:
                q2 = (t > PRE[0] + 0.5 * (PRE[1] - PRE[0])) & (t < PRE[1]) & np.isfinite(fc)
                q0 = q2 & np.isfinite(f)
                print('      held-out half: rms about line %.2f (uncorrected %.2f)' % (np.std(fc[q2] - np.polyval(np.polyfit(t[q2], fc[q2], 1), t[q2])), np.std(f[q0] - np.polyval(np.polyfit(t[q0], f[q0], 1), t[q0]))))
            np.save('data/fqv_variants/cotrend_%s_%d.npy' % (lab.split()[0].replace('+', '_'), k), np.array([t, fc]))

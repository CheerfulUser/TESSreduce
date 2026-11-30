"""Choose scene neighbours by pixel cross-validation instead of by hand.

Pixels are split into four interleaved folds by (row, column) parity. For a candidate neighbour set the model is
fitted on three folds in every frame and predicts the fourth; the score is the summed squared prediction error.
Neighbours are added greedily while the cross-validated error decreases."""
import sys
import numpy as np
from tessreduce import scene_photom as sp
from neighbour_rule_test import setup, DEFECTS
from pipeline_figs import BASELINE


def cv_error(A, D, folds):
    err = 0.0
    for k in range(folds.max() + 1):
        tr_, te = folds != k, folds == k
        co = np.linalg.lstsq(A[tr_], D[:, tr_].T, rcond=None)[0]
        err += np.sum((D[:, te] - (A[te] @ co).T) ** 2)
    return err


if __name__ == '__main__':
    name = sys.argv[1]
    r = setup(name)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    n = r._scene_neighbour_cat()
    sel = (np.abs(n.x - xi) <= 4) & (np.abs(n.y - yi) <= 4) & (np.hypot(n.x - xf, n.y - yf) > 0.5)
    nb = list(zip(n.x[sel].values - xi, n.y[sel].values - yi))
    mags = n.mag[sel].values
    D = r.flux[:, yi - 4:yi + 5, xi - 4:xi + 5].reshape(len(t), -1)
    live = np.isfinite(D).any(1)
    g = np.isfinite(D[live]).all(0)
    Dl = D[live][:, g]
    yy, xx = np.mgrid[:9, :9]
    folds = ((yy % 2) * 2 + (xx % 2)).ravel()[g]

    def A_for(idx):
        A, _ = sp.build_design_matrix(prf, 4.0, (xf - xi, yf - yi), [nb[i] for i in idx], 9, poly_order=2)
        return A[g]

    chosen, best = [], cv_error(A_for([]), Dl, folds)
    print('%s: %d candidates; CV error with none %.4g' % (name, len(nb), best))
    while True:
        trial = {i: cv_error(A_for(chosen + [i]), Dl, folds) for i in range(len(nb)) if i not in chosen}
        if not trial:
            break
        i = min(trial, key=trial.get)
        if trial[i] >= best:
            break
        chosen.append(i)
        print('  + neighbour sep %.2f px mag %.1f: CV error %.4g (%.2f%% better)' % (
            np.hypot(nb[i][0] - (xf - xi), nb[i][1] - (yf - yi)), mags[i], trial[i], 100 * (1 - trial[i] / best)))
        best = trial[i]
    lo, hi = BASELINE[name]
    for lab, idx in [('no neighbours', []), ('all free', list(range(len(nb)))), ('CV-selected', chosen)]:
        A = A_for(idx)
        f = np.full(len(t), np.nan)
        f[live] = np.linalg.lstsq(A, Dl.T, rcond=None)[0][0]
        q = (t > lo) & (t < hi) & np.isfinite(f)
        print('%-15s (%2d nb)  %s  pre rms %.2f  peak %.0f  CV err %.4g' % (lab, len(idx), '  '.join('%s %+6.2f' % kv for kv in DEFECTS[name](t, f).items()),
              np.std(f[q]), np.nanpercentile(f, 99) - np.nanmedian(f[q]), cv_error(A, Dl, folds)), flush=True)

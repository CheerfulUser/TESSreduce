"""Choose scene neighbours by the false flux they produce at empty control positions.

For a candidate neighbour set, each control position c (2-3.5 px from the target, >1 px from any catalogue
source) gets its own PRF column in the target's 9x9 model (target, target derivatives, neighbours, polynomial).
No source is there, so the control's fitted flux should be zero in every frame; its variance measures the spurious
flux the model leaks into a point-source column. Neighbours are added greedily while the summed control variance
decreases."""
import sys
import numpy as np
from tessreduce import scene_photom as sp
from neighbour_rule_test import setup, DEFECTS
from pipeline_figs import BASELINE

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
    tx, ty = xf - xi, yf - yi
    D = r.flux[:, yi - 4:yi + 5, xi - 4:xi + 5].reshape(len(t), -1)
    live = np.isfinite(D).any(1)
    g = np.isfinite(D[live]).all(0)
    Dl = D[live][:, g]

    allsrc = np.array([(tx, ty)] + nb)
    ctrl = []
    for rad in (2.0, 2.75, 3.5):
        for ang in np.arange(0, 2 * np.pi, np.pi / 6):
            c = (tx + rad * np.cos(ang), ty + rad * np.sin(ang))
            if max(abs(c[0]), abs(c[1])) <= 3.5 and np.min(np.hypot(allsrc[:, 0] - c[0], allsrc[:, 1] - c[1])) > 1.0:
                ctrl.append(c)
    print('%s: %d candidate neighbours, %d control positions' % (name, len(nb), len(ctrl)))

    def design(idx, extra=None):
        A, _ = sp.build_design_matrix(prf, 4.0, (tx, ty), [nb[i] for i in idx], 9, poly_order=2)
        if extra is not None:
            A = np.column_stack([A, sp.prf_column(prf, 4.0, extra[0], extra[1], 9)])
        return A[g]

    def score(idx):
        v = 0.0
        for c in ctrl:
            co = np.linalg.lstsq(design(idx, c), Dl.T, rcond=None)[0]
            v += np.var(co[-1])
        return v

    chosen, best = [], score([])
    print('  control variance with none %.4g' % best)
    while True:
        trial = {i: score(chosen + [i]) for i in range(len(nb)) if i not in chosen}
        if not trial:
            break
        i = min(trial, key=trial.get)
        if trial[i] >= best:
            break
        chosen.append(i)
        print('  + neighbour sep %.2f px mag %.1f: control variance %.4g (%.1f%% lower)' % (
            np.hypot(nb[i][0] - tx, nb[i][1] - ty), mags[i], trial[i], 100 * (1 - trial[i] / best)), flush=True)
        best = trial[i]
    lo, hi = BASELINE[name]
    for lab, idx in [('no neighbours', []), ('all free', list(range(len(nb)))), ('control-selected', chosen)]:
        f = np.full(len(t), np.nan)
        f[live] = np.linalg.lstsq(design(idx), Dl.T, rcond=None)[0][0]
        q = (t > lo) & (t < hi) & np.isfinite(f)
        print('%-17s (%2d nb)  %s  pre rms %.2f  peak %.0f  control var %.4g' % (lab, len(idx), '  '.join('%s %+6.2f' % kv for kv in DEFECTS[name](t, f).items()),
              np.std(f[q]), np.nanpercentile(f, 99) - np.nanmedian(f[q]), score(idx)), flush=True)

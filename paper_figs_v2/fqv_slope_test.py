"""SN 2020fqv: where does the orbit-1 baseline slope come from? Scene-fit slopes at the SN, at blank-sky and host
positions around it, of the fitted host-nucleus component, and of the local background model."""
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC

T0, T1 = 58930.0, 58937.0


def slope(t, f):
    q = (t > T0) & (t < T1) & np.isfinite(f)
    return np.polyfit(t[q], f[q], 1)[0]


if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    print('orbit-1 window %.1f-%.1f, slopes in e/s/day' % (T0, T1))
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    print('SN (package scene)         %+6.2f' % slope(t, f))
    # nucleus component: refit with the coefficients returned
    xi, yi = int(round(xf)), int(round(yf))
    col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    n = r._scene_neighbour_cat()
    sel = (np.abs(n.x - xi) <= 4) & (np.abs(n.y - yi) <= 4) & (np.hypot(n.x - xf, n.y - yf) > 0.5)
    nb = list(zip(n.x[sel] - xi, n.y[sel] - yi))
    A, info = sp.build_design_matrix(prf, 4.0, (xf - xi, yf - yi), nb, 9, poly_order=2)
    ff, _, c = sp.fit_scene_lightcurve(r.flux[:, yi - 4:yi + 5, xi - 4:xi + 5], A)
    c = np.asarray(c)
    if c.shape[0] != len(t):
        c = c.T
    for k, idx in enumerate(info['neighbours']):
        print('neighbour dx %+.2f dy %+.2f   %+6.2f' % (nb[k][0] - (xf - xi), nb[k][1] - (yf - yi), slope(t, c[:, idx])))
    print('bkg poly constant          %+6.2f (per pixel)' % slope(t, c[:, info['background'][0]]))
    yy, xx = np.mgrid[:r.ref.shape[0], :r.ref.shape[1]]
    for lab, cond in [('blank sky (ref<20), r 10-25 px', (r.ref < 20)), ('host-ish (ref 100-600), r 3-10 px', (r.ref > 100) & (r.ref < 600))]:
        d = np.hypot(xx - xf, yy - yf)
        rr = (10, 25) if 'blank' in lab else (3, 10)
        pts = np.argwhere(cond & (d > rr[0]) & (d < rr[1]))
        pts = pts[np.random.default_rng(1).choice(len(pts), min(15, len(pts)), replace=False)]
        s = [slope(t, r.scene_photometry(x, y, diff=True, snap='fixed', neighbours=False)[0]) for y, x in pts]
        print('%-34s median %+6.2f, spread %.2f (n=%d)' % (lab, np.median(s), np.std(s), len(s)))
    q = (t > T0) & (t < T1)
    rb = np.nanmedian(r.bkg[:, yi - 1:yi + 2, xi - 1:xi + 2], (1, 2))
    print('bkg model at SN (per px)   %+6.2f;  mean level %.0f' % (slope(t, rb), np.nanmean(rb[q])))
    np.save('data/fqv_variants/slope_nuc.npy', np.array([t, ff] + [c[:, i] for i in info['neighbours']]))
    nuc = c[:, info['neighbours'][int(np.argmin([abs(d[0] - (xf - xi) - 0.24) + abs(d[1] - (yf - yi) - 1.43) for d in nb]))]]
    ok = q & np.isfinite(nuc) & np.isfinite(rb) & np.isfinite(ff)
    for lab, v in [('nucleus', nuc), ('SN', ff)]:
        p = np.polyfit(rb[ok], v[ok], 1)
        print('%-8s vs bkg level: r = %+.2f, slope %+.3f e/s per e/s/px, rms about fit %.2f, raw rms %.2f' % (
            lab, np.corrcoef(rb[ok], v[ok])[0, 1], p[0], np.std(v[ok] - np.polyval(p, rb[ok])), np.std(v[ok])))
    raw_nuc = r.flux[:, yi + 1:yi + 3, xi - 1:xi + 2].sum((1, 2))
    print('diff-image 3x2 at nucleus vs bkg: r = %+.2f' % np.corrcoef(rb[ok], raw_nuc[ok])[0, 1])
    h = 6
    s = np.s_[yi - h:yi + h + 1, xi - h:xi + h + 1]
    sky = rb[ok] - rb[ok].mean()
    D = r.flux[ok][(slice(None),) + s]
    k = np.einsum('t,tij->ij', sky, D - np.nanmean(D, 0)) / (sky @ sky)
    m = r.mask[s] if np.ndim(r.mask) == 2 else r.mask[0][s]
    np.set_printoptions(linewidth=250, precision=3, suppress=True)
    print('per-pixel d(diff)/d(sky):\n', k)
    print('mask (bit 1 = source):\n', (m & 1).astype(int))
    refc = r.ref[s]
    print('corr(k, ref) = %+.2f; corr(k, source mask) = %+.2f; k/ref fit %.5f' % (
        np.corrcoef(k.ravel(), refc.ravel())[0, 1], np.corrcoef(k.ravel(), (m & 1).ravel())[0, 1], (k * refc).sum() / (refc * refc).sum()))
    gk = []
    for _ in range(1):
        bright = (r.ref > 300) & (np.hypot(xx - xf, yy - yf) > 10)
        Dall = r.flux[ok][:, bright]
        rball = np.nanmedian(r.bkg[ok][:, bright], 1)
        sk = rball - rball.mean()
        kk = (sk @ (Dall - np.nanmean(Dall, 0))) / (sk @ sk)
        print('field bright px (n=%d): median k/ref = %.5f, median k = %.3f' % (bright.sum(), np.nanmedian(kk / r.ref[bright]), np.nanmedian(kk)))

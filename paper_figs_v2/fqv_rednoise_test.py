"""SN 2020fqv: what drives the correlated (red) residual noise in orbit 1? Regress detrended scene residuals on
per-frame diagnostics of the refined-shift reduction."""
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from tessreduce.adaptive_background import get_tessvectors
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC

PRE = (58930, 58937)

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
    row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
    prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)
    n = r._scene_neighbour_cat()
    sel = (np.abs(n.x - xi) <= 4) & (np.abs(n.y - yi) <= 4) & (np.hypot(n.x - xf, n.y - yf) > 0.5)
    nb = list(zip(n.x[sel] - xi, n.y[sel] - yi))
    A, info = sp.build_design_matrix(prf, 4.0, (xf - xi, yf - yi), nb, 9, poly_order=2)
    cut = r.flux[:, yi - 4:yi + 5, xi - 4:xi + 5]
    D = cut.reshape(len(t), -1)
    g = np.isfinite(D).all(0)
    c = np.linalg.lstsq(A[g], D[:, g].T, rcond=None)[0].T
    f = c[:, 0]
    model = c @ A[g].T
    stamp_res = np.sqrt(np.mean((D[:, g] - model) ** 2, 1))

    e = r.residual_shifts()
    bk = r.bkg
    by, bx = [np.nanmean(np.gradient(np.nanmedian(bk[:, yi - 10:yi + 11, xi - 10:xi + 11], 0) * 0 + bk[:, yi - 10:yi + 11, xi - 10:xi + 11], axis=a)[:, 5:16, 5:16], (1, 2)) for a in (1, 2)]
    blev = np.nanmedian(bk[:, yi - 4:yi + 5, xi - 4:xi + 5], (1, 2))
    field = np.nanmedian(r.flux[:, r.mask == 0] if r.mask.ndim == 2 else r.flux.reshape(len(t), -1), 1)
    vec = get_tessvectors(r.sector, r.camera, VEC)
    vt = vec['MidTime'].values + 57000
    earth = np.interp(t, vt, vec['Earth_Camera_Angle'].values)
    moon = np.interp(t, vt, vec['Moon_Camera_Angle'].values)
    cols = [c_ for c_ in vec.columns if 'Quat' in c_ or 'Pos' in c_ or 'Jitter' in c_ or 'Temp' in c_]
    nuc = c[:, info['neighbours'][int(np.argmin([abs(x - (xf - xi) - 0.24) + abs(y - (yf - yi) - 1.43) for x, y in nb]))]]

    q = (t > PRE[0]) & (t < PRE[1]) & np.isfinite(f) & np.isfinite(e).all(1)
    p = np.polyfit(t[q], f[q], 2)
    res = f[q] - np.polyval(p, t[q])
    ac = [np.corrcoef(res[:-k], res[k:])[0, 1] for k in (1, 2, 4, 8, 16)]
    print('detrended rms %.2f; autocorrelation at lag 1,2,4,8,16 frames: %s' % (np.std(res), np.round(ac, 2)))
    feats = {'shift ex': e[:, 0], 'shift ey': e[:, 1], 'bkg level': blev, 'bkg grad x': bx, 'bkg grad y': by,
             'field diff median': field, 'earth angle': earth, 'moon angle': moon, 'nucleus flux': nuc,
             'stamp residual rms': stamp_res, 'poly const': c[:, info['background'][0]]}
    for k in cols:
        feats[k] = np.interp(t, vt, vec[k].values)
    out = []
    for k, v in feats.items():
        vv = v[q] - np.polyval(np.polyfit(t[q], v[q], 2), t[q])
        if np.nanstd(vv) == 0 or not np.isfinite(vv).all():
            continue
        rr = np.corrcoef(vv, res)[0, 1]
        out.append((abs(rr), k, rr))
    for _, k, rr in sorted(out, reverse=True)[:14]:
        print('%-26s r = %+.2f' % (k, rr))
    np.savez('data/fqv_variants/rednoise.npz', t=t[q], res=res, **{k.replace(' ', '_'): v[q] for k, v in feats.items()})

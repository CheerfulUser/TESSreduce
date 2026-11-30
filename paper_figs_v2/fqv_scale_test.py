"""SN 2020fqv: remove a per-frame multiplicative flux change (diff_i = s_i * ref) fitted on the field, excluding the SN region."""
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC

if __name__ == '__main__':
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC)
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    yy, xx = np.mgrid[:r.ref.shape[0], :r.ref.shape[1]]
    use = (np.hypot(xx - xf, yy - yf) > 6) & np.isfinite(r.ref) & (r.ref > 100)
    s = np.full(len(t), np.nan)
    for i in range(len(t)):
        d = r.flux[i][use]
        ok = np.isfinite(d)
        if ok.sum() > 50:
            s[i] = np.linalg.lstsq(np.column_stack([r.ref[use][ok], np.ones(ok.sum())]), d[ok], rcond=None)[0][0]
    b = (t > 58934.6) & (t < 58935.45)
    a = (t > 58935.75) & (t < 58936.5)
    pre = t < 58937
    for lab in ['before', 'after']:
        f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
        q = pre & np.isfinite(f)
        p = np.polyfit(t[q], f[q], 1)
        print('%s: step %+.2f, pre slope %+.2f, rms %.2f, post-SN median %.0f' % (lab, np.nanmedian(f[a]) - np.nanmedian(f[b]), p[0], np.std(f[q] - np.polyval(p, t[q])), np.nanmedian(f[t > 58950])))
        r.flux = r.flux - np.nan_to_num(s)[:, None, None] * r.ref[None]
    print('scale s: pre-step %.4f, post-step %.4f, ptp %.4f' % (np.nanmedian(s[b]), np.nanmedian(s[a]), np.nanpercentile(s, 99) - np.nanpercentile(s, 1)))
    np.save('data/fqv_variants/scale_s.npy', np.array([t, s]))

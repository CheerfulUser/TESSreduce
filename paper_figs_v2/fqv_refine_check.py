"""SN 2020fqv: package reduction with and without refine_shifts; residual star drift and SN light-curve metrics."""
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC
from fqv_psfmatch_test import metrics

if __name__ == '__main__':
    for ref in [True]:
        r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=1, vector_path=VEC, refine_shifts=ref)
        t = r.mjd
        e = r.residual_shifts()
        q = (t > 58930) & (t < 58937) & np.isfinite(e[:, 0])
        lc, _ = r.diff_lc(plot=False)
        f = lc[1]
        ok = (t > 58930) & (t < 58937) & np.isfinite(f)
        print('refine_shifts=%s: star residual pre-SN mean ex %+.4f ey %+.4f, drift %+.4f %+.4f px/day | step %+.2f, pre slope %+.2f, rms %.2f, peak %.0f, orbit-1 slope %+.2f' % (
            (ref, np.nanmean(e[q, 0]), np.nanmean(e[q, 1]), np.polyfit(t[q], e[q, 0], 1)[0], np.polyfit(t[q], e[q, 1], 1)[0]) + metrics(t, f) + (np.polyfit(t[ok], f[ok], 1)[0],)), flush=True)
        np.save('data/fqv_variants/refine_%s.npy' % ref, np.array([t, f]))

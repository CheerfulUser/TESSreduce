"""SN 2020fqv: current TESSreduce with the lightkurve 'default' quality bitmask instead of 'hard'."""
import sys
import numpy as np
import tessreduce as tr
from ref_gradient_test import TPF, CAT
from fqv_vectors_test import VEC

if __name__ == '__main__':
    mask = sys.argv[1] if len(sys.argv) > 1 else 'default'
    r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, calibrate=False, plot=False, verbose=0, vector_path=VEC, quality_bitmask=mask)
    lc, _ = r.diff_lc(plot=False)
    t, f = lc[0], lc[1]
    print('background leak beta %+.4f +- %.4f' % r.bkg_leak_beta)
    good = np.isfinite(f)
    q = (t > 58929) & (t < 58935.5) & good
    np.save('data/fqv_variants/bitmask_%s.npy' % mask, np.array([t, f]))
    for lo in np.arange(np.floor(t.min()), t.max(), 2.0):
        w = (t >= lo) & (t < lo + 2)
        print('%.0f-%.0f: %3d cadences, %3d finite' % (lo, lo + 2, w.sum(), (w & good).sum()))
    print('bad frames flagged:', int(np.sum(~np.isfinite(np.nansum(np.abs(r.flux), axis=(1, 2))) | (np.nansum(np.abs(r.flux), axis=(1, 2)) == 0))))
    print('quality_bitmask=%s: %d cadences, %d finite; pre-SN rms %.2f e/s, slope %+.2f e/s/day' % (
        mask, len(t), good.sum(), np.std(f[q]), np.polyfit(t[q], f[q], 1)[0]))
    np.save('data/fqv_variants/bitmask_%s.npy' % mask, np.array([t, f]))

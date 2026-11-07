"""SN 2020ghq: what makes the +6 e/s bump at MJD 58933-58935 in the current package light curve? Package scene fit
(automatic order and neighbours), background level, quality flags, residual shifts, and before/during maps of the
difference image and background model around the SN."""
import numpy as np
import lightkurve as lk
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero

BEFORE, DURING, AFTER = (58930.5, 58932.5), (58933.2, 58935.0), (58935.8, 58937.5)

if __name__ == '__main__':
    r = setup('sn2020ghq')
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    f = pre_zero(t, f, *BASELINE['sn2020ghq'])
    print('package: order %d, neighbours %s' % (r._scene_bkg_order, r._scene_neighbours))
    tp = lk.read('data/v1_tpf/sn2020ghq.fits', quality_bitmask='none')
    qd = dict(zip(np.round(np.asarray(tp.time.value) + 56999.5, 4), np.asarray(tp.quality)))
    qual = np.array([qd.get(round(x, 4), -1) for x in t])
    B = np.nanmedian(r.bkg[:, yi - 4:yi + 5, xi - 4:xi + 5], (1, 2))
    e = r.residual_shifts()
    m = lambda v, w: np.nanmedian(v[(t > w[0]) & (t < w[1])])
    for lab, v in (('SN flux', f), ('local bkg', B), ('residual shift ex', e[:, 0]), ('residual shift ey', e[:, 1])):
        print('%-18s before %8.3f  during %8.3f  after %8.3f' % (lab, m(v, BEFORE), m(v, DURING), m(v, AFTER)))
    for lab, w in (('before', BEFORE), ('during', DURING), ('after', AFTER)):
        s_ = (t > w[0]) & (t < w[1])
        print('quality flags %s: %s' % (lab, dict(zip(*np.unique(qual[s_], return_counts=True)))))
    np.set_printoptions(linewidth=200, precision=1, suppress=True)
    s = np.s_[yi - 4:yi + 5, xi - 4:xi + 5]
    wb, wd = (t > BEFORE[0]) & (t < BEFORE[1]), (t > DURING[0]) & (t < DURING[1])
    print('difference image, during minus before:\n', np.nanmedian(r.flux[wd], 0)[s] - np.nanmedian(r.flux[wb], 0)[s])
    print('background model, during minus before:\n', np.nanmedian(r.bkg[wd], 0)[s] - np.nanmedian(r.bkg[wb], 0)[s])
    print('reference:\n', r.ref[s])
    print('\n0.25-d bins: MJD, SN flux, local bkg')
    for a in np.arange(58930.5, 58938, 0.25):
        w = (t >= a) & (t < a + 0.25)
        if w.sum():
            print('%.2f %7.2f %8.1f' % (a, np.nanmedian(f[w]), np.nanmedian(B[w])))

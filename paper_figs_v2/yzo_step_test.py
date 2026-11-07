"""SN 2020yzo: what causes the sharp MJD 59164.85 jump and the 59149.4-59150.3 depression in the current v2?
Background level and quality flags around each event, plus before/after maps of the difference image and the
background model around the SN."""
import numpy as np
import lightkurve as lk
import tessreduce as tr
from neighbour_regression import gaia_csv

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
TPF = 'data/v1_tpf/sn2020yzo.fits'
EVENTS = {'jump 59164.85': ((59164.0, 59164.8), (59164.9, 59165.6)),
          'dip start 59149.35': ((59148.5, 59149.3), (59149.4, 59150.3)),
          'dip end 59150.35': ((59149.4, 59150.3), (59150.4, 59151.2))}

if __name__ == '__main__':
    d = np.load('data/sn2020yzo.npz', allow_pickle=True)
    ra, dec = float(d['ra']), float(d['dec'])
    r = tr.tessreduce(tpf=TPF, catalogue_path=gaia_csv('sn2020yzo', ra, dec), calibrate=False, plot=False, verbose=0,
                      vector_path=VEC, quality_bitmask='default')
    t = r.mjd
    xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    xi, yi = int(round(xf)), int(round(yf))
    f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
    tp = lk.read(TPF, quality_bitmask='none')
    qd = dict(zip(np.round(np.asarray(tp.time.value) + 56999.5, 4), np.asarray(tp.quality)))
    qual = np.array([qd.get(round(x, 4), -1) for x in t])
    blev = np.nanmedian(r.bkg[:, yi - 4:yi + 5, xi - 4:xi + 5], (1, 2))
    field = np.nanmedian(r.bkg.reshape(len(t), -1), 1)
    np.set_printoptions(linewidth=200, precision=1, suppress=True)
    print('SN at', xf, yf, ' ref peak near SN %.0f' % np.nanmax(r.ref[yi - 3:yi + 4, xi - 3:xi + 4]))
    for lab, (b, a) in EVENTS.items():
        wb = (t > b[0]) & (t < b[1]); wa = (t > a[0]) & (t < a[1])
        print('\n== %s: SN %+.1f e/s; local bkg %.1f -> %.1f; field bkg %.1f -> %.1f; quality flags before %s after %s' % (
            lab, np.nanmedian(f[wa]) - np.nanmedian(f[wb]), np.nanmedian(blev[wb]), np.nanmedian(blev[wa]),
            np.nanmedian(field[wb]), np.nanmedian(field[wa]), np.unique(qual[wb]), np.unique(qual[wa])))
        s = np.s_[yi - 4:yi + 5, xi - 4:xi + 5]
        st = lambda c: np.nanmedian(c[wa], 0)[s] - np.nanmedian(c[wb], 0)[s]
        print('difference-image step:\n', st(r.flux))
        print('background-model step:\n', st(r.bkg))
        k = np.where(wb | wa)[0]
        j = k[np.argmax(np.abs(np.diff(f[k])))] if len(k) > 1 else None
    w = (t > 59164.6) & (t < 59165.1)
    print('\ncadences across the jump: MJD, SN, local bkg, field bkg, quality')
    for k in np.where(w)[0]:
        print('%.4f %7.1f %8.1f %8.1f %6d' % (t[k], f[k], blev[k], field[k], qual[k]))
    np.savez('data/compare_v2/yzo_diag.npz', t=t, f=f, blev=blev, field=field, qual=qual)

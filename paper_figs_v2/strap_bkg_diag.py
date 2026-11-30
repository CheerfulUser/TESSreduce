"""Where does the strap excess enter the pass-1 background? SN 2020fqv (Sector 23): run the reduction's pass-1 steps
(reference, mask, background with rerun_negative=True as in reduce) serially, capture frame 0 of every Smooth_bkg
call, and compare the strap excess at the strap columns (strap table) in: the raw frame, each smooth fit, the final
pass-1 background, and the QE."""
import numpy as np
from scipy.ndimage import median_filter
import sys
import tessreduce as tr
# the package exports a class named tessreduce, which shadows the module of the same name
trmod = sys.modules['tessreduce.tessreduce']

TPF = '/Users/rridden/Documents/work/data/tess/2020fqv.fits'
VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
CAT = 'data/fqv_variants/gaia_fqv.csv'
FRAME = 0
captured = []
_orig = trmod.Smooth_bkg


def capture(frame, *a, **k):
    out = _orig(frame, *a, **k)
    captured.append(np.array(out))
    return out


trmod.Smooth_bkg = capture

# record the background after each later pass-1 stage, and the per-frame QE ratio before time smoothing
stages = {}
_fix = trmod.fix_background_anomalies


def fix_capture(bkg, *a, **k):
    stages['before anomaly fix'] = np.array(bkg[FRAME])
    out = _fix(bkg, *a, **k)
    stages['after anomaly fix'] = np.array(out[0][FRAME])
    return out


trmod.fix_background_anomalies = fix_capture
_orig_qe = trmod.tessreduce._calc_qe


def qe_capture(self):
    from astropy.stats import sigma_clipped_stats
    strap_data = (self.flux) * ((self.mask & 4) > 0) * (~self.mask & 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        q = strap_data / self.bkg
    q[~np.isfinite(q)] = np.nan
    _, med, _ = sigma_clipped_stats(q[FRAME:FRAME + 1], axis=1, sigma_upper=2)
    stages['qe ratio (frame, before smoothing)'] = med[0]
    stages['bkg at QE step'] = np.array(self.bkg[FRAME])
    mk = np.asarray(self.mask)
    mk2 = mk[FRAME] if mk.ndim == 3 else mk
    print('mask at QE step: dtype %s, ndim %d' % (mk.dtype, mk.ndim))
    for c in (40, 41, 42, 43, 84, 85, 88, 89):
        col = mk2[:, c].astype(int)
        print('  col %d: strap bit %d/%d rows, source bit %d, values %s' % (
            c, ((col & 4) > 0).sum(), len(col), ((col & 1) > 0).sum(), np.unique(col).tolist()))
    return _orig_qe(self)


trmod.tessreduce._calc_qe = qe_capture
r = tr.tessreduce(tpf=TPF, reduce=False, plot=False, verbose=0, catalogue_path=CAT, vector_path=VEC)
r.parallel = False
r.get_ref()
r.make_mask(catalogue_path=r._catalogue_path, maglim=18, strapsize=7, scale=1)
nfr = len(r.flux)
r.background(rerun_negative=True)
fits = [np.array(captured[i * nfr + FRAME]) for i in range(len(captured) // nfr)]


def excess(img):
    c = np.nanmedian(img, axis=0)
    return c - median_filter(c, 11, mode='nearest')


strap = np.where(((np.asarray(r.mask) & 4) > 0).any(axis=0))[0]
cols = [c for c in (40, 41, 42, 43, 84, 85, 88, 89) if c < r.flux.shape[2]]
print('strap-masked columns:', strap.tolist())
rows = [('raw frame', excess(np.asarray(r.flux[FRAME])))]
rows += [('smooth fit %d' % (i + 1), excess(f)) for i, f in enumerate(fits)]
rows += [(k, excess(v)) for k, v in stages.items() if v.ndim == 2]
rows += [('final pass-1 bkg', excess(np.asarray(r.bkg[FRAME]))), ('final bkg / qe', excess(np.asarray(r.bkg[FRAME]) / np.asarray(r.qe[FRAME])))]
print('%-34s' % 'stage' + ''.join('%8d' % c for c in cols))
for lab, e in rows:
    print('%-34s' % lab + ''.join('%+8.1f' % e[c] for c in cols))
print('%-34s' % 'qe' + ''.join('%8.3f' % np.nanmedian(np.asarray(r.qe[FRAME])[:, c]) for c in cols))
qr = stages.get('qe ratio (frame, before smoothing)')
if qr is not None:
    print('%-34s' % 'qe ratio raw' + ''.join('%8.3f' % qr[c] for c in cols))

"""SN 2020bqr (Sector 20): why is the current TESSreduce light curve inverted relative to ISIS? Aperture against scene
photometry, with and without neighbours, and the neighbours kept with their separation from the SN."""
import io
import contextlib
import numpy as np
import tessreduce as tr
from fausnaugh_retest import bin8, VEC

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    obs = tr.sn_lookup('2020bqr', time='disc')
o = next((o for o in obs if o[3]), obs[0])
r = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC)
x, y = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
t = r.mjd
f_ap = r.diff_lc(phot_method='aperture', plot=False)[0][1]
f_sc, _ = r.scene_photometry(x, y, diff=True, snap='fixed')
nb, order = list(r._scene_neighbours), r._scene_bkg_order
f_nn, _ = r.scene_photometry(x, y, diff=True, snap='fixed', neighbours=False)
print('SN at pixel (%.2f, %.2f); background order %d; %d neighbours kept:' % (x, y, order, len(nb)))
for dx, dy in nb:
    print('   neighbour %.2f px from the SN' % np.hypot(dx - (x - round(x)), dy - (y - round(y))))
for lab, f in (('aperture', f_ap), ('scene', f_sc), ('scene, no neighbours', f_nn)):
    ok = np.isfinite(f)
    tb, fb = bin8(t[ok], f[ok])
    print('%-22s first day %+6.1f  last day %+6.1f e/s' % (lab, np.mean(fb[:3]), np.mean(fb[-3:])))
cat = r._scene_neighbour_cat()
d = np.hypot(cat['x'].values - x, cat['y'].values - y)
print('nearest catalogue sources (px, mag):', [(round(float(d[i]), 2), round(float(cat['mag'].values[i]), 2)) for i in np.argsort(d)[:5]])

# background model and reference at the SN: does the background absorb the SN as it brightens?
xi, yi = int(round(x)), int(round(y))
b_sn = np.nanmedian(np.asarray(r.bkg)[:, yi - 1:yi + 2, xi - 1:xi + 2], axis=(1, 2))
b_far = np.nanmedian(np.asarray(r.bkg)[:, yi - 12:yi + 13, xi - 12:xi + 13], axis=(1, 2))
ok = np.isfinite(b_sn)
tb, bb = bin8(t[ok], b_sn[ok] - b_far[ok])
print('background at SN minus 25x25 surroundings (8 h bins): first day %+.2f, last day %+.2f e/s' % (np.mean(bb[:3]), np.mean(bb[-3:])))
print('reference frames: indices %s, MJD %.2f-%.2f' % (np.atleast_1d(r.ref_ind)[:3], np.min(t[np.atleast_1d(r.ref_ind)]), np.max(t[np.atleast_1d(r.ref_ind)])))
mk = np.asarray(r.mask)
mk2 = mk[0] if mk.ndim == 3 else mk
print('mask bits at the SN pixel and 3x3:', np.unique(mk2[yi - 1:yi + 2, xi - 1:xi + 2]).tolist())

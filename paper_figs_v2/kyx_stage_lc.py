"""SN 2020kyx (Sector 25): the 3x3 SN flux at each reduction stage, 8-hour bins, against ISIS: raw - pass-1 background
(no reference subtracted, so it includes the host), the aligned frame - pass-1 background - reference (difference image
before pass 2), and the final difference image after pass 2. Shows at which stage the supernova's growth is lost."""
import io
import contextlib
import numpy as np
import tessreduce as tr
from fausnaugh_retest import VEC, bin8, isis_table

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    obs = tr.sn_lookup('2020kyx', time='disc')
o = next((o for o in obs if o[3]), obs[0])
r = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC,
                  quality_bitmask='default')
x, y = [int(round(float(np.ravel(v)[0]))) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
box = lambda c: np.nansum(np.asarray(c)[:, y - 1:y + 2, x - 1:x + 2], axis=(1, 2))
t = r.mjd
stages = {'raw - pass-1 bkg': box(r.flux_raw) - box(r.bkg_orig),
          'aligned - pass-1 bkg - ref': box(r._flux_aligned) - box(r.bkg_orig) - box(r.ref[None]),
          'final difference': box(r.flux)}
li = isis_table()
li = li[li.ID == 'SN2020kyx']
ti, fi = bin8(li.BTJD.values + 56999.5, li.rate.values)
for t0 in (58993.5, 58997.5, 59001.5, 59005.5):
    q = np.abs(t - t0) < 0.17
    print('MJD %.1f  ' % t0 + '  '.join('%s %+8.1f' % (k, np.nanmedian(v[q])) for k, v in stages.items())
          + '  | ISIS %+6.1f' % np.interp(t0, ti, fi))

# model-free check: raw 3x3 at the SN minus 9x the median of an annulus (radius 4-7 px) of unmasked pixels, aligned frames
yy, xx = np.indices(r.ref.shape)
rr = np.hypot(xx - x, yy - y)
mk = np.asarray(r.mask)
mk2 = mk[0] if mk.ndim == 3 else mk
ann = (rr >= 4) & (rr <= 7) & (mk2 == 0)
for lab, cube in (('raw frames', r.flux_raw), ('aligned frames', r._flux_aligned)):
    c = np.asarray(cube)
    core = np.nansum(c[:, y - 1:y + 2, x - 1:x + 2], axis=(1, 2))
    sky = np.nanmedian(c[:, ann], axis=1)
    v = core - 9 * sky
    print(lab + ':  ' + '  '.join('MJD %.1f %+7.1f' % (t0, np.nanmedian(v[np.abs(t - t0) < 0.17]))
                                  for t0 in (58993.5, 58997.5, 59001.5, 59005.5)) + '  (annulus pixels: %d)' % ann.sum())

# where is the growth? model-free change in the 3x3 sum (local annulus sky) between MJD 58997.5 and 59005.5 at every
# pixel within +-7 of the target, in the aligned frames
c = np.asarray(r._flux_aligned)
q1, q2 = np.abs(t - 58997.5) < 0.17, np.abs(t - 59005.5) < 0.17
grow = np.full((15, 15), np.nan)
for j, yc in enumerate(range(y - 7, y + 8)):
    for i, xc in enumerate(range(x - 7, x + 8)):
        rr = np.hypot(xx - xc, yy - yc)
        ann = (rr >= 4) & (rr <= 7) & (mk2 == 0)
        v = np.nansum(c[:, yc - 1:yc + 2, xc - 1:xc + 2], axis=(1, 2)) - 9 * np.nanmedian(c[:, ann], axis=1)
        grow[j, i] = np.nanmedian(v[q2]) - np.nanmedian(v[q1])
jm, im = np.unravel_index(np.nanargmax(grow), grow.shape)
print('growth 58997.5 -> 59005.5: at the target %+.1f; maximum %+.1f at offset (%+d, %+d) px; rms over the map %.1f' % (
    grow[7, 7], np.nanmax(grow), im - 7, jm - 7, np.nanstd(grow)))
import pandas as pd, os
z = pd.read_csv(os.path.join('data', 'fausnaugh_retest', 'SN2020kyx_ztf.csv'))
rc = [cn for cn in z.columns if cn.lower() in ('ra', 'meanra', 'ra_deg')]
print('sn_lookup position %.6f %.6f; ZTF table columns with positions: %s' % (r.ra, r.dec, rc))
if rc:
    dc = [cn for cn in z.columns if cn.lower() in ('dec', 'meandec', 'dec_deg')][0]
    print('ZTF median position %.6f %.6f -> offset %.2f arcsec' % (z[rc[0]].median(), z[dc].median(),
          3600 * np.hypot((z[rc[0]].median() - r.ra) * np.cos(np.radians(r.dec)), z[dc].median() - r.dec)))

# is the SN on a strap? strap bit and QE at the SN columns, and how the QE there varies through the sector
qe = np.asarray(r.qe)
print('SN column %d: strap bit in mask %s; strap columns within +-3: %s' % (
    x, bool((mk2[:, x] & 4).any()), [xc - x for xc in range(x - 3, x + 4) if (mk2[:, xc] & 4).any()]))
for xc in range(x - 1, x + 2):
    q = np.nanmedian(qe[:, y - 3:y + 4, xc], axis=1)
    print('  column %+d: QE median %.4f, 5-95%% over time %.4f-%.4f' % (xc - x, np.nanmedian(q), *np.nanpercentile(q, [5, 95])))
# implied strap excess in the 3x3 box: (QE - 1) x background, at the four epochs
exc = np.nansum((qe[:, y - 1:y + 2, x - 1:x + 2] - 1) * np.asarray(r.bkg_orig)[:, y - 1:y + 2, x - 1:x + 2] / qe[:, y - 1:y + 2, x - 1:x + 2], axis=(1, 2))
print('strap excess in the 3x3 box (QE-1)*bkg: ' + '  '.join('MJD %.1f %+7.1f' % (t0, np.nanmedian(exc[np.abs(t - t0) < 0.17]))
                                                          for t0 in (58993.5, 58997.5, 59001.5, 59005.5)))

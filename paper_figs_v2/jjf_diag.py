"""SN 2020jjf (Sector 24): where do the smooth ramps in the TESSreduce light curve come from? Time series at the SN
(3x3 pixels) of the raw counts, the pass-1 and final background models, and the difference image, against the
TESSreduce light curve and the ISIS light curve of Fausnaugh et al. (2023)."""
import io
import os
import contextlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tessreduce as tr
from fausnaugh_retest import bin8, VEC, OUT, isis_table

NAME = os.environ.get('SN', 'SN2020jjf')
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    obs = tr.sn_lookup(NAME.replace('SN', ''), time='disc')
o = next((o for o in obs if o[3]), obs[0])
r = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC,
                  quality_bitmask=os.environ.get('QMASK', 'hard'), center_mask=int(os.environ.get('CMASK', 3)))
x, y = [int(round(float(np.ravel(v)[0]))) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
t = r.mjd
box = lambda c: np.nansum(np.asarray(c)[:, y - 1:y + 2, x - 1:x + 2], axis=(1, 2))
series = {'raw counts': box(r.flux_raw), 'pass-1 background': box(r.bkg_orig), 'final background': box(r.bkg),
          'difference image': box(r.flux), 'TESSreduce light curve': np.asarray(r.lc[1], float)}
li = isis_table()
li = li[li.ID == NAME]
fig, axs = plt.subplots(len(series) + 1, 1, figsize=(8, 11), sharex=True)
for ax, (lab, v) in zip(axs, series.items()):
    ok = np.isfinite(v)
    ax.plot(t[ok], v[ok], '.', ms=1, color='0.5')
    tb, fb = bin8(t[ok], v[ok])
    ax.plot(tb, fb, 'k-', lw=1)
    ax.set_ylabel(lab, fontsize=8)
axs[-1].plot(li.BTJD + 56999.5, li.rate, '.', ms=1, color='red')
tb, fb = bin8(li.BTJD.values + 56999.5, li.rate.values)
axs[-1].plot(tb, fb, 'r-', lw=1)
axs[-1].set_ylabel('ISIS (F23)', fontsize=8)
axs[-1].set_xlabel('MJD')
fig.suptitle(f'{NAME} Sector {int(o[2])}: 3x3 pixels at the SN')
path = os.path.join(OUT, f"{NAME}_diag_{os.environ.get('QMASK', 'hard')}_c{os.environ.get('CMASK', 3)}.png")
fig.savefig(path, dpi=110, bbox_inches='tight')
os.system(f'open {path}')
# numbers: correlation of the light curve's slow trend with the background at the SN
lc = series['TESSreduce light curve']
ok = np.isfinite(lc) & np.isfinite(series['final background'])
tb, fl = bin8(t[ok], lc[ok])
_, fbk = bin8(t[ok], series['final background'][ok])
print('%s: correlation of 8-h binned light curve with background at the SN: r = %.2f; ref frame MJD %.2f' % (
    NAME, np.corrcoef(fl, fbk)[0, 1], t[np.atleast_1d(r.ref_ind)[0]]))
print('saved', path)

"""SN 2020kyx (Sector 25): is the supernova's rise in the difference images, and where? 21x21 stamps of the
difference image around the SN position, 8-hour medians at three epochs in orbit 2 minus one before the rise, with the
target position marked; plus the pass-1 background minus its own value at the start of orbit 2 at the same epochs."""
import io
import os
import contextlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tessreduce as tr
from fausnaugh_retest import VEC, OUT

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    obs = tr.sn_lookup('2020kyx', time='disc')
o = next((o for o in obs if o[3]), obs[0])
r = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC,
                  quality_bitmask='default')
xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
x, y = int(round(xf)), int(round(yf))
t = r.mjd
h = 10
epochs = [58993.5, 58997.5, 59001.5, 59006.5]  # one before the rise (end of orbit 1), three through orbit 2
cut = lambda c, t0: np.nanmedian(np.asarray(c)[(t > t0 - 0.17) & (t < t0 + 0.17), y - h:y + h + 1, x - h:x + h + 1], axis=0)
d0 = cut(r.flux, epochs[0])
b0 = cut(r.bkg_orig, epochs[1])
fig, axs = plt.subplots(2, 3, figsize=(12, 8))
for j, t0 in enumerate(epochs[1:]):
    for i, (img, lab) in enumerate(((cut(r.flux, t0) - d0, 'difference - pre-rise'), (cut(r.bkg_orig, t0) - b0, 'pass-1 bkg - orbit-2 start'))):
        ax = axs[i, j]
        lim = np.nanpercentile(np.abs(img), 99)
        im = ax.imshow(img, origin='lower', cmap='RdBu_r', vmin=-lim, vmax=lim)
        ax.plot(h + xf - x, h + yf - y, 'k+', ms=12)
        ax.set_title(f'{lab}\nMJD {t0}', fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.046)
        c = img[h - 1:h + 2, h - 1:h + 2].sum()
        print(f'MJD {t0} {lab:28s}: 3x3 sum at SN {c:+8.1f}; peak in stamp {np.nanmax(img):+.1f} at offset '
              f'{np.unravel_index(np.nanargmax(img), img.shape)[1] - h:+d},{np.unravel_index(np.nanargmax(img), img.shape)[0] - h:+d} px')
path = os.path.join(OUT, 'SN2020kyx_stamps.png')
fig.savefig(path, dpi=100, bbox_inches='tight')
os.system(f'open {path}')
print('saved', path)

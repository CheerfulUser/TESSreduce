"""Synthetic TESS - ATLAS o (AB) colour of a normal SN Ia (Hsiao et al. 2007 template, sncosmo) against phase, with
ZTF g - r for matching the observed colour. TESS response: calibrimbore examples/tess.dat; ATLAS o and c: SVO Filter
Profile Service (Misc/Atlas.orange, Misc/Atlas.cyan), saved in data/bandpasses."""
import matplotlib
matplotlib.use('Agg')
import os
import numpy as np
import sncosmo
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tw, tt = np.loadtxt('/Users/rridden/Documents/work/code/calibrimbore/examples/tess.dat')[:, :2].T
sncosmo.register(sncosmo.Bandpass(tw, tt, name='tess_cb'), force=True)
for f, n in (('orange', 'atlas_o'), ('cyan', 'atlas_c')):
    w, r = np.loadtxt(os.path.join(HERE, 'data', 'bandpasses', f'atlas_{f}.dat')).T
    sncosmo.register(sncosmo.Bandpass(w, r, name=n), force=True)
m = sncosmo.Model('hsiao')
m.set(z=0.02, amplitude=1e-9)
ph = np.arange(-15, 31, 1.0)
mag = {b: m.bandmag(b, 'ab', ph) for b in ('tess_cb', 'atlas_o', 'ztfg', 'ztfr')}
d = mag['tess_cb'] - mag['atlas_o']
gr = mag['ztfg'] - mag['ztfr']
for p in (-15, -10, -5, 0, 5, 10, 20):
    i = np.argmin(abs(ph - p))
    print('phase %+3d d: TESS - o %+.3f mag, g - r %+.3f' % (p, d[i], gr[i]))
fw = 240 / 72.27
plt.rcParams.update({'font.family': 'serif', 'text.usetex': True, 'font.size': 8})
fig, ax = plt.subplots(figsize=(1.5 * fw, fw))
ax.plot(ph, d, '-', color='tab:blue', label='TESS $-$ ATLAS $o$')
ax.plot(ph, gr, '--', color='tab:orange', label='ZTF $g-r$')
ax.axhline(0, color='0.5', lw=0.5)
ax.set_xlabel('Phase from $B$ maximum (days)')
ax.set_ylabel('Colour (AB mag)')
ax.set_title('SN Ia template (Hsiao 2007), $z = 0.02$', fontsize=8)
ax.legend(fontsize=6, frameon=False)
out = os.path.join(HERE, 'data', 'fausnaugh_retest', 'snia_tess_minus_o.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)

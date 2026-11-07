"""SN 2020ghq light curves: as reduced vs kernel-matched (non-negative, source-mask pixels, time-smoothed kernels)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

d = np.load('data/compare_v2/sn2020ghq_kernel_spatial.npz')
t = d['t']
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for a, key, lab, c in ((ax[0], 'as_reduced', 'As reduced', 'k'), (ax[1], 'local_nn_R25', 'Sharp reference + local kernel (R = 25 px, 0.25 d smoothed)', 'C0')):
    a.plot(t, d[key], '.', ms=1.5, color=c, label=lab)
    a.axvspan(58933.2, 58935.0, color='orange', alpha=0.2, label='Bump window')
    a.axhline(0, color='grey', lw=0.5)
    a.set_ylabel('Flux (e/s)')
    a.legend(loc='upper left', fontsize=8)
ax[1].set_xlabel('MJD')
fig.savefig('sn2020ghq_kernel_local_lc.png', dpi=150, bbox_inches='tight')

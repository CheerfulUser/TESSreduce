"""Plot SN 2020fqv scene light curves with and without the free host-nucleus/neighbour components."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D = 'data/fqv_variants/'
fig, axs = plt.subplots(2, 1, figsize=(9, 6))
for ax, lim in zip(axs, [None, (58930, 58940)]):
    for f, c, lab in [('nb_no_neighbours', 'grey', 'Scene, no neighbours'), ('package_scene', 'k', 'TESSreduce diff_lc (free Gaia neighbours)')]:
        t, y = np.load(D + f + '.npy')
        ax.plot(t, y, '.', ms=2, c=c, label=lab)
    ax.axvline(58935.6, c='r', ls=':', lw=1)
    ax.set_ylabel('Flux (e/s)')
axs[1].set_xlim(58930, 58940)
axs[1].set_ylim(-270, -150)
axs[1].set_xlabel('MJD')
axs[0].legend(loc='upper left', markerscale=4)
axs[0].set_title('SN 2020fqv (offline test reduction, uncalibrated)')
fig.tight_layout()
fig.savefig('diagnostics/fqv_neighbour_fix.png', dpi=150, bbox_inches='tight')

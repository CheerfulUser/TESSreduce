"""Plot SN 2020fqv package light curves before and after the iterative residual-shift refinement."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D = 'data/fqv_variants/'
fig, axs = plt.subplots(2, 1, figsize=(9, 6))
for ax in axs:
    for f, c, lab in [('nb_no_neighbours', 'silver', 'Original (no neighbours)'), ('package_scene', 'royalblue', 'Free neighbours'),
                      ('refine_True', 'k', 'Free neighbours + refined shifts (converged)')]:
        t, y = np.load(D + f + '.npy')[:2]
        ax.plot(t, y, '.', ms=2, c=c, label=lab)
    ax.axvline(58935.6, c='r', ls=':', lw=1)
    ax.set_ylabel('Flux (e/s)')
axs[1].set_xlim(58928, 58940)
axs[1].set_ylim(-270, -140)
axs[1].set_xlabel('MJD')
axs[0].legend(loc='upper left', markerscale=4)
axs[0].set_title('SN 2020fqv (offline test reduction, uncalibrated)')
fig.tight_layout()
fig.savefig('diagnostics/fqv_refine_shifts.png', dpi=150, bbox_inches='tight')

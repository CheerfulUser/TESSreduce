"""Paper figure: the packaged fallback zeropoint map (tessreduce/tessellate_zp_map.csv) across the TESS focal plane,
in the physical layout of tessellate.zp_analysis.zp_focal_plane (per_cut=True): cameras stacked along the 96-degree
strip with camera 1 first (southern ordering), each camera a 2x2 CCD block placed per the TESS Instrument Handbook,
the top-row CCDs rotated 180 degrees, camera 1 at the bottom. Each CCD is drawn on a fine pixel grid evaluated with
field_calibration.zp_from_map, i.e. the bicubic spline through the cut centres that the fallback uses."""
import numpy as np
from paper_style import plt, fig_width, save, colorbar, CMAP
from tessreduce.field_calibration import zp_from_map

# tessellate.zp_analysis._CCD_ARRAY: per camera position, [row i (0 = top)][column j (0 = left)] CCD numbers
CCD_ARRAY = [[[4, 3], [1, 2]], [[4, 3], [1, 2]], [[2, 1], [3, 4]], [[2, 1], [3, 4]]]
CAM_ORDER = [1, 2, 3, 4]
N = 64  # samples per CCD side
CCD_PIX = np.linspace(1, 2048, N)

grid = np.full((4 * 2 * N, 2 * N), np.nan)
for cidx, cam in enumerate(CAM_ORDER):
    for i in range(2):
        for j in range(2):
            ccd = CCD_ARRAY[cidx][i][j]
            # CCD column = FFI array index + 1, including the 44 prescan columns; row 0 = low y
            g = np.array([[zp_from_map(cam, ccd, x + 44, y)[0] for x in CCD_PIX] for y in CCD_PIX])
            if i == 0:
                g = np.rot90(g, 2)                               # top-row CCDs are rotated 180 deg
            r0 = (cidx * 2 + (1 - i)) * N
            grid[r0:r0 + N, j * N:(j + 1) * N] = g
img = grid

vmin, vmax = np.nanpercentile(img, [1, 99])
# full column height less room for the caption: 0.85 x the aastex631 twocolumn \textheight (657.3 pt)
fig, ax = plt.subplots(figsize=(1 * fig_width, 0.85 * 657.3 / 72.27), constrained_layout=True)
im = ax.imshow(img, origin='lower', cmap=CMAP, vmin=vmin, vmax=vmax, aspect='equal')
for cidx, cam in enumerate(CAM_ORDER):
    if cidx:
        ax.axhline(cidx * 2 * N - 0.5, color='w', lw=2)
    ax.text(-0.8 * N / 8, cidx * 2 * N + N - 0.5, f'Camera {cam}', rotation=90, ha='right', va='center', fontsize=9)
ax.set_xticks([])
ax.set_yticks([])
colorbar(im, ax, 'Zeropoint (AB mag)')
save(fig, 'zp_focal_plane_v2.pdf')
print('zeropoint %.3f-%.3f (1st-99th percentile), median %.3f' % (vmin, vmax, np.nanmedian(img)))

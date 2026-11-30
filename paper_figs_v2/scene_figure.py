"""Paper figure: decomposition of the scene-photometry model for TOI-519 (Sector 7) on the reference image, as fitted by
scene_photometry(diff=False): the target PRF, the catalogue neighbour scene (every Gaia neighbour rendered through the
PRF at its catalogue flux ratio to the target, with one common scale), and the polynomial background, plus the
residual. Uses the package's scene_photom functions on the 9x9 stamp around the target."""
import os
import json
import numpy as np
import tessreduce as tr
from tessreduce import scene_photom as sp
from paper_style import plt, fig_width, save, colorbar, CMAP

HERE = os.path.dirname(os.path.abspath(__file__))
TPF = os.path.join(HERE, 'data', 'benchmark', 'tpf', 'toi519_s7_90.fits')
GAIA = os.path.join(HERE, 'data', 'neighbour_regression', 'gaia_toi519.csv')
VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
SIZE, PAD = 9, 3

r = tr.tessreduce(tpf=TPF, plot=False, verbose=0, calibrate=False, catalogue_path=GAIA, vector_path=VEC,
                  quality_bitmask='default')
st = json.load(open(os.path.join(HERE, 'data', 'toi519_s7_stats.json')))
xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(st['ra'], st['dec'], 0)]
# run the package fit once so the background order it chooses is the one shown
r.scene_photometry(xf, yf, diff=False, snap='fixed')
order = r._scene_bkg_order
xi, yi = int(round(xf)), int(round(yf))
half = SIZE // 2
cent = (SIZE - 1) / 2.0
tdx, tdy = xf - xi, yf - yi
col = int(np.clip(r.column - r.size // 2 + xi + 45, 45, 2090))
row = int(np.clip(r.row - r.size // 2 + yi + 1, 10, 2040))
prf = sp._prf_cache(r.camera, r.ccd, r.sector, col, row, r._prf_path)

ncat = r._scene_neighbour_cat()
dcol, drow = ncat['x'].values - xi, ncat['y'].values - yi
near = (np.abs(dcol) <= half + PAD) & (np.abs(drow) <= half + PAD)
k = np.where(near)[0][np.argmin(np.hypot(dcol[near] - tdx, drow[near] - tdy))]
others = near & (np.arange(len(dcol)) != k)
w = 10 ** (-0.4 * (ncat['mag'].values - ncat['mag'].values[k]))
target_col = sp.render_catalogue_scene(prf, SIZE, [(dcol[k], drow[k])], [1.0], pad=PAD)
nb_scene = sp.render_catalogue_scene(prf, SIZE, list(zip(dcol[others], drow[others])), w[others], pad=PAD)
A0, _ = sp.build_design_matrix(prf, cent, (tdx, tdy), [], SIZE, poly_order=order, include_psf_derivatives=False)
npoly = A0.shape[1] - 1
data = np.asarray(r.ref, float)[yi - half:yi + half + 1, xi - half:xi + half + 1].ravel()
A = np.column_stack([target_col, nb_scene, A0[:, -npoly:]])
ok = np.isfinite(data)
c = np.linalg.lstsq(A[ok], data[ok], rcond=None)[0]
parts = [c[0] * target_col, c[1] * nb_scene, A[:, 2:] @ c[2:]]
resid = data - sum(parts)
print('TOI-519 S7: %d catalogue neighbours in the scene; background order %d; target %.1f, neighbour scale %.3f; '
      'neighbour light %.0f%% of the stamp; residual rms %.2f e/s (%.2f%% of the stamp peak)' % (
          others.sum(), order, c[0], c[1], 100 * parts[1].sum() / np.nansum(data), np.nanstd(resid),
          100 * np.nanstd(resid) / np.nanmax(data)))

panels = [(data, 'Reference stamp'), (parts[0], 'Target PRF'), (parts[1], 'Neighbour scene'), (resid, 'Residual')]
lo, hi = np.nanmin(data), np.nanmax(data)
fig, axs = plt.subplots(1, 4, figsize=(3 * fig_width, 1 * fig_width), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.01, wspace=0.02)
for i, (ax, (img, title)) in enumerate(zip(axs, panels)):
    img = img.reshape(SIZE, SIZE)
    lims = (lo, hi) if i < 3 else np.nanpercentile(img, [1, 99])
    im = ax.imshow(img, origin='lower', cmap=CMAP, vmin=lims[0], vmax=lims[1])
    ax.set_title(title, fontsize=plt.rcParams['axes.labelsize'])
    ax.set_xlabel('Column')
    if i:
        ax.set_yticklabels([])
    # colourbar under each panel: axes appended beside shared panels overlap their neighbours
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, location='bottom')
    cb.set_label(r'$e^-\,s^{-1}$')
    cb.locator = plt.MaxNLocator(3)
    cb.update_ticks()
axs[0].plot(half + tdx, half + tdy, '+', color='red', ms=8)
sel = others & (np.abs(dcol) <= half + 0.5) & (np.abs(drow) <= half + 0.5)
axs[2].plot(half + dcol[sel], half + drow[sel], 'o', mfc='none', color='white', ms=3, mew=0.6)
axs[0].set_ylabel('Row')
save(fig, 'scene_photometry_v2.pdf')

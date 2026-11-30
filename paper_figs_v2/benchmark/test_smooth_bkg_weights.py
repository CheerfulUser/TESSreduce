"""S1 prototype: griddata linear interpolation + nearest extrapolation with the triangulation and the barycentric
weights built once per mask, applied to every frame as one sparse matrix product. Checked against
helpers.Smooth_bkg(frame, 0, interpolate=True) on real frames of the yzo cutout."""
import sys
import time
import numpy as np
import scipy.sparse as sps
from scipy.spatial import Delaunay, cKDTree
from scipy.ndimage import gaussian_filter

sys.path.insert(0, '/Users/rridden/Documents/work/code/tess/tessreduce/paper_figs_v2')
import tessreduce as tr
from tessreduce.helpers import Smooth_bkg
from neighbour_regression import gaia_csv


class LinearBackgroundInterpolator:
    """Interpolate the unmasked pixels of (ny, nx) frames over the masked ones: linear inside the convex hull of the
    valid pixels, nearest-neighbour outside it (as scipy griddata 'linear' + 'nearest' fallback). The valid-pixel set
    is fixed, so the Delaunay triangulation, barycentric weights and nearest indices are computed once and every
    frame is a single sparse matrix product."""

    def __init__(self, valid):
        valid = np.asarray(valid, bool)
        ny, nx = valid.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        self.valid = valid
        self.vidx = np.flatnonzero(valid.ravel())
        pts = np.column_stack([xx.ravel()[self.vidx], yy.ravel()[self.vidx]]).astype(float)
        q = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
        tri = Delaunay(pts)
        s = tri.find_simplex(q)
        inside = s >= 0
        rows, cols, vals = [], [], []
        if inside.any():
            T = tri.transform[s[inside]]                       # (n, 3, 2)
            d = q[inside] - T[:, 2]
            b = np.einsum('nij,nj->ni', T[:, :2], d)
            w = np.column_stack([b, 1 - b.sum(axis=1)])        # barycentric weights
            verts = tri.simplices[s[inside]]                   # (n, 3) indices into pts
            r = np.repeat(np.flatnonzero(inside), 3)
            rows.append(r)
            cols.append(verts.ravel())
            vals.append(w.ravel())
        if (~inside).any():
            _, nn = cKDTree(pts).query(q[~inside])
            rows.append(np.flatnonzero(~inside))
            cols.append(nn)
            vals.append(np.ones((~inside).sum()))
        self.W = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(ny * nx, len(self.vidx)))
        self.shape = (ny, nx)

    def __call__(self, frames, gauss_smooth=0):
        """frames: (nfr, ny, nx) or (ny, nx); masked pixels are ignored (their values may be NaN)."""
        f = np.asarray(frames, float)
        single = f.ndim == 2
        f = f.reshape(-1, self.shape[0] * self.shape[1])[:, self.vidx]
        out = (self.W @ f.T).T.reshape(-1, *self.shape)
        if gauss_smooth > 0:
            out = np.array([gaussian_filter(o, gauss_smooth) for o in out])
        return out[0] if single else out


if __name__ == '__main__':
    tpf = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0031-4-3_100.883958_-72.590369_90x90_astrocut.fits'
    tess = tr.tessreduce(tpf=tpf, plot=False, verbose=0, reduce=False)
    tess._catalogue_path = gaia_csv('yzo', float(tess.ra), float(tess.dec))
    tess.get_ref()
    tess.make_mask(catalogue_path=tess._catalogue_path, maglim=18, strapsize=7, scale=1)
    frac = np.nansum((tess.mask == 0) * 1.) / tess.mask.size
    if frac < 0.05:  # reduce() rebuilds a sparser mask in this case
        tess.make_mask(catalogue_path=tess._catalogue_path, maglim=15, strapsize=7, scale=0.2)
    m = (tess.mask == 0) * 1.
    m[m == 0] = np.nan
    flux = np.asarray(tess.flux[:300], float)
    # the per-frame valid set is the static mask minus any non-finite pixel of that frame
    static_valid = np.isfinite(m) & np.isfinite(flux).all(axis=0)
    print('valid pixels', static_valid.sum(), 'of', static_valid.size, '(frames with extra NaNs:',
          int((np.isfinite(flux).sum(axis=(1, 2)) != np.isfinite(flux).all(axis=0).sum()).sum()), ')')
    mm = np.where(static_valid, 1.0, np.nan)

    t0 = time.perf_counter()
    interp = LinearBackgroundInterpolator(static_valid)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    new = interp(flux)
    t_new = time.perf_counter() - t0
    t0 = time.perf_counter()
    old = np.array([Smooth_bkg(fr * mm, 0, True) for fr in flux])
    t_old = time.perf_counter() - t0
    d = np.abs(new - old)
    print(f'build {t_build:.2f}s, new {t_new:.2f}s, old (serial) {t_old:.2f}s for {len(flux)} frames')
    print(f'max |diff| {d.max():.3e}, max rel {np.nanmax(d / np.abs(old)):.3e}, n(|diff|>1e-9) {np.sum(d > 1e-9)}')
    # with the gaussian smoothing used in the negative-correction rerun
    new4 = interp(flux[:20], gauss_smooth=4)
    old4 = np.array([Smooth_bkg(fr * mm, 4, True) for fr in flux[:20]])
    print(f'gauss 4: max |diff| {np.abs(new4 - old4).max():.3e}')

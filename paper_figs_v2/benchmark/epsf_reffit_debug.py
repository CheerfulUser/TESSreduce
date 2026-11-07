"""Step through FramePSFModel._fit_reference_fluxes on yzo and print the node sums per iteration, with and without
the signal-pixel restriction and the faint-star subtraction, to find what drives the base ePSF negative."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reduction import VEC
from neighbour_regression import gaia_csv
import tessreduce as tr
from tessreduce.frame_psf import FramePSFModel, _background_basis
tess = tr.tessreduce(tpf=sys.argv[1], plot=False, verbose=0, phot_method='scene', quality_bitmask='default', vector_path=VEC, reduce=False)
tess._catalogue_path = gaia_csv('yzo', float(tess.ra), float(tess.dec)); tess.reduce()
m = FramePSFModel(tess, fit=False)
inside = (m.cat_x > -3) & (m.cat_x < m.nx + 2) & (m.cat_y > -3) & (m.cat_y < m.ny + 2) & np.isfinite(m.cat_mag)
idx = np.flatnonzero(inside); zp = float(tess.zp); flux0 = 10 ** (-0.4 * (m.cat_mag[idx] - zp))
ref = np.nan_to_num(np.asarray(tess.ref, float)); cx, cy = (m.nx - 1) / 2, (m.ny - 1) / 2
W = [m.grid.weights(x - cx, y - cy, m.ny, m.nx, cy, cx) for x, y in zip(m.cat_x[idx], m.cat_y[idx])]
B = _background_basis(m.ny, m.nx); d = ref.ravel(); ok = np.isfinite(d); n2 = m.grid.n ** 2
use = m.cat_mag[idx] < 15
print(f'{len(idx)} stars, {use.sum()} bright; ref median {np.median(d):.1f}, max {d.max():.0f}')
for restrict in (False, True):
    for subtract_faint in (False, True):
        g = m.grid.model.copy(); scale = np.median(np.maximum(flux0, 1)) ** 2; lam_f = np.r_[0.1 * scale / np.maximum(flux0, 1) ** 2, np.zeros(3)]
        for it in range(3):
            A = np.column_stack([w @ g for w in W] + [B]); N = A[ok].T @ A[ok] + np.diag(lam_f); b = A[ok].T @ d[ok] + lam_f * np.r_[flux0, np.zeros(3)]
            sol = np.linalg.solve(N, b); F = sol[:len(idx)]; F = np.where(np.isfinite(F) & (F > 0), F, flux0); c_bkg = sol[len(idx):]
            Ag = sum(F[k] * W[k] for k in np.flatnonzero(use)).toarray()
            faint = sum(F[k] * W[k] for k in np.flatnonzero(~use))
            d_g = d - (faint @ g if subtract_faint else 0) - B @ c_bkg
            sig = (Ag @ g) > 0.01 * np.max(Ag @ g) if restrict else np.ones(len(d), bool)
            okg = ok & sig
            lam_g = np.full(n2, 0.1 * np.median(np.abs(Ag).sum(axis=0)))
            Ng = Ag[okg].T @ Ag[okg] + np.diag(lam_g); bg = Ag[okg].T @ d_g[okg] + lam_g * m.grid.model
            g = np.linalg.solve(Ng, bg)
            bright3 = np.argsort(-F)[:3]
            print(f'restrict={restrict} faint_sub={subtract_faint} iter {it}: g sum {g.sum():+.3f} (model {m.grid.model.sum():.3f}), g min {g.min():+.4f} max {g.max():.4f}, 9x9 render {(m.grid.stamp_weights(0,0,9) @ g).sum():+.4f}; F/flux0 brightest {np.round(F[bright3]/flux0[bright3], 3)}; c_bkg {np.round(c_bkg, 2)}; pixels used {okg.sum()}; lam_g {lam_g[0]:.1f}; diag(Ng) median {np.median(np.diag(Ng)):.1f}')

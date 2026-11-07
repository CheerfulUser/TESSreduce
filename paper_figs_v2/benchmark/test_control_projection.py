"""S2 prototype: the control-position false-flux score of scene_photom.select_neighbours_by_controls without one
lstsq per control. The fitted amplitude of a control column c appended to the design matrix A equals
r.D / r.r with r = c - Q Q^T c (c orthogonalised against A), so one QR of A serves every control."""
import time
import numpy as np


def control_coeffs_lstsq(A, ctrl_cols, D):
    return np.array([np.linalg.lstsq(np.column_stack([A, cc]), D.T, rcond=None)[0][-1] for cc in ctrl_cols])


def control_coeffs_qr(A, ctrl_cols, D):
    Q, _ = np.linalg.qr(A)
    C = np.column_stack(ctrl_cols)                 # (npix, nctrl)
    R = C - Q @ (Q.T @ C)
    return (R.T @ D.T) / np.sum(R * R, axis=0)[:, None]


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    npix, nfr, ncol, nctrl = 81, 3445, 7, 36
    A = rng.normal(size=(npix, ncol))
    A[:, -1] = 1.0
    ctrl = [np.abs(rng.normal(size=npix)) for _ in range(nctrl)]
    D = rng.normal(size=(nfr, npix)) * 50 + (A @ rng.normal(size=(ncol, nfr))).T * 100
    t0 = time.perf_counter(); a = control_coeffs_lstsq(A, ctrl, D); t1 = time.perf_counter() - t0
    t0 = time.perf_counter(); b = control_coeffs_qr(A, ctrl, D); t2 = time.perf_counter() - t0
    print(f'lstsq {t1:.3f}s  qr {t2:.4f}s  max |diff| {np.abs(a - b).max():.3e}  max rel {np.max(np.abs(a - b) / np.abs(a)):.3e}')

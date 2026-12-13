import os
import time
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import (
	binary_dilation,
	maximum_filter,
	shift as nd_shift,
	spline_filter,
)
from scipy.signal import fftconvolve

from .cat_mask import Big_sat, detect_straps_empirical
from .catalog_tools import Get_Gaia, external_load_cat
from .helpers import _shift_one


_STRAPS_CSV_CACHE = None


def _load_straps_csv():
	global _STRAPS_CSV_CACHE
	if _STRAPS_CSV_CACHE is None:
		pkg_dir = os.path.dirname(os.path.abspath(__file__))
		_STRAPS_CSV_CACHE = pd.read_csv(os.path.join(pkg_dir, 'tess_straps.csv'))['Column'].to_numpy(dtype=int)
	return _STRAPS_CSV_CACHE


def bspline_basis_1d(x, knots, degree=3):
	"""Evaluate 1D clamped B-spline basis columns on grid `x`."""
	n_b = len(knots) - degree - 1
	B = np.empty((len(x), n_b), dtype=np.float64)
	for j in range(n_b):
		c = np.zeros(n_b, dtype=np.float64)
		c[j] = 1.0
		B[:, j] = BSpline(knots, c, degree)(x)
	return B


def build_separable_2d_spline(ny, nx, knot_step=10.0, lam=25.0):
	"""Build separable 1D cubic B-spline bases `(By, Bx)` and exact 2D thin-plate
	second-difference penalty `P_pen` (`(K, K)`)."""
	n_int_y = max(int(np.round(ny / knot_step)) - 1, 2)
	n_int_x = max(int(np.round(nx / knot_step)) - 1, 2)
	ky_int = np.linspace(0.0, ny - 1.0, n_int_y + 2)[1:-1]
	kx_int = np.linspace(0.0, nx - 1.0, n_int_x + 2)[1:-1]
	knots_y = np.concatenate([np.zeros(4), ky_int, np.full(4, ny - 1.0)])
	knots_x = np.concatenate([np.zeros(4), kx_int, np.full(4, nx - 1.0)])

	By = bspline_basis_1d(np.arange(ny, dtype=np.float64), knots_y, degree=3)
	Bx = bspline_basis_1d(np.arange(nx, dtype=np.float64), knots_x, degree=3)
	ky_n, kx_n = By.shape[1], Bx.shape[1]

	D2y = By[2:, :] - 2.0 * By[1:-1, :] + By[:-2, :]
	D2x = Bx[2:, :] - 2.0 * Bx[1:-1, :] + Bx[:-2, :]
	D1y = By[1:, :] - By[:-1, :]
	D1x = Bx[1:, :] - Bx[:-1, :]

	Gy = By.T @ By
	Gx = Bx.T @ Bx
	P2y = D2y.T @ D2y
	P2x = D2x.T @ D2x
	P1y = D1y.T @ D1y
	P1x = D1x.T @ D1x

	P_pen = lam * (np.kron(Gy, P2x) + np.kron(P2y, Gx) + 2.0 * np.kron(P1y, P1x)) + 1e-6 * np.eye(ky_n * kx_n)
	return By, Bx, P_pen


def separable_normal_matrix(By, Bx, w_2d, P_pen):
	"""Compute exact `(By (x) Bx)^T diag(w_2d) (By (x) Bx) + P_pen` without forming dense `Phi`."""
	ky_n = By.shape[1]
	kx_n = Bx.shape[1]
	tx = np.einsum('yx,xj,xl->yjl', np.asarray(w_2d, dtype=np.float64), Bx, Bx)
	H = np.einsum('yi,yk,yjl->ijkl', By, By, tx).reshape(ky_n * kx_n, ky_n * kx_n)
	return H + P_pen


def _eval_spline_batch_cpu(By, Bx, A_flat):
	"""Evaluate `(Phi @ A_flat.T).T` as `(C, ny, nx)` via 2D separable GEMMs."""
	C = A_flat.shape[0]
	ky_n, kx_n = By.shape[1], Bx.shape[1]
	A_3d = A_flat.reshape(C, ky_n, kx_n)
	tmp = np.matmul(By[None, :, :], A_3d)
	return np.matmul(tmp, Bx.T[None, :, :])


def _proj_spline_batch_cpu(By, Bx, R_3d):
	"""Evaluate `(Phi.T @ R_flat.T).T` as `(C, K)` via 2D separable GEMMs."""
	C = R_3d.shape[0]
	ky_n, kx_n = By.shape[1], Bx.shape[1]
	tmp = np.matmul(By.T[None, :, :], R_3d)
	return np.matmul(tmp, Bx[None, :, :]).reshape(C, ky_n * kx_n)


def physical_strap_columns(nx, column_1based, expand=1, flux_cube=None):
	"""Return sorted int array of physical strap columns (+/- `expand` px lateral spread) in `0..nx-1`."""
	col = int(column_1based) if column_1based is not None else 0
	if col > 0:
		straps_csv = _load_straps_csv()
		in_cut = straps_csv - col + 44
		in_cut = in_cut[(in_cut >= -expand) & (in_cut < nx + expand)]
		cols = set()
		for c in in_cut:
			for d in range(-expand, expand + 1):
				cc = int(c) + d
				if 0 <= cc < nx:
					cols.add(cc)
		return np.array(sorted(cols), dtype=int)
	if flux_cube is not None:
		return detect_straps_empirical(flux_cube, size=max(2 * int(expand) + 1, 1))
	return np.array([], dtype=int)


def quiet_ref_indices(cube, mjd, ref_ind, time_window=0.85, max_frames=300,
					  ref_start=None, ref_stop=None, use_gpu=False):
	"""Select up to `max_frames` quiet reference frames within `ref_ind`'s orbit segment."""
	T, ny, nx = cube.shape
	if use_gpu:
		from .gpu_backend import _auto_chunk, _require_gpu
		cp, _, _ = _require_gpu()
		med_t = np.empty(T, dtype=np.float64)
		nz_t = np.empty(T, dtype=bool)
		c_step = _auto_chunk(512, ny, nx, min_chunk=64)
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			g = cp.asarray(cube[s0:s1], dtype=cp.float64)
			med_t[s0:s1] = cp.asnumpy(cp.nanmedian(g, axis=(1, 2)))
			nz_t[s0:s1] = cp.asnumpy(cp.nansum(g, axis=(1, 2)) != 0)
	else:
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			med_t = np.nanmedian(cube, axis=(1, 2))
			nz_t = np.nansum(cube, axis=(1, 2)) != 0

	valid = np.isfinite(med_t) & nz_t
	if ref_start is not None:
		valid[:max(0, int(ref_start))] = False
	if ref_stop is not None:
		valid[min(T, int(ref_stop)):] = False
	if not valid.any():
		return np.array([int(ref_ind)], dtype=int)

	mjd_arr = np.asarray(mjd, dtype=np.float64)
	breaks = np.where(np.diff(mjd_arr) > 0.45)[0] + 1
	seg_id = np.searchsorted(breaks, np.arange(T), side='right')
	in_seg = valid & (seg_id == seg_id[int(ref_ind)])
	if in_seg.sum() < 5:
		in_seg = valid

	seg_vals = med_t[in_seg]
	q_floor = float(np.nanpercentile(seg_vals, 25))
	q_mad = max(float(1.4826 * np.nanmedian(np.abs(seg_vals - np.nanmedian(seg_vals)))), 1.0)
	is_quiet = in_seg & (med_t <= q_floor + 2.5 * q_mad)

	dt = np.abs(mjd_arr - float(mjd_arr[ref_ind]))
	cand = np.where(is_quiet & (dt <= time_window))[0]
	if len(cand) < min(15, int(in_seg.sum())):
		cand = np.where(is_quiet)[0]
	if len(cand) < min(10, int(in_seg.sum())):
		cand = np.where(in_seg)[0]
	order = np.argsort(dt[cand])
	return np.sort(cand[order[:max_frames]])


def _median_eflux_2d(eflux, ny, nx, use_gpu=False):
	"""Compute 2D temporal median of `eflux` in spatial row strips without duplicating the cube."""
	if eflux is None:
		return None
	ef = np.asarray(eflux)
	if ef.ndim == 2:
		return np.asarray(ef, dtype=np.float64)
	if ef.ndim != 3:
		return None
	ef_med = np.empty((ny, nx), dtype=np.float64)
	row_step = 64 if (ny * nx > 16384) else ny
	if use_gpu:
		from .gpu_backend import _require_gpu
		cp, _, _ = _require_gpu()
		for r0 in range(0, ny, row_step):
			r1 = min(ny, r0 + row_step)
			sub_g = cp.asarray(ef[:, r0:r1, :], dtype=cp.float32)
			ef_med[r0:r1, :] = cp.asnumpy(cp.nanmedian(sub_g, axis=0)).astype(np.float64)
	else:
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			for r0 in range(0, ny, row_step):
				r1 = min(ny, r0 + row_step)
				ef_med[r0:r1, :] = np.nanmedian(np.asarray(ef[:, r0:r1, :], dtype=np.float32), axis=0).astype(np.float64)
	return ef_med


def build_spline_static_weights(ref_0, eflux, gaia_df, wcs, strap_cols,
								center_xy=None, center_half=3, eta=0.035,
								min_sky_frac=0.50, use_gpu=False):
	"""Build continuous inverse-variance static pixel weights with `Big_sat` bleed-trail
	masking, extended-galaxy protection, `min_sky_frac` crowded-field floor, and compact
	Gaia-core hunt exclusion."""
	ny, nx = ref_0.shape
	strap_2d = np.zeros((ny, nx), dtype=bool)
	if len(strap_cols) > 0:
		strap_2d[:, strap_cols] = True
	off_strap = (~strap_2d) & np.isfinite(ref_0)

	ef_med = _median_eflux_2d(eflux, ny, nx, use_gpu=use_gpu)
	if ef_med is not None and np.isfinite(ef_med).any():
		vals = ef_med[off_strap & np.isfinite(ef_med) & (ef_med > 0)]
		sigma_q = float(np.nanpercentile(vals, 25)) if len(vals) > 10 else float(np.nanmedian(ef_med))
		sigma_q = max(sigma_q, 0.25)
	else:
		rv = ref_0[off_strap]
		if len(rv) > 10:
			lq = rv[rv <= np.nanpercentile(rv, 35)]
			sigma_q = max(float(1.4826 * np.nanmedian(np.abs(lq - np.nanmedian(lq)))), 0.5)
		else:
			sigma_q = 1.0

	rv = ref_0[off_strap]
	med_q = float(np.nanpercentile(rv, 20)) if len(rv) > 10 else float(np.nanmedian(ref_0))

	S_cat = np.zeros((ny, nx), dtype=np.float64)
	sat_mask = np.zeros((ny, nx), dtype=bool)
	cat_core_mask = np.zeros((ny, nx), dtype=bool)
	yy_g, xx_g = np.mgrid[:ny, :nx]

	if gaia_df is not None and len(gaia_df) > 0:
		g = gaia_df.copy()
		if 'x' not in g.columns or 'y' not in g.columns:
			gx, gy = wcs.all_world2pix(g['ra'].values, g['dec'].values, 0)
			g['x'], g['y'] = gx, gy
		if 'mag' not in g.columns:
			if 'Gmag' in g.columns:
				g['mag'] = g['Gmag']
			elif 'RPmag' in g.columns:
				g['mag'] = g['RPmag'] + 0.3561
		if 'mag' in g.columns:
			sm = Big_sat(g[np.isfinite(g['mag'])], ref_0, scale=1.0)
			if len(sm) > 0:
				sat_mask = np.nansum(sm, axis=0) > 0

			gx = np.asarray(g['x'].values, dtype=np.float64)
			gy = np.asarray(g['y'].values, dtype=np.float64)
			gm = np.asarray(g['mag'].values, dtype=np.float64)
			keep = (
				np.isfinite(gx) & np.isfinite(gy) & np.isfinite(gm)
				& (gm < 19.5) & (gx >= -6) & (gx <= nx + 5) & (gy >= -6) & (gy <= ny + 5)
			)
			gx, gy, gm = gx[keep], gy[keep], gm[keep]
			flux_est = 10.0 ** (-0.4 * (gm - 20.6))
			hy, hx = np.mgrid[-14:15, -14:15]
			r2 = hx ** 2 + hy ** 2
			k_prof = 0.82 * np.exp(-0.5 * r2 / (0.90 ** 2)) + 0.18 * (1.0 + r2 / (1.8 ** 2)) ** (-2.2)
			k_prof /= np.sum(k_prof)
			for x0, y0, f0, m0 in zip(gx, gy, flux_est, gm):
				ix, iy = int(np.round(x0)), int(np.round(y0))
				y_lo, y_hi = max(0, iy - 14), min(ny, iy + 15)
				x_lo, x_hi = max(0, ix - 14), min(nx, ix + 15)
				if y_lo < y_hi and x_lo < x_hi:
					ky_lo = y_lo - (iy - 14)
					kx_lo = x_lo - (ix - 14)
					S_cat[y_lo:y_hi, x_lo:x_hi] += f0 * k_prof[ky_lo:ky_lo + (y_hi - y_lo), kx_lo:kx_lo + (x_hi - x_lo)]
				if m0 < 17.0 and -3 <= x0 <= nx + 2 and -3 <= y0 <= ny + 2:
					rc = 2.8 if m0 < 11.5 else 2.1
					cat_core_mask |= ((xx_g - x0) ** 2 + (yy_g - y0) ** 2) <= rc ** 2

	R_emp = np.maximum(np.nan_to_num(ref_0 - med_q, nan=0.0), 0.0)
	emp_sat = R_emp > 8.5e4
	if emp_sat.any():
		sat_mask |= binary_dilation(emp_sat, structure=np.ones((7, 3), dtype=bool))

	ext_bright = R_emp > 6.0 * sigma_q
	if off_strap.any() and np.mean((~ext_bright) & off_strap & (~sat_mask)) >= 0.32:
		yr, xr = np.ogrid[-2:3, -2:3]
		ext_mask = binary_dilation(ext_bright, structure=(xr ** 2 + yr ** 2 <= 4))
	else:
		ext_mask = np.zeros((ny, nx), dtype=bool)

	R_star = np.maximum(S_cat, 0.85 * R_emp)
	thresh = 10.0 * sigma_q
	core_ok = (R_star < thresh) & (~sat_mask) & (~ext_mask) & np.isfinite(ref_0)
	eff_ch = int(center_half) if center_half is not None else 0
	if center_xy is not None and eff_ch > 0:
		cx, cy = int(np.round(center_xy[0])), int(np.round(center_xy[1]))
		c_sub = R_emp[max(0, cy - 2):min(ny, cy + 3), max(0, cx - 2):min(nx, cx + 3)]
		if c_sub.size > 0 and float(np.nanmax(c_sub)) > 80.0 * sigma_q:
			eff_ch = max(eff_ch, 5)
		core_ok[max(0, cy - eff_ch):min(ny, cy + eff_ch + 1),
				max(0, cx - eff_ch):min(nx, cx + eff_ch + 1)] = False

	w_static = np.where(core_ok, 1.0 / (1.0 + (eta * R_star / sigma_q) ** 2), 0.0)

	elig = off_strap & (~sat_mask)
	if elig.any() and np.mean(w_static[off_strap] > 0) < min_sky_frac:
		pct = min(100.0 * (min_sky_frac + 0.08), 95.0)
		thresh_c = max(thresh, float(np.nanpercentile(R_star[elig], pct)))
		core_ok = (R_star <= thresh_c) & (~sat_mask) & np.isfinite(ref_0)
		if center_xy is not None and eff_ch > 0:
			cx, cy = int(np.round(center_xy[0])), int(np.round(center_xy[1]))
			core_ok[max(0, cy - eff_ch):min(ny, cy + eff_ch + 1),
					max(0, cx - eff_ch):min(nx, cx + eff_ch + 1)] = False
		w_static = np.where(core_ok, 1.0 / (1.0 + (eta * R_star / sigma_q) ** 2), 0.0)

	exclude_hunt = (w_static == 0.0) | cat_core_mask | sat_mask | ext_mask
	if center_xy is not None and eff_ch > 0:
		cx, cy = int(np.round(center_xy[0])), int(np.round(center_xy[1]))
		exclude_hunt[max(0, cy - eff_ch):min(ny, cy + eff_ch + 1),
					 max(0, cx - eff_ch):min(nx, cx + eff_ch + 1)] = True
	return w_static, R_star, sigma_q, sat_mask, exclude_hunt


def build_zero_sum_6modes():
	"""Four symmetric PSF breathing modes + two sub-pixel translation dipoles (`5x5` zero-sum)."""
	k_r1 = np.zeros((5, 5), dtype=np.float64)
	k_r1[2, 2] = -1.0
	for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
		k_r1[2 + dy, 2 + dx] = 0.25
	k_r2 = np.zeros((5, 5), dtype=np.float64)
	k_r2[2, 2] = -1.0
	r2_pts = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if 1 < dy ** 2 + dx ** 2 <= 5]
	for dy, dx in r2_pts:
		k_r2[2 + dy, 2 + dx] = 1.0 / len(r2_pts)
	k_e1 = np.zeros((5, 5), dtype=np.float64)
	k_e1[2, 1] = 0.5; k_e1[2, 3] = 0.5; k_e1[1, 2] = -0.5; k_e1[3, 2] = -0.5
	k_e2 = np.zeros((5, 5), dtype=np.float64)
	k_e2[1, 1] = 0.25; k_e2[3, 3] = 0.25; k_e2[1, 3] = -0.25; k_e2[3, 1] = -0.25
	k_dx = np.zeros((5, 5), dtype=np.float64)
	k_dx[2, 3] = 0.5; k_dx[2, 1] = -0.5
	k_dy = np.zeros((5, 5), dtype=np.float64)
	k_dy[3, 2] = 0.5; k_dy[1, 2] = -0.5
	return [k_r1, k_r2, k_e1, k_e2, k_dx, k_dy]


def _gpu_cho_solve(L_g, rhs_bk):
	"""Solve `(L L^T) X = rhs_bk.T` on GPU via two triangular cuBLAS solves."""
	from cupyx.scipy import linalg as cpx_linalg
	y = cpx_linalg.solve_triangular(L_g, rhs_bk.T, lower=True, check_finite=False)
	x = cpx_linalg.solve_triangular(L_g.T, y, lower=False, check_finite=False)
	return x.T


def batched_separable_pcg_cpu(By, Bx, P_pen, cf_precond, W_3d, Y_3d, A_init, n_cg=8):
	"""Solve `(Phi^T diag(W_t) Phi + P_pen) a_t = Phi^T (W_t Y_t)` on CPU via separable 2D GEMMs."""
	b = _proj_spline_batch_cpu(By, Bx, W_3d * Y_3d)
	x = np.asarray(A_init, dtype=np.float64).copy()

	Px = _eval_spline_batch_cpu(By, Bx, x)
	Ax = _proj_spline_batch_cpu(By, Bx, W_3d * Px) + x @ P_pen
	r = b - Ax
	z = cho_solve(cf_precond, r.T).T
	p = z.copy()
	rz = np.sum(r * z, axis=1)

	for _ in range(n_cg):
		active = rz > 1e-16
		if not np.any(active):
			break
		Pp = _eval_spline_batch_cpu(By, Bx, p)
		Ap = _proj_spline_batch_cpu(By, Bx, W_3d * Pp) + p @ P_pen
		pAp = np.maximum(np.sum(p * Ap, axis=1), 1e-18)
		alpha = np.where(active, rz / pAp, 0.0)
		x = x + alpha[:, None] * p
		r = r - alpha[:, None] * Ap
		z = cho_solve(cf_precond, r.T).T
		rz_new = np.sum(r * z, axis=1)
		beta = np.where(active, rz_new / np.maximum(rz, 1e-18), 0.0)
		p = z + beta[:, None] * p
		rz = rz_new
	return x


def batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_precond_g, W_3d_g, Y_3d_g, A_init_g, n_cg=8):
	"""Solve `(Phi^T diag(W_t) Phi + P_pen) a_t = Phi^T (W_t Y_t)` on GPU via separable 2D cuBLAS GEMMs."""
	import cupy as cp
	C = Y_3d_g.shape[0]
	ky_n, kx_n = By_g.shape[1], Bx_g.shape[1]
	K = ky_n * kx_n

	def _eval_g(A_f):
		tmp = cp.matmul(By_g[None, :, :], A_f.reshape(C, ky_n, kx_n))
		return cp.matmul(tmp, Bx_g.T[None, :, :])

	def _proj_g(R_3):
		tmp = cp.matmul(By_g.T[None, :, :], R_3)
		return cp.matmul(tmp, Bx_g[None, :, :]).reshape(C, K)

	b = _proj_g(W_3d_g * Y_3d_g)
	x = A_init_g.copy()

	Px = _eval_g(x)
	Ax = _proj_g(W_3d_g * Px) + x @ P_pen_g
	r = b - Ax
	z = _gpu_cho_solve(L_precond_g, r)
	p = z.copy()
	rz = cp.sum(r * z, axis=1)

	for _ in range(n_cg):
		active = rz > 1e-16
		if not bool(cp.any(active)):
			break
		Pp = _eval_g(p)
		Ap = _proj_g(W_3d_g * Pp) + p @ P_pen_g
		pAp = cp.maximum(cp.sum(p * Ap, axis=1), 1e-18)
		alpha = cp.where(active, rz / pAp, 0.0)
		x = x + alpha[:, None] * p
		r = r - alpha[:, None] * Ap
		z = _gpu_cho_solve(L_precond_g, r)
		rz_new = cp.sum(r * z, axis=1)
		beta = cp.where(active, rz_new / cp.maximum(rz, 1e-18), 0.0)
		p = z + beta[:, None] * p
		rz = rz_new
	return x


def adaptive_segment_hunt(D_wing, A_cur, By, Bx, gamma_t, eps_col, mjd, prf_2d,
						  exclude_2d, sigma_q, sigma_thresh=5.8, use_gpu=False, chunk=256):
	"""Local-peak matched-filter transient/mover hunter across all pixels outside compact
	catalogued star cores, using single-frame + orbit-segment 1-hr, 6-hr, and 24-hr stacks."""
	T, ny, nx = D_wing.shape
	k = np.asarray(prf_2d, dtype=np.float64)
	k_norm = float(np.sqrt(np.sum(k ** 2)))
	k_unit = k / max(k_norm, 1e-12)
	k_sum = float(np.sum(k_unit))
	k_rev = k_unit[::-1, ::-1]
	sky_mask_flat = ~np.asarray(exclude_2d, dtype=bool).ravel()

	r_clean = np.empty((T, ny, nx), dtype=np.float32)
	peak_snr = np.zeros((T, ny, nx), dtype=np.float32)

	if use_gpu:
		from .gpu_backend import _auto_chunk, _require_gpu
		from cupyx.scipy.signal import fftconvolve as cpx_fftconvolve
		cp, cpx_ndi, _ = _require_gpu()
		eff_chunk = _auto_chunk(chunk, ny, nx, min_chunk=64)
		By_g = cp.asarray(By, dtype=np.float64)
		Bx_g = cp.asarray(Bx, dtype=np.float64)
		eps_g = cp.asarray(eps_col, dtype=np.float64)
		excl_g = cp.asarray(exclude_2d, dtype=cp.bool_)[None, :, :]
		sky_idx_g = cp.asarray(np.flatnonzero(sky_mask_flat), dtype=cp.int64)
		k_rev_g = cp.asarray(k_rev, dtype=np.float64)[None, :, :]

		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			C = s1 - s0
			d_g = cp.asarray(D_wing[s0:s1], dtype=np.float64)
			a_g = cp.asarray(A_cur[s0:s1], dtype=np.float64).reshape(C, By.shape[1], Bx.shape[1])
			gam_g = cp.asarray(gamma_t[s0:s1], dtype=np.float64)
			bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g), Bx_g.T[None, :, :])
			sfac_g = 1.0 + gam_g[:, None, None] * eps_g[None, None, :]
			res_g = d_g - bsp_g * sfac_g

			sky_g = res_g.reshape(C, ny * nx)[:, sky_idx_g]
			med_g = cp.nanmedian(sky_g, axis=1)
			sig_g = cp.maximum(1.4826 * cp.nanmedian(cp.abs(sky_g - med_g[:, None]), axis=1), 0.65 * sigma_q)
			med_g = cp.nan_to_num(med_g, nan=0.0)
			sig_g = cp.nan_to_num(sig_g, nan=sigma_q)

			rc_g = cp.nan_to_num(res_g, nan=0.0)
			r_clean[s0:s1] = cp.asnumpy(rc_g.astype(cp.float32))
			conv_g = cpx_fftconvolve(rc_g, k_rev_g, mode='same', axes=(1, 2))
			snr_g = (conv_g - med_g[:, None, None] * k_sum) / sig_g[:, None, None]
			lmax_g = snr_g == cpx_ndi.maximum_filter(snr_g, size=(1, 5, 5))
			pk_g = cp.where((~excl_g) & lmax_g & (snr_g > sigma_thresh), snr_g, 0.0)
			peak_snr[s0:s1] = cp.asnumpy(pk_g.astype(cp.float32))
	else:
		eff_chunk = min(chunk, T) if T > 0 else 1
		sky_idx = np.flatnonzero(sky_mask_flat)
		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			C = s1 - s0
			d_c = np.asarray(D_wing[s0:s1], dtype=np.float64)
			bsp_c = _eval_spline_batch_cpu(By, Bx, A_cur[s0:s1])
			sfac_c = 1.0 + gamma_t[s0:s1, None, None] * eps_col[None, None, :]
			res_c = d_c - bsp_c * sfac_c

			with warnings.catch_warnings():
				warnings.simplefilter('ignore', RuntimeWarning)
				sky_c = res_c.reshape(C, ny * nx)[:, sky_idx]
				med_c = np.nanmedian(sky_c, axis=1)
				sig_c = np.maximum(1.4826 * np.nanmedian(np.abs(sky_c - med_c[:, None]), axis=1), 0.65 * sigma_q)
			med_c = np.nan_to_num(med_c, nan=0.0)
			sig_c = np.nan_to_num(sig_c, nan=sigma_q)

			rc_c = np.nan_to_num(res_c, nan=0.0)
			r_clean[s0:s1] = rc_c.astype(np.float32)
			conv_c = fftconvolve(rc_c, k_rev[None, :, :], mode='same', axes=(1, 2))
			snr_c = (conv_c - med_c[:, None, None] * k_sum) / sig_c[:, None, None]
			lmax_c = snr_c == maximum_filter(snr_c, size=(1, 5, 5))
			pk_c = np.where((~exclude_2d[None]) & lmax_c & (snr_c > sigma_thresh), snr_c, 0.0)
			peak_snr[s0:s1] = pk_c.astype(np.float32)

	mjd_arr = np.asarray(mjd, dtype=np.float64)
	dt = float(np.nanmedian(np.diff(mjd_arr))) if T > 1 else (10.0 / 1440.0)
	breaks = np.where(np.diff(mjd_arr) > 0.4)[0] + 1
	seg_bounds = list(zip(np.r_[0, breaks], np.r_[breaks, T]))

	for win_days in (1.0 / 24.0, 0.25, 1.0):
		bsz = int(np.round(win_days / dt))
		if bsz < 4:
			continue
		blk_floor = max(0.85 * sigma_q / np.sqrt(bsz), 0.30 * sigma_q)
		all_starts = []
		for s0, s1 in seg_bounds:
			if s1 - s0 < bsz:
				continue
			st_seg = list(range(s0, s1 - bsz + 1, bsz))
			if st_seg[-1] + bsz < s1:
				st_seg.append(s1 - bsz)
			all_starts.extend(st_seg)
		if not all_starts:
			continue

		if use_gpu:
			from cupyx.scipy.signal import fftconvolve as cpx_fftconvolve
			cp, cpx_ndi, _ = _require_gpu()
			excl_g = cp.asarray(exclude_2d, dtype=cp.bool_)[None, :, :]
			sky_idx_g = cp.asarray(np.flatnonzero(sky_mask_flat), dtype=cp.int64)
			k_rev_g = cp.asarray(k_rev, dtype=np.float64)[None, :, :]
			blk_meds = np.empty((len(all_starts), ny, nx), dtype=np.float64)
			for b0 in range(0, len(all_starts), 64):
				b1 = min(len(all_starts), b0 + 64)
				st_sub = all_starts[b0:b1]
				stack_np = np.stack([r_clean[st:st + bsz] for st in st_sub], axis=0)
				blk_meds[b0:b1] = cp.asnumpy(cp.median(cp.asarray(stack_np, dtype=cp.float32), axis=1)).astype(np.float64)

			bm_g = cp.asarray(blk_meds, dtype=np.float64)
			bsky_g = bm_g.reshape(len(all_starts), ny * nx)[:, sky_idx_g]
			med_b = cp.median(bsky_g, axis=1)
			sig_b = cp.maximum(1.4826 * cp.median(cp.abs(bsky_g - med_b[:, None]), axis=1), blk_floor)
			bc_g = cpx_fftconvolve(bm_g, k_rev_g, mode='same', axes=(1, 2))
			bsnr_g = (bc_g - med_b[:, None, None] * k_sum) / sig_b[:, None, None]
			blmax_g = bsnr_g == cpx_ndi.maximum_filter(bsnr_g, size=(1, 5, 5))
			b_peak = cp.asnumpy(cp.where((~excl_g) & blmax_g & (bsnr_g > sigma_thresh + 0.7), bsnr_g, 0.0)).astype(np.float32)
		else:
			sky_idx = np.flatnonzero(sky_mask_flat)
			blk_meds = np.array([np.median(r_clean[st:st + bsz], axis=0) for st in all_starts], dtype=np.float64)
			bsky = blk_meds.reshape(len(all_starts), ny * nx)[:, sky_idx]
			med_b = np.median(bsky, axis=1)
			sig_b = np.maximum(1.4826 * np.median(np.abs(bsky - med_b[:, None]), axis=1), blk_floor)
			bc = fftconvolve(blk_meds, k_rev[None, :, :], mode='same', axes=(1, 2))
			bsnr = (bc - med_b[:, None, None] * k_sum) / sig_b[:, None, None]
			blmax = bsnr == maximum_filter(bsnr, size=(1, 5, 5))
			b_peak = np.where((~exclude_2d[None]) & blmax & (bsnr > sigma_thresh + 0.7), bsnr, 0.0).astype(np.float32)

		for bi, st in enumerate(all_starts):
			if np.any(b_peak[bi] > 0):
				peak_snr[st:st + bsz] = np.maximum(peak_snr[st:st + bsz], b_peak[bi][None, :, :])

	del r_clean
	if not np.any(peak_snr > 0):
		return np.zeros((T, ny, nx), dtype=bool)

	disks = {}
	for rad in (3, 4, 6):
		yr, xr = np.ogrid[-rad:rad + 1, -rad:rad + 1]
		disks[rad] = (xr ** 2 + yr ** 2) <= rad ** 2

	hunted = np.zeros((T, ny, nx), dtype=bool)
	active_frames = np.flatnonzero(np.any(peak_snr > 0, axis=(1, 2)))
	if use_gpu and len(active_frames) > 0:
		from .gpu_backend import _auto_chunk, _require_gpu
		cp, cpx_ndi, _ = _require_gpu()
		d3_g = cp.asarray(disks[3])[None, :, :]
		d4_g = cp.asarray(disks[4])[None, :, :]
		d6_g = cp.asarray(disks[6])[None, :, :]
		c_step = _auto_chunk(256, ny, nx, min_chunk=32)
		for s0 in range(0, len(active_frames), c_step):
			af = active_frames[s0:s0 + c_step]
			ps_g = cp.asarray(peak_snr[af])
			h_g = cpx_ndi.binary_dilation(ps_g > 0, structure=d3_g)
			if bool(cp.any(ps_g >= 14.0)):
				h_g |= cpx_ndi.binary_dilation(ps_g >= 14.0, structure=d4_g)
			if bool(cp.any(ps_g >= 40.0)):
				h_g |= cpx_ndi.binary_dilation(ps_g >= 40.0, structure=d6_g)
			hunted[af] = cp.asnumpy(h_g)
	else:
		for i in active_frames:
			si = peak_snr[i]
			h_i = binary_dilation(si > 0, structure=disks[3])
			if np.any(si >= 14.0):
				h_i |= binary_dilation(si >= 14.0, structure=disks[4])
			if np.any(si >= 40.0):
				h_i |= binary_dilation(si >= 40.0, structure=disks[6])
			hunted[i] = h_i
	return hunted


def _cpu_backshift_single_ref(flux_raw, ref_star0, shift_arr, bad_frames, n_jobs=1, out_dtype=np.float32):
	"""Compute `D_work = flux_raw - shift(ref_star0, -shift_arr, order=5, mode='nearest')` on CPU,
	prefiltering `ref_star0` once."""
	T, ny, nx = flux_raw.shape
	npad = 12
	ref_clean = np.nan_to_num(np.asarray(ref_star0, dtype=np.float64), nan=0.0)
	ref_pad = np.pad(ref_clean, npad, mode='edge')
	c_pad = spline_filter(ref_pad, order=5, mode='nearest')

	def _one(i):
		if bad_frames[i]:
			return np.asarray(flux_raw[i], dtype=out_dtype)
		sh = shift_arr[i]
		shifted = nd_shift(c_pad, [-float(sh[0]), -float(sh[1])], mode='nearest', order=5, prefilter=False)[npad:npad + ny, npad:npad + nx]
		return (np.asarray(flux_raw[i], dtype=np.float64) - shifted).astype(out_dtype)

	if n_jobs is not None and int(n_jobs) != 1:
		rows = Parallel(n_jobs=n_jobs, backend='threading')(delayed(_one)(i) for i in range(T))
		return np.stack(rows, axis=0)
	out = np.empty((T, ny, nx), dtype=out_dtype)
	for i in range(T):
		out[i] = _one(i)
	return out


def _cpu_shift_star_only_and_nan(flux_raw, bkg_cube, shift_arr, bad_frames, n_jobs=1, out_dtype=np.float64):
	"""Subtract `bkg_cube` in raw coordinates (filling isolated NaNs prior to order=5 shifting)
	and restore shifted NaN masks on CPU."""
	T, ny, nx = flux_raw.shape

	def _one(i):
		if bad_frames[i]:
			return np.full((ny, nx), np.nan, dtype=out_dtype)
		raw_i = np.asarray(flux_raw[i], dtype=np.float64)
		bkg_i = np.asarray(bkg_cube[i], dtype=np.float64)
		nan_i = ~np.isfinite(raw_i)
		star_i = np.where(nan_i, 0.0, raw_i - bkg_i)
		out_i = _shift_one(star_i, shift_arr[i])
		if nan_i.any():
			bad_s = nd_shift(nan_i.astype(np.float64), [float(shift_arr[i, 0]), float(shift_arr[i, 1])], mode='nearest', order=1) > 0.2
			out_i[bad_s] = np.nan
		return out_i.astype(out_dtype, copy=False)

	if n_jobs is not None and int(n_jobs) != 1:
		rows = Parallel(n_jobs=n_jobs, backend='threading')(delayed(_one)(i) for i in range(T))
		return np.stack(rows, axis=0)
	out = np.empty((T, ny, nx), dtype=out_dtype)
	for i in range(T):
		out[i] = _one(i)
	return out


def fit_spline_strap_background(
	flux_raw,
	eflux,
	shift_arr,
	mjd,
	ref_ind,
	gaia_df,
	wcs,
	column_1based,
	prf_2d,
	center_xy=None,
	center_half=3,
	enable_hunt=True,
	moving_mask=None,
	knot_step=10.0,
	lam=25.0,
	min_sky_frac=0.50,
	n_cg=8,
	n_jobs=1,
	use_gpu=False,
	diff=True,
	ref_image=None,
	ref_type='stack',
	ref_start=None,
	ref_stop=None,
	out_dtype=np.float64,
	bkg_dtype=np.float32,
):
	"""Fit raw-detector-coordinate penalized cubic tensor B-spline + physical `tess_straps.csv`
	additive sky strap background, subtract in raw coordinates, and shift to aligned reference."""
	t0 = time.perf_counter()
	T, ny, nx = flux_raw.shape
	sh_arr = np.asarray(shift_arr, dtype=np.float64)

	if use_gpu:
		from .gpu_backend import (
			_auto_chunk,
			_require_gpu,
			gpu_backshift_single_ref,
			gpu_shift_star_only_and_nan,
		)
		cp, _, _ = _require_gpu()
		c_step = _auto_chunk(256, ny, nx, min_chunk=64)
		nz_raw = np.empty(T, dtype=bool)
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			nz_raw[s0:s1] = cp.asnumpy(cp.nansum(cp.asarray(flux_raw[s0:s1], dtype=cp.float64), axis=(1, 2)) == 0)
		bad_frames = nz_raw | (~np.all(np.isfinite(sh_arr), axis=1))
	else:
		bad_frames = (np.nansum(flux_raw, axis=(1, 2)) == 0) | (~np.all(np.isfinite(sh_arr), axis=1))
		c_step = 256 if (ny * nx > 16384) else 512

	valid_f = ~bad_frames
	By, Bx, P_pen = build_separable_2d_spline(ny, nx, knot_step=knot_step, lam=lam)
	ky_n, kx_n = By.shape[1], Bx.shape[1]
	K = ky_n * kx_n

	strap_cols = physical_strap_columns(nx, column_1based, expand=1, flux_cube=flux_raw if int(column_1based or 0) <= 0 else None)
	strap_2d = np.zeros((ny, nx), dtype=bool)
	if len(strap_cols) > 0:
		strap_2d[:, strap_cols] = True

	q_idx = quiet_ref_indices(
		flux_raw, mjd, ref_ind, time_window=0.85, max_frames=300,
		ref_start=ref_start, ref_stop=ref_stop, use_gpu=use_gpu
	)
	if use_gpu:
		q_shifted = gpu_shift_star_only_and_nan(
			flux_raw[q_idx], np.zeros((len(q_idx), ny, nx), dtype=np.float32),
			sh_arr[q_idx], bad_frames[q_idx], out_dtype=np.float64, chunk=c_step
		)
		ref_0 = np.nanmedian(q_shifted, axis=0)
		del q_shifted
	else:
		q_shifted = np.array([_shift_one(np.nan_to_num(flux_raw[i]), sh_arr[i]) for i in q_idx], dtype=np.float64)
		ref_0 = np.nanmedian(q_shifted, axis=0)
		del q_shifted

	w_static, R_star, sigma_q, sat_mask, exclude_hunt_al = build_spline_static_weights(
		ref_0, eflux, gaia_df, wcs, strap_cols, center_xy=center_xy,
		center_half=center_half, min_sky_frac=min_sky_frac, use_gpu=use_gpu
	)
	w_off_2d = w_static * (~strap_2d)
	H_off = separable_normal_matrix(By, Bx, w_off_2d, P_pen)
	H_all = separable_normal_matrix(By, Bx, w_static, P_pen)
	cf_off = cho_factor(H_off, lower=True)
	cf_all = cho_factor(H_all, lower=True)

	rhs_ref = _proj_spline_batch_cpu(By, Bx, (w_off_2d * np.nan_to_num(ref_0, nan=0.0))[None, :, :])[0]
	b_ref0 = _eval_spline_batch_cpu(By, Bx, cho_solve(cf_off, rhs_ref)[None, :])[0]
	eps_ref0 = np.zeros(nx, dtype=np.float64)
	if len(strap_cols) > 0:
		for c in strap_cols:
			rows_ok = (w_static[:, c] > 0.20) & np.isfinite(ref_0[:, c]) & (b_ref0[:, c] > 3.0 * sigma_q)
			if rows_ok.sum() >= 4:
				ratios = (ref_0[rows_ok, c] - b_ref0[rows_ok, c]) / b_ref0[rows_ok, c]
				eps_ref0[c] = np.clip(float(np.nanmedian(ratios)), -0.01, 0.12)
	ref_star0 = np.nan_to_num(ref_0 - b_ref0 * (1.0 + eps_ref0[None, :]), nan=0.0)

	# 1. Back-shift static star template into raw detector coordinates -> compact float32 D_work
	if use_gpu:
		D_work = gpu_backshift_single_ref(flux_raw, ref_star0, sh_arr, bad_frames, out_dtype=np.float32, chunk=c_step)
	else:
		D_work = _cpu_backshift_single_ref(flux_raw, ref_star0, sh_arr, bad_frames, n_jobs=n_jobs, out_dtype=np.float32)

	# 2. 3-pass alternating joint calibration of (B_smooth, eps_col) using exact separable 1D column contraction
	S_all = np.empty((T, ky_n, nx), dtype=np.float64)
	A_cur = np.empty((T, K), dtype=np.float64)
	sky_med = np.empty(T, dtype=np.float64)

	if use_gpu:
		By_g = cp.asarray(By, dtype=np.float64)
		Bx_g = cp.asarray(Bx, dtype=np.float64)
		P_pen_g = cp.asarray(P_pen, dtype=np.float64)
		L_off_g = cp.asarray(cf_off[0], dtype=np.float64)
		L_all_g = cp.asarray(cf_all[0], dtype=np.float64)
		w_static_g = cp.asarray(w_static, dtype=np.float64)
		off_col_g = cp.asarray((~strap_2d)[0, :], dtype=np.float64)

		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			d_g = cp.nan_to_num(cp.asarray(D_work[s0:s1], dtype=np.float64), nan=0.0)
			s_g = cp.matmul(By_g.T[None, :, :], d_g * w_static_g[None, :, :])  # (C, ky_n, nx)
			S_all[s0:s1] = cp.asnumpy(s_g)
			rhs_off_g = cp.matmul(s_g * off_col_g[None, None, :], Bx_g[None, :, :]).reshape(s1 - s0, K)
			a_g = _gpu_cho_solve(L_off_g, rhs_off_g)
			A_cur[s0:s1] = cp.asnumpy(a_g)
			bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g.reshape(s1 - s0, ky_n, kx_n)), Bx_g.T[None, :, :])
			sky_med[s0:s1] = cp.asnumpy(cp.nanmedian(bsp_g, axis=(1, 2)))
	else:
		off_col = (~strap_2d)[0, :].astype(np.float64)
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			d_c = np.nan_to_num(np.asarray(D_work[s0:s1], dtype=np.float64), nan=0.0)
			s_c = np.matmul(By.T[None, :, :], d_c * w_static[None, :, :])
			S_all[s0:s1] = s_c
			rhs_off = np.matmul(s_c * off_col[None, None, :], Bx[None, :, :]).reshape(s1 - s0, K)
			a_c = cho_solve(cf_off, rhs_off.T).T
			A_cur[s0:s1] = a_c
			bsp_c = _eval_spline_batch_cpu(By, Bx, a_c)
			sky_med[s0:s1] = np.nanmedian(bsp_c, axis=(1, 2))

	eps_col = np.zeros(nx, dtype=np.float64)
	D_strap_orig = np.asarray(D_work[:, :, strap_cols], dtype=np.float64) if len(strap_cols) > 0 else None
	if len(strap_cols) > 0 and valid_f.any():
		hi_f = valid_f & (sky_med > np.nanpercentile(sky_med[valid_f], 70))
		if hi_f.sum() < 10:
			hi_f = valid_f
		Bx_strap = Bx[strap_cols, :]
		A_hi = A_cur[hi_f]
		for _ in range(3):
			B_strap_hi = np.matmul(np.matmul(By[None, :, :], A_hi.reshape(-1, ky_n, kx_n)), Bx_strap.T[None, :, :])
			for ci, c in enumerate(strap_cols):
				wy = w_static[:, c]
				rows_ok = wy > 0.20
				if rows_ok.sum() < 4:
					continue
				bs = B_strap_hi[:, rows_ok, ci]
				rc = D_strap_orig[hi_f][:, rows_ok, ci] - bs
				fin_rc = np.isfinite(rc)
				rc_clean = np.where(fin_rc, rc, 0.0)
				w_rc = wy[rows_ok][None, :] * (bs > 3.0 * sigma_q) * fin_rc
				den = float(np.sum(w_rc * (bs ** 2)))
				if den > 500.0:
					e0 = float(np.sum(w_rc * rc_clean * bs) / den)
					re = rc_clean - e0 * bs
					re_valid = re[w_rc > 0]
					se = max(float(1.4826 * np.median(np.abs(re_valid))), sigma_q) if len(re_valid) > 0 else sigma_q
					wh = w_rc * np.minimum(1.0, (2.5 * se) / np.maximum(np.abs(re), 1e-6))
					den2 = float(np.sum(wh * (bs ** 2)))
					if den2 > 500.0:
						eps_col[c] = np.clip(float(np.sum(wh * rc_clean * bs) / den2), -0.01, 0.12)
			Bx_scaled = Bx / (1.0 + eps_col[:, None])
			rhs_joint = np.matmul(S_all, Bx_scaled[None, :, :]).reshape(T, K)
			A_cur = cho_solve(cf_all, rhs_joint.T).T
			A_hi = A_cur[hi_f]
	del S_all

	def _fit_gamma_all(A_sp, W_strap_3d=None):
		gamma = np.ones(T, dtype=np.float64)
		if len(strap_cols) == 0 or not np.any(np.abs(eps_col) > 1e-5):
			return gamma
		Bx_s = Bx[strap_cols, :]
		eps_s = eps_col[strap_cols]
		B_s = np.matmul(np.matmul(By[None, :, :], A_sp.reshape(T, ky_n, kx_n)), Bx_s.T[None, :, :])
		u_s = B_s * eps_s[None, None, :]
		r_s = np.nan_to_num(D_strap_orig - B_s, nan=0.0)
		if W_strap_3d is None:
			w_s = np.where(np.isfinite(D_strap_orig), w_static[None, :, strap_cols], 0.0)
		else:
			w_s = W_strap_3d
		s_uu = np.sum(w_s * (u_s ** 2), axis=(1, 2))
		tau2 = 0.04 * s_uu + (25.0 * sigma_q) ** 2
		return np.clip((np.sum(w_s * r_s * u_s, axis=(1, 2)) + tau2) / np.maximum(s_uu + tau2, 1e-12), 0.65, 1.45)

	gamma_t = _fit_gamma_all(A_cur)

	# 3. Pre-hunt 6-mode zero-sum PSF-wing breathing clean (updated in-place on D_work)
	sh_spread = float(np.nanstd(sh_arr[valid_f])) if valid_f.any() else 0.0
	fit_pix_w = np.isfinite(ref_star0) & (ref_star0 > 12.0 * sigma_q) & (ref_star0 < 8.5e4) & (~strap_2d) & (~sat_mask)
	if center_xy is not None:
		yy, xx = np.mgrid[:ny, :nx]
		fit_pix_w &= np.hypot(xx - center_xy[0], yy - center_xy[1]) > 6.0
	if sh_spread < 0.12 and fit_pix_w.sum() >= 60:
		modes6 = build_zero_sum_6modes()
		B6 = np.column_stack([fftconvolve(ref_star0, m, mode='same').ravel() for m in modes6])
		fp_idx = np.flatnonzero(fit_pix_w.ravel())
		A6 = np.column_stack([B6[fp_idx], np.ones(len(fp_idx), dtype=np.float64)])
		pinv_A6_6 = np.linalg.pinv(A6)[:6]  # (6, N_fp)

		if use_gpu:
			B6_g = cp.asarray(B6, dtype=np.float64)
			fp_g = cp.asarray(fp_idx, dtype=cp.int64)
			pinv6_g = cp.asarray(pinv_A6_6, dtype=np.float64)
			eps_g = cp.asarray(eps_col, dtype=np.float64)
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				C = s1 - s0
				d_g = cp.asarray(D_work[s0:s1], dtype=np.float64)
				a_g = cp.asarray(A_cur[s0:s1], dtype=np.float64).reshape(C, ky_n, kx_n)
				bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g), Bx_g.T[None, :, :])
				sfac_g = 1.0 + cp.asarray(gamma_t[s0:s1], dtype=np.float64)[:, None, None] * eps_g[None, None, :]
				pres_g = cp.nan_to_num(d_g - bsp_g * sfac_g, nan=0.0).reshape(C, ny * nx)[:, fp_g]
				c6_g = pres_g @ pinv6_g.T
				wmod_g = (c6_g @ B6_g.T).reshape(C, ny, nx)
				wmod_g -= cp.median(wmod_g, axis=(1, 2), keepdims=True)
				D_work[s0:s1] = cp.asnumpy((d_g - wmod_g).astype(cp.float32))
		else:
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				C = s1 - s0
				d_c = np.asarray(D_work[s0:s1], dtype=np.float64)
				bsp_c = _eval_spline_batch_cpu(By, Bx, A_cur[s0:s1])
				sfac_c = 1.0 + gamma_t[s0:s1, None, None] * eps_col[None, None, :]
				pres_c = np.nan_to_num(d_c - bsp_c * sfac_c, nan=0.0).reshape(C, ny * nx)[:, fp_idx]
				c6_c = pres_c @ pinv_A6_6.T
				wmod_c = (c6_c @ B6.T).reshape(C, ny, nx)
				wmod_c -= np.median(wmod_c, axis=(1, 2), keepdims=True)
				D_work[s0:s1] = (d_c - wmod_c).astype(np.float32)

	# 4. Segment-bounded local-peak matched-filter transient & mover hunt
	if enable_hunt and prf_2d is not None:
		hunted_3d = adaptive_segment_hunt(
			D_work, A_cur, By, Bx, gamma_t, eps_col, mjd, prf_2d,
			exclude_hunt_al, sigma_q, sigma_thresh=5.8, use_gpu=use_gpu, chunk=c_step
		)
	else:
		hunted_3d = np.zeros((T, ny, nx), dtype=bool)

	if moving_mask is not None:
		hunted_3d |= np.asarray(moving_mask, dtype=bool)

	# 5. Re-estimate eps_col once excluding hunted/NaN strap pixels when any strap pixel was hunted
	if len(strap_cols) > 0 and np.any(hunted_3d[:, :, strap_cols]) and valid_f.any():
		Bx_strap = Bx[strap_cols, :]
		sky_med2 = np.empty(T, dtype=np.float64)
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			sky_med2[s0:s1] = np.nanmedian(_eval_spline_batch_cpu(By, Bx, A_cur[s0:s1]), axis=(1, 2))
		hi_f2 = valid_f & (sky_med2 > np.nanpercentile(sky_med2[valid_f], 70))
		if hi_f2.sum() >= 10:
			B_strap_hi2 = np.matmul(np.matmul(By[None, :, :], A_cur[hi_f2].reshape(-1, ky_n, kx_n)), Bx_strap.T[None, :, :])
			for ci, c in enumerate(strap_cols):
				wy = w_static[:, c]
				rows_ok = wy > 0.20
				if rows_ok.sum() < 4:
					continue
				bs = B_strap_hi2[:, rows_ok, ci]
				rc = D_strap_orig[hi_f2][:, rows_ok, ci] - bs
				not_h = (~hunted_3d[hi_f2][:, rows_ok, c]) & np.isfinite(rc)
				rc_clean = np.where(not_h, rc, 0.0)
				w_rc = wy[rows_ok][None, :] * (bs > 3.0 * sigma_q) * not_h
				den = float(np.sum(w_rc * (bs ** 2)))
				if den > 500.0:
					e0 = float(np.sum(w_rc * rc_clean * bs) / den)
					re = rc_clean - e0 * bs
					re_valid = re[w_rc > 0]
					se = max(float(1.4826 * np.median(np.abs(re_valid))), sigma_q) if len(re_valid) > 0 else sigma_q
					wh = w_rc * np.minimum(1.0, (2.5 * se) / np.maximum(np.abs(re), 1e-6))
					den2 = float(np.sum(wh * (bs ** 2)))
					if den2 > 500.0:
						eps_col[c] = np.clip(float(np.sum(wh * rc_clean * bs) / den2), -0.01, 0.12)

	# 6. Chunked 2-iteration joint (a_t, gamma_t) Huber IRLS via Separable Preconditioned CG
	pos_w_idx = np.flatnonzero(w_static.ravel() > 0.25)
	B_final = np.empty((T, ny, nx), dtype=bkg_dtype)

	if use_gpu:
		pos_idx_g = cp.asarray(pos_w_idx, dtype=cp.int64)
		eps_g = cp.asarray(eps_col, dtype=np.float64)
		strap_idx_g = cp.asarray(strap_cols, dtype=cp.int64) if len(strap_cols) > 0 else None
		has_straps = (len(strap_cols) > 0) and bool(np.any(np.abs(eps_col) > 1e-5))

		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			C = s1 - s0
			d_g = cp.asarray(D_work[s0:s1], dtype=np.float64)
			d_orig_s_g = cp.asarray(D_strap_orig[s0:s1], dtype=np.float64) if has_straps else None
			zero_g = cp.asarray(hunted_3d[s0:s1], dtype=cp.bool_) | (~cp.isfinite(d_g))
			a_g = cp.asarray(A_cur[s0:s1], dtype=np.float64)
			gam_g = cp.asarray(gamma_t[s0:s1], dtype=np.float64)
			bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g.reshape(C, ky_n, kx_n)), Bx_g.T[None, :, :])

			w_g = None
			for _ in range(2):
				sfac_g = 1.0 + gam_g[:, None, None] * eps_g[None, None, :]
				res_g = cp.nan_to_num(d_g - bsp_g * sfac_g, nan=0.0)
				rpos_g = res_g.reshape(C, ny * nx)[:, pos_idx_g]
				med_r = cp.median(rpos_g, axis=1)[:, None, None]
				sig_f = cp.maximum(1.4826 * cp.median(cp.abs(rpos_g - med_r[:, :, 0]), axis=1), 0.5 * sigma_q)[:, None, None]
				hw_g = cp.minimum(1.0, (2.5 * sig_f) / cp.maximum(cp.abs(res_g - med_r), 1e-6))
				w_g = cp.where(zero_g, 0.0, w_static_g[None, :, :] * hw_g)

				if has_straps:
					bs_s = bsp_g[:, :, strap_idx_g]
					u_s = bs_s * eps_g[None, None, strap_idx_g]
					r_s = cp.nan_to_num(d_orig_s_g - bs_s, nan=0.0)
					w_s = w_g[:, :, strap_idx_g]
					s_uu = cp.sum(w_s * (u_s ** 2), axis=(1, 2))
					tau2 = 0.04 * s_uu + (25.0 * sigma_q) ** 2
					gam_g = cp.clip((cp.sum(w_s * r_s * u_s, axis=(1, 2)) + tau2) / cp.maximum(s_uu + tau2, 1e-12), 0.65, 1.45)

				sfac_g = 1.0 + gam_g[:, None, None] * eps_g[None, None, :]
				ysky_g = cp.nan_to_num(d_g / sfac_g, nan=0.0)
				a_g = batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_all_g, w_g, ysky_g, a_g, n_cg=n_cg)
				bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g.reshape(C, ky_n, kx_n)), Bx_g.T[None, :, :])

			if has_straps:
				bs_s = bsp_g[:, :, strap_idx_g]
				u_s = bs_s * eps_g[None, None, strap_idx_g]
				r_s = cp.nan_to_num(d_orig_s_g - bs_s, nan=0.0)
				w_s = w_g[:, :, strap_idx_g]
				s_uu = cp.sum(w_s * (u_s ** 2), axis=(1, 2))
				tau2 = 0.04 * s_uu + (25.0 * sigma_q) ** 2
				gam_g = cp.clip((cp.sum(w_s * r_s * u_s, axis=(1, 2)) + tau2) / cp.maximum(s_uu + tau2, 1e-12), 0.65, 1.45)

			sfac_g = 1.0 + gam_g[:, None, None] * eps_g[None, None, :]
			bf_g = bsp_g * sfac_g
			B_final[s0:s1] = cp.asnumpy(bf_g.astype(cp.float32) if bkg_dtype == np.float32 else bf_g)
			A_cur[s0:s1] = cp.asnumpy(a_g)
			gamma_t[s0:s1] = cp.asnumpy(gam_g)
	else:
		has_straps = (len(strap_cols) > 0) and bool(np.any(np.abs(eps_col) > 1e-5))
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			C = s1 - s0
			d_c = np.asarray(D_work[s0:s1], dtype=np.float64)
			zero_c = hunted_3d[s0:s1] | (~np.isfinite(d_c))
			a_c = A_cur[s0:s1].copy()
			gam_c = gamma_t[s0:s1].copy()
			bsp_c = _eval_spline_batch_cpu(By, Bx, a_c)

			w_c = None
			for _ in range(2):
				sfac_c = 1.0 + gam_c[:, None, None] * eps_col[None, None, :]
				res_c = np.nan_to_num(d_c - bsp_c * sfac_c, nan=0.0)
				rpos_c = res_c.reshape(C, ny * nx)[:, pos_w_idx]
				med_r = np.median(rpos_c, axis=1)[:, None, None]
				sig_f = np.maximum(1.4826 * np.median(np.abs(rpos_c - med_r[:, :, 0]), axis=1), 0.5 * sigma_q)[:, None, None]
				hw_c = np.minimum(1.0, (2.5 * sig_f) / np.maximum(np.abs(res_c - med_r), 1e-6))
				w_c = np.where(zero_c, 0.0, w_static[None, :, :] * hw_c)

				if has_straps:
					bs_s = bsp_c[:, :, strap_cols]
					u_s = bs_s * eps_col[None, None, strap_cols]
					r_s = np.nan_to_num(D_strap_orig[s0:s1] - bs_s, nan=0.0)
					w_s = w_c[:, :, strap_cols]
					s_uu = np.sum(w_s * (u_s ** 2), axis=(1, 2))
					tau2 = 0.04 * s_uu + (25.0 * sigma_q) ** 2
					gam_c = np.clip((np.sum(w_s * r_s * u_s, axis=(1, 2)) + tau2) / np.maximum(s_uu + tau2, 1e-12), 0.65, 1.45)

				sfac_c = 1.0 + gam_c[:, None, None] * eps_col[None, None, :]
				ysky_c = np.nan_to_num(d_c / sfac_c, nan=0.0)
				a_c = batched_separable_pcg_cpu(By, Bx, P_pen, cf_all, w_c, ysky_c, a_c, n_cg=n_cg)
				bsp_c = _eval_spline_batch_cpu(By, Bx, a_c)

			if has_straps:
				bs_s = bsp_c[:, :, strap_cols]
				u_s = bs_s * eps_col[None, None, strap_cols]
				r_s = np.nan_to_num(D_strap_orig[s0:s1] - bs_s, nan=0.0)
				w_s = w_c[:, :, strap_cols]
				s_uu = np.sum(w_s * (u_s ** 2), axis=(1, 2))
				tau2 = 0.04 * s_uu + (25.0 * sigma_q) ** 2
				gam_c = np.clip((np.sum(w_s * r_s * u_s, axis=(1, 2)) + tau2) / np.maximum(s_uu + tau2, 1e-12), 0.65, 1.45)

			sfac_c = 1.0 + gam_c[:, None, None] * eps_col[None, None, :]
			bf_c = bsp_c * sfac_c
			B_final[s0:s1] = bf_c.astype(bkg_dtype, copy=False)
			A_cur[s0:s1] = a_c
			gamma_t[s0:s1] = gam_c

	del D_work, D_strap_orig

	# 7. Subtract background + straps in raw detector coordinates prior to order-5 shifting
	if use_gpu:
		aligned_clean = gpu_shift_star_only_and_nan(
			flux_raw, B_final, sh_arr, bad_frames, out_dtype=out_dtype, chunk=c_step
		)
	else:
		aligned_clean = _cpu_shift_star_only_and_nan(
			flux_raw, B_final, sh_arr, bad_frames, n_jobs=n_jobs, out_dtype=out_dtype
		)
	aligned_clean[bad_frames] = np.nan

	if ref_image is not None:
		ref_clean = np.asarray(ref_image, dtype=np.float64).copy()
	elif str(ref_type).lower() == 'single':
		ref_clean = np.asarray(aligned_clean[ref_ind], dtype=np.float64).copy()
	else:
		if use_gpu:
			ref_clean = np.empty((ny, nx), dtype=np.float64)
			row_step = 64 if (ny * nx > 16384) else ny
			for r0 in range(0, ny, row_step):
				r1 = min(ny, r0 + row_step)
				ref_clean[r0:r1, :] = cp.asnumpy(cp.nanmedian(cp.asarray(aligned_clean[q_idx, r0:r1, :], dtype=cp.float64), axis=0))
		else:
			with warnings.catch_warnings():
				warnings.simplefilter('ignore', RuntimeWarning)
				ref_clean = np.nanmedian(aligned_clean[q_idx], axis=0).astype(np.float64)

	if diff:
		aligned_clean -= ref_clean.astype(out_dtype)[None, :, :]
		aligned_clean[bad_frames] = np.nan

	elapsed = time.perf_counter() - t0
	hunted_pix = hunted_3d.sum(axis=(1, 2))
	diag = dict(
		runtime_seconds=float(elapsed),
		sigma_quiet_counts=float(sigma_q),
		positive_weight_sky_frac=float(np.mean(w_static > 0)),
		n_physical_strap_cols=int(len(strap_cols)),
		strap_cols=strap_cols.tolist(),
		strap_eps_col=eps_col,
		strap_gamma_t=gamma_t,
		strap_eps_max_ppt=float(1e3 * np.max(eps_col)) if len(eps_col) else 0.0,
		hunted_frame_frac=float(np.mean(hunted_pix > 0)),
		hunted_median_pix_when_active=float(np.median(hunted_pix[hunted_pix > 0])) if np.any(hunted_pix > 0) else 0.0,
		sat_mask=sat_mask,
	)
	return aligned_clean, ref_clean, B_final, diag


def _resolve_gaia_catalogue(tess, maglim=19.5):
	"""Load deep Gaia source catalogue (`mag < maglim`) for continuous static sky weighting."""
	if getattr(tess, '_catalogue_path', None) is not None:
		cat = external_load_cat(tess._catalogue_path, maglim)
		x, y = tess.wcs.all_world2pix(cat['ra'], cat['dec'], 0)
		cat = cat.copy()
		cat['x'], cat['y'] = x, y
		return cat
	gaia_attr = getattr(tess, 'gaia', None)
	if gaia_attr is not None and len(gaia_attr) > 0:
		cat = gaia_attr.copy()
		if 'mag' not in cat.columns:
			if 'RPmag' in cat.columns and np.isfinite(cat['RPmag']).any():
				cat['mag'] = np.where(np.isfinite(cat['RPmag']), cat['RPmag'] + 0.3561, cat.get('Gmag', np.nan))
			elif 'Gmag' in cat.columns:
				cat['mag'] = cat['Gmag']
		return cat
	try:
		gp, gm = Get_Gaia(tess.ra, tess.dec, tess.wcs, tess.flux_raw.shape, magnitude_limit=maglim)
		return pd.DataFrame(np.array([gp[:, 0], gp[:, 1], gm]).T, columns=['x', 'y', 'mag'])
	except Exception:
		return getattr(tess, '_mask_cat', None)


def _load_cutout_prf(tess, ny, nx):
	"""Load `(11, 11)` TESS PRF at cutout center, falling back to an analytic Gaussian+Moffat kernel offline."""
	from . import scene_photom as sp
	try:
		col, row = tess._ccd_col_row(nx // 2, ny // 2)
		prf = sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path)
		prf_2d = prf.locate(5.0, 5.0, (11, 11))
		tess.prf = prf_2d
		return prf_2d
	except Exception as err:
		warnings.warn(f'spline_background: could not load TESS PRF ({err}); using analytic fallback PRF for source hunt')
		hy, hx = np.mgrid[-5:6, -5:6]
		r2 = hx ** 2 + hy ** 2
		k_prof = 0.82 * np.exp(-0.5 * r2 / (0.90 ** 2)) + 0.18 * (1.0 + r2 / (1.8 ** 2)) ** (-2.2)
		return k_prof / np.sum(k_prof)


def prelim_smooth_sky_subtract(flux_raw, w_off_2d, By, Bx, cf_off, use_gpu=False, out_dtype=np.float32):
	"""Fast 1-pass off-strap B-spline sky subtraction (`flux_raw - B_0`) for pre-alignment centroiding."""
	T, ny, nx = flux_raw.shape
	K = By.shape[1] * Bx.shape[1]
	out = np.empty((T, ny, nx), dtype=out_dtype)

	if use_gpu:
		from .gpu_backend import _auto_chunk, _require_gpu
		cp, _, _ = _require_gpu()
		c_step = _auto_chunk(256, ny, nx, min_chunk=64)
		By_g = cp.asarray(By, dtype=np.float64)
		Bx_g = cp.asarray(Bx, dtype=np.float64)
		L_off_g = cp.asarray(cf_off[0], dtype=np.float64)
		w_g = cp.asarray(w_off_2d, dtype=np.float64)[None, :, :]
		ky_n, kx_n = By.shape[1], Bx.shape[1]
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			C = s1 - s0
			f_g = cp.asarray(flux_raw[s0:s1], dtype=np.float64)
			fc_g = cp.nan_to_num(f_g, nan=0.0)
			rhs_g = cp.matmul(cp.matmul(By_g.T[None, :, :], fc_g * w_g), Bx_g[None, :, :]).reshape(C, K)
			a_g = _gpu_cho_solve(L_off_g, rhs_g).reshape(C, ky_n, kx_n)
			b_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g), Bx_g.T[None, :, :])
			sub_g = f_g - b_g
			out[s0:s1] = cp.asnumpy(sub_g.astype(cp.float32) if out_dtype == np.float32 else sub_g)
	else:
		c_step = 256 if (ny * nx > 16384) else 512
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			f_c = np.asarray(flux_raw[s0:s1], dtype=np.float64)
			fc_c = np.nan_to_num(f_c, nan=0.0)
			rhs_c = _proj_spline_batch_cpu(By, Bx, fc_c * w_off_2d[None, :, :])
			a_c = cho_solve(cf_off, rhs_c.T).T
			b_c = _eval_spline_batch_cpu(By, Bx, a_c)
			out[s0:s1] = (f_c - b_c).astype(out_dtype, copy=False)
	return out


def cpu_refine_shifts_streaming(flux_sub, shifts_init, q_idx, bad_frames, ra, dec, wcs,
								min_ref=500, half=2, exclude_radius=6, max_sources=200,
								sat_frac=0.7, max_iter=6, tol=0.0005, n_jobs=1, verbose=0):
	"""CPU execution of `residual_shifts()` iterative refinement matching `gpu_refine_shifts_streaming`."""
	T, ny, nx = flux_sub.shape
	shifts = np.asarray(shifts_init, dtype=np.float64).copy()
	bad_f = np.asarray(bad_frames, dtype=bool)
	q_idx = np.asarray(q_idx, dtype=int)
	tx, ty = [float(np.ravel(v)[0]) for v in wcs.all_world2pix(ra, dec, 0)]

	for _ in range(max_iter):
		q_sh = _cpu_shift_star_only_and_nan(
			flux_sub[q_idx], np.zeros((len(q_idx), ny, nx), dtype=np.float32),
			shifts[q_idx], bad_f[q_idx], n_jobs=n_jobs, out_dtype=np.float64
		)
		ref_cur = np.nanmedian(q_sh, axis=0)
		ref_cur -= np.nanpercentile(ref_cur, 1)
		ref = np.nan_to_num(ref_cur, nan=0.0)

		gy, gx = np.gradient(ref)
		ys, xs = np.where((ref == maximum_filter(ref, 7)) & (ref > min_ref))
		ok = (
			(ys > half + 2) & (xs > half + 2)
			& (ys < ny - half - 3) & (xs < nx - half - 3)
			& (np.hypot(xs - tx, ys - ty) > exclude_radius)
			& (ref[ys, xs] < sat_frac * np.nanmax(ref))
		)
		if ok.sum() < 3:
			break
		ys, xs = ys[ok], xs[ok]
		if max_sources is not None and len(ys) > max_sources:
			keep = np.argsort(ref[ys, xs])[::-1][:max_sources]
			ys, xs = ys[keep], xs[keep]

		pix = np.zeros((ny, nx), dtype=bool)
		lab = np.zeros((ny, nx), dtype=int)
		for k, (y, x) in enumerate(zip(ys, xs)):
			pix[y - half:y + half + 1, x - half:x + half + 1] = True
			lab[y - half:y + half + 1, x - half:x + half + 1] = k

		A = np.column_stack([-gx[pix], -gy[pix], np.eye(len(ys))[lab[pix]]])
		P2 = np.linalg.pinv(A)[:2]
		pix_flat = np.flatnonzero(pix.ravel())
		ref_pix = ref_cur.ravel()[pix_flat]

		def _eval_one(i):
			if bad_f[i] or not np.all(np.isfinite(shifts[i])):
				return np.array([np.nan, np.nan], dtype=np.float64)
			f_i = np.nan_to_num(np.asarray(flux_sub[i], dtype=np.float64), nan=0.0)
			sh_i = _shift_one(f_i, shifts[i])
			d_i = sh_i.ravel()[pix_flat] - ref_pix
			return P2 @ d_i

		if n_jobs is not None and int(n_jobs) != 1:
			e = np.array(Parallel(n_jobs=n_jobs, backend='threading')(delayed(_eval_one)(i) for i in range(T)), dtype=np.float64)
		else:
			e = np.array([_eval_one(i) for i in range(T)], dtype=np.float64)

		good = np.isfinite(e).all(axis=1)
		if (good.sum() == 0) or (np.nanmedian(np.abs(e[good])) < tol):
			break
		shifts[good, 0] -= e[good, 1]
		shifts[good, 1] -= e[good, 0]
		if verbose > 0:
			print('refined shifts: median |residual| %.4f px' % np.nanmedian(np.hypot(e[:, 0], e[:, 1])))

	return shifts.astype(np.float32)


def run_spline_background_reduce(tess, mask_scale=1, ref_start=None, ref_stop=None,
								 moving_mask=None, mask=None, test_seed=None, _times=None):
	"""Execute alignment + raw-frame penalized B-spline & physical strap background inside `tessreduce.reduce()`."""
	if _times is None:
		_times = {}
	use_gpu = bool(getattr(tess, 'gpu', False))
	n_jobs = tess.num_cores if tess.parallel else 1
	T, ny, nx = tess.flux_raw.shape
	col_1based = int(getattr(tess, 'column', 0) or 0) + int(getattr(tess, '_col_offset', 0) or 0)

	# 1. Source mask + deep Gaia catalogue (evaluated on 1-frame reference rather than scanning full 3D cube)
	_t = time.perf_counter()
	if mask is None:
		tess.flux = np.asarray(tess.ref, dtype=np.float64)[None, :, :]
		tess.make_mask(catalogue_path=tess._catalogue_path, maglim=18, strapsize=7, scale=mask_scale)
		frac = np.nansum((tess.mask == 0) * 1.0) / (tess.mask.shape[0] * tess.mask.shape[1])
		if frac < 0.05:
			tess.make_mask(catalogue_path=tess._catalogue_path, maglim=15, strapsize=7, scale=0.2)
		_mask_msg = 'made source mask'
	else:
		tess.mask = mask
		_mask_msg = 'assigned source mask'
	if moving_mask is not None:
		tess._moving_mask = moving_mask > 0
	gaia_df = _resolve_gaia_catalogue(tess, maglim=19.5)
	_times['source mask'] = time.perf_counter() - _t
	if tess.verbose > 0:
		print(f'{_mask_msg} ({_times["source mask"]:.2f}s)')

	# Center target mask settings
	if tess._center_mask is False or tess._center_mask == 0:
		center_xy = None
		center_half = 0
	else:
		center_xy = (nx // 2, ny // 2)
		if tess._center_mask is True:
			center_half = 3
		else:
			center_half = max(int(tess._center_mask) // 2, 1)

	strap_cols = physical_strap_columns(nx, col_1based, expand=1, flux_cube=tess.flux_raw if col_1based <= 0 else None)
	strap_2d = np.zeros((ny, nx), dtype=bool)
	if len(strap_cols) > 0:
		strap_2d[:, strap_cols] = True

	# 2. Fast preliminary off-strap spline sky subtraction + SepAligner + streaming shift refinement
	_t = time.perf_counter()
	if tess.align and tess.shift is None:
		if tess.verbose > 0:
			print('aligning images')
		By0, Bx0, P0 = build_separable_2d_spline(ny, nx, knot_step=tess._bkg_knot_step, lam=tess._bkg_lam)
		w_st0, _, _, _, _ = build_spline_static_weights(
			np.asarray(tess.ref, dtype=np.float64), tess.eflux, gaia_df, tess.wcs, strap_cols,
			center_xy=center_xy, center_half=center_half, min_sky_frac=tess._bkg_min_sky_frac, use_gpu=use_gpu
		)
		w_off0 = w_st0 * (~strap_2d)
		cf_off0 = cho_factor(separable_normal_matrix(By0, Bx0, w_off0, P0), lower=True)
		rhs_r0 = _proj_spline_batch_cpu(By0, Bx0, (w_off0 * np.nan_to_num(tess.ref, nan=0.0))[None, :, :])[0]
		b_r0 = _eval_spline_batch_cpu(By0, Bx0, cho_solve(cf_off0, rhs_r0)[None, :])[0]
		tess.ref = np.asarray(tess.ref, dtype=np.float64) - b_r0
		tess.flux = prelim_smooth_sky_subtract(tess.flux_raw, w_off0, By0, Bx0, cf_off0, use_gpu=use_gpu, out_dtype=np.float32)

		if tess._shift_method == 'centroid':
			tess.centroids_shifts_starfind()
		elif tess._shift_method == 'difference':
			tess.fit_shift(smooth=tess._smooth_motion)
		elif tess._shift_method == 'sep_core':
			from .sep_aligner import SepAligner
			try:
				aligner = SepAligner.from_tessreduce(tess, max_sources=tess._align_max_sources)
				aligner.run(verbose=tess._joblib_verbose)
				if tess._smooth_motion:
					aligner.smooth_shift(time=tess.mjd, gap_thresh=0.5, update_shift=True)
				tess.shift = aligner.shift
			except RuntimeError as err:
				warnings.warn(f'{err}; continuing without image alignment')
				tess.align = False
				tess.shift = np.zeros((T, 2), dtype=np.float32)
		else:
			raise ValueError(f'Shift method {tess._shift_method} is not supported, choose from:\ncentroid\ndifference\nsep_core')

		if tess.align and tess._refine_shifts and tess.diff:
			q_idx_al = quiet_ref_indices(
				tess.flux_raw, tess.mjd, tess.ref_ind, time_window=tess._ref_time_window,
				max_frames=300, ref_start=ref_start, ref_stop=ref_stop, use_gpu=use_gpu
			)
			bad_al = (np.nansum(tess.flux_raw, axis=(1, 2)) == 0) | (~np.all(np.isfinite(tess.shift), axis=1))
			if use_gpu:
				from .gpu_backend import gpu_refine_shifts_streaming
				tess.shift = gpu_refine_shifts_streaming(
					tess.flux, tess.shift, q_idx_al, bad_al, tess.ra, tess.dec, tess.wcs,
					max_sources=tess._align_max_sources, verbose=tess.verbose
				)
			else:
				tess.shift = cpu_refine_shifts_streaming(
					tess.flux, tess.shift, q_idx_al, bad_al, tess.ra, tess.dec, tess.wcs,
					max_sources=tess._align_max_sources, n_jobs=n_jobs, verbose=tess.verbose
				)
	elif tess.shift is None:
		tess.shift = np.zeros((T, 2), dtype=np.float32)

	# Free temporary preliminary sky-subtracted cube prior to raw-frame B-spline + strap solve
	tess.flux = None
	_times['alignment'] = time.perf_counter() - _t
	if tess.verbose > 0:
		print(f'alignment done ({_times["alignment"]:.2f}s)')

	# 3. Converged raw-frame Penalized B-Spline + Physical Strap IRLS background + order-5 shift
	_t = time.perf_counter()
	if tess.verbose > 0:
		print('fitting spline + physical strap background...')
	prf_2d = _load_cutout_prf(tess, ny, nx) if tess._sourcehunt else None
	flux_out, ref_clean, bkg_final, diag = fit_spline_strap_background(
		tess.flux_raw,
		tess.eflux,
		tess.shift if tess.align else np.zeros((T, 2), dtype=np.float64),
		tess.mjd,
		tess.ref_ind,
		gaia_df,
		tess.wcs,
		col_1based,
		prf_2d,
		center_xy=center_xy,
		center_half=center_half,
		enable_hunt=bool(tess._sourcehunt),
		moving_mask=tess._moving_mask,
		knot_step=tess._bkg_knot_step,
		lam=tess._bkg_lam,
		min_sky_frac=tess._bkg_min_sky_frac,
		n_jobs=n_jobs,
		use_gpu=use_gpu,
		diff=bool(tess.diff),
		ref_image=tess._ref_image,
		ref_type=tess._ref_type,
		ref_start=ref_start,
		ref_stop=ref_stop,
		out_dtype=np.float64,
		bkg_dtype=np.float32,
	)
	if test_seed is not None:
		flux_out = flux_out + test_seed

	tess.flux = flux_out
	tess.ref = ref_clean
	tess.bkg = bkg_final
	tess.qe = None
	tess._spline_bkg_diagnostics = diag
	_times['background (spline + strap)'] = time.perf_counter() - _t
	if tess.verbose > 0:
		print(f'spline + strap background done ({_times["background (spline + strap)"]:.2f}s)')

	# 4. Prepare source bitmask expected by downstream correlation_corrector / kernel_matching
	# Evaluate on clean 1-frame star reference so random empty-sky difference noise never triggers m_second
	if tess.diff and mask is None:
		_t = time.perf_counter()
		tess.flux = np.asarray(ref_clean, dtype=np.float64)[None, :, :]
		tess.make_mask(catalogue_path=tess._catalogue_path, maglim=13, strapsize=7, scale=mask_scale * 0.5, useref=False)
		frac = np.nansum((tess.mask == 0) * 1.0) / (tess.mask.shape[0] * tess.mask.shape[1])
		if frac < 0.05:
			tess.make_mask(catalogue_path=tess._catalogue_path, maglim=11, strapsize=7, scale=mask_scale * 0.25, useref=False)
		tess.flux = flux_out
		_times['difference imaging setup'] = time.perf_counter() - _t

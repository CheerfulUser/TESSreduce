from functools import lru_cache
import os
import time
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.fft import irfft2 as sp_irfft2, next_fast_len, rfft2 as sp_rfft2
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import (
	binary_dilation,
	convolve1d,
	gaussian_filter,
	gaussian_filter1d,
	label as cc_label,
	map_coordinates,
	maximum_filter,
	median_filter,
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
					cy_lo, cy_hi = max(0, iy - 4), min(ny, iy + 5)
					cx_lo, cx_hi = max(0, ix - 4), min(nx, ix + 5)
					if cy_lo < cy_hi and cx_lo < cx_hi:
						cat_core_mask[cy_lo:cy_hi, cx_lo:cx_hi] |= (
							(xx_g[cy_lo:cy_hi, cx_lo:cx_hi] - x0) ** 2
							+ (yy_g[cy_lo:cy_hi, cx_lo:cx_hi] - y0) ** 2
						) <= (rc ** 2)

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
		ext_mask = np.zeros((ny, nx), dtype=bool)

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
						  exclude_2d, sigma_q, sigma_thresh=5.8, use_gpu=False, chunk=256,
						  eps_tc=None):
	"""Local-peak matched-filter transient/mover hunter across all pixels outside compact
	catalogued star cores, using single-frame + orbit-segment 1-hr, 6-hr, and 24-hr stacks.
	When `eps_tc` (`(T, nx)`) is supplied, applies `maximum(1 + eps_tc, 0.85)` per chunk."""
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
		eps_g = cp.asarray(eps_col, dtype=np.float64) if eps_tc is None else None
		excl_g = cp.asarray(exclude_2d, dtype=cp.bool_)[None, :, :]
		sky_idx_g = cp.asarray(np.flatnonzero(sky_mask_flat), dtype=cp.int64)
		k_rev_g = cp.asarray(k_rev, dtype=np.float64)[None, :, :]

		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			C = s1 - s0
			d_g = cp.asarray(D_wing[s0:s1], dtype=np.float64)
			a_g = cp.asarray(A_cur[s0:s1], dtype=np.float64).reshape(C, By.shape[1], Bx.shape[1])
			bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g), Bx_g.T[None, :, :])
			if eps_tc is not None:
				sfac_g = cp.maximum(1.0 + cp.asarray(eps_tc[s0:s1], dtype=cp.float64)[:, None, :], 0.85)
			else:
				gam_g = cp.asarray(gamma_t[s0:s1], dtype=cp.float64)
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
			if eps_tc is not None:
				sfac_c = np.maximum(1.0 + eps_tc[s0:s1, None, :], 0.85)
			else:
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
	ref_clean = np.nan_to_num(np.asarray(ref_star0, dtype=np.float64), nan=0.0)
	good_f = ~np.asarray(bad_frames, dtype=bool)
	if (not np.any(good_f)) or np.all(shift_arr[good_f] == 0.0):
		out = np.empty((T, ny, nx), dtype=out_dtype)
		for i in range(T):
			if bad_frames[i]:
				out[i] = np.asarray(flux_raw[i], dtype=out_dtype)
			else:
				out[i] = (np.asarray(flux_raw[i], dtype=np.float64) - ref_clean).astype(out_dtype, copy=False)
		return out
	npad = 12
	ref_pad = np.pad(ref_clean, npad, mode='edge')
	c_pad = spline_filter(ref_pad, order=5, mode='nearest')
	out = np.empty((T, ny, nx), dtype=out_dtype)

	def _one(i):
		if bad_frames[i]:
			out[i] = np.asarray(flux_raw[i], dtype=out_dtype)
			return
		sh = shift_arr[i]
		if float(sh[0]) == 0.0 and float(sh[1]) == 0.0:
			out[i] = (np.asarray(flux_raw[i], dtype=np.float64) - ref_clean).astype(out_dtype, copy=False)
			return
		shifted = nd_shift(c_pad, [-float(sh[0]), -float(sh[1])], mode='nearest', order=5, prefilter=False)[npad:npad + ny, npad:npad + nx]
		out[i] = (np.asarray(flux_raw[i], dtype=np.float64) - shifted).astype(out_dtype, copy=False)

	if n_jobs is not None and int(n_jobs) != 1:
		Parallel(n_jobs=n_jobs, backend='threading')(delayed(_one)(i) for i in range(T))
	else:
		for i in range(T):
			_one(i)
	return out


def _cpu_shift_star_only_and_nan(flux_raw, bkg_cube, shift_arr, bad_frames, n_jobs=1, out_dtype=np.float64, isolate_mask_3d=None):
	"""Subtract `bkg_cube` in raw coordinates (filling isolated NaNs prior to order=5 shifting),
	optionally isolating `isolate_mask_3d` spikes from the order=5 prefilter via order=1 restore,
	and restore shifted NaN masks on CPU."""
	T, ny, nx = flux_raw.shape
	out = np.empty((T, ny, nx), dtype=out_dtype)

	def _one(i):
		if bad_frames[i]:
			out[i] = np.nan
			return
		raw_i = np.asarray(flux_raw[i], dtype=np.float64)
		bkg_i = np.asarray(bkg_cube[i], dtype=np.float64)
		nan_i = ~np.isfinite(raw_i)
		sh = shift_arr[i]
		if float(sh[0]) == 0.0 and float(sh[1]) == 0.0:
			out[i] = np.where(nan_i, np.nan, raw_i - bkg_i).astype(out_dtype, copy=False)
			return
		star_i = np.where(nan_i, 0.0, raw_i - bkg_i)
		mi = (np.asarray(isolate_mask_3d[i], dtype=bool) & (~nan_i)) if isolate_mask_3d is not None else None
		if mi is not None and np.any(mi):
			clean_i = np.where(mi, 0.0, star_i)
			out_i = _shift_one(clean_i, sh)
			raw_o1 = nd_shift(star_i, [float(sh[0]), float(sh[1])], mode='nearest', order=1)
			m_s = nd_shift(mi.astype(np.float64), [float(sh[0]), float(sh[1])], mode='nearest', order=1) > 0.25
			out_i[m_s] = raw_o1[m_s]
		else:
			out_i = _shift_one(star_i, sh)
		if nan_i.any():
			bad_s = nd_shift(nan_i.astype(np.float64), [float(sh[0]), float(sh[1])], mode='nearest', order=1) > 0.2
			out_i[bad_s] = np.nan
		out[i] = out_i.astype(out_dtype, copy=False)

	if n_jobs is not None and int(n_jobs) != 1:
		Parallel(n_jobs=n_jobs, backend='threading')(delayed(_one)(i) for i in range(T))
	else:
		for i in range(T):
			_one(i)
	return out


class _MaskedRawCubeView:
	"""Zero-copy sliceable view overlaying a 3D boolean NaN mask onto `flux_raw`."""
	def __init__(self, raw, nan_mask_3d):
		self.raw = raw
		self.nan_mask_3d = nan_mask_3d
		self.shape = raw.shape
		self.ndim = raw.ndim

	def __len__(self):
		return len(self.raw)

	def __getitem__(self, idx):
		arr = np.asarray(self.raw[idx], dtype=np.float64)
		m = self.nan_mask_3d[idx]
		return np.where(m, np.nan, arr) if np.any(m) else arr


def _detect_off_ccd_and_raw_nans(flux_raw, eflux, valid_f, raw_nan_mask=None, use_gpu=False, chunk=256):
	"""Detect static off-CCD / zero-padded border pixels (`always_zero_2d`) and transient
	pre-zero-fill NaN pixels (`transient_nan_3d`, or `None` when none exist) in streaming chunks."""
	T, ny, nx = flux_raw.shape
	v_idx = np.flatnonzero(valid_f)
	if len(v_idx) == 0:
		return np.zeros((ny, nx), dtype=bool), None

	zero_cnt = np.zeros((ny, nx), dtype=np.int64)
	nonpos_cnt = np.zeros((ny, nx), dtype=np.int64)
	s_idx = v_idx[np.linspace(0, len(v_idx) - 1, min(len(v_idx), 16), dtype=int)]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		sample_med = float(np.nanmedian(np.asarray(flux_raw[s_idx], dtype=np.float64)))
	if use_gpu:
		from .gpu_backend import _auto_chunk, _require_gpu
		cp, _, _ = _require_gpu()
		c_step = _auto_chunk(chunk, ny, nx, min_chunk=64)
		zc_g = cp.zeros((ny, nx), dtype=cp.int64)
		npc_g = cp.zeros((ny, nx), dtype=cp.int64)
		for s0 in range(0, len(v_idx), c_step):
			vi = v_idx[s0:s0 + c_step]
			fg = cp.asarray(flux_raw[vi], dtype=cp.float64)
			nfin = ~cp.isfinite(fg)
			zc_g += cp.sum(nfin | (fg == 0.0), axis=0)
			npc_g += cp.sum(nfin | (fg <= 0.0), axis=0)
		zero_cnt = cp.asnumpy(zc_g)
		nonpos_cnt = cp.asnumpy(npc_g)
	else:
		c_step = 256 if (ny * nx > 16384) else 512
		for s0 in range(0, len(v_idx), c_step):
			vi = v_idx[s0:s0 + c_step]
			fc = np.asarray(flux_raw[vi])
			nfin = ~np.isfinite(fc)
			zero_cnt += np.sum(nfin | (fc == 0.0), axis=0)
			nonpos_cnt += np.sum(nfin | (fc <= 0.0), axis=0)

	# TESS collateral/overclock columns carry zero or negative smear-subtracted values (temporal median `<= 0`)
	if np.isfinite(sample_med) and sample_med > 5.0:
		always_zero_2d = nonpos_cnt >= max(int(np.ceil(0.50 * len(v_idx))), 1)
	else:
		always_zero_2d = zero_cnt >= max(int(np.ceil(0.98 * len(v_idx))), 1)

	trans_nan = None
	if raw_nan_mask is not None and np.shape(raw_nan_mask) == flux_raw.shape:
		found_any = False
		for s0 in range(0, T, 512):
			s1 = min(T, s0 + 512)
			rm = np.asarray(raw_nan_mask[s0:s1], dtype=bool) & (~always_zero_2d[None, :, :]) & valid_f[s0:s1, None, None]
			if np.any(rm):
				if not found_any:
					trans_nan = np.zeros((T, ny, nx), dtype=bool)
					found_any = True
				trans_nan[s0:s1] = rm
	elif eflux is not None and np.ndim(eflux) == 3 and np.shape(eflux) == flux_raw.shape:
		# Recover pre-zero-fill TPF NaNs from `eflux` (which `tessreduce` never zero-fills) in chunks
		found_any = False
		for s0 in range(0, T, 512):
			s1 = min(T, s0 + 512)
			em = (~np.isfinite(eflux[s0:s1])) & (~always_zero_2d[None, :, :]) & valid_f[s0:s1, None, None]
			if np.any(em):
				if not found_any:
					trans_nan = np.zeros((T, ny, nx), dtype=bool)
					found_any = True
				trans_nan[s0:s1] = em
	return always_zero_2d, trans_nan


def grow_dynamic_bleed_mask(raw_cube, star_sub_cube, sat_thresh=7.2e4, col_excess=4.0e3, max_grow=28):
	"""Detect frames where `sky + star` crosses full-well (`sat_thresh`) during extreme glare
	and grow along the CCD column (`axis=0` of 2D frame) in raw detector coordinates while
	star-subtracted excess (`star_sub_cube - med_sky > col_excess`) persists."""
	T, ny, nx = raw_cube.shape
	active_f = []
	for s0 in range(0, T, 512):
		s1 = min(T, s0 + 512)
		sub = np.asarray(raw_cube[s0:s1])
		hit = np.any(np.isfinite(sub) & (sub > sat_thresh), axis=(1, 2))
		if np.any(hit):
			active_f.extend((s0 + np.flatnonzero(hit)).tolist())
	if not active_f:
		return None

	out = np.zeros((T, ny, nx), dtype=bool)
	k_col = np.ones((3, 1), dtype=bool)
	k_lat = np.ones((3, 3), dtype=bool)
	for i in active_f:
		im = np.asarray(raw_cube[i], dtype=np.float64)
		d_i = np.asarray(star_sub_cube[i], dtype=np.float64)
		c_i = np.isfinite(im) & (im > sat_thresh)
		pos_d = d_i[np.isfinite(d_i) & (im > 0)]
		med_i = float(np.median(pos_d)) if len(pos_d) > 0 else 0.0
		bleed_elig = np.isfinite(d_i) & ((d_i - med_i) > col_excess)
		cur = c_i
		for _ in range(max_grow):
			nxt = binary_dilation(cur, structure=k_col) & (bleed_elig | c_i)
			if np.array_equal(nxt, cur):
				break
			cur = nxt
		out[i] = binary_dilation(cur, structure=k_lat)
	return out


def estimate_effective_texp(flux_raw, eflux, mjd, valid_2d, texp_seconds=None):
	"""Return clamped single-frame effective integration time `t_exp` (seconds) from FITS
	`EXPOSURE` header or differential `d(eflux^2) / d(flux)` slope."""
	T = flux_raw.shape[0]
	mjd_arr = np.asarray(mjd, dtype=np.float64)
	dt_days = float(np.nanmedian(np.diff(mjd_arr))) if T > 1 else (10.0 / 1440.0)
	dt_sec = float(np.clip(dt_days * 86400.0, 20.0, 1800.0))
	if texp_seconds is not None and np.isfinite(texp_seconds):
		ts = float(texp_seconds)
		if 0.50 * dt_sec <= ts <= 0.98 * dt_sec:
			return ts
	t_nominal = 0.792 * dt_sec
	if eflux is None or np.ndim(eflux) != 3 or np.shape(eflux) != flux_raw.shape:
		return t_nominal
	idx = np.linspace(0, T - 1, min(T, 24), dtype=int)
	f_sub = np.asarray(flux_raw[idx], dtype=np.float64)
	e_sub = np.asarray(eflux[idx], dtype=np.float64)
	m_sub = valid_2d[None, :, :] & np.isfinite(f_sub) & np.isfinite(e_sub) & (f_sub > 20.0) & (f_sub < 5.0e4)
	if np.sum(m_sub) < 400:
		return t_nominal
	fv = f_sub[m_sub]
	ev2 = e_sub[m_sub] ** 2
	q25, q85 = float(np.percentile(fv, 25)), float(np.percentile(fv, 85))
	lo = fv <= q25
	hi = fv >= q85
	df = float(np.median(fv[hi]) - np.median(fv[lo]))
	de2 = float(np.median(ev2[hi]) - np.median(ev2[lo]))
	if df > 20.0 and de2 > 1e-6:
		return float(np.clip(df / de2, 0.50 * dt_sec, 0.98 * dt_sec))
	return t_nominal


def _find_glare_blocks(mjd, sky_1d, valid_f, min_hi_frames=8):
	"""Partition frames into contiguous orbit/glare blocks (`gap > 0.45 d` or >=0.8 d low-sky trough)."""
	T = len(mjd)
	mjd_arr = np.asarray(mjd, dtype=np.float64)
	sky = np.nan_to_num(sky_1d, nan=0.0)
	v_sky = sky[valid_f]
	if len(v_sky) < 12:
		return np.zeros(T, dtype=int), 0

	q20 = float(np.percentile(v_sky, 20))
	s_max = float(np.max(v_sky))
	hi_thresh = max(3.0 * q20, 0.22 * s_max, 250.0)
	is_hi = valid_f & (sky >= hi_thresh)
	if int(np.sum(is_hi)) < min_hi_frames:
		return np.zeros(T, dtype=int), 0

	orb_br = np.where(np.diff(mjd_arr) > 0.45)[0] + 1
	orb_segs = list(zip(np.r_[0, orb_br], np.r_[orb_br, T]))

	block_id = np.full(T, -1, dtype=int)
	cur_bid = 0
	for s0, s1 in orb_segs:
		hi_in = np.flatnonzero(is_hi[s0:s1]) + s0
		if len(hi_in) < min_hi_frames:
			block_id[s0:s1] = cur_bid
			cur_bid += 1
			continue
		t_hi = mjd_arr[hi_in]
		gap_idx = np.where(np.diff(t_hi) > 0.8)[0]
		if len(gap_idx) == 0:
			block_id[s0:s1] = cur_bid
			cur_bid += 1
		else:
			splits = [s0]
			for gi in gap_idx:
				splits.append(int((hi_in[gi] + hi_in[gi + 1]) // 2))
			splits.append(s1)
			for a, b in zip(splits[:-1], splits[1:]):
				block_id[a:b] = cur_bid
				cur_bid += 1

	n_inf = 0
	for b in range(cur_bid):
		bm = (block_id == b) & valid_f
		if int(np.sum(bm & is_hi)) >= min_hi_frames:
			n_inf += 1
	return block_id, n_inf


def _eval_strap_cols_batch(By, Bx_aff, A_sub, use_gpu=False):
	"""Evaluate spline `(C, ny, n_aff)` on affected strap columns only (CPU or GPU)."""
	C = A_sub.shape[0]
	ky_n, kx_n = By.shape[1], Bx_aff.shape[1]
	if use_gpu:
		from .gpu_backend import _require_gpu
		cp, _, _ = _require_gpu()
		By_g = cp.asarray(By, dtype=cp.float64)
		Bx_g = cp.asarray(Bx_aff, dtype=cp.float64)
		A_g = cp.asarray(A_sub, dtype=cp.float64).reshape(C, ky_n, kx_n)
		return cp.asnumpy(cp.matmul(cp.matmul(By_g[None, :, :], A_g), Bx_g.T[None, :, :]))
	tmp = np.matmul(By[None, :, :], A_sub.reshape(C, ky_n, kx_n))
	return np.matmul(tmp, Bx_aff.T[None, :, :])


def _solve_rts_block_tridiag(Lam_seg, eta_seg, dt_seg, q_rw):
	"""Exact O(M * R^3) symmetric block-tridiagonal Gaussian random-walk smoother solving:
	    `min_g sum_m [0.5 g_m^T Lam_m g_m - eta_m^T g_m] + sum_m |g_{m+1} - g_m|^2 / (2 q_rw dt_m)`."""
	M, R = eta_seg.shape
	if M == 0 or R == 0:
		return np.zeros((M, R), dtype=np.float64)
	if M == 1:
		return np.linalg.solve(Lam_seg[0], eta_seg[0])[None, :]

	p = 1.0 / np.maximum(float(q_rw) * np.maximum(dt_seg, 1e-4), 1e-9)
	eye_r = np.eye(R, dtype=np.float64)
	D_tilde = np.empty((M, R, R), dtype=np.float64)
	r_tilde = np.empty((M, R), dtype=np.float64)

	D_cur = Lam_seg[0] + p[0] * eye_r
	r_cur = eta_seg[0].copy()
	D_tilde[0] = D_cur
	r_tilde[0] = r_cur

	for m in range(1, M):
		pm_prev = p[m - 1]
		pm_next = p[m] if m < (M - 1) else 0.0
		# Eliminate -pm_prev * I using D_tilde[m - 1]
		inv_prev = np.linalg.solve(D_cur, eye_r)
		D_cur = Lam_seg[m] + (pm_prev + pm_next) * eye_r - (pm_prev * pm_prev) * inv_prev
		r_cur = eta_seg[m] + pm_prev * (inv_prev @ r_cur)
		D_tilde[m] = D_cur
		r_tilde[m] = r_cur

	g_out = np.empty((M, R), dtype=np.float64)
	g_out[M - 1] = np.linalg.solve(D_tilde[M - 1], r_tilde[M - 1])
	for m in range(M - 2, -1, -1):
		g_out[m] = np.linalg.solve(D_tilde[m], r_tilde[m] + p[m] * g_out[m + 1])
	return g_out


def fit_convolutional_strap_model(
	D_work, A_cur, By, Bx, sky_1d, mjd, valid_f, strap_0, w_static, sat_mask, on_ccd_ref,
	dyn_bad_3d, sigma_q, block_id=None, half_w=5, n_alt=4, hunted_3d=None,
	fixed_basis=None, use_gpu=False, q_idx=None, eps_ref0=None,
):
	"""Convolutional shifting strap excess model:
	    `eps(t, c) = sum_{d=-half_w..+half_w} K_t(d) * rho(c - d)`
	Uses a shared `(2*half_w+1)`-tap kernel `K_t` across all straps and rows, low-rank SVD
	truncation (`R=2`, auto `R=3` if <95% tap variance), gap-segmented median-5 smoothing,
	nearest-in-block low-sky fade, and static-column fallback on dark sectors. Reduced ALS/SVD
	always runs on CPU for CPU/GPU parity."""
	T, ny, nx = D_work.shape
	n_tap = 2 * half_w + 1
	eps_tc = np.zeros((T, nx), dtype=np.float64)
	diag_s = dict(
		rank_used=0, tap_var_r2=0.0, tap_var_r3=0.0, n_hi_frames=0,
		hi_cut=np.nan, fallback_static=False, kernel_mean=[], g_modes=None,
		quiet_pedestal_max_counts=0.0, _basis=None,
	)
	if len(strap_0) == 0 or not np.any(valid_f):
		return eps_tc, diag_s

	aff_set = set()
	for c0 in strap_0:
		for d in range(-half_w, half_w + 1):
			cc = int(c0) + d
			if 0 <= cc < nx:
				aff_set.add(cc)
	aff_cols = np.array(sorted(aff_set), dtype=int)
	n_aff = len(aff_cols)
	n_rho = len(strap_0)
	col_to_ai = {int(c): i for i, c in enumerate(aff_cols)}
	Bx_aff = Bx[aff_cols, :]

	M_col_rho_tap = np.zeros((n_aff, n_rho, n_tap), dtype=np.float64)
	rho_set = {int(c): ri for ri, c in enumerate(strap_0)}
	for ai, c in enumerate(aff_cols):
		for ti, d in enumerate(range(-half_w, half_w + 1)):
			src = int(c) - d
			if src in rho_set:
				M_col_rho_tap[ai, rho_set[src], ti] = 1.0

	sky_arr = np.asarray(sky_1d, dtype=np.float64)
	v_idx = np.flatnonzero(valid_f & np.isfinite(sky_arr))
	if len(v_idx) == 0:
		return eps_tc, diag_s
	v_sky = sky_arr[v_idx]
	q20 = float(np.percentile(v_sky, 20))
	hi_cut = max(3.0 * q20, 0.15 * float(np.max(v_sky)), 250.0)
	diag_s['hi_cut'] = float(hi_cut)
	hi_idx = np.flatnonzero(valid_f & np.isfinite(sky_arr) & (sky_arr >= hi_cut))
	if len(hi_idx) < 8:
		hi_idx = np.flatnonzero(valid_f & np.isfinite(sky_arr) & (sky_arr > max(8.0 * sigma_q, 100.0)))

	ok_row_2d = on_ccd_ref[:, aff_cols] & (~sat_mask[:, aff_cols]) & (w_static[:, aff_cols] > 0.25)

	if len(hi_idx) < 8:
		diag_s['fallback_static'] = True
		n_top = max(1, int(np.ceil(0.30 * len(v_idx))))
		top_idx = np.sort(v_idx[np.argsort(v_sky)[-n_top:]])
		if len(top_idx) > 256:
			top_idx = top_idx[np.linspace(0, len(top_idx) - 1, 256).astype(int)]
		d_sub = np.asarray(D_work[top_idx][:, :, aff_cols], dtype=np.float64)
		b_sub = _eval_strap_cols_batch(By, Bx_aff, A_cur[top_idx], use_gpu=use_gpu)
		bad_sub = (~ok_row_2d[None, :, :]) | (~np.isfinite(d_sub)) | (~np.isfinite(b_sub)) | (b_sub <= 3.0 * sigma_q)
		if dyn_bad_3d is not None and np.any(dyn_bad_3d[top_idx][:, :, aff_cols]):
			bad_sub = bad_sub | dyn_bad_3d[top_idx][:, :, aff_cols]
		if hunted_3d is not None and np.any(hunted_3d[top_idx][:, :, aff_cols]):
			bad_sub = bad_sub | hunted_3d[top_idx][:, :, aff_cols]
		eps_stat = np.zeros(n_aff, dtype=np.float64)
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			for ai in range(n_aff):
				ok_a = ~bad_sub[:, :, ai]
				if int(np.sum(ok_a)) >= 4:
					rat = (d_sub[:, :, ai][ok_a] - b_sub[:, :, ai][ok_a]) / np.maximum(b_sub[:, :, ai][ok_a], 1.0)
					eps_stat[ai] = float(np.clip(np.nanmedian(rat), -0.01, 0.12))
		eps_tc[:, aff_cols] = eps_stat[None, :]
		return eps_tc, diag_s

	diag_s['n_hi_frames'] = int(len(hi_idx))
	n_hi = len(hi_idx)
	Y_hi = np.zeros((n_hi, n_aff), dtype=np.float64)
	b_col = np.zeros((n_hi, n_aff), dtype=np.float64)
	wsum_all = np.zeros((n_hi, n_aff), dtype=np.float64)
	c_hi = 128
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		for s0 in range(0, n_hi, c_hi):
			s1 = min(n_hi, s0 + c_hi)
			sub = hi_idx[s0:s1]
			d_sub = np.asarray(D_work[sub][:, :, aff_cols], dtype=np.float64)
			b_sub = _eval_strap_cols_batch(By, Bx_aff, A_cur[sub], use_gpu=use_gpu)
			bad_sub = (~ok_row_2d[None, :, :]) | (~np.isfinite(d_sub)) | (~np.isfinite(b_sub)) | (b_sub <= 3.0 * sigma_q)
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[sub][:, :, aff_cols]):
				bad_sub = bad_sub | dyn_bad_3d[sub][:, :, aff_cols]
			if hunted_3d is not None and np.any(hunted_3d[sub][:, :, aff_cols]):
				bad_sub = bad_sub | hunted_3d[sub][:, :, aff_cols]
			frac_sub = np.where(bad_sub, np.nan, (d_sub - b_sub) / np.maximum(b_sub, 1.0))
			Y_med = np.nanmedian(frac_sub, axis=1)
			mad_sub = 1.4826 * np.nanmedian(np.abs(frac_sub - Y_med[:, None, :]), axis=1)
			mad_sub = np.where(np.isfinite(mad_sub) & (mad_sub > 1e-5), mad_sub, 5e-4)
			res_s = np.nan_to_num(frac_sub - Y_med[:, None, :], nan=0.0)
			hw_s = np.where(
				np.isfinite(frac_sub),
				np.minimum(1.0, (2.2 * mad_sub[:, None, :]) / np.maximum(np.abs(res_s), 1e-6)),
				0.0,
			)
			ws = np.sum(hw_s, axis=1)
			yh = np.where(
				ws > 2.0,
				np.sum(hw_s * np.nan_to_num(frac_sub, nan=0.0), axis=1) / np.maximum(ws, 1e-12),
				np.nan_to_num(Y_med, nan=0.0),
			)
			bc = np.nan_to_num(np.nanmedian(np.where(bad_sub, np.nan, b_sub), axis=1), nan=0.0)
			Y_hi[s0:s1] = yh
			b_col[s0:s1] = bc
			wsum_all[s0:s1] = ws

	b_pos = b_col[b_col > 0]
	b_scale = float(np.median(b_pos)) if len(b_pos) > 0 else 1.0
	W_hi = np.where(
		(wsum_all > 2.0) & np.isfinite(Y_hi),
		(b_col / max(b_scale, 1.0)) ** 2 * np.minimum(wsum_all, 80.0),
		0.0,
	)
	diag_s['n_weighted_hi_frames'] = int(np.sum(np.sum(W_hi, axis=1) > 1e-6))

	if fixed_basis is not None:
		eps_0, eps_basis, R_use, var_r2, var_r3, K_bar = fixed_basis
		diag_s['rank_used'] = int(R_use)
		diag_s['tap_var_r2'] = var_r2
		diag_s['tap_var_r3'] = var_r3
		diag_s['kernel_mean'] = K_bar.tolist()
		diag_s['_basis'] = fixed_basis
	else:
		rho_init = float(np.nanmedian(Y_hi[:, [col_to_ai[int(c)] for c in strap_0]]))
		rho = np.full(n_rho, max(rho_init if np.isfinite(rho_init) else 5e-3, 5e-3), dtype=np.float64)
		ds = np.arange(-half_w, half_w + 1, dtype=np.float64)
		k_init = np.exp(-0.5 * (ds / 1.0) ** 2)
		k_init /= np.sum(k_init)
		K_hi = np.tile(k_init[None, :], (n_hi, 1))

		for _ in range(n_alt):
			A_K = np.einsum('art,r->at', M_col_rho_tap, rho)
			for ti in range(n_hi):
				wt = W_hi[ti]
				if np.sum(wt) < 1e-6:
					K_hi[ti] = k_init
					continue
				G_data = (A_K.T * wt[None, :]) @ A_K
				lam_k = 0.01 * max(float(np.trace(G_data)), 1e-12) / float(n_tap)
				P_K = lam_k * np.eye(n_tap)
				K_hi[ti] = np.linalg.solve(G_data + P_K, A_K.T @ (wt * Y_hi[ti]) + P_K @ k_init)
			A_R = np.einsum('art,it->iar', M_col_rho_tap, K_hi)
			G_r = np.einsum('ia,iar,ias->rs', W_hi, A_R, A_R) + 1e-4 * np.eye(n_rho)
			rhs_r = np.einsum('ia,iar,ia->r', W_hi, A_R, Y_hi)
			rho_new = np.clip(np.linalg.solve(G_r, rhs_r), 0.0, 0.25)
			k_bar = np.mean(K_hi, axis=0)
			s_kb = float(np.sum(k_bar))
			if abs(s_kb) > 1e-4:
				K_hi = K_hi / s_kb
				rho_new = np.clip(rho_new * s_kb, 0.0, 0.25)
			rho = rho_new

		K_bar = np.mean(K_hi, axis=0)
		K_dev = K_hi - K_bar[None, :]
		w_f = np.sqrt(np.maximum(np.sum(W_hi, axis=1), 0.0))
		_, S_k, Vt_k = np.linalg.svd(K_dev * w_f[:, None], full_matrices=False)
		ev_k = (S_k ** 2) / max(float(np.sum(S_k ** 2)), 1e-12)
		var_r2 = float(np.sum(ev_k[:2])) if len(ev_k) >= 2 else 1.0
		var_r3 = float(np.sum(ev_k[:3])) if len(ev_k) >= 3 else 1.0
		R_use = 2 if (var_r2 >= 0.95 or len(ev_k) < 3) else 3
		R_use = min(R_use, len(ev_k))
		diag_s['rank_used'] = int(R_use)
		diag_s['tap_var_r2'] = var_r2
		diag_s['tap_var_r3'] = var_r3
		diag_s['kernel_mean'] = K_bar.tolist()

		eps_0 = np.einsum('art,r,t->a', M_col_rho_tap, rho, K_bar)
		eps_basis = np.stack(
			[np.einsum('art,r,t->a', M_col_rho_tap, rho, Vt_k[rk]) for rk in range(R_use)], axis=1
		) if R_use > 0 else np.zeros((n_aff, 0), dtype=np.float64)
		diag_s['_basis'] = (eps_0, eps_basis, R_use, var_r2, var_r3, K_bar)

	g_all = np.zeros((T, R_use), dtype=np.float64)
	if R_use > 0:
		for ti, fi in enumerate(hi_idx):
			wt = W_hi[ti]
			if np.sum(wt) < 1e-6:
				continue
			y_res = Y_hi[ti] - eps_0
			Gg = (eps_basis.T * wt[None, :]) @ eps_basis + 1e-6 * np.eye(R_use)
			rhsg = eps_basis.T @ (wt * y_res)
			g_all[fi] = np.linalg.solve(Gg, rhsg)

		mjd_arr = np.asarray(mjd, dtype=np.float64)
		t_hi = mjd_arr[hi_idx]
		seg_br = np.where(np.diff(t_hi) > 0.3)[0] + 1
		for a_s, b_s in zip(np.r_[0, seg_br], np.r_[seg_br, n_hi]):
			seg_len = b_s - a_s
			if seg_len >= 5:
				s_idx = hi_idx[a_s:b_s]
				g_seg = g_all[s_idx].copy()
				for rk in range(R_use):
					g_seg[:, rk] = median_filter(g_seg[:, rk], size=5, mode='nearest')
				g_all[s_idx] = g_seg
			elif seg_len >= 3:
				s_idx = hi_idx[a_s:b_s]
				g_seg = g_all[s_idx].copy()
				for rk in range(R_use):
					g_seg[:, rk] = median_filter(g_seg[:, rk], size=3, mode='nearest')
				g_all[s_idx] = g_seg

		hi_mask = np.zeros(T, dtype=bool)
		hi_mask[hi_idx] = True
		low_idx = np.flatnonzero(valid_f & (~hi_mask) & np.isfinite(sky_arr))
		if len(low_idx) > 0:
			bid_arr = np.zeros(T, dtype=int) if block_id is None else np.asarray(block_id, dtype=int)
			hi_by_blk = {}
			for b_val in set(bid_arr[hi_idx].tolist()):
				hi_by_blk[b_val] = hi_idx[bid_arr[hi_idx] == b_val]
			t_hi_all = mjd_arr[hi_idx]
			for fi in low_idx:
				sky_f = max(float(sky_arr[fi]), 0.0)
				frac_glare = float(np.clip((sky_f - q20) / max(hi_cut - q20, 1.0), 0.0, 1.0))
				b_fi = int(bid_arr[fi])
				cand_hi = hi_by_blk.get(b_fi)
				if cand_hi is not None and len(cand_hi) > 0:
					near_fi = int(cand_hi[int(np.argmin(np.abs(mjd_arr[cand_hi] - mjd_arr[fi])))])
				else:
					near_fi = int(hi_idx[int(np.argmin(np.abs(t_hi_all - mjd_arr[fi])))])
				g_all[fi] = frac_glare * g_all[near_fi]

		diag_s['g_modes'] = g_all.tolist()

	eps_aff = eps_0[None, :] + (g_all @ eps_basis.T if R_use > 0 else 0.0)
	if q_idx is not None and len(q_idx) >= 2:
		q_sub = np.asarray(q_idx, dtype=np.int64)
		q_sub = q_sub[(q_sub >= 0) & (q_sub < T) & valid_f[q_sub]]
		if len(q_sub) >= 2:
			d_q = np.asarray(D_work[q_sub][:, :, aff_cols], dtype=np.float64)
			b_q = _eval_strap_cols_batch(By, Bx_aff, A_cur[q_sub], use_gpu=use_gpu)
			bad_q = (~ok_row_2d[None, :, :]) | (~np.isfinite(d_q)) | (~np.isfinite(b_q)) | (b_q <= 3.0 * sigma_q)
			with warnings.catch_warnings():
				warnings.simplefilter('ignore', RuntimeWarning)
				bq_med = np.nan_to_num(np.nanmedian(np.where(bad_q, np.nan, b_q), axis=(0, 1)), nan=max(q20, 1.0))
				bq_med = np.maximum(bq_med, max(3.0 * float(sigma_q), 1.0))
				rq_3d = np.where(bad_q, np.nan, (d_q - b_q) / np.maximum(b_q, 1.0) - eps_aff[q_sub][:, None, :])
				r_q = np.clip(np.nan_to_num(np.nanmedian(rq_3d, axis=(0, 1)), nan=0.0), -0.05, 0.05)
			beta_t = np.clip(bq_med[None, :] / np.maximum(np.nan_to_num(sky_arr, nan=q20)[:, None], bq_med[None, :]), 0.0, 1.0)
			eps_aff = eps_aff + beta_t * r_q[None, :]
			diag_s['quiet_pedestal_max_counts'] = round(float(np.max(np.abs(r_q) * bq_med)), 4)

	eps_tc[:, aff_cols] = np.clip(eps_aff, -0.02, 0.25)
	return eps_tc, diag_s


def fit_crossfit_glare_flat(
	D_work, A_cur, By, Bx, eps_tc, base_valid_2d, hunted_3d, dyn_bad_3d,
	mjd, sky_1d, valid_f, t_exp, sigma_q, R_star,
	strap_cols, off_ccd_2d, eta_star=0.035, sigma_pi_off=1.2e-3,
	n_irls=2, k_huber=2.5, chunk=256, include_straps=True,
	strap_demean_col=True, min_t1_blocks=3, use_gpu=False,
):
	"""Leave-one-block-out cross-fitted static glare flat `e_tilde_k(p)` (opt-in).
	Stores unshrunk per-block `(S_j, num_j)` sums, requires `median(S_j) >= prec_pi`,
	caps `low_q` at 64 frames, combines leave-one-out blocks conservatively (`minmod` for
	2 others, `median` for >=3 others), and removes per-column row-median on strap columns
	when `include_straps` and `strap_demean_col` are enabled. GPU runs the 5 per-pixel sums
	on device in `float64`."""
	T, ny, nx = D_work.shape
	n_pix = ny * nx
	flat_diag = dict(block_shrink={}, n_informative_blocks=0, min_t1_blocks=int(min_t1_blocks))
	block_id, n_inf = _find_glare_blocks(mjd, sky_1d, valid_f, min_hi_frames=8)
	flat_diag['n_informative_blocks'] = int(n_inf)
	if n_inf < int(min_t1_blocks):
		return None, block_id, 'T2', flat_diag

	is_strap_col = np.zeros(nx, dtype=bool)
	if len(strap_cols) > 0:
		is_strap_col[strap_cols] = True
	valid_2d_flat = (~off_ccd_2d).ravel()
	if not include_straps:
		valid_2d_flat = valid_2d_flat & (~np.broadcast_to(is_strap_col[None, :], (ny, nx))).ravel()
	inv_texp = 1.0 / max(t_exp, 1.0)
	sig_q2 = sigma_q ** 2
	star_var_flat = ((eta_star * R_star) ** 2).ravel()
	prec_pi = 1.0 / (sigma_pi_off ** 2)

	if use_gpu:
		from .gpu_backend import _auto_chunk, _require_gpu
		cp, _, _ = _require_gpu()
		eff_chunk = _auto_chunk(chunk, ny, nx, min_chunk=64)
		By_g = cp.asarray(By, dtype=cp.float64)
		Bx_g = cp.asarray(Bx, dtype=cp.float64)
		base_v_g = cp.asarray(base_valid_2d, dtype=cp.bool_)
		valid_f_g = cp.asarray(valid_2d_flat, dtype=cp.bool_)
		star_v_g = cp.asarray(star_var_flat, dtype=cp.float64)
		ky_n, kx_n = By.shape[1], Bx.shape[1]
	else:
		eff_chunk = chunk

	uniq_blocks = sorted(set(int(b) for b in block_id if b >= 0))
	S_blocks = {}
	num_blocks = {}
	for b in uniq_blocks:
		b_idx = np.flatnonzero((block_id == b) & valid_f)
		if len(b_idx) < 8:
			continue
		b_sky = sky_1d[b_idx]
		if float(np.nanmax(b_sky) - np.nanmin(b_sky)) < max(50.0, 20.0 * sigma_q):
			continue
		n_lo = min(64, max(5, len(b_idx) // 4))
		low_q = b_idx[np.argsort(b_sky)[:n_lo]]
		b_lo = _eval_spline_batch_cpu(By, Bx, A_cur[low_q]) * np.maximum(1.0 + eps_tc[low_q, None, :], 0.85)
		r_lo = np.asarray(D_work[low_q], dtype=np.float64) - b_lo
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			c_cur = np.nan_to_num(np.nanmedian(r_lo, axis=0), nan=0.0).ravel()
		del b_lo, r_lo
		e_cur = np.zeros(n_pix, dtype=np.float64)
		S_eff_fin = np.zeros(n_pix, dtype=np.float64)
		num_fin = np.zeros(n_pix, dtype=np.float64)

		for _ in range(n_irls + 1):
			if use_gpu:
				s0_g = cp.zeros(n_pix, dtype=cp.float64)
				sb_g = cp.zeros(n_pix, dtype=cp.float64)
				sbb_g = cp.zeros(n_pix, dtype=cp.float64)
				sr_g = cp.zeros(n_pix, dtype=cp.float64)
				sbr_g = cp.zeros(n_pix, dtype=cp.float64)
				c_g = cp.asarray(c_cur, dtype=cp.float64)
				e_g = cp.asarray(e_cur, dtype=cp.float64)
				for s_i in range(0, len(b_idx), eff_chunk):
					sub = b_idx[s_i:s_i + eff_chunk]
					C_s = len(sub)
					d_g = cp.asarray(D_work[sub], dtype=cp.float64).reshape(C_s, n_pix)
					a_g = cp.asarray(A_cur[sub], dtype=cp.float64).reshape(C_s, ky_n, kx_n)
					ep_g = cp.maximum(1.0 + cp.asarray(eps_tc[sub], dtype=cp.float64)[:, None, :], 0.85)
					b_g = (cp.matmul(cp.matmul(By_g[None, :, :], a_g), Bx_g.T[None, :, :]) * ep_g).reshape(C_s, n_pix)
					b_g = cp.maximum(b_g, 0.0)
					v_g = cp.broadcast_to(base_v_g[None, :, :], (C_s, ny, nx)).copy()
					if hunted_3d is not None and np.any(hunted_3d[sub]):
						v_g &= (~cp.asarray(hunted_3d[sub], dtype=cp.bool_))
					if dyn_bad_3d is not None and np.any(dyn_bad_3d[sub]):
						v_g &= (~cp.asarray(dyn_bad_3d[sub], dtype=cp.bool_))
					v_gf = v_g.reshape(C_s, n_pix).astype(cp.float64)
					r_g = d_g - b_g
					fin_g = cp.isfinite(r_g) & cp.isfinite(b_g) & valid_f_g[None, :]
					r_g = cp.where(fin_g, r_g, 0.0)
					b_g = cp.where(fin_g, b_g, 0.0)
					sig2_g = b_g * inv_texp + sig_q2 + star_v_g[None, :]
					w_g = cp.where(fin_g, v_gf / cp.maximum(sig2_g, 1e-4), 0.0)
					res_g = r_g - (c_g[None, :] + e_g[None, :] * b_g)
					hw_g = cp.minimum(1.0, (k_huber * cp.sqrt(cp.maximum(sig2_g, 1e-4))) / cp.maximum(cp.abs(res_g), 1e-6))
					w_g = w_g * hw_g
					wb_g = w_g * b_g
					s0_g += cp.sum(w_g, axis=0)
					sb_g += cp.sum(wb_g, axis=0)
					sbb_g += cp.sum(wb_g * b_g, axis=0)
					sr_g += cp.sum(w_g * r_g, axis=0)
					sbr_g += cp.sum(wb_g * r_g, axis=0)
				s0 = cp.asnumpy(s0_g)
				sb = cp.asnumpy(sb_g)
				sbb = cp.asnumpy(sbb_g)
				sr = cp.asnumpy(sr_g)
				sbr = cp.asnumpy(sbr_g)
			else:
				s0 = np.zeros(n_pix, dtype=np.float64)
				sb = np.zeros(n_pix, dtype=np.float64)
				sbb = np.zeros(n_pix, dtype=np.float64)
				sr = np.zeros(n_pix, dtype=np.float64)
				sbr = np.zeros(n_pix, dtype=np.float64)
				for s_i in range(0, len(b_idx), eff_chunk):
					sub = b_idx[s_i:s_i + eff_chunk]
					d_c = np.asarray(D_work[sub], dtype=np.float64).reshape(len(sub), n_pix)
					b_c = (_eval_spline_batch_cpu(By, Bx, A_cur[sub]) * np.maximum(1.0 + eps_tc[sub, None, :], 0.85)).reshape(len(sub), n_pix)
					b_c = np.maximum(b_c, 0.0)
					v_c = np.broadcast_to(base_valid_2d[None, :, :], (len(sub), ny, nx)).copy()
					if hunted_3d is not None and np.any(hunted_3d[sub]):
						v_c &= (~hunted_3d[sub])
					if dyn_bad_3d is not None and np.any(dyn_bad_3d[sub]):
						v_c &= (~dyn_bad_3d[sub])
					v_cf = v_c.reshape(len(sub), n_pix).astype(np.float64)
					r_c = d_c - b_c
					fin = np.isfinite(r_c) & np.isfinite(b_c) & valid_2d_flat[None, :]
					r_c = np.where(fin, r_c, 0.0)
					b_c = np.where(fin, b_c, 0.0)
					sig2_c = b_c * inv_texp + sig_q2 + star_var_flat[None, :]
					w_c = np.where(fin, v_cf / np.maximum(sig2_c, 1e-4), 0.0)
					res = r_c - (c_cur[None, :] + e_cur[None, :] * b_c)
					hw = np.minimum(1.0, (k_huber * np.sqrt(np.maximum(sig2_c, 1e-4))) / np.maximum(np.abs(res), 1e-6))
					w_c = w_c * hw
					wb = w_c * b_c
					s0 += np.sum(w_c, axis=0)
					sb += np.sum(wb, axis=0)
					sbb += np.sum(wb * b_c, axis=0)
					sr += np.sum(w_c * r_c, axis=0)
					sbr += np.sum(wb * r_c, axis=0)

			ok_p = (s0 > 1e-8) & valid_2d_flat
			sb_bar = np.where(ok_p, sb / np.maximum(s0, 1e-12), 0.0)
			sr_bar = np.where(ok_p, sr / np.maximum(s0, 1e-12), 0.0)
			S_eff = np.maximum(sbb - sb * sb_bar, 0.0)
			num_e = sbr - sb * sr_bar
			e_cur = np.where(ok_p, np.clip(num_e / np.maximum(S_eff + prec_pi, 1e-12), -0.02, 0.02), 0.0)
			c_cur = np.where(ok_p, sr_bar - sb_bar * e_cur, 0.0)
			S_eff_fin = np.where(ok_p, S_eff, 0.0)
			num_fin = np.where(ok_p, num_e, 0.0)

		med_S = float(np.median(S_eff_fin[valid_2d_flat])) if np.any(valid_2d_flat) else 0.0
		shrink_b = float(med_S / max(med_S + prec_pi, 1e-12))
		flat_diag['block_shrink'][str(b)] = dict(med_S=med_S, prec_pi=prec_pi, shrink=shrink_b, n_frames=int(len(b_idx)))
		if med_S >= prec_pi:
			S_blocks[b] = S_eff_fin
			num_blocks[b] = num_fin

	inf_keys = sorted(S_blocks.keys())
	flat_diag['n_informative_blocks'] = int(len(inf_keys))
	if len(inf_keys) < int(min_t1_blocks):
		return None, block_id, 'T2', flat_diag

	e_per_block = {}
	for b in uniq_blocks:
		others = [j for j in inf_keys if j != b]
		if not others:
			e_per_block[b] = np.zeros((ny, nx), dtype=np.float64)
			continue
		if len(others) == 1:
			j0 = others[0]
			e_comb = np.clip(num_blocks[j0] / np.maximum(S_blocks[j0] + prec_pi, 1e-12), -0.02, 0.02)
		else:
			e_others = [
				np.where(valid_2d_flat, np.clip(num_blocks[j] / np.maximum(S_blocks[j] + prec_pi, 1e-12), -0.02, 0.02), 0.0)
				for j in others
			]
			if len(e_others) == 2:
				e1, e2 = e_others[0], e_others[1]
				e_comb = np.where(e1 * e2 > 0.0, np.sign(e1) * np.minimum(np.abs(e1), np.abs(e2)), 0.0)
			else:
				e_comb = np.median(np.stack(e_others, axis=0), axis=0)
		e_map = np.where(valid_2d_flat, e_comb, 0.0).reshape(ny, nx)
		if include_straps and strap_demean_col and len(strap_cols) > 0:
			ok_2d = valid_2d_flat.reshape(ny, nx)
			for c in strap_cols:
				cm = ok_2d[:, c]
				if cm.any():
					e_map[cm, c] -= float(np.median(e_map[cm, c]))
		e_per_block[b] = e_map
	return e_per_block, block_id, 'T1', flat_diag


def _keep_runs_ge(mask_1d, min_len=4):
	"""Return a copy of 1D boolean `mask_1d` keeping only contiguous True runs of length >= `min_len`."""
	m = np.asarray(mask_1d, dtype=bool)
	out = np.zeros_like(m)
	n = len(m)
	i = 0
	while i < n:
		if not m[i]:
			i += 1
			continue
		j = i
		while j < n and m[j]:
			j += 1
		if (j - i) >= min_len:
			out[i:j] = True
		i = j
	return out


def _classify_imaging_components(flux_raw, valid_f, always_zero_2d, min_dim=15, min_area=400, beta_thresh=0.3):
	"""Classify columns/rows as imaging vs non-imaging (virtual or collateral strips) via column
	and row median temporal covariance slope `beta(p) = Cov_t(raw_p, sky_t) / Var_t(sky_t)`.
	Failing runs narrower than 4 columns/rows are ignored so bleed columns cannot split the CCD.
	Uses <=64 `float32` frames to cap transient RAM. Returns `(imaging_mask, comps)` sorted by area."""
	_, ny, nx = flux_raw.shape
	base_on = ~always_zero_2d
	if (not np.any(valid_f)) or (not np.any(base_on)):
		return base_on, [(base_on, 0, ny, 0, nx)]

	v_idx = np.flatnonzero(valid_f)
	if len(v_idx) > 64:
		sub_idx = v_idx[np.linspace(0, len(v_idx) - 1, 64, dtype=int)]
	else:
		sub_idx = v_idx

	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		sub = np.asarray(flux_raw[sub_idx], dtype=np.float32)
		sky_t = np.nanmedian(sub[:, base_on], axis=1).astype(np.float32)
	ok_t = np.isfinite(sky_t)
	if int(np.sum(ok_t)) < 8:
		return base_on, [(base_on, 0, ny, 0, nx)]
	sky_ok = sky_t[ok_t]
	var_sky = float(np.var(sky_ok))
	q_mad = max(float(1.4826 * np.median(np.abs(sky_ok - np.median(sky_ok)))), 1.0)
	if var_sky < (3.0 * q_mad) ** 2 and (float(np.max(sky_ok) - np.min(sky_ok)) < 50.0):
		imaging_raw = base_on.copy()
	else:
		sub_ok = sub[ok_t]
		fin = np.isfinite(sub_ok) & base_on[None, :, :]
		n_fin = np.sum(fin, axis=0, dtype=np.float32)
		n_safe = np.maximum(n_fin, np.float32(1.0))
		sub_z = np.where(fin, np.nan_to_num(sub_ok, nan=0.0), np.float32(0.0))
		sky_3d = sky_ok[:, None, None]
		s_mean = np.sum(np.where(fin, sky_3d, np.float32(0.0)), axis=0) / n_safe
		y_mean = np.sum(sub_z, axis=0) / n_safe
		ds = np.where(fin, sky_3d - s_mean[None, :, :], np.float32(0.0))
		dy = np.where(fin, sub_z - y_mean[None, :, :], np.float32(0.0))
		den = np.sum(ds * ds, axis=0)
		num = np.sum(ds * dy, axis=0)
		beta = np.where((n_fin >= 6) & (den > np.float32(1e-6)), num / np.maximum(den, np.float32(1e-6)), np.float32(1.0))
		b_nan = np.where(base_on, beta, np.nan)
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			col_med = np.nanmedian(b_nan, axis=0)
			row_med = np.nanmedian(b_nan, axis=1)
		col_bad = _keep_runs_ge(np.any(base_on, axis=0) & (~(col_med > float(beta_thresh))), min_len=4)
		row_bad = _keep_runs_ge(np.any(base_on, axis=1) & (~(row_med > float(beta_thresh))), min_len=4)
		imaging_raw = base_on & (~col_bad)[None, :] & (~row_bad)[:, None]

	lbl_map, n_cc = cc_label(imaging_raw, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int))
	comps = []
	keep_all = np.zeros((ny, nx), dtype=bool)
	for cid in range(1, n_cc + 1):
		cm = lbl_map == cid
		area = int(np.sum(cm))
		ys, xs = np.where(cm)
		h = int(ys.max() - ys.min() + 1)
		w = int(xs.max() - xs.min() + 1)
		if area >= min_area and h >= min_dim and w >= min_dim:
			comps.append((area, cm, int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1))
			keep_all |= cm
	if not comps:
		return base_on, [(base_on, 0, ny, 0, nx)]
	comps.sort(key=lambda item: item[0], reverse=True)
	return keep_all, [c[1:] for c in comps]


def _apply_strap_column_shrinkage(
	eps_conv, D_work, A_cur, By, Bx, sky_med, valid_f, strap_0, w_static, sat_mask,
	on_ccd_ref, dyn_bad_3d, hunted_3d, sigma_q, t_exp_eff, tau=0.0, half_w=5, use_gpu=False,
):
	"""Opt-in empirical per-frame, per-column Huber shrinkage of `eps_conv(t, c)` toward
	measured row-mean fractional excess `Y(t, c)` with `omega = S / (S + tau^-2)`,
	`S = w_sum * B_col * t_exp`. Disabled when `tau <= 0`.

	Note: `tau ~ 1.5e-4` substantially reduces bright-strap residuals on large cutouts,
	but absorbs `~1 / N_sky_rows` of flux from un-hunted faint sources on narrow cutouts."""
	if tau is None or float(tau) <= 0.0 or len(strap_0) == 0:
		return eps_conv
	_, ny, nx = D_work.shape
	aff_cols = np.array(
		sorted({int(c0 + d) for c0 in strap_0 for d in range(-half_w, half_w + 1) if 0 <= c0 + d < nx}),
		dtype=int,
	)
	if len(aff_cols) == 0:
		return eps_conv
	Bx_aff = Bx[aff_cols, :]
	ok_row_2d = on_ccd_ref[:, aff_cols] & (~sat_mask[:, aff_cols]) & (w_static[:, aff_cols] > 0.25)

	sky_arr = np.asarray(sky_med, dtype=np.float64)
	v_idx = np.flatnonzero(valid_f & np.isfinite(sky_arr))
	if len(v_idx) < 4:
		return eps_conv
	v_sky = sky_arr[v_idx]
	q20 = float(np.percentile(v_sky, 20))
	hi_cut = max(3.0 * q20, 0.15 * float(np.max(v_sky)), 250.0)
	hi_idx = np.flatnonzero(valid_f & np.isfinite(sky_arr) & (sky_arr >= hi_cut))
	if len(hi_idx) == 0:
		return eps_conv

	eps_out = eps_conv.copy()
	inv_tau2 = 1.0 / (float(tau) ** 2)
	c_hi = 128
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		for s0 in range(0, len(hi_idx), c_hi):
			sub = hi_idx[s0:s0 + c_hi]
			d_sub = np.asarray(D_work[sub][:, :, aff_cols], dtype=np.float64)
			b_sub = _eval_strap_cols_batch(By, Bx_aff, A_cur[sub], use_gpu=use_gpu)
			bad_sub = (~ok_row_2d[None, :, :]) | (~np.isfinite(d_sub)) | (~np.isfinite(b_sub)) | (b_sub <= 3.0 * sigma_q)
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[sub][:, :, aff_cols]):
				bad_sub = bad_sub | dyn_bad_3d[sub][:, :, aff_cols]
			if hunted_3d is not None and np.any(hunted_3d[sub][:, :, aff_cols]):
				bad_sub = bad_sub | hunted_3d[sub][:, :, aff_cols]
			frac_sub = np.where(bad_sub, np.nan, (d_sub - b_sub) / np.maximum(b_sub, 1.0))
			y_med = np.nanmedian(frac_sub, axis=1)
			mad_sub = 1.4826 * np.nanmedian(np.abs(frac_sub - y_med[:, None, :]), axis=1)
			mad_sub = np.where(np.isfinite(mad_sub) & (mad_sub > 1e-5), mad_sub, 5e-4)
			res_s = np.nan_to_num(frac_sub - y_med[:, None, :], nan=0.0)
			hw_s = np.where(
				np.isfinite(frac_sub),
				np.minimum(1.0, (2.2 * mad_sub[:, None, :]) / np.maximum(np.abs(res_s), 1e-6)),
				0.0,
			)
			w_sum = np.sum(hw_s, axis=1)
			y_col = np.where(
				w_sum > 2.0,
				np.sum(hw_s * np.nan_to_num(frac_sub, nan=0.0), axis=1) / np.maximum(w_sum, 1e-12),
				np.nan,
			)
			b_col = np.nan_to_num(np.nanmedian(np.where(bad_sub, np.nan, b_sub), axis=1), nan=0.0)
			S_tc = np.maximum(w_sum * b_col * float(t_exp_eff), 0.0)
			omega = np.where((w_sum >= 4.0) & np.isfinite(y_col), S_tc / (S_tc + inv_tau2), 0.0)
			ec = eps_conv[sub][:, aff_cols]
			upd = ec + omega * (np.nan_to_num(y_col, nan=0.0) - ec)
			eps_out[np.ix_(sub, aff_cols)] = np.clip(upd, -0.02, 0.25)
	return eps_out


def _solve_component_splines_batch(
	d_c, zero_c, w_use_2d, comps, comp_objs, n_cg=4, irls_k=None,
	inv_texp=0.0, sig_q2=0.0, prnu2=0.0, star_var_2d=None, strap_var_2d=None,
	sfac_c=None, A_inits=None, max_irls=1, irls_tol=0.0, valid_mask=None,
	use_gpu=False, cp=None,
):
	"""Fit separable 2D B-spline independently on each connected CCD component's bounding box."""
	C = d_c.shape[0]
	B_out = np.zeros_like(d_c, dtype=np.float64)
	A_news = []
	act_base = np.arange(C, dtype=int) if valid_mask is None else np.flatnonzero(valid_mask)
	for ci, (cm, y0, y1, x0, x1) in enumerate(comps):
		By_i, Bx_i, P_i, cf_i, gpu_obj = comp_objs[ci]
		ky_i, kx_i = By_i.shape[1], Bx_i.shape[1]
		K_i = ky_i * kx_i
		cm_sub = cm[y0:y1, x0:x1]
		d_sub = d_c[:, y0:y1, x0:x1]
		z_sub = zero_c[:, y0:y1, x0:x1] | (~cm_sub[None, :, :])
		sf_sub = sfac_c[:, :, x0:x1] if sfac_c is not None else None
		d_clean = np.where(z_sub, 0.0, np.nan_to_num(d_sub, nan=0.0))
		y_clean = np.where(z_sub, 0.0, np.nan_to_num(d_sub / sf_sub, nan=0.0)) if sf_sub is not None else d_clean
		w_base = w_use_2d[y0:y1, x0:x1] * cm_sub
		sv_sub = star_var_2d[y0:y1, x0:x1] if star_var_2d is not None else None
		stv_sub = strap_var_2d[y0:y1, x0:x1] if strap_var_2d is not None else None
		pos_sub = np.flatnonzero((w_base > 0.25).ravel())
		if len(pos_sub) == 0:
			pos_sub = np.flatnonzero(cm_sub.ravel())

		if use_gpu:
			By_g, Bx_g, P_g, L_g = gpu_obj
			w_base_g = cp.asarray(w_base, dtype=cp.float64)
			d_clean_g = cp.asarray(d_clean, dtype=cp.float64)
			y_clean_g = cp.asarray(y_clean, dtype=cp.float64)
			z_sub_g = cp.asarray(z_sub, dtype=cp.bool_)
			sf_g = cp.asarray(sf_sub, dtype=cp.float64) if sf_sub is not None else None
			if A_inits is not None and A_inits[ci] is not None:
				a_g = cp.asarray(A_inits[ci], dtype=cp.float64)
			else:
				rhs_g = cp.matmul(cp.matmul(By_g.T[None, :, :], y_clean_g * w_base_g[None, :, :]), Bx_g[None, :, :]).reshape(C, K_i)
				a_g = _gpu_cho_solve(L_g, rhs_g)
				if bool(cp.any(z_sub_g)):
					w_sub_g = cp.where(z_sub_g, 0.0, w_base_g[None, :, :])
					a_g = batched_separable_pcg_gpu(By_g, Bx_g, P_g, L_g, w_sub_g, y_clean_g, a_g, n_cg=4)
			bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g.reshape(C, ky_i, kx_i)), Bx_g.T[None, :, :])
			if irls_k is not None and max_irls > 0:
				sv_g = cp.asarray(sv_sub, dtype=cp.float64)[None, :, :] if sv_sub is not None else 0.0
				stv_g = cp.asarray(stv_sub, dtype=cp.float64)[None, :, :] if stv_sub is not None else None
				pos_g = cp.asarray(pos_sub, dtype=cp.int64)
				act = act_base.copy()
				for it_h in range(max_irls):
					if len(act) == 0:
						break
					k_eff = irls_k[0] if (isinstance(irls_k, (list, tuple)) and it_h == 0) else (irls_k[-1] if isinstance(irls_k, (list, tuple)) else irls_k)
					idx_g = cp.asarray(act, dtype=cp.int64)
					ba_g = bsp_g[idx_g]
					da_g = d_clean_g[idx_g]
					ya_g = y_clean_g[idx_g]
					za_g = z_sub_g[idx_g]
					btot_g = cp.maximum(ba_g * sf_g[idx_g], 0.0) if sf_g is not None else cp.maximum(ba_g, 0.0)
					res_g = cp.where(za_g, 0.0, da_g - (ba_g * sf_g[idx_g] if sf_g is not None else ba_g))
					rpos_g = cp.where(za_g, cp.nan, res_g).reshape(len(act), -1)[:, pos_g]
					med_r = cp.nan_to_num(cp.nanmedian(rpos_g, axis=1), nan=0.0)[:, None, None]
					base_v = btot_g * inv_texp + sig_q2 + prnu2 * (btot_g ** 2) + sv_g
					if stv_g is not None:
						extra_v = stv_g * (btot_g ** 2)
						sig_p = cp.sqrt(base_v + extra_v)
						hw = cp.minimum(1.0, (k_eff * sig_p) / cp.maximum(cp.abs(res_g - med_r), 1e-6))
						wa_g = cp.where(za_g, 0.0, w_base_g[None, :, :] * hw * (base_v / cp.maximum(base_v + extra_v, 1e-6)))
					else:
						sig_p = cp.sqrt(base_v)
						hw = cp.minimum(1.0, (k_eff * sig_p) / cp.maximum(cp.abs(res_g - med_r), 1e-6))
						wa_g = cp.where(za_g, 0.0, w_base_g[None, :, :] * hw)
					aa_new = batched_separable_pcg_gpu(By_g, Bx_g, P_g, L_g, wa_g, ya_g, a_g[idx_g], n_cg=n_cg)
					ba_new = cp.matmul(cp.matmul(By_g[None, :, :], aa_new.reshape(len(act), ky_i, kx_i)), Bx_g.T[None, :, :])
					a_g[idx_g] = aa_new
					bsp_g[idx_g] = ba_new
					if it_h >= 1 and irls_tol > 0:
						act = act[cp.asnumpy(cp.max(cp.abs(ba_new - ba_g), axis=(1, 2))) > irls_tol]
			a_c = cp.asnumpy(a_g)
			bsp = cp.asnumpy(bsp_g)
		else:
			if A_inits is not None and A_inits[ci] is not None:
				a_c = A_inits[ci].copy()
			else:
				rhs = _proj_spline_batch_cpu(By_i, Bx_i, y_clean * w_base[None, :, :])
				a_c = cho_solve(cf_i, rhs.T).T
				if np.any(z_sub):
					w_sub = np.where(z_sub, 0.0, w_base[None, :, :])
					a_c = batched_separable_pcg_cpu(By_i, Bx_i, P_i, cf_i, w_sub, y_clean, a_c, n_cg=4)
			bsp = _eval_spline_batch_cpu(By_i, Bx_i, a_c)
			if irls_k is not None and max_irls > 0:
				act = act_base.copy()
				for it_h in range(max_irls):
					if len(act) == 0:
						break
					k_eff = irls_k[0] if (isinstance(irls_k, (list, tuple)) and it_h == 0) else (irls_k[-1] if isinstance(irls_k, (list, tuple)) else irls_k)
					ba = bsp[act]
					da = d_clean[act]
					ya = y_clean[act]
					za = z_sub[act]
					sfa = sf_sub[act] if sf_sub is not None else None
					btot = np.maximum(ba * sfa, 0.0) if sfa is not None else np.maximum(ba, 0.0)
					res = np.where(za, 0.0, da - (ba * sfa if sfa is not None else ba))
					rpos = np.where(za, np.nan, res).reshape(len(act), -1)[:, pos_sub]
					with warnings.catch_warnings():
						warnings.simplefilter('ignore', RuntimeWarning)
						med_r = np.nan_to_num(np.nanmedian(rpos, axis=1), nan=0.0)[:, None, None]
					base_v = btot * inv_texp + sig_q2 + prnu2 * (btot ** 2) + (sv_sub[None, :, :] if sv_sub is not None else 0.0)
					if stv_sub is not None:
						extra_v = stv_sub[None, :, :] * (btot ** 2)
						sig_p = np.sqrt(base_v + extra_v)
						hw = np.minimum(1.0, (k_eff * sig_p) / np.maximum(np.abs(res - med_r), 1e-6))
						wa = np.where(za, 0.0, w_base[None, :, :] * hw * (base_v / np.maximum(base_v + extra_v, 1e-6)))
					else:
						sig_p = np.sqrt(base_v)
						hw = np.minimum(1.0, (k_eff * sig_p) / np.maximum(np.abs(res - med_r), 1e-6))
						wa = np.where(za, 0.0, w_base[None, :, :] * hw)
					aa_new = batched_separable_pcg_cpu(By_i, Bx_i, P_i, cf_i, wa, ya, a_c[act], n_cg=n_cg)
					ba_new = _eval_spline_batch_cpu(By_i, Bx_i, aa_new)
					a_c[act] = aa_new
					bsp[act] = ba_new
					if it_h >= 1 and irls_tol > 0:
						act = act[np.max(np.abs(ba_new - ba), axis=(1, 2)) > irls_tol]

		B_out[:, y0:y1, x0:x1] = np.where(cm_sub[None, :, :], bsp, B_out[:, y0:y1, x0:x1])
		A_news.append(a_c)
	return B_out, A_news


def _huber_loss(r, c=2.5):
	"""Elementwise Huber loss."""
	a = np.abs(r)
	return np.where(a <= c, 0.5 * a * a, c * (a - 0.5 * c))


def _tukey_weights(r_norm, c=4.685):
	"""Redescending Tukey biweight (exact zero for |r_norm| >= c)."""
	u = r_norm / c
	return np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)


def _tukey_loss(r_norm, c=4.685):
	"""Bounded Tukey biweight loss (saturated at 1.0 for |r_norm| >= c)."""
	u = np.abs(r_norm) / float(c)
	return np.where(u < 1.0, 1.0 - (1.0 - u * u) ** 3, 1.0)


def _weighted_median_rows(vals, weights):
	"""Row-wise weighted median along axis=1."""
	order = np.argsort(vals, axis=1)
	vs = np.take_along_axis(vals, order, axis=1)
	ws = np.take_along_axis(weights, order, axis=1)
	cs = np.cumsum(ws, axis=1)
	half = 0.5 * cs[:, -1:]
	idx = np.argmax(cs >= half, axis=1)
	return vs[np.arange(vals.shape[0]), idx]


def _solve_scalar_rts_1d(obs, prec, dt_seg, q_vec):
	"""Exact vectorized 1D Rauch-Tung-Striebel state-space smoother over `(M, P)` trajectories
	with observation `obs`, observation precision `prec`, step durations `dt_seg` (`(M-1,)`),
	and per-trajectory diffusion variance rate `q_vec` (`(P,)`). Returns `(mu_s, prec_s)`."""
	M, P = obs.shape
	if M <= 1:
		return obs.copy(), prec.copy()

	lam_f = np.empty((M, P), dtype=np.float64)
	lam_pred = np.empty((M, P), dtype=np.float64)
	mu_f = np.empty((M, P), dtype=np.float64)

	p0 = np.maximum(prec[0], 0.0)
	lam_f[0] = p0
	lam_pred[0] = p0
	mu_f[0] = np.where(p0 > 1e-18, obs[0], 0.0)

	q_pos = np.maximum(q_vec, 1e-14)
	for m in range(1, M):
		p_step = 1.0 / np.maximum(q_pos * float(dt_seg[m - 1]), 1e-14)
		lp = (lam_f[m - 1] * p_step) / np.maximum(lam_f[m - 1] + p_step, 1e-18)
		pm = np.maximum(prec[m], 0.0)
		lf = lp + pm
		lam_pred[m] = lp
		lam_f[m] = lf
		mu_f[m] = np.where(lf > 1e-18, (lp * mu_f[m - 1] + pm * obs[m]) / np.maximum(lf, 1e-18), 0.0)

	mu_s = np.empty((M, P), dtype=np.float64)
	v_s = np.empty((M, P), dtype=np.float64)
	mu_s[M - 1] = mu_f[M - 1]
	v_s[M - 1] = np.where(lam_f[M - 1] > 1e-18, 1.0 / np.maximum(lam_f[M - 1], 1e-18), 1e18)

	for m in range(M - 2, -1, -1):
		p_step = 1.0 / np.maximum(q_pos * float(dt_seg[m]), 1e-14)
		lf = lam_f[m]
		has_info = lf > 1e-18
		gain_j = np.where(has_info, p_step / np.maximum(lf + p_step, 1e-18), 1.0)
		mu_s[m] = np.where(has_info, mu_f[m] + gain_j * (mu_s[m + 1] - mu_f[m]), mu_s[m + 1])
		vf = np.where(has_info, 1.0 / np.maximum(lf, 1e-18), 1e18)
		vp_next = np.where(lam_pred[m + 1] > 1e-18, 1.0 / np.maximum(lam_pred[m + 1], 1e-18), 1e18)
		vs_m = np.where(
			has_info & (v_s[m + 1] < 1e17) & (vp_next < 1e17),
			np.maximum(vf + (gain_j * gain_j) * (v_s[m + 1] - vp_next), 1e-18),
			np.minimum(vf, v_s[m + 1] + 1.0 / p_step),
		)
		v_s[m] = vs_m

	prec_s = np.where(v_s < 1e17, 1.0 / np.maximum(v_s, 1e-18), 0.0)
	return mu_s, prec_s


def _fit_strap_row_jackknife_huber(
	D_work,
	B_base,
	sky_med,
	q_idx,
	valid_f,
	strap_3,
	w_static,
	on_ccd_ref,
	sat_mask,
	dyn_bad_3d,
	t_exp_eff,
	sigma_q,
	r_h=5,
	huber_c=2.5,
	min_donors=8,
	mjd=None,
	hunted_3d=None,
):
	"""Quiet-baseline-aligned (`delta_q_col`), Empirical-Bayes shrunk (`omega_eb`), full-column
	leave-|y'-y|<r_h-out Huber slope refinement on detector strap columns."""
	T, ny, nx = B_base.shape
	B_out = np.zeros((T, ny, nx), dtype=np.float64)
	if len(strap_3) == 0 or not np.any(valid_f):
		return B_out, dict(n_strap_cols=int(len(strap_3)), n_active_frames=0, K_s=0)

	sky_arr = np.asarray(sky_med, dtype=np.float64)
	v_sky = sky_arr[valid_f & np.isfinite(sky_arr)]
	q25 = float(np.percentile(v_sky, 25.0)) if len(v_sky) > 4 else 0.0
	sky_q = float(np.nanmedian(sky_arr[q_idx])) if (q_idx is not None and len(q_idx) > 0) else q25
	if not np.isfinite(sky_q):
		sky_q = q25
	hi_thresh = max(35.0, 1.20 * max(sky_q, 0.0))
	frames = np.flatnonzero(valid_f & np.isfinite(sky_arr) & (sky_arr > hi_thresh))
	if len(frames) < 3:
		return B_out, dict(n_strap_cols=int(len(strap_3)), n_active_frames=int(len(frames)), K_s=0)

	sc = np.asarray(strap_3, dtype=np.int64)
	nt = len(frames)
	nc = len(sc)
	inv_texp = 1.0 / max(float(t_exp_eff), 1.0)
	sig_q2 = float(sigma_q) ** 2
	base_ok = on_ccd_ref[:, sc] & (~sat_mask[:, sc])
	ws_c = w_static[:, sc]

	# Per-column quiet pedestal scalar delta_q_col(c) on q_idx (ws_c > 0.35):
	# aligns elevated strap residuals with ref_clean's quiet strap baseline so there is zero
	# DC step across hi_thresh between quiet and elevated glare regimes.
	dq_cap = max(15.0 * float(sigma_q), 0.05 * max(float(sky_q), 25.0))
	delta_q_col = np.zeros(nc, dtype=np.float64)
	if q_idx is not None and len(q_idx) >= 3:
		q_sub = np.asarray(q_idx, dtype=np.int64)
		q_sub = q_sub[(q_sub >= 0) & (q_sub < T) & valid_f[q_sub]]
		if len(q_sub) >= 3:
			Bq_c = np.maximum(np.nan_to_num(np.asarray(B_base[q_sub][:, :, sc], dtype=np.float64), nan=0.0), 0.0)
			Rq_c = np.asarray(D_work[q_sub][:, :, sc], dtype=np.float64) - Bq_c
			ok_q = base_ok[None, :, :] & (ws_c[None, :, :] > 0.35) & np.isfinite(Rq_c) & (Bq_c > 3.0 * float(sigma_q))
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[q_sub][:, :, sc]):
				ok_q &= (~dyn_bad_3d[q_sub][:, :, sc])
			for ci in range(nc):
				vq = Rq_c[:, :, ci][ok_q[:, :, ci]]
				if len(vq) >= 24:
					delta_q_col[ci] = float(np.clip(np.median(vq), -dq_cap, dq_cap))

	B_sc = np.maximum(np.nan_to_num(np.asarray(B_base[frames][:, :, sc], dtype=np.float64), nan=0.0), 0.0)
	D_sc = np.asarray(D_work[frames][:, :, sc], dtype=np.float64)
	R_sc_raw = (D_sc - B_sc) - delta_q_col[None, None, :]
	bad_dyn = dyn_bad_3d[frames][:, :, sc] if dyn_bad_3d is not None else None
	ok_sc = base_ok[None, :, :] & np.isfinite(R_sc_raw) & (B_sc > 50.0)
	if bad_dyn is not None:
		ok_sc &= (~bad_dyn)
	# Exclude compact hunted transients (<=25% of valid column rows) without vetoing diagonal caustics
	if hunted_3d is not None and np.any(hunted_3d[frames][:, :, sc]):
		h_sc = np.asarray(hunted_3d[frames][:, :, sc], dtype=bool)
		n_ok_tc = np.sum(ok_sc, axis=1, keepdims=True)
		n_h_tc = np.sum(h_sc & ok_sc, axis=1, keepdims=True)
		sparse_h = (n_h_tc > 0) & (n_h_tc <= np.maximum(1, (0.25 * n_ok_tc).astype(np.int64)))
		ok_sc = np.where(sparse_h, ok_sc & (~h_sc), ok_sc)
	R_sc = np.where(ok_sc, R_sc_raw, 0.0)
	s2_sc = np.maximum(B_sc * inv_texp + sig_q2, 0.25)
	sig_sc = np.sqrt(s2_sc)
	w_sc = np.where(ok_sc & (ws_c[None, :, :] > 0.25), ws_c[None, :, :] / s2_sc, 0.0)

	good_tc = np.sum(w_sc > 0.0, axis=1, keepdims=True) >= int(min_donors)
	w_sc = np.where(good_tc, w_sc, 0.0)
	if not np.any(w_sc > 0.0):
		return B_out, dict(n_strap_cols=int(nc), n_active_frames=int(nt), K_s=0)

	yy = np.arange(ny, dtype=np.int64)
	y_lo = np.maximum(0, yy - int(r_h) + 1)
	y_hi = np.minimum(ny, yy + int(r_h))

	def _jackknife_slope(wt_arr):
		num_i = wt_arr * B_sc * R_sc
		den_i = wt_arr * B_sc * B_sc
		cnt_i = (wt_arr > 0.0).astype(np.int64)
		cs_n = np.concatenate([np.zeros((nt, 1, nc), dtype=np.float64), np.cumsum(num_i, axis=1)], axis=1)
		cs_d = np.concatenate([np.zeros((nt, 1, nc), dtype=np.float64), np.cumsum(den_i, axis=1)], axis=1)
		cs_c = np.concatenate([np.zeros((nt, 1, nc), dtype=np.int64), np.cumsum(cnt_i, axis=1)], axis=1)
		num_ex = cs_n[:, -1:, :] - (cs_n[:, y_hi, :] - cs_n[:, y_lo, :])
		den_ex = cs_d[:, -1:, :] - (cs_d[:, y_hi, :] - cs_d[:, y_lo, :])
		cnt_ex = cs_c[:, -1:, :] - (cs_c[:, y_hi, :] - cs_c[:, y_lo, :])
		val = (cnt_ex >= int(min_donors)) & (den_ex > 1e-12)
		return np.where(val, num_ex / np.maximum(den_ex, 1e-12), 0.0), np.where(val, den_ex, 0.0)

	rb = np.where(ok_sc & (ws_c[None, :, :] > 0.25), R_sc / np.maximum(B_sc, 1.0), np.nan)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		col_med = np.nanmedian(rb, axis=1, keepdims=True)
	col_med = np.where(np.isfinite(col_med), col_med, 0.0)

	eps_cur = np.broadcast_to(col_med, (nt, ny, nc)).copy()
	den_last = np.zeros_like(eps_cur)
	for _ in range(2):
		hw = np.minimum(1.0, (huber_c * sig_sc) / np.maximum(np.abs(R_sc - eps_cur * B_sc), 1e-6))
		ep_step, den_last = _jackknife_slope(w_sc * hw)
		eps_cur = np.clip(ep_step, -0.25, 0.25)

	# Smooth per-(frame, column) Empirical-Bayes James-Stein shrinkage + continuous sky ramp
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		e_tc = np.nanmedian(np.where(den_last > 1e-12, eps_cur, np.nan), axis=1)
		d_tc = np.nanmedian(np.where(den_last > 1e-12, den_last, np.nan), axis=1)
	z2_tc = np.where(np.isfinite(e_tc) & np.isfinite(d_tc) & (d_tc > 0.0), (e_tc * e_tc) * d_tc, 0.0)
	if mjd is not None and len(mjd) == T and nt >= 3:
		t_f = np.asarray(mjd, dtype=np.float64)[frames]
		br = np.where((~np.isfinite(np.diff(t_f))) | (np.diff(t_f) > 0.15))[0] + 1
		for a_s, b_s in zip(np.r_[0, br], np.r_[br, nt]):
			if (b_s - a_s) >= 3:
				z2_tc[a_s:b_s] = gaussian_filter1d(z2_tc[a_s:b_s], sigma=1.0, axis=0, mode='nearest')
	omega_eb = np.clip((z2_tc - 1.5) / np.maximum(z2_tc, 1.5), 0.0, 1.0)
	w_sky = _smooth_step_ramp(sky_arr[frames], hi_thresh, 1.35 * hi_thresh)
	eps_eb = eps_cur * (omega_eb * w_sky[:, None])[:, None, :]

	eval_m = ok_sc & (ws_c[None, :, :] > 0.35) & good_tc
	if not np.any(eval_m):
		return B_out, dict(n_strap_cols=int(nc), n_active_frames=int(nt), K_s=0)

	def _hl(e_arr):
		return float(np.mean(_huber_loss(((R_sc - B_sc * e_arr) / sig_sc)[eval_m], huber_c)))

	l0 = _hl(np.zeros_like(eps_eb))
	lf = _hl(eps_eb)
	best_ks, best_loss, best_eps = 0, l0, np.zeros_like(eps_eb)
	ks_losses = {'0': round(l0, 4), 'full': round(lf, 4)}
	if lf < best_loss:
		best_ks, best_loss, best_eps = -1, lf, eps_eb

	col_med_2d = col_med[:, 0, :]
	col_med_ok = np.sum(ok_sc & (ws_c[None, :, :] > 0.25), axis=1) >= int(min_donors)
	good_cols = np.sum(col_med_ok, axis=0) >= max(5, nt // 2)
	if int(np.sum(good_cols)) >= 1 and nt >= 3:
		M_cm = np.where(col_med_ok[:, good_cols], col_med_2d[:, good_cols], 0.0)
		U_s, _, _ = np.linalg.svd(M_cm, full_matrices=False)
		for ks in (1, 2):
			if ks > U_s.shape[1]:
				continue
			Uk = U_s[:, :ks]
			ep = np.einsum('tk,sk,syc->tyc', Uk, Uk, eps_eb)
			lk = _hl(ep)
			ks_losses[str(ks)] = round(lk, 4)
			if lk < best_loss:
				best_loss, best_ks, best_eps = lk, ks, ep

	if best_ks != 0 and (l0 - best_loss) / max(l0, 1e-12) < 0.020:
		best_ks = 0
		best_eps = np.zeros_like(eps_eb)
	if best_ks != 0:
		B_add = np.where(base_ok[None, :, :], B_sc * best_eps, 0.0)
		B_out[frames[:, None, None], yy[None, :, None], sc[None, None, :]] = B_add
	return B_out, dict(
		n_strap_cols=int(nc),
		n_active_frames=int(nt),
		K_s=int(best_ks),
		delta_q_max=round(float(np.max(np.abs(delta_q_col))), 4),
		delta_q_col=[round(float(v), 4) for v in delta_q_col],
		ks_losses=ks_losses,
	)


def _reconcile_post_stage2_straps(
	aligned_sub,
	B_sub,
	sh_sub,
	mjd_sub,
	strap_3,
	strap_5,
	w_static,
	on_ccd_ref,
	sat_mask,
	dyn_bad_sub,
	hunted_sub,
	t_exp_eff,
	sigma_q,
	r_h=5,
	huber_c=2.5,
	min_donors=10,
):
	"""Reconcile residual detector-column strap offsets after Stage-2 2D glare removal
	via leave-|y'-y|<r_h-out (`min_d2 >= 25 px^2`) flank-referenced Huber EB shrinkage."""
	nt, ny, nx = aligned_sub.shape
	sc = np.asarray(strap_3, dtype=np.int64)
	if nt < 3 or len(sc) == 0:
		return None, None, dict(n_active_frames=0, gain_rel=0.0)

	# Back-shift post-Stage-2 aligned residuals into raw detector coordinates so strap columns align
	R_raw = np.empty((nt, ny, nx), dtype=np.float64)
	fin_raw = np.empty((nt, ny, nx), dtype=bool)
	for i in range(nt):
		im = np.asarray(aligned_sub[i], dtype=np.float64)
		fm = np.isfinite(im)
		R_raw[i] = nd_shift(np.where(fm, im, 0.0), [-float(sh_sub[i, 0]), -float(sh_sub[i, 1])], order=3, mode='nearest')
		fin_raw[i] = nd_shift(fm.astype(np.float64), [-float(sh_sub[i, 0]), -float(sh_sub[i, 1])], order=1, mode='constant', cval=0.0) > 0.75

	nc = len(sc)
	inv_texp = 1.0 / max(float(t_exp_eff), 1.0)
	sig_q2 = float(sigma_q) ** 2
	s5_set = set(int(c) for c in strap_5)
	flank_cols = [
		np.array([x for x in range(max(2, int(c) - 14), min(nx - 2, int(c) + 15)) if x not in s5_set], dtype=np.int64)
		for c in sc
	]

	# Subtract leave-|y'-y|<r_h-out local off-strap flank median so only narrow column-specific strap offsets remain
	yy = np.arange(ny, dtype=np.int64)
	y_lo = np.maximum(0, yy - int(r_h) + 1)
	y_hi = np.minimum(ny, yy + int(r_h))
	flank_ref = np.zeros((nt, ny, nc), dtype=np.float64)
	base_all_ok = on_ccd_ref & (~sat_mask) & (w_static > 0.35)
	for ci, fc in enumerate(flank_cols):
		if len(fc) < 3:
			continue
		ok_f = fin_raw[:, :, fc] & base_all_ok[None, :, fc]
		if dyn_bad_sub is not None:
			ok_f &= (~dyn_bad_sub[:, :, fc])
		rf = np.where(ok_f, R_raw[:, :, fc], np.nan)
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			row_m = np.nanmedian(rf, axis=2)
		ok_rm = np.isfinite(row_m)
		vals_rm = np.where(ok_rm, row_m, 0.0)
		cs_v = np.concatenate([np.zeros((nt, 1), dtype=np.float64), np.cumsum(vals_rm, axis=1)], axis=1)
		cs_c = np.concatenate([np.zeros((nt, 1), dtype=np.int64), np.cumsum(ok_rm.astype(np.int64), axis=1)], axis=1)
		v_ex = cs_v[:, -1:] - (cs_v[:, y_hi] - cs_v[:, y_lo])
		c_ex = cs_c[:, -1:] - (cs_c[:, y_hi] - cs_c[:, y_lo])
		flank_ref[:, :, ci] = np.where(c_ex >= 6, v_ex / np.maximum(c_ex, 1), 0.0)

	B_sc = np.maximum(np.nan_to_num(np.asarray(B_sub[:, :, sc], dtype=np.float64), nan=0.0), 0.0)
	R_sc_raw = R_raw[:, :, sc] - flank_ref
	ws_c = w_static[:, sc]
	ok_sc = fin_raw[:, :, sc] & on_ccd_ref[None, :, sc] & (~sat_mask[None, :, sc]) & (ws_c[None, :, :] > 0.25)
	if dyn_bad_sub is not None:
		ok_sc &= (~dyn_bad_sub[:, :, sc])
	if hunted_sub is not None and np.any(hunted_sub[:, :, sc]):
		h_sc = np.asarray(hunted_sub[:, :, sc], dtype=bool)
		n_ok_tc = np.sum(ok_sc, axis=1, keepdims=True)
		n_h_tc = np.sum(h_sc & ok_sc, axis=1, keepdims=True)
		sparse_h = (n_h_tc > 0) & (n_h_tc <= np.maximum(1, (0.25 * n_ok_tc).astype(np.int64)))
		ok_sc = np.where(sparse_h, ok_sc & (~h_sc), ok_sc)

	R_sc = np.where(ok_sc, R_sc_raw, 0.0)
	s2_sc = np.maximum(B_sc * inv_texp + sig_q2, 0.25)
	sig_sc = np.sqrt(s2_sc)
	w_sc = np.where(ok_sc, ws_c[None, :, :] / s2_sc, 0.0)
	good_tc = np.sum(w_sc > 0.0, axis=1, keepdims=True) >= int(min_donors)
	w_sc = np.where(good_tc, w_sc, 0.0)
	if not np.any(w_sc > 0.0):
		return None, None, dict(n_active_frames=0, gain_rel=0.0)

	def _jk_mean(wt_arr):
		num_i = wt_arr * R_sc
		cnt_i = (wt_arr > 0.0).astype(np.int64)
		cs_n = np.concatenate([np.zeros((nt, 1, nc), dtype=np.float64), np.cumsum(num_i, axis=1)], axis=1)
		cs_d = np.concatenate([np.zeros((nt, 1, nc), dtype=np.float64), np.cumsum(wt_arr, axis=1)], axis=1)
		cs_c = np.concatenate([np.zeros((nt, 1, nc), dtype=np.int64), np.cumsum(cnt_i, axis=1)], axis=1)
		num_ex = cs_n[:, -1:, :] - (cs_n[:, y_hi, :] - cs_n[:, y_lo, :])
		den_ex = cs_d[:, -1:, :] - (cs_d[:, y_hi, :] - cs_d[:, y_lo, :])
		cnt_ex = cs_c[:, -1:, :] - (cs_c[:, y_hi, :] - cs_c[:, y_lo, :])
		val = (cnt_ex >= int(min_donors)) & (den_ex > 1e-12)
		return np.where(val, num_ex / np.maximum(den_ex, 1e-12), 0.0), np.where(val, den_ex, 0.0)

	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		d_cur = np.nan_to_num(np.nanmedian(np.where(ok_sc, R_sc, np.nan), axis=1, keepdims=True), nan=0.0)
	d_cur = np.broadcast_to(d_cur, (nt, ny, nc)).copy()
	den_last = np.zeros_like(d_cur)
	for _ in range(2):
		hw = np.minimum(1.0, (huber_c * sig_sc) / np.maximum(np.abs(R_sc - d_cur), 1e-6))
		d_cur, den_last = _jk_mean(w_sc * hw)

	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		d_tc = np.nanmedian(np.where(den_last > 1e-12, d_cur, np.nan), axis=1)
		p_tc = np.nanmedian(np.where(den_last > 1e-12, den_last, np.nan), axis=1)
	z2_tc = np.where(np.isfinite(d_tc) & np.isfinite(p_tc) & (p_tc > 0.0), (d_tc * d_tc) * p_tc, 0.0)
	if mjd_sub is not None and len(mjd_sub) == nt and nt >= 3:
		t_f = np.asarray(mjd_sub, dtype=np.float64)
		br = np.where((~np.isfinite(np.diff(t_f))) | (np.diff(t_f) > 0.15))[0] + 1
		for a_s, b_s in zip(np.r_[0, br], np.r_[br, nt]):
			if (b_s - a_s) >= 3:
				z2_tc[a_s:b_s] = gaussian_filter1d(z2_tc[a_s:b_s], sigma=1.0, axis=0, mode='nearest')
	omega_eb = np.clip((z2_tc - 1.5) / np.maximum(z2_tc, 1.5), 0.0, 1.0)
	d_eb = d_cur * omega_eb[:, None, :]

	eval_m = ok_sc & (ws_c[None, :, :] > 0.35) & good_tc
	if not np.any(eval_m):
		return None, None, dict(n_active_frames=0, gain_rel=0.0)
	l0 = float(np.mean(_huber_loss((R_sc / sig_sc)[eval_m], huber_c)))
	l1 = float(np.mean(_huber_loss(((R_sc - d_eb) / sig_sc)[eval_m], huber_c)))
	gain_rel = (l0 - l1) / max(l0, 1e-12)
	if gain_rel < 0.003:
		return None, None, dict(n_active_frames=0, gain_rel=round(gain_rel, 4))

	dB_raw = np.zeros((nt, ny, nx), dtype=np.float64)
	valid_col_2d = on_ccd_ref[:, sc] & (~sat_mask[:, sc])
	dB_raw[:, :, sc] = np.where(valid_col_2d[None, :, :], d_eb, 0.0)
	dB_al = np.empty((nt, ny, nx), dtype=np.float64)
	for i in range(nt):
		if np.any(dB_raw[i] != 0.0):
			dB_al[i] = nd_shift(dB_raw[i], [float(sh_sub[i, 0]), float(sh_sub[i, 1])], order=3, mode='nearest')
		else:
			dB_al[i] = 0.0
	n_act_p2 = int(np.sum(np.any(omega_eb > 0.0, axis=1)))
	return dB_al, dB_raw, dict(n_active_frames=n_act_p2, gain_rel=round(gain_rel, 4))


def _canon_radon_angle(deg, kap):
	"""Map (theta_deg, kappa) canonically into theta in [0, 180) preserving curve geometry."""
	d = float(deg) % 360.0
	k = float(kap)
	if d >= 180.0:
		d -= 180.0
		k = -k
	return d, k


@lru_cache(maxsize=256)
def _radon_bin_geometry(ny, nx, theta_mdeg, kappa_e6, r_h_m, r_max_m):
	"""Cached int32 bin-sort geometry for leave-|v'-v|<r_h-out windowed curved-Radon."""
	N = ny * nx
	theta_rad = float(np.radians(theta_mdeg * 1e-3))
	kappa = float(kappa_e6) * 1e-6
	r_h = float(r_h_m) * 1e-3
	r_max = np.inf if r_max_m < 0 else (float(r_max_m) * 1e-3)

	cy, cx = 0.5 * (ny - 1.0), 0.5 * (nx - 1.0)
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
	dy = yy - cy
	dx = xx - cx
	ct, st = np.cos(theta_rad), np.sin(theta_rad)
	v = -dx * st + dy * ct
	u = dx * ct + dy * st + 0.5 * kappa * (v * v)

	u_min = float(np.min(u))
	u_idx_f = u - u_min
	u_lo = np.floor(u_idx_f).astype(np.int64).ravel()
	frac = u_idx_f.ravel() - u_lo
	v_f = v.ravel()
	n_bins = int(np.max(u_lo)) + 2

	# Monotonic 1D sort key orders bins and v; lo_out/hi_out clamp strictly to [pix_bs, pix_be].
	v_min = float(np.min(v_f))
	v_max = float(np.max(v_f))
	v_span = (v_max - v_min) + 2.0 * r_h + 10.0

	p_idx = np.arange(N, dtype=np.int64)
	b_2n = np.concatenate([u_lo, u_lo + 1])
	c_2n = np.concatenate([1.0 - frac, frac])
	v_2n = np.concatenate([v_f, v_f])
	p_2n = np.concatenate([p_idx, p_idx])
	key = b_2n.astype(np.float64) * v_span + (v_2n - v_min + r_h + 1.0)

	order = np.argsort(key, kind='mergesort')
	key_s = key[order]
	b_s = b_2n[order]
	v_s = v_2n[order]
	c_s = c_2n[order]
	p_s = p_2n[order]

	bin_ids = np.arange(n_bins, dtype=np.int64)
	bs_idx = np.searchsorted(b_s, bin_ids, side='left')
	be_idx = np.searchsorted(b_s, bin_ids, side='right')
	pix_bs = bs_idx[b_s]
	pix_be = be_idx[b_s]

	lo_k = np.searchsorted(key_s, key_s - r_h, side='right')
	hi_k = np.searchsorted(key_s, key_s + r_h, side='left')
	if np.isfinite(r_max):
		lo_out = np.maximum(np.searchsorted(key_s, key_s - r_max, side='left'), pix_bs)
		hi_out = np.minimum(np.searchsorted(key_s, key_s + r_max, side='right'), pix_be)
	else:
		lo_out = pix_bs
		hi_out = pix_be

	inv = np.empty(2 * N, dtype=np.int64)
	inv[order] = np.arange(2 * N, dtype=np.int64)
	c0_pos = inv[:N]
	c1_pos = inv[N:]
	c0_w = c_s[c0_pos]
	c1_w = c_s[c1_pos]

	min_d2 = np.inf
	has_l = lo_k > lo_out
	has_r = hi_k < hi_out
	if np.any(has_l):
		dl = v_s[has_l] - v_s[lo_k[has_l] - 1]
		min_d2 = min(min_d2, float(np.min(dl * dl)))
	if np.any(has_r):
		dh = v_s[hi_k[has_r]] - v_s[has_r]
		min_d2 = min(min_d2, float(np.min(dh * dh)))

	return (
		p_s.astype(np.int32),
		c_s,
		lo_k.astype(np.int32),
		hi_k.astype(np.int32),
		lo_out.astype(np.int32),
		hi_out.astype(np.int32),
		c0_pos.astype(np.int32),
		c1_pos.astype(np.int32),
		c0_w,
		c1_w,
		float(min_d2) if np.isfinite(min_d2) else 999.0,
	)


def _smooth_step_ramp(val, lo, hi):
	"""C1 cubic Hermite ramp in [0, 1] across [lo, hi] for Lipschitz threshold transitions."""
	t = np.clip((val - lo) / max(float(hi) - float(lo), 1e-12), 0.0, 1.0)
	res = t * t * (3.0 - 2.0 * t)
	return float(res) if np.ndim(t) == 0 else res


def _radon_donor_precomp(R_f, sig_f, ok_f, donor_w_2d, tukey_c=5.0):
	"""Precompute flattened residuals, ridge-preserving point-source-blind Tukey weights,
	and continuous effective donor counts (`min_d2 >= 32 px^2`)."""
	nt, ny, nx = R_f.shape
	N = ny * nx
	w_base = donor_w_2d.ravel()
	R_clean = np.nan_to_num(R_f, nan=0.0)
	R_flat = R_clean.reshape(nt, N)
	sig_flat = np.maximum(np.nan_to_num(sig_f.reshape(nt, N), nan=1.0), 0.25)
	ok_flat = ok_f.reshape(nt, N)
	mad_t = np.ones(nt, dtype=np.float64)
	for ti in range(nt):
		vals = R_flat[ti][ok_flat[ti]]
		if len(vals) >= 30:
			med = float(np.median(vals))
			mad_t[ti] = max(1.4826 * float(np.median(np.abs(vals - med))), 0.25)
	sig_d_3d = np.maximum(np.nan_to_num(sig_f, nan=1.0), mad_t[:, None, None])
	sig_d_3d = np.maximum(sig_d_3d, 0.25)

	z_raw = np.abs(R_clean) / sig_d_3d
	z_min_dir = z_raw.copy()
	for (dy, dx) in ((0, 6), (6, 0), (4, 4), (4, -4)):
		ya0, ya1 = abs(dy), ny - abs(dy)
		xa0, xa1 = abs(dx), nx - abs(dx)
		if ya1 <= ya0 or xa1 <= xa0:
			continue
		ok_p = ok_f[:, ya0 + dy:ya1 + dy, xa0 + dx:xa1 + dx]
		ok_m = ok_f[:, ya0 - dy:ya1 - dy, xa0 - dx:xa1 - dx]
		rp = R_clean[:, ya0 + dy:ya1 + dy, xa0 + dx:xa1 + dx]
		rm = R_clean[:, ya0 - dy:ya1 - dy, xa0 - dx:xa1 - dx]
		both = ok_p & ok_m
		diff_p = np.abs(R_clean[:, ya0:ya1, xa0:xa1] - rp)
		diff_m = np.abs(R_clean[:, ya0:ya1, xa0:xa1] - rm)
		diff_d = np.maximum(diff_p, diff_m) / sig_d_3d[:, ya0:ya1, xa0:xa1]
		cur_s = z_min_dir[:, ya0:ya1, xa0:xa1]
		z_min_dir[:, ya0:ya1, xa0:xa1] = np.where(both, np.minimum(cur_s, diff_d), cur_s)

	z_eff = np.maximum(z_min_dir, 0.22 * z_raw).reshape(nt, N)
	tw = _tukey_weights(z_eff, c=float(tukey_c))
	ceff_all = np.where(ok_flat & (w_base[None, :] > 0.0), tw, 0.0)
	w_all = np.where(ok_flat, w_base[None, :] * tw / (sig_flat * sig_flat), 0.0)
	return R_flat, w_all, ceff_all


def _apply_one_radon_jackknife(
	R_f,
	sig_f,
	ok_f,
	donor_w_2d,
	theta_rad,
	kappa,
	r_h=5.0,
	r_max=14.0,
	min_donors=8,
	tukey_c=5.0,
	chunk=10,
	_precomp=None,
):
	"""Zero-loop vectorized leave-|v'-v|<r_h-out windowed curved-Radon 1D profile predictor
	with Lipschitz-continuous effective donor ramps and centroid-balanced border weights."""
	nt, ny, nx = R_f.shape
	N = ny * nx
	deg_c, kap_c = _canon_radon_angle(float(np.degrees(theta_rad)), float(kappa))
	theta_mdeg = int(round(deg_c * 1000.0)) % 180000
	kappa_e6 = int(round(kap_c * 1e6))
	r_h_m = int(round(float(r_h) * 1000.0))
	r_max_m = int(round(float(r_max) * 1000.0)) if np.isfinite(r_max) else -1
	p_s, c_s, lo_k, hi_k, lo_out, hi_out, c0_pos, c1_pos, c0_w, c1_w, min_d2 = _radon_bin_geometry(
		int(ny), int(nx), theta_mdeg, kappa_e6, r_h_m, r_max_m
	)

	if _precomp is not None and len(_precomp) == 3:
		R_flat, w_all, ceff_all = _precomp
	elif _precomp is not None and len(_precomp) == 2:
		R_flat, w_all = _precomp
		ceff_all = (w_all > 0.0).astype(np.float64)
	else:
		R_flat, w_all, ceff_all = _radon_donor_precomp(R_f, sig_f, ok_f, donor_w_2d, tukey_c=tukey_c)

	lo_c = np.clip(lo_k, lo_out, hi_out)
	hi_c = np.clip(hi_k, lo_out, hi_out)
	th = float(np.radians(theta_mdeg * 1e-3))
	cy, cx = 0.5 * (ny - 1.0), 0.5 * (nx - 1.0)
	yy_s = (p_s // nx).astype(np.float64) - cy
	xx_s = (p_s % nx).astype(np.float64) - cx
	v_s = -xx_s * np.sin(th) + yy_s * np.cos(th)

	P_out = np.empty((nt, N), dtype=np.float64)
	c_step = max(int(chunk), 1)
	z_col_f = np.zeros((1, 1), dtype=np.float64)

	for s0 in range(0, nt, c_step):
		s1 = min(nt, s0 + c_step)
		cs_n = s1 - s0
		ws = w_all[s0:s1][:, p_s] * c_s[None, :]
		ns = ws * R_flat[s0:s1][:, p_s]
		vs_w = ws * v_s[None, :]
		cs_eff = ceff_all[s0:s1][:, p_s] * c_s[None, :]

		cw = np.concatenate([np.broadcast_to(z_col_f, (cs_n, 1)), np.cumsum(ws, axis=1)], axis=1)
		cn = np.concatenate([np.broadcast_to(z_col_f, (cs_n, 1)), np.cumsum(ns, axis=1)], axis=1)
		cv = np.concatenate([np.broadcast_to(z_col_f, (cs_n, 1)), np.cumsum(vs_w, axis=1)], axis=1)
		cc = np.concatenate([np.broadcast_to(z_col_f, (cs_n, 1)), np.cumsum(cs_eff, axis=1)], axis=1)

		den_L = cw[:, lo_c] - cw[:, lo_out]
		den_R = cw[:, hi_out] - cw[:, hi_c]
		num_L = cn[:, lo_c] - cn[:, lo_out]
		num_R = cn[:, hi_out] - cn[:, hi_c]
		sv_L = cv[:, lo_c] - cv[:, lo_out]
		sv_R = cv[:, hi_out] - cv[:, hi_c]
		ce_L = cc[:, lo_c] - cc[:, lo_out]
		ce_R = cc[:, hi_out] - cc[:, hi_c]

		den = den_L + den_R
		num = num_L + num_R
		ce_tot = ce_L + ce_R
		w_val = _smooth_step_ramp(ce_tot, float(min_donors) - 2.0, float(min_donors)) * np.where(den > 1e-12, 1.0, 0.0)
		w_both = _smooth_step_ramp(np.minimum(ce_L, ce_R), 1.0, 2.2) * np.where((den_L > 1e-12) & (den_R > 1e-12), 1.0, 0.0)

		mu_L = np.where(den_L > 1e-12, num_L / np.maximum(den_L, 1e-12), 0.0)
		mu_R = np.where(den_R > 1e-12, num_R / np.maximum(den_R, 1e-12), 0.0)
		d_L = np.maximum(v_s[None, :] - np.where(den_L > 1e-12, sv_L / np.maximum(den_L, 1e-12), v_s[None, :] - r_h), r_h)
		d_R = np.maximum(np.where(den_R > 1e-12, sv_R / np.maximum(den_R, 1e-12), v_s[None, :] + r_h) - v_s[None, :], r_h)
		w_L = np.clip(d_R / np.maximum(d_L + d_R, 1e-6), 0.15, 0.85)
		est_both = w_L * mu_L + (1.0 - w_L) * mu_R
		est_1s = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
		est = w_val * (w_both * est_both + (1.0 - w_both) * est_1s)

		w0 = w_val[:, c0_pos] * c0_w[None, :]
		w1 = w_val[:, c1_pos] * c1_w[None, :]
		wt = w0 + w1
		P_out[s0:s1] = np.where(wt > 1e-8, (w0 * est[:, c0_pos] + w1 * est[:, c1_pos]) / np.maximum(wt, 1e-8), 0.0)

	return P_out.reshape(nt, ny, nx), float(min_d2)


def _masked_gauss_2d(img, mask, sigma):
	"""Normalized 2D Gaussian smoothing over valid pixels in `mask`."""
	m = mask.astype(np.float64)
	num = gaussian_filter(np.where(mask, img, 0.0), sigma=float(sigma), mode='nearest')
	den = gaussian_filter(m, sigma=float(sigma), mode='nearest')
	return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


def fit_stage2_radon_curv_jackknife(
	R_in,
	sig2_3d,
	bad_3d,
	donor_ok_2d,
	eval_mask_2d,
	frames,
	mjd=None,
	r_h=5.0,
	r_max=18.0,
	m_max=3,
	tukey_c=4.685,
	min_rel_gain=0.008,
	min_angle_sep=14.0,
	n_coarse=24,
	neighbor_dt_days=0.15,
	apply_chunk=16,
	n_jobs=1,
	forbid_vertical_deg=0.0,
):
	"""Leave-t-out neighbor-selected soft-min bounded-Tukey windowed 2D curved-Radon jackknife."""
	T, ny, nx = R_in.shape
	frames = np.sort(np.asarray(frames, dtype=np.int64))
	nt = len(frames)
	B_out = np.zeros_like(R_in, dtype=np.float64)
	if nt < 2:
		return B_out, dict(
			n_active_frames=0,
			n_modes_total=0,
			n_skipped_coarse=0,
			median_modes_per_active=0.0,
			min_d2=999.0,
			sample_frames={},
		)

	R_f = np.asarray(R_in[frames], dtype=np.float64)
	sig_f = np.sqrt(np.maximum(np.nan_to_num(sig2_3d[frames], nan=1.0), 0.25))
	ok_f = (~bad_3d[frames]) & donor_ok_2d[None, :, :] & np.isfinite(R_f)
	ev_f = (~bad_3d[frames]) & eval_mask_2d[None, :, :] & np.isfinite(R_f)
	donor_w = donor_ok_2d.astype(np.float64)
	mjd_f = np.asarray(mjd, dtype=np.float64) if mjd is not None else None
	if mjd_f is not None and len(mjd_f) != nt:
		mjd_f = mjd_f[frames] if len(mjd_f) == T else None

	def _frame_sig_d(res_sub, sig_sub, ev_sub):
		mad_t = np.ones(res_sub.shape[0], dtype=np.float64)
		for ti in range(res_sub.shape[0]):
			vals = res_sub[ti][ev_sub[ti]]
			if len(vals) >= 30:
				med = float(np.median(vals))
				mad_t[ti] = max(1.4826 * float(np.median(np.abs(vals - med))), 0.25)
		return np.maximum(sig_sub, mad_t[:, None, None])

	sd_f = _frame_sig_d(R_f, sig_f, ev_f)

	# Precompute bandpass-filtered maps (float32) for neighbor similarity weights.
	ev_flat = ev_f.reshape(nt, -1)
	vecs = np.zeros((nt, ny * nx), dtype=np.float32)
	for ti in range(nt):
		if int(np.sum(ev_f[ti])) >= 50:
			zi = np.where(
				ev_f[ti],
				np.clip(np.nan_to_num(R_f[ti] / sig_f[ti], nan=0.0), -4.0, 4.0),
				0.0,
			)
			g_bp = _masked_gauss_2d(zi, ev_f[ti], 1.5) - _masked_gauss_2d(zi, ev_f[ti], 6.0)
			vecs[ti] = np.where(ev_f[ti], g_bp, 0.0).ravel().astype(np.float32)

	def _min_donors(rm):
		return 6 if (np.isfinite(rm) and float(rm) <= 14.0) else 10

	def _loss(res_sub, sd_sub, ev_sub, w_nb=None):
		if w_nb is None:
			m = ev_sub & np.isfinite(res_sub)
			return float(np.mean(_tukey_loss(res_sub[m] / sd_sub[m], c=tukey_c))) if int(np.sum(m)) >= 100 else np.inf
		n_tot = 0
		num = 0.0
		den = 0.0
		for k in range(res_sub.shape[0]):
			m = ev_sub[k] & np.isfinite(res_sub[k])
			nk = int(np.sum(m))
			if nk > 0:
				wk = float(w_nb[k])
				n_tot += nk
				num += wk * float(np.sum(_tukey_loss(res_sub[k][m] / sd_sub[k][m], c=tukey_c)))
				den += wk * float(nk)
		return (num / den) if (n_tot >= 100 and den > 1e-12) else np.inf

	def _fit_gamma(cur, p, sig_sub, sd_sub, ev_sub, w_nb=None, n_iter=3, g_init=0.8):
		m = ev_sub & (p != 0.0) & np.isfinite(cur)
		if int(np.sum(m)) < 100:
			return 0.0
		yt, pt, st_e, sd_e = cur[m], p[m], sig_sub[m], sd_sub[m]
		if w_nb is None:
			inv_v = 1.0 / (st_e * st_e)
		else:
			w3 = np.broadcast_to(w_nb[:, None, None], cur.shape)
			inv_v = w3[m] / (st_e * st_e)
		g = float(g_init)
		den = 0.0
		num = 0.0
		for _ in range(int(n_iter)):
			tw = inv_v * _tukey_weights((yt - g * pt) / sd_e, c=tukey_c)
			den = float(np.sum(tw * pt * pt))
			num = float(np.sum(tw * pt * yt))
			if den <= 1e-10:
				return 0.0
			g = float(np.clip(num / den, 0.0, 1.0))
		if den <= 1e-10 or (num / np.sqrt(den)) < 4.1:
			return 0.0
		return g

	fv_deg = max(float(forbid_vertical_deg), 0.0)

	def _ang_far(deg_val, modes):
		dv0 = deg_val % 180.0
		if fv_deg > 0.0 and min(dv0, 180.0 - dv0) < fv_deg:
			return False
		for md in modes:
			d = abs(deg_val - md['theta_rep']) % 180.0
			if min(d, 180.0 - d) < float(min_angle_sep):
				return False
		return True

	# Precompute per-frame baseline and coarse-angle bounded Tukey loss sums once across all frames.
	thetas_c = np.linspace(0.0, np.pi, int(n_coarse), endpoint=False)
	r_max_base = float(r_max)
	r_max_grid = (11.0, 18.0, 32.0) if r_max_base >= 18.0 else (r_max_base, 11.0, 18.0, 32.0)
	kaps_fine = (-0.028, -0.014, 0.0, 0.014, 0.028)
	md_base = _min_donors(r_max_base)
	precomp_f = _radon_donor_precomp(R_f, sig_f, ok_f, donor_w, tukey_c=5.0)
	soft_band_rel = 0.008
	soft_tau_rel = 0.0015
	soft_k_max = 8

	n_ev = np.sum(ev_f, axis=(1, 2)).astype(np.int64)
	l_base = np.zeros(nt, dtype=np.float64)
	for i in range(nt):
		if n_ev[i] > 0:
			l_base[i] = float(np.sum(_tukey_loss((R_f[i] / sd_f[i])[ev_f[i]], c=tukey_c)))

	nw = max(1, int(n_jobs or 1))
	c_step_r = max(1, int(apply_chunk))
	def _coarse_angle(ai):
		th = float(thetas_c[ai])
		deg_ai = float(np.degrees(th)) % 180.0
		if fv_deg > 0.0 and min(deg_ai, 180.0 - deg_ai) < fv_deg:
			return np.full(nt, np.inf, dtype=np.float64)
		col = np.zeros(nt, dtype=np.float64)
		for s0 in range(0, nt, c_step_r):
			s1 = min(nt, s0 + c_step_r)
			pre_s = tuple(arr[s0:s1] for arr in precomp_f)
			p_s, _ = _apply_one_radon_jackknife(
				R_f[s0:s1], sig_f[s0:s1], ok_f[s0:s1], donor_w, th, 0.0,
				r_h=r_h, r_max=r_max_base, min_donors=md_base, tukey_c=5.0,
				chunk=(s1 - s0), _precomp=pre_s,
			)
			res_z = (R_f[s0:s1] - p_s) / sd_f[s0:s1]
			loss_z = np.where(ev_f[s0:s1] & np.isfinite(res_z), _tukey_loss(res_z, c=tukey_c), 0.0)
			col[s0:s1] = np.sum(loss_z, axis=(1, 2))
		return col

	l_coarse = np.full((nt, int(n_coarse)), np.inf, dtype=np.float64)
	if nw > 1 and int(n_coarse) > 1:
		cols = Parallel(n_jobs=min(nw, int(n_coarse)), backend='threading')(
			delayed(_coarse_angle)(ai) for ai in range(int(n_coarse))
		)
	else:
		cols = [_coarse_angle(ai) for ai in range(int(n_coarse))]
	for ai, col in enumerate(cols):
		l_coarse[:, ai] = col

	def _neighbors(i):
		if mjd_f is not None:
			ti = mjd_f[i]
			if not np.isfinite(ti):
				return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
			nb = [
				j for j in (i - 2, i - 1, i + 1, i + 2)
				if 0 <= j < nt and j != i and np.isfinite(mjd_f[j]) and abs(mjd_f[j] - ti) <= float(neighbor_dt_days)
			]
		else:
			nb = [j for j in (i - 1, i + 1) if 0 <= j < nt and j != i]
		if not nb:
			return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
		nb_arr = np.array(nb, dtype=np.int64)
		w = np.empty(len(nb_arr), dtype=np.float64)
		for k, j in enumerate(nb_arr):
			om = ev_flat[i] & ev_flat[j]
			if int(np.sum(om)) < 50:
				w[k] = 0.05
			else:
				vi = vecs[i][om].astype(np.float64)
				vj = vecs[j][om].astype(np.float64)
				dn = float(np.sqrt(np.sum(vi * vi) * np.sum(vj * vj)))
				c = float(np.sum(vi * vj) / dn) if dn > 1e-12 else 0.0
				w[k] = max(0.05, c) ** 2
		w /= max(float(np.mean(w)), 1e-12)
		return nb_arr, w

	def _select_from_nb(nb_idx, pre_scores, w_nb):
		cur = R_f[nb_idx].copy()
		s_n, sd_n, o_n, e_n = sig_f[nb_idx], sd_f[nb_idx], ok_f[nb_idx], ev_f[nb_idx]
		cur_loss = _loss(cur, sd_n, e_n, w_nb=w_nb)
		modes = []
		for mi in range(int(m_max)):
			pre_nb = _radon_donor_precomp(cur, s_n, o_n, donor_w, tukey_c=5.0)
			if mi == 0:
				order_c = np.argsort(pre_scores)
				c0_l = float(pre_scores[order_c[0]])
				if not np.isfinite(c0_l):
					break
				th_seeds = [(float(np.degrees(thetas_c[int(order_c[0])])), (-4, -2, 0, 2, 4))]
				for idx2 in order_c[1:]:
					l2 = float(pre_scores[int(idx2)])
					if (not np.isfinite(l2)) or (l2 - c0_l) > 0.01 * max(c0_l, 1e-12):
						break
					deg2 = float(np.degrees(thetas_c[int(idx2)]))
					d12 = abs(deg2 - th_seeds[0][0]) % 180.0
					if min(d12, 180.0 - d12) >= 12.0:
						th_seeds.append((deg2, (-2, 0, 2)))
						break
			else:
				c_scores = []
				for th in thetas_c:
					deg_c = float(np.degrees(th))
					if not _ang_far(deg_c, modes):
						continue
					p_c, _ = _apply_one_radon_jackknife(
						cur, s_n, o_n, donor_w, float(th), 0.0,
						r_h=r_h, r_max=r_max_base, min_donors=md_base, tukey_c=5.0,
						chunk=len(nb_idx), _precomp=pre_nb,
					)
					c_scores.append((_loss(cur - p_c, sd_n, e_n, w_nb=w_nb), deg_c))
				if not c_scores:
					break
				c_scores.sort(key=lambda t: t[0])
				if c_scores[0][0] >= cur_loss:
					break
				th_seeds = [(c_scores[0][1], (-4, -2, 0, 2, 4))]

			seen = set()
			cands = []
			for deg0, dds in th_seeds:
				for dd in dds:
					for kap in kaps_fine:
						deg_c, kap_c = _canon_radon_angle(deg0 + dd, kap)
						key_c = (round(deg_c, 3), round(kap_c, 6), round(r_max_base, 3))
						if key_c in seen or (not _ang_far(deg_c, modes)):
							continue
						seen.add(key_c)
						p_f, _ = _apply_one_radon_jackknife(
							cur, s_n, o_n, donor_w, float(np.radians(deg_c)), kap_c,
							r_h=r_h, r_max=r_max_base, min_donors=md_base, tukey_c=5.0,
							chunk=len(nb_idx), _precomp=pre_nb,
						)
						lv = _loss(cur - p_f, sd_n, e_n, w_nb=w_nb)
						if np.isfinite(lv) and lv < cur_loss:
							cands.append((lv, deg_c, kap_c, r_max_base, p_f))

			if not cands:
				break
			cands.sort(key=lambda t: t[0])
			l_min = cands[0][0]
			keep_base = [
				c for c in cands
				if (c[0] - l_min) / max(l_min, 1e-12) <= soft_band_rel
			][:soft_k_max]

			pool = list(cands)
			for _, deg_c, kap_c, _, _ in keep_base:
				for rm in r_max_grid:
					rm_f = float(rm)
					if rm_f == r_max_base:
						continue
					key_r = (round(deg_c, 3), round(kap_c, 6), 'inf' if not np.isfinite(rm_f) else round(rm_f, 3))
					if key_r in seen:
						continue
					seen.add(key_r)
					p_r, _ = _apply_one_radon_jackknife(
						cur, s_n, o_n, donor_w, float(np.radians(deg_c)), kap_c,
						r_h=r_h, r_max=rm_f, min_donors=_min_donors(rm_f), tukey_c=5.0,
						chunk=len(nb_idx), _precomp=pre_nb,
					)
					lv_r = _loss(cur - p_r, sd_n, e_n, w_nb=w_nb)
					if np.isfinite(lv_r) and lv_r < cur_loss:
						pool.append((lv_r, deg_c, kap_c, rm_f, p_r))

			pool.sort(key=lambda t: t[0])
			l_min = pool[0][0]
			band_abs = max(soft_band_rel * l_min, 1e-9)
			tau_abs = max(soft_tau_rel * l_min, 1e-6)
			kept = [c for c in pool if (c[0] - l_min) < band_abs][:soft_k_max]
			if not kept:
				break

			# C0-smooth soft-min weights eliminate discontinuous hard-argmin angle flips.
			dl = np.array([c[0] - l_min for c in kept], dtype=np.float64)
			w_k = np.exp(-dl / tau_abs) * np.maximum(0.0, 1.0 - dl / band_abs)
			w_sum = float(np.sum(w_k))
			if w_sum <= 1e-12:
				w_k = np.zeros(len(kept), dtype=np.float64)
				w_k[0] = 1.0
			else:
				w_k /= w_sum

			p_ens = np.zeros_like(cur)
			comps = []
			s2t = 0.0
			c2t = 0.0
			for wk, (_, deg_k, kap_k, rm_k, p_k) in zip(w_k, kept):
				if wk <= 1e-8:
					continue
				p_ens += wk * p_k
				comps.append((float(wk), float(deg_k), float(kap_k), float(rm_k)))
				a2 = 2.0 * np.radians(deg_k)
				s2t += float(wk) * np.sin(a2)
				c2t += float(wk) * np.cos(a2)
			if not comps:
				break
			w_tot = sum(c[0] for c in comps)
			comps = [(w / w_tot, d, k, r) for w, d, k, r in comps]
			theta_rep = float((0.5 * np.degrees(np.arctan2(s2t, c2t))) % 180.0)

			gam = _fit_gamma(cur, p_ens, s_n, sd_n, e_n, w_nb=w_nb)
			l_gam = _loss(cur - gam * p_ens, sd_n, e_n, w_nb=w_nb)
			rel_gain = (cur_loss - l_gam) / max(cur_loss, 1e-12)
			if gam <= 0.0 or rel_gain < float(min_rel_gain):
				break
			modes.append(dict(components=comps, theta_rep=theta_rep, gam_sel=round(gam, 3)))
			cur = cur - gam * p_ens
			cur_loss = l_gam
		return modes

	n_active = 0
	n_modes_tot = 0
	n_skipped = 0
	modes_per_active = []
	min_d2 = 999.0
	sample_frames = {}

	def _process_frame(i):
		nb_idx, w_nb = _neighbors(i)
		if len(nb_idx) == 0:
			return ('skip', i, None, None, 999.0)
		n_nb = int(np.sum(n_ev[nb_idx]))
		den_nb = float(np.sum(w_nb * n_ev[nb_idx]))
		if n_nb < 100 or den_nb <= 1e-12:
			return ('skip', i, None, None, 999.0)
		l0_nb = float(np.sum(w_nb * l_base[nb_idx])) / den_nb
		scores_nb = np.sum(w_nb[:, None] * l_coarse[nb_idx], axis=0) / den_nb
		best_c_nb = float(np.min(scores_nb))
		if (l0_nb - best_c_nb) / max(l0_nb, 1e-12) < 0.5 * float(min_rel_gain):
			return ('skip', i, None, None, 999.0)

		modes = _select_from_nb(nb_idx, scores_nb, w_nb)
		if not modes:
			return ('none', i, None, None, 999.0)

		cur_t = R_f[i:i + 1].copy()
		b_t = np.zeros_like(cur_t)
		s_t, sd_t, o_t, e_t = sig_f[i:i + 1], sd_f[i:i + 1], ok_f[i:i + 1], ev_f[i:i + 1]
		applied = []
		d2_loc = 999.0
		for md in modes:
			pre_t = _radon_donor_precomp(cur_t, s_t, o_t, donor_w, tukey_c=5.0)
			p_t = np.zeros_like(cur_t)
			for wk, deg_k, kap_k, rm_k in md['components']:
				p_k, d2_k = _apply_one_radon_jackknife(
					cur_t, s_t, o_t, donor_w, float(np.radians(deg_k)), kap_k,
					r_h=r_h, r_max=rm_k, min_donors=_min_donors(rm_k), tukey_c=5.0,
					chunk=1, _precomp=pre_t,
				)
				if wk > 0.0:
					d2_loc = min(d2_loc, d2_k)
				p_t += wk * p_k
			gam = _fit_gamma(cur_t, p_t, s_t, sd_t, e_t)
			if gam > 0.0:
				step = gam * p_t
				cur_t -= step
				b_t += step
				applied.append((round(md['theta_rep'], 1), len(md['components']), round(gam, 3)))
		if applied:
			return ('active', i, b_t[0], applied, d2_loc)
		return ('none', i, None, None, d2_loc)

	if nw > 1 and nt > 1:
		f_res = Parallel(n_jobs=min(nw, nt), backend='threading')(
			delayed(_process_frame)(i) for i in range(nt)
		)
	else:
		f_res = [_process_frame(i) for i in range(nt)]

	for status, i, b_arr, applied, d2_loc in f_res:
		min_d2 = min(min_d2, d2_loc)
		if status == 'skip':
			n_skipped += 1
		elif status == 'active':
			B_out[frames[i]] = b_arr
			n_active += 1
			n_modes_tot += len(applied)
			modes_per_active.append(len(applied))
			if len(sample_frames) < 6 or i == nt // 2:
				sample_frames[int(frames[i])] = applied

	return B_out, dict(
		n_active_frames=int(n_active),
		n_modes_total=int(n_modes_tot),
		n_skipped_coarse=int(n_skipped),
		median_modes_per_active=round(float(np.median(modes_per_active)), 2) if modes_per_active else 0.0,
		min_d2=round(float(min_d2), 2),
		sample_frames=sample_frames,
	)


_V3_N_TH = 16
_V3_N_PHI = 32
_V3_KAPPAS = (-0.05, -0.025, 0.0, 0.025, 0.05)
_V3_N_KAP = len(_V3_KAPPAS)
_V3_N_DIR = _V3_N_PHI * _V3_N_KAP
_V3_N_UND = _V3_N_TH * _V3_N_KAP
_V3_S_RINGS = np.arange(4, 13, dtype=np.int64)
_V3_L_GRID = (2.5, 4.0, 6.0, 10.0, 20.0)


def _embed_corr_fft_f32(kern, rad, pad_n):
	"""Embed centered kernel for exact correlation via float32 rfft2/irfft2."""
	k_pad = np.zeros((pad_n, pad_n), dtype=np.float32)
	side = 2 * rad + 1
	for oy in range(side):
		py_k = (-(oy - rad)) % pad_n
		row = kern[oy]
		nz = np.flatnonzero(row != 0.0)
		for ox in nz:
			px_k = (-(ox - rad)) % pad_n
			k_pad[py_k, px_k] += float(row[ox])
	return sp_rfft2(k_pad).astype(np.complex64)


@lru_cache(maxsize=4)
def _build_outward_v3_bank(pad_n, r_h=4, arc_sigma=6.0, rho=5.0):
	"""Cached complex64 outward one-sided V3 kernel bank with zero-self-touch assertion."""
	phis = np.arange(_V3_N_PHI, dtype=np.float64) * (2.0 * np.pi / _V3_N_PHI)
	s_out = _V3_S_RINGS.astype(np.float64)
	g_out = np.exp(-0.5 * ((s_out - float(r_h)) / float(arc_sigma)) ** 2)
	r_h2 = float(r_h * r_h)
	rad = 14
	side = 2 * rad + 1

	k_fft = np.zeros((_V3_N_DIR, pad_n, pad_n // 2 + 1), dtype=np.complex64)
	k_nz_offsets = []
	for m in range(_V3_N_PHI):
		cp, sp = np.cos(phis[m]), np.sin(phis[m])
		for j, kap in enumerate(_V3_KAPPAS):
			did = m * _V3_N_KAP + j
			dy = s_out * sp + 0.5 * kap * (s_out ** 2) * cp
			dx = s_out * cp - 0.5 * kap * (s_out ** 2) * sp
			kern = np.zeros((side, side), dtype=np.float64)
			for p_i in range(len(s_out)):
				fy_a, fx_a = rad + dy[p_i], rad + dx[p_i]
				iy0, ix0 = int(np.floor(fy_a)), int(np.floor(fx_a))
				fy, fx = fy_a - iy0, fx_a - ix0
				for oy, wy in ((iy0, 1.0 - fy), (iy0 + 1, fy)):
					for ox, wx in ((ix0, 1.0 - fx), (ix0 + 1, fx)):
						ddy, ddx = oy - rad, ox - rad
						if 0 <= oy < side and 0 <= ox < side and (ddy * ddy + ddx * ddx) >= r_h2:
							kern[oy, ox] += g_out[p_i] * wy * wx
			ks = float(np.sum(kern))
			if ks > 0.0:
				kern /= ks
			ny_i, nx_i = np.where(kern > 0.0)
			k_nz_offsets.append((ny_i - rad, nx_i - rad))
			k_fft[did] = _embed_corr_fft_f32(kern, rad, pad_n)

	rad_h = int(np.ceil(2.6 * float(rho)))
	yy_h, xx_h = np.mgrid[-rad_h:rad_h + 1, -rad_h:rad_h + 1]
	r2_h = yy_h * yy_h + xx_h * xx_h
	gauss_h = np.exp(-0.5 * r2_h / (float(rho) ** 2)) * (r2_h >= 36.0)
	h_fft = np.zeros((_V3_N_PHI, pad_n, pad_n // 2 + 1), dtype=np.complex64)
	h_nz_offsets = []
	for m in range(_V3_N_PHI):
		cp, sp = np.cos(phis[m]), np.sin(phis[m])
		fwd = yy_h * sp + xx_h * cp
		hm = gauss_h * (fwd >= 2.0)
		hs = float(np.sum(hm))
		if hs > 0.0:
			hm /= hs
		hy_i, hx_i = np.where(hm > 0.0)
		h_nz_offsets.append((hy_i - rad_h, hx_i - rad_h))
		h_fft[m] = _embed_corr_fft_f32(hm, rad_h, pad_n)

	min_d2_hann = np.inf
	for m in range(_V3_N_PHI):
		hy, hx = h_nz_offsets[m]
		for j in range(_V3_N_KAP):
			ky, kx = k_nz_offsets[m * _V3_N_KAP + j]
			d2 = (hy[:, None] + ky[None, :]) ** 2 + (hx[:, None] + kx[None, :]) ** 2
			m2 = float(np.min(d2))
			if m2 < min_d2_hann:
				min_d2_hann = m2
	if min_d2_hann < r_h2:
		raise AssertionError(f'V3 zero-self-touch violation: min_d2={min_d2_hann} < {r_h2}')

	ring_dy = np.zeros((_V3_N_UND, 2 * len(s_out)), dtype=np.float64)
	ring_dx = np.zeros((_V3_N_UND, 2 * len(s_out)), dtype=np.float64)
	n_s = len(s_out)
	for i in range(_V3_N_TH):
		phi_p, phi_m = phis[i], phis[i + _V3_N_TH]
		cp_p, sp_p = np.cos(phi_p), np.sin(phi_p)
		cp_m, sp_m = np.cos(phi_m), np.sin(phi_m)
		for j, kp in enumerate(_V3_KAPPAS):
			uid = i * _V3_N_KAP + j
			km = -kp
			ring_dy[uid, :n_s] = s_out * sp_p + 0.5 * kp * (s_out ** 2) * cp_p
			ring_dx[uid, :n_s] = s_out * cp_p - 0.5 * kp * (s_out ** 2) * sp_p
			ring_dy[uid, n_s:] = s_out * sp_m + 0.5 * km * (s_out ** 2) * cp_m
			ring_dx[uid, n_s:] = s_out * cp_m - 0.5 * km * (s_out ** 2) * sp_m

	return dict(
		pad_n=int(pad_n),
		k_fft=k_fft,
		h_fft=h_fft,
		ring_dy=ring_dy,
		ring_dx=ring_dx,
		min_d2_hann=float(min_d2_hann),
	)


def fit_stage2_outward_arc_v3(
	R_in,
	sig2_3d,
	bad_3d,
	on_ccd_2d,
	sat_mask_2d,
	w_static_2d,
	sky_mask_2d,
	frames,
	r_h=4,
	huber_c=2.5,
	tukey_c=4.685,
	clip_sigma=6.0,
	min_rel_gain=0.005,
	n_sel_max=16,
	apply_chunk=16,
	n_jobs=1,
):
	"""Streaming low-RAM cross-fitted outward-arc V3 with Tukey-biweight rings and global null gate."""
	T, ny, nx = R_in.shape
	frames = np.asarray(frames, dtype=np.int64)
	nt = len(frames)
	B_out = np.zeros_like(R_in, dtype=np.float64)
	eval_mask = on_ccd_2d & (~sat_mask_2d)
	donor_static = eval_mask & (w_static_2d > 0.25)
	py, px = np.where(eval_mask)
	sky_col = sky_mask_2d[py, px]
	if len(py) < 30 or int(np.sum(sky_col)) < 20 or nt < 4:
		return B_out, dict(gamma_med=0.0, gamma_p95=0.0, L_star=0.0, active_halves=0, min_d2=999.0)

	pad_n = next_fast_len(max(ny, nx) + 30)
	bank = _build_outward_v3_bank(pad_n, r_h=int(r_h))
	k_fft = bank['k_fft']
	h_fft = bank['h_fft']
	n_workers = max(1, min(int(n_jobs or 1), 4))

	ev_all = frames[::2]
	od_all = frames[1::2]

	def _pick_sel(f_arr):
		if len(f_arr) <= int(n_sel_max):
			return f_arr
		sv = np.nanmedian(sig2_3d[f_arr], axis=(1, 2))
		return f_arr[np.sort(np.argsort(sv)[::-1][:int(n_sel_max)])]

	ev_sel = _pick_sel(ev_all)
	od_sel = _pick_sel(od_all)

	s2_med = np.median(np.maximum(np.nan_to_num(sig2_3d[frames], nan=1.0), 1e-4), axis=0)
	W_2d = np.where(donor_static, w_static_2d / np.maximum(s2_med, 1e-4), 0.0)
	w_d_vals = W_2d[donor_static]
	W_2d /= max(float(np.median(w_d_vals)) if len(w_d_vals) > 0 else 1.0, 1e-8)
	W_pad = np.zeros((pad_n, pad_n), dtype=np.float32)
	W_pad[:ny, :nx] = W_2d.astype(np.float32)
	FW = sp_rfft2(W_pad).astype(np.complex64)

	def _prep_half(f_h):
		Rh = np.asarray(R_in[f_h], dtype=np.float64)
		s2h = np.maximum(np.nan_to_num(sig2_3d[f_h], nan=1.0), 1e-4)
		okh = (~bad_3d[f_h]) & donor_static[None, :, :] & np.isfinite(Rh)
		sigh = np.sqrt(s2h)
		z_raw = np.where(okh, np.nan_to_num(Rh / sigh, nan=0.0), 0.0)
		# Hard donor rejection for bright excursions prevents wing moats around stars/transients.
		ok_in = okh & (np.abs(z_raw) <= float(clip_sigma))
		z_in = np.where(ok_in, z_raw, 0.0).astype(np.float32)
		wz = np.zeros((len(f_h), pad_n, pad_n), dtype=np.float32)
		wz[:, :ny, :nx] = z_in * W_2d[None, :, :].astype(np.float32)
		FWZ = sp_rfft2(wz, axes=(1, 2), workers=n_workers).astype(np.complex64)
		return z_in, ok_in, okh, s2h, FWZ

	def _select_uid_stream(z_in, ok_in, FWZ):
		nt_h = z_in.shape[0]
		z_cnt = np.maximum(np.sum(ok_in, axis=0), 1).astype(np.float32)
		ok_min = np.sum(ok_in, axis=0) >= max(2, nt_h // 4)
		best_E = np.full(len(py), np.inf, dtype=np.float64)
		best_uid = np.zeros(len(py), dtype=np.int64)
		ep_buf = np.zeros((pad_n, pad_n), dtype=np.float32)
		ok_buf = np.zeros((pad_n, pad_n), dtype=np.float32)

		def _pool_dir(did, m):
			kf = k_fft[did]
			hf = h_fft[m]
			den = sp_irfft2(FW * kf, s=(pad_n, pad_n))[:ny, :nx]
			gd = den > 1e-3
			bz = sp_irfft2(FWZ * kf[None, :, :], s=(pad_n, pad_n), axes=(1, 2), workers=n_workers)[:, :ny, :nx]
			bz = np.where(gd[None, :, :], bz / np.maximum(den[None, :, :], 1e-3), 0.0)
			err = np.where(ok_in & gd[None, :, :], _huber_loss(z_in - bz, huber_c), 0.0)
			e_map = np.sum(err, axis=0) / z_cnt
			om = (gd & ok_min).astype(np.float32)
			ep_buf[:ny, :nx] = e_map * om
			ok_buf[:ny, :nx] = om
			num_p = sp_irfft2(sp_rfft2(ep_buf) * hf, s=(pad_n, pad_n))[:ny, :nx]
			den_p = sp_irfft2(sp_rfft2(ok_buf) * hf, s=(pad_n, pad_n))[:ny, :nx]
			return np.where(den_p > 0.25, num_p / np.maximum(den_p, 0.25), np.inf)[py, px]

		for i in range(_V3_N_TH):
			for j in range(_V3_N_KAP):
				uid = i * _V3_N_KAP + j
				d_p = i * _V3_N_KAP + j
				d_m = (i + _V3_N_TH) * _V3_N_KAP + (_V3_N_KAP - 1 - j)
				ep = _pool_dir(d_p, i)
				em = _pool_dir(d_m, i + _V3_N_TH)
				fp, fm = np.isfinite(ep), np.isfinite(em)
				score = np.where(fp & fm, 0.5 * (ep + em), np.where(fp, ep, np.where(fm, em, np.inf)))
				imp = score < best_E
				best_E = np.where(imp, score, best_E)
				best_uid = np.where(imp, uid, best_uid)
		return best_uid

	def _geom_for_uid(best_uid):
		N_pix = len(py)
		r_h2 = float(r_h * r_h)
		ys_a = py.astype(np.float64)[:, None] + bank['ring_dy'][best_uid]
		xs_a = px.astype(np.float64)[:, None] + bank['ring_dx'][best_uid]
		inb_a = (ys_a >= 0.0) & (ys_a <= ny - 1.0) & (xs_a >= 0.0) & (xs_a <= nx - 1.0)
		yc_a = np.clip(ys_a, 0.0, ny - 1.0001)
		xc_a = np.clip(xs_a, 0.0, nx - 1.0001)
		iy0_a = np.floor(yc_a).astype(np.int64)
		ix0_a = np.floor(xc_a).astype(np.int64)
		fy_a, fx_a = yc_a - iy0_a, xc_a - ix0_a
		qys = np.stack([iy0_a, iy0_a, iy0_a + 1, iy0_a + 1], axis=2)
		qxs = np.stack([ix0_a, ix0_a + 1, ix0_a, ix0_a + 1], axis=2)
		bw_q = np.stack([
			(1.0 - fy_a) * (1.0 - fx_a),
			(1.0 - fy_a) * fx_a,
			fy_a * (1.0 - fx_a),
			fy_a * fx_a,
		], axis=2)
		d2_q = (qys - py[:, None, None]) ** 2 + (qxs - px[:, None, None]) ** 2
		bw_q = np.where(inb_a[:, :, None] & (d2_q >= r_h2), bw_q, 0.0)
		return qys.reshape(N_pix, -1), qxs.reshape(N_pix, -1), bw_q.reshape(N_pix, -1)

	def _ring_features(R_h, s2_h, ok_h, qys_f, qxs_f, bw_f):
		nt_h = R_h.shape[0]
		N_pix = len(py)
		n_rings = len(_V3_S_RINGS)
		F_rings = np.zeros((nt_h, N_pix, n_rings), dtype=np.float64)
		F_ok = np.zeros((nt_h, N_pix, n_rings), dtype=bool)
		for ti in range(nt_h):
			Rt = np.nan_to_num(R_h[ti], nan=0.0)
			s2t = s2_h[ti]
			okt = ok_h[ti]
			vals_f = Rt[qys_f, qxs_f]
			w_f = bw_f * np.where(okt[qys_f, qxs_f], w_static_2d[qys_f, qxs_f] / s2t[qys_f, qxs_f], 0.0)
			w_den_all = np.sum(w_f, axis=1)
			med_l = np.where(w_den_all > 1e-12, _weighted_median_rows(vals_f, w_f), 0.0)
			sig_q = np.sqrt(s2t[qys_f, qxs_f])
			# Redescending Tukey biweight removes star-wing moat bias.
			tw_f = _tukey_weights((vals_f - med_l[:, None]) / np.maximum(sig_q, 1e-6), c=tukey_c)
			wh_r = (w_f * tw_f).reshape(N_pix, 2 * n_rings, 4)
			vr = vals_f.reshape(N_pix, 2 * n_rings, 4)
			wp = np.concatenate([wh_r[:, :n_rings, :], wh_r[:, n_rings:, :]], axis=2)
			vp = np.concatenate([vr[:, :n_rings, :], vr[:, n_rings:, :]], axis=2)
			den = np.sum(wp, axis=2)
			F_ok[ti] = den > 1e-12
			F_rings[ti] = np.where(den > 1e-12, np.sum(wp * vp, axis=2) / np.maximum(den, 1e-12), 0.0)
		return F_rings, F_ok

	def _eval_and_apply(f_sel_eval, f_app_all, best_uid):
		z_ev, ok_in_ev, ok_ev, s2_ev, FWZ_ev = _prep_half(f_sel_eval)
		qys_f, qxs_f, bw_f = _geom_for_uid(best_uid)
		R_ev = np.asarray(R_in[f_sel_eval], dtype=np.float64)
		Fr_s, Fo_s = _ring_features(R_ev, s2_ev, ok_ev, qys_f, qxs_f, bw_f)

		# 1-parameter along-arc decay length L* on sky pixels.
		R_sky = np.nan_to_num(R_ev[:, py[sky_col], px[sky_col]], nan=0.0)
		sig_sky = np.sqrt(s2_ev[:, py[sky_col], px[sky_col]])
		ok_sky = (~bad_3d[f_sel_eval][:, py[sky_col], px[sky_col]]) & np.isfinite(R_ev[:, py[sky_col], px[sky_col]])
		if not np.any(ok_sky):
			return 0.0, 0.0, 0.0, False
		l0_sky = float(np.mean(_huber_loss((R_sky / sig_sky)[ok_sky], huber_c)))
		Fr_sky = Fr_s[:, sky_col, :]
		Fo_sky = Fo_s[:, sky_col, :]
		best_L, best_L_loss = _V3_L_GRID[0], np.inf
		for Lv in _V3_L_GRID:
			c_l = np.exp(-(_V3_S_RINGS.astype(np.float64) - float(r_h)) / Lv)
			cw = np.where(Fo_sky, c_l[None, None, :], 0.0)
			cd = np.sum(cw, axis=2)
			pred = np.where(cd > 1e-12, np.sum(cw * Fr_sky, axis=2) / np.maximum(cd, 1e-12), 0.0)
			lk = float(np.mean(_huber_loss(((R_sky - pred) / sig_sky)[ok_sky], huber_c)))
			if lk < best_L_loss:
				best_L_loss = lk
				best_L = Lv
		c_best = np.exp(-(_V3_S_RINGS.astype(np.float64) - float(r_h)) / best_L)

		# Streaming zero-3D-buffer computation of target-only Huber outward gain gamma(p).
		i_u = best_uid // _V3_N_KAP
		j_u = best_uid % _V3_N_KAP
		d_p_arr = i_u * _V3_N_KAP + j_u
		d_m_arr = (i_u + _V3_N_TH) * _V3_N_KAP + (_V3_N_KAP - 1 - j_u)
		needed_dids = np.unique(np.concatenate([d_p_arr, d_m_arr]))
		hw_z = np.where(ok_in_ev, np.minimum(1.0, huber_c / np.maximum(np.abs(z_ev), 1e-6)), 0.0)
		num_p = np.zeros(len(py), dtype=np.float64)
		den_p = np.zeros(len(py), dtype=np.float64)
		w_num = np.zeros((pad_n, pad_n), dtype=np.float32)
		w_den = np.zeros((pad_n, pad_n), dtype=np.float32)
		for did in needed_dids:
			did_i = int(did)
			m = did_i // _V3_N_KAP
			kf = k_fft[did_i]
			hf = h_fft[m]
			den_k = sp_irfft2(FW * kf, s=(pad_n, pad_n))[:ny, :nx]
			gd = den_k > 1e-3
			bz = sp_irfft2(FWZ_ev * kf[None, :, :], s=(pad_n, pad_n), axes=(1, 2), workers=n_workers)[:, :ny, :nx]
			bz = np.where(gd[None, :, :], bz / np.maximum(den_k[None, :, :], 1e-3), 0.0)
			w_num[:ny, :nx] = np.sum(hw_z * z_ev * bz, axis=0)
			w_den[:ny, :nx] = np.sum(hw_z * bz * bz, axis=0)
			np_loc = sp_irfft2(sp_rfft2(w_num) * hf, s=(pad_n, pad_n))[:ny, :nx]
			dp_loc = sp_irfft2(sp_rfft2(w_den) * hf, s=(pad_n, pad_n))[:ny, :nx]
			sel = (d_p_arr == did_i) | (d_m_arr == did_i)
			num_p[sel] += np_loc[py[sel], px[sel]]
			den_p[sel] += dp_loc[py[sel], px[sel]]
		gamma_p = np.clip(num_p / np.maximum(den_p, 1e-12), 0.0, 1.0)

		# Global cross-fitted sky Huber gate: exact zero no-op on white noise.
		cw_sky = np.where(Fo_sky, c_best[None, None, :], 0.0)
		cd_sky = np.sum(cw_sky, axis=2)
		b_sky_1 = np.where(cd_sky > 1e-12, np.sum(cw_sky * Fr_sky, axis=2) / np.maximum(cd_sky, 1e-12), 0.0)
		b_sky = b_sky_1 * gamma_p[sky_col][None, :]
		l1_sky = float(np.mean(_huber_loss(((R_sky - b_sky) / sig_sky)[ok_sky], huber_c)))
		rel_gain = (l0_sky - l1_sky) / max(l0_sky, 1e-12)
		if rel_gain < float(min_rel_gain):
			return 0.0, 0.0, float(best_L), False

		# Zero-FFT application to all frames in this half.
		for s0 in range(0, len(f_app_all), int(apply_chunk)):
			s1 = min(len(f_app_all), s0 + int(apply_chunk))
			f_sub = f_app_all[s0:s1]
			R_sub = np.asarray(R_in[f_sub], dtype=np.float64)
			s2_sub = np.maximum(np.nan_to_num(sig2_3d[f_sub], nan=1.0), 1e-4)
			ok_sub = (~bad_3d[f_sub]) & donor_static[None, :, :] & np.isfinite(R_sub)
			Fr_a, Fo_a = _ring_features(R_sub, s2_sub, ok_sub, qys_f, qxs_f, bw_f)
			cw_a = np.where(Fo_a, c_best[None, None, :], 0.0)
			cd_a = np.sum(cw_a, axis=2)
			b_a = np.where(cd_a > 1e-12, np.sum(cw_a * Fr_a, axis=2) / np.maximum(cd_a, 1e-12), 0.0)
			B_out[f_sub[:, None], py[None, :], px[None, :]] = b_a * gamma_p[None, :]

		gs = gamma_p[sky_col]
		return float(np.median(gs)), float(np.percentile(gs, 95)), float(best_L), True

	z_ev_s, ok_in_ev_s, _, _, FWZ_ev_s = _prep_half(ev_sel)
	uid_ev = _select_uid_stream(z_ev_s, ok_in_ev_s, FWZ_ev_s)
	del z_ev_s, ok_in_ev_s, FWZ_ev_s

	z_od_s, ok_in_od_s, _, _, FWZ_od_s = _prep_half(od_sel)
	uid_od = _select_uid_stream(z_od_s, ok_in_od_s, FWZ_od_s)
	del z_od_s, ok_in_od_s, FWZ_od_s

	gm_od, gp_od, L_od, act_od = _eval_and_apply(od_sel, od_all, uid_ev)
	gm_ev, gp_ev, L_ev, act_ev = _eval_and_apply(ev_sel, ev_all, uid_od)
	if not (act_od and act_ev):
		B_out[:] = 0.0
		gm_od = gm_ev = gp_od = gp_ev = 0.0
		act_od = act_ev = False
	return B_out, dict(
		gamma_med=round(0.5 * (gm_od + gm_ev), 4),
		gamma_p95=round(0.5 * (gp_od + gp_ev), 4),
		L_star=round(0.5 * (L_od + L_ev), 2),
		active_halves=int(act_od) + int(act_ev),
		min_d2=round(float(r_h * r_h), 2),
		min_d2_sel=round(float(bank['min_d2_hann']), 2),
		min_d2_pred=round(float(r_h * r_h), 2),
	)


@lru_cache(maxsize=8)
def _donut_kernel_2d(r_h_t, sigma_t):
	"""Cached normalized hollow Gaussian annulus kernel (`r >= r_h_t`)."""
	rad = int(np.ceil(3.0 * float(sigma_t)))
	yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float64)
	rr = np.sqrt(yy * yy + xx * xx)
	k = np.where(rr >= float(r_h_t), np.exp(-0.5 * (rr / float(sigma_t)) ** 2), 0.0)
	s = float(np.sum(k))
	return (k / s) if s > 0.0 else k


def _hollow_structure_tensor_2d(img, mask, r_h_t=5.0, sigma_g=1.0, sigma_t=3.5, clip_val=4.0):
	"""Structure tensor averaged strictly over `r >= r_h_t` so compact sources inside
	`r < r_h_t` cannot rotate tangent vectors or inflate coherence at their own core."""
	m = mask & np.isfinite(img)
	sm = _masked_gauss_2d(np.clip(np.nan_to_num(img, nan=0.0), -clip_val, clip_val), m, sigma_g)
	gy, gx = np.gradient(sm)
	gy = np.where(m, gy, 0.0)
	gx = np.where(m, gx, 0.0)
	k = _donut_kernel_2d(float(r_h_t), float(sigma_t))
	den = np.maximum(fftconvolve(m.astype(np.float64), k, mode='same'), 1e-8)
	jyy = fftconvolve(gy * gy, k, mode='same') / den
	jxx = fftconvolve(gx * gx, k, mode='same') / den
	jyx = fftconvolve(gy * gx, k, mode='same') / den
	tr = jyy + jxx
	diff = jyy - jxx
	rad = np.sqrt(diff * diff + 4.0 * jyx * jyx)
	coh = np.clip(rad / np.maximum(tr, 1e-12), 0.0, 1.0)
	th_t = 0.5 * np.arctan2(2.0 * jyx, jxx - jyy) + 0.5 * np.pi
	return np.sin(th_t), np.cos(th_t), coh


def _streamline_linear_pred_2d(R_2d, sd_2d, ok_2d, ty, tx, coh,
							   r_h=5.0, r_max=18.0, step=1.0, min_coh=0.30,
							   max_turn_deg=70.0, min_donors=6, tukey_c=4.685,
							   slope_ridge=1.5, s_scale=12.0):
	"""Blind-spot (`r >= r_h`) RK2 streamline predictor with centered-Tukey median init
	and ridge-damped 1D linear intercept along the curved arc."""
	ny, nx = R_2d.shape
	ok = ok_2d & np.isfinite(R_2d)
	r_z = np.where(ok, R_2d, np.nan)
	yy0, xx0 = np.mgrid[0:ny, 0:nx].astype(np.float64)
	cos_lim = float(np.cos(np.radians(max_turn_deg)))
	n_steps = int(np.ceil(float(r_max) / float(step)))
	s_vals, s_pos = [], []
	for sgn in (1.0, -1.0):
		y, x = yy0.copy(), xx0.copy()
		py_d, px_d = sgn * ty.copy(), sgn * tx.copy()
		ty0, tx0 = py_d.copy(), px_d.copy()
		alive = coh >= float(min_coh)
		arc_len = 0.0
		for _ in range(n_steps):
			ym = y + 0.5 * step * py_d
			xm = x + 0.5 * step * px_d
			in_m = alive & (ym >= 0.5) & (ym <= ny - 1.5) & (xm >= 0.5) & (xm <= nx - 1.5)
			if not np.any(in_m):
				break
			tym = map_coordinates(ty, [ym, xm], order=1, mode='nearest')
			txm = map_coordinates(tx, [ym, xm], order=1, mode='nearest')
			flp = (tym * py_d + txm * px_d) < 0.0
			tym = np.where(flp, -tym, tym)
			txm = np.where(flp, -txm, txm)
			tn = np.sqrt(tym * tym + txm * txm)
			tym = np.where(tn > 1e-8, tym / np.maximum(tn, 1e-8), py_d)
			txm = np.where(tn > 1e-8, txm / np.maximum(tn, 1e-8), px_d)
			alive = in_m & ((tym * ty0 + txm * tx0) >= cos_lim)
			y = y + step * tym
			x = x + step * txm
			py_d, px_d = tym, txm
			arc_len += float(step)
			in_b = alive & (y >= 0.5) & (y <= ny - 1.5) & (x >= 0.5) & (x <= nx - 1.5)
			dist = np.sqrt((y - yy0) ** 2 + (x - xx0) ** 2)
			use = in_b & (dist >= float(r_h)) & (dist <= float(r_max))
			if np.any(use):
				iy = np.clip(np.rint(y).astype(np.int64), 0, ny - 1)
				ix = np.clip(np.rint(x).astype(np.int64), 0, nx - 1)
				s_vals.append(np.where(use, r_z[iy, ix], np.nan))
				s_pos.append(sgn * arc_len)
	if not s_vals:
		return np.zeros((ny, nx), dtype=np.float64)
	S = np.stack(s_vals, axis=0)
	M = S.shape[0]
	sp = np.array(s_pos, dtype=np.float64)
	fin = np.isfinite(S)
	cnt = np.sum(fin, axis=0)
	act = np.flatnonzero(cnt >= int(min_donors))
	if act.size == 0:
		return np.zeros((ny, nx), dtype=np.float64)
	# Exact masked median via +inf sort restricted strictly to eligible pixels
	Sa = S.reshape(M, -1)[:, act]
	fa = fin.reshape(M, -1)[:, act]
	ca = cnt.ravel()[act]
	idx_a = np.arange(act.size)
	lo_a = (ca - 1) // 2
	hi_a = ca // 2
	s_inf = np.where(fa, Sa, np.inf)
	s_inf.sort(axis=0)
	med_ok = 0.5 * (s_inf[lo_a, idx_a] + s_inf[hi_a, idx_a])
	sd_a = np.maximum(sd_2d.ravel()[act], 0.25)
	tw = np.where(fa, _tukey_weights(np.where(fa, (Sa - med_ok[None, :]) / sd_a[None, :], 0.0), c=tukey_c), 0.0)
	ws = np.exp(-0.5 * (sp / float(s_scale)) ** 2)[:, None]
	w = tw * ws
	sz = np.where(fa, Sa, 0.0)
	sn = (sp / float(r_max))[:, None]
	a00 = np.sum(w, axis=0)
	a01 = np.sum(w * sn, axis=0)
	a11 = np.sum(w * sn * sn, axis=0) + float(slope_ridge)
	b0 = np.sum(w * sz, axis=0)
	b1 = np.sum(w * sn * sz, axis=0)
	det = a00 * a11 - a01 * a01
	c0 = np.where((det > 1e-10) & (a00 > 1e-10), (a11 * b0 - a01 * b1) / np.maximum(det, 1e-12), 0.0)
	d_inf = np.where(fa, np.abs(Sa - med_ok[None, :]), np.inf)
	d_inf.sort(axis=0)
	mad_s = np.maximum(1.4826 * 0.5 * (d_inf[lo_a, idx_a] + d_inf[hi_a, idx_a]), sd_2d.ravel()[act])
	c0 = np.where(np.isfinite(c0) & (np.abs(c0 - med_ok) <= 2.5 * np.nan_to_num(mad_s, nan=1e6)), c0, med_ok)
	out = np.zeros(ny * nx, dtype=np.float64)
	out[act] = np.where(np.isfinite(c0), c0, 0.0)
	return out.reshape(ny, nx)


def fit_stage2_donut_streamline(
	R_in,
	sig2_3d,
	bad_3d,
	donor_ok_2d,
	eval_mask_2d,
	frames,
	mjd=None,
	r_h_t=5.0,
	sigma_t=3.5,
	sigma_g=1.0,
	clip_val=4.0,
	r_h=5.0,
	r_max=18.0,
	step=1.0,
	wc0=0.28,
	wc1=0.58,
	max_turn_deg=72.0,
	min_donors=6,
	tukey_c=5.5,
	slope_ridge=1.5,
	s_scale=12.0,
	n_passes=3,
	min_rel_gain=0.004,
	n_jobs=1,
):
	"""3D time-pooled hollow-donut blind-spot RK2 streamline Stage-2b arc cleaner with
	bilinear streamline sampling and Lipschitz-continuous thresholds."""
	frames = np.sort(np.asarray(frames, dtype=np.int64))
	B_out = np.zeros_like(R_in, dtype=np.float64)
	if len(frames) == 0:
		return B_out, dict(n_active_frames=0, med_gamma=0.0)
	sig_all = np.sqrt(np.maximum(np.nan_to_num(sig2_3d, nan=1.0), 0.25))
	work = np.asarray(R_in, dtype=np.float64).copy()
	mjd_a = np.asarray(mjd, dtype=np.float64) if mjd is not None else None
	k_donut = _donut_kernel_2d(float(r_h_t), float(sigma_t))
	ny, nx = R_in.shape[1:]
	yy0, xx0 = np.mgrid[0:ny, 0:nx].astype(np.float64)
	cos_lim = float(np.cos(np.radians(max_turn_deg)))
	n_steps = int(np.ceil(float(r_max) / float(step)))
	nw = max(1, int(n_jobs or 1))
	touched = set()
	gammas = []

	def _raw_tensor_components(fi):
		y = work[fi]
		ok = (~bad_3d[fi]) & donor_ok_2d & np.isfinite(y)
		if int(np.sum(ok)) < 50:
			z = np.zeros((ny, nx), dtype=np.float64)
			return z, z, z
		sm = _masked_gauss_2d(np.clip(np.nan_to_num(y / sig_all[fi], nan=0.0), -clip_val, clip_val), ok, sigma_g)
		gy, gx = np.gradient(sm)
		gy = np.where(ok, gy, 0.0)
		gx = np.where(ok, gx, 0.0)
		den = np.maximum(fftconvolve(ok.astype(np.float64), k_donut, mode='same'), 1e-8)
		return (
			fftconvolve(gy * gy, k_donut, mode='same') / den,
			fftconvolve(gx * gx, k_donut, mode='same') / den,
			fftconvolve(gy * gx, k_donut, mode='same') / den,
		)

	def _stream_pred_bilinear(R_2d, sd_2d, ok_2d, ty, tx, coh):
		ok = ok_2d & np.isfinite(R_2d)
		r_val = np.where(ok, R_2d, 0.0)
		ok_f = ok.astype(np.float64)
		s_vals, s_pos = [], []
		for sgn in (1.0, -1.0):
			y, x = yy0.copy(), xx0.copy()
			py_d, px_d = sgn * ty.copy(), sgn * tx.copy()
			ty0, tx0 = py_d.copy(), px_d.copy()
			alive = coh >= float(wc0)
			arc_len = 0.0
			for _ in range(n_steps):
				ym = y + 0.5 * step * py_d
				xm = x + 0.5 * step * px_d
				in_m = alive & (ym >= 0.5) & (ym <= ny - 1.5) & (xm >= 0.5) & (xm <= nx - 1.5)
				if not np.any(in_m):
					break
				tym = map_coordinates(ty, [ym, xm], order=1, mode='nearest')
				txm = map_coordinates(tx, [ym, xm], order=1, mode='nearest')
				flp = (tym * py_d + txm * px_d) < 0.0
				tym = np.where(flp, -tym, tym)
				txm = np.where(flp, -txm, txm)
				tn = np.sqrt(tym * tym + txm * txm)
				tym = np.where(tn > 1e-8, tym / np.maximum(tn, 1e-8), py_d)
				txm = np.where(tn > 1e-8, txm / np.maximum(tn, 1e-8), px_d)
				alive = in_m & ((tym * ty0 + txm * tx0) >= cos_lim)
				y = y + step * tym
				x = x + step * txm
				py_d, px_d = tym, txm
				arc_len += float(step)
				in_b = alive & (y >= 0.5) & (y <= ny - 1.5) & (x >= 0.5) & (x <= nx - 1.5)
				dist = np.sqrt((y - yy0) ** 2 + (x - xx0) ** 2)
				use = in_b & (dist >= float(r_h) + 0.75) & (dist <= float(r_max))
				if np.any(use):
					coords = [np.clip(y, 0.0, ny - 1.0), np.clip(x, 0.0, nx - 1.0)]
					m_int = np.where(use, map_coordinates(ok_f, coords, order=1, mode='constant', cval=0.0), 0.0)
					v_int = map_coordinates(r_val, coords, order=1, mode='constant', cval=0.0)
					good_s = m_int > 0.85
					s_vals.append(np.where(good_s, v_int / np.maximum(m_int, 0.85), np.nan))
					s_pos.append(sgn * arc_len)
		if not s_vals:
			return np.zeros((ny, nx), dtype=np.float64)
		S = np.stack(s_vals, axis=0)
		M = S.shape[0]
		sp = np.array(s_pos, dtype=np.float64)
		fin = np.isfinite(S)
		cnt = np.sum(fin, axis=0)
		act = np.flatnonzero(cnt >= int(min_donors))
		if act.size == 0:
			return np.zeros((ny, nx), dtype=np.float64)
		Sa = S.reshape(M, -1)[:, act]
		fa = fin.reshape(M, -1)[:, act]
		ca = cnt.ravel()[act]
		idx_a = np.arange(act.size)
		lo_a, hi_a = (ca - 1) // 2, ca // 2
		s_inf = np.where(fa, Sa, np.inf)
		s_inf.sort(axis=0)
		med_ok = 0.5 * (s_inf[lo_a, idx_a] + s_inf[hi_a, idx_a])
		sd_a = np.maximum(sd_2d.ravel()[act], 0.25)
		tw = np.where(fa, _tukey_weights(np.where(fa, (Sa - med_ok[None, :]) / sd_a[None, :], 0.0), c=tukey_c), 0.0)
		ws = np.exp(-0.5 * (sp / float(s_scale)) ** 2)[:, None]
		w = tw * ws
		sz = np.where(fa, Sa, 0.0)
		sn = (sp / float(r_max))[:, None]
		a00 = np.sum(w, axis=0)
		a01 = np.sum(w * sn, axis=0)
		a11 = np.sum(w * sn * sn, axis=0) + float(slope_ridge)
		b0 = np.sum(w * sz, axis=0)
		b1 = np.sum(w * sn * sz, axis=0)
		det = a00 * a11 - a01 * a01
		c0 = np.where((det > 1e-10) & (a00 > 1e-10), (a11 * b0 - a01 * b1) / np.maximum(det, 1e-12), med_ok)
		d_inf = np.where(fa, np.abs(Sa - med_ok[None, :]), np.inf)
		d_inf.sort(axis=0)
		mad_s = np.maximum(1.4826 * 0.5 * (d_inf[lo_a, idx_a] + d_inf[hi_a, idx_a]), sd_a)
		c0_smooth = med_ok + np.clip(np.nan_to_num(c0 - med_ok, nan=0.0), -2.5 * mad_s, 2.5 * mad_s)
		out = np.zeros(ny * nx, dtype=np.float64)
		out[act] = c0_smooth
		return out.reshape(ny, nx)

	active_frames = frames
	pos_map = {int(f): k for k, f in enumerate(frames)}
	sl_max_dt = 0.022
	if mjd_a is not None and len(frames) >= 2:
		dt_sl = np.diff(mjd_a[frames])
		pos_sl = dt_sl[np.isfinite(dt_sl) & (dt_sl > 0.0) & (dt_sl <= 0.10)]
		if len(pos_sl) > 0:
			sl_max_dt = min(max(0.022, 2.25 * float(np.median(pos_sl))), 0.09)

	for _ in range(int(n_passes)):
		if len(active_frames) == 0:
			break
		need_set = set()
		for fi in active_frames:
			ki = pos_map[int(fi)]
			for dk in (-2, -1, 0, 1, 2):
				kj = ki + dk
				if 0 <= kj < len(frames):
					need_set.add(int(frames[kj]))
		need_list = sorted(need_set)
		if nw > 1 and len(need_list) > 1:
			j_raw = Parallel(n_jobs=min(nw, len(need_list)), backend='threading')(
				delayed(_raw_tensor_components)(fi) for fi in need_list
			)
		else:
			j_raw = [_raw_tensor_components(fi) for fi in need_list]
		j_map = {fi: jr for fi, jr in zip(need_list, j_raw)}

		def _sl_one(fi):
			y = work[fi]
			ok = (~bad_3d[fi]) & donor_ok_2d & np.isfinite(y)
			ev = (~bad_3d[fi]) & eval_mask_2d & np.isfinite(y)
			if int(np.sum(ev)) < 150:
				return None
			ki = pos_map[int(fi)]
			jyy = np.zeros((ny, nx), dtype=np.float64)
			jxx = np.zeros((ny, nx), dtype=np.float64)
			jyx = np.zeros((ny, nx), dtype=np.float64)
			wt_sum = 0.0
			for dk, wk_t in ((-2, 0.35), (-1, 0.70), (0, 1.00), (1, 0.70), (2, 0.35)):
				kj = ki + dk
				if 0 <= kj < len(frames):
					fj = int(frames[kj])
					if dk != 0 and mjd_a is not None:
						if (not np.isfinite(mjd_a[fi])) or (not np.isfinite(mjd_a[fj])) or abs(float(mjd_a[fj] - mjd_a[fi])) > sl_max_dt:
							continue
					a_yy, a_xx, a_yx = j_map[fj]
					jyy += wk_t * a_yy
					jxx += wk_t * a_xx
					jyx += wk_t * a_yx
					wt_sum += wk_t
			jyy /= max(wt_sum, 1e-8)
			jxx /= max(wt_sum, 1e-8)
			jyx /= max(wt_sum, 1e-8)
			tr_j = jyy + jxx
			diff_j = jyy - jxx
			coh = np.clip(np.sqrt(diff_j * diff_j + 4.0 * jyx * jyx) / np.maximum(tr_j, 1e-12), 0.0, 1.0)
			th_t = 0.5 * np.arctan2(2.0 * jyx, jxx - jyy) + 0.5 * np.pi
			ty, tx = np.sin(th_t), np.cos(th_t)

			sig = sig_all[fi]
			vals = y[ev]
			mad = max(1.4826 * float(np.median(np.abs(vals - np.median(vals)))), 0.25)
			sd = np.maximum(sig, mad)
			p_raw = _stream_pred_bilinear(y, sd, ok, ty, tx, coh)
			wc = np.clip((coh - float(wc0)) / max(float(wc1) - float(wc0), 1e-6), 0.0, 1.0)
			p = p_raw * wc
			ye, pe, se, sde = y[ev], p[ev], sig[ev], sd[ev]
			l0 = float(np.mean(_tukey_loss(ye / sde, c=tukey_c)))
			iv = 1.0 / np.maximum(se * se, 0.0625)
			g = 0.8
			num, den = 0.0, 0.0
			for _ in range(3):
				tw = iv * _tukey_weights((ye - g * pe) / sde, c=tukey_c)
				den = float(np.sum(tw * pe * pe))
				num = float(np.sum(tw * pe * ye))
				if den <= 1e-10:
					g = 0.0
					break
				g = float(np.clip(num / den, 0.0, 1.0))
			snr_g = (num / np.sqrt(den)) if den > 1e-10 else 0.0
			if g > 0.0 and snr_g >= 3.8:
				l1 = float(np.mean(_tukey_loss((ye - g * pe) / sde, c=tukey_c)))
				rel_g = (l0 - l1) / max(l0, 1e-12)
				if rel_g >= float(min_rel_gain):
					g_eff = g * _smooth_step_ramp(rel_g, float(min_rel_gain), 1.8 * float(min_rel_gain)) * _smooth_step_ramp(snr_g, 3.8, 4.9)
					if g_eff > 1e-6:
						return (int(fi), g_eff * p, float(g_eff))
			return None

		if nw > 1 and len(active_frames) > 1:
			p_res = Parallel(n_jobs=min(nw, len(active_frames)), backend='threading')(
				delayed(_sl_one)(fi) for fi in active_frames
			)
		else:
			p_res = [_sl_one(fi) for fi in active_frames]
		next_active = []
		for item in p_res:
			if item is None:
				continue
			fi, sub, g = item
			y = work[fi]
			B_out[fi] = np.where(np.isfinite(y), B_out[fi] + sub, 0.0)
			work[fi] = np.where(np.isfinite(y), y - sub, np.nan)
			touched.add(fi)
			gammas.append(g)
			next_active.append(fi)
		if not next_active:
			break
		active_frames = np.asarray(next_active, dtype=np.int64)
	return B_out, dict(
		n_active_frames=len(touched),
		med_gamma=round(float(np.median(gammas)), 3) if gammas else 0.0,
	)


def _split_episodes_mjd(frames, mjd, max_gap_min=30.0, max_ep_min=150.0):
	"""Group sorted frame indices into contiguous episodes separated by > max_gap_min,
	also splitting stretches longer than max_ep_min so episode medians stay local."""
	idx = np.sort(np.asarray(frames, dtype=np.int64))
	if len(idx) == 0:
		return []
	eps = [[int(idx[0])]]
	for k in range(1, len(idx)):
		dt_m = (float(mjd[idx[k]]) - float(mjd[idx[k - 1]])) * 1440.0
		dur_m = (float(mjd[idx[k]]) - float(mjd[eps[-1][0]])) * 1440.0
		if not np.isfinite(dt_m) or dt_m > float(max_gap_min) or (max_ep_min is not None and dur_m > float(max_ep_min)):
			eps.append([int(idx[k])])
		else:
			eps[-1].append(int(idx[k]))
	return [np.asarray(e, dtype=np.int64) for e in eps]


def _fit_tukey_irls_basis(y, T_mat, sd, c=4.685, n_iter=5, ridge=1e-3,
						  min_snr=4.0, min_gain=0.004, max_norm=50.0):
	"""Noise-whitened Tukey-IRLS basis fit y ~= T_mat @ beta gated by Wald SNR and loss gain."""
	K = T_mat.shape[1]
	inv_s = 1.0 / np.maximum(sd, 1e-6)
	Tw = T_mat * inv_s[:, None]
	yw = y * inv_s
	Ht0 = Tw.T @ Tw + float(ridge) * np.eye(K)
	try:
		beta = np.linalg.solve(Ht0, Tw.T @ yw)
	except np.linalg.LinAlgError:
		return np.zeros(K, dtype=np.float64), False, 0.0, 0.0
	for _ in range(int(n_iter)):
		r = yw - Tw @ beta
		w = _tukey_weights(r, c=c)
		H = (Tw.T * w[None, :]) @ Tw + float(ridge) * np.eye(K)
		rhs = Tw.T @ (w * yw)
		try:
			beta = np.linalg.solve(H, rhs)
		except np.linalg.LinAlgError:
			return np.zeros(K, dtype=np.float64), False, 0.0, 0.0
	bn = float(np.linalg.norm(beta))
	if not np.isfinite(bn):
		return np.zeros(K, dtype=np.float64), False, 0.0, 0.0
	if bn > float(max_norm):
		beta = beta * (float(max_norm) / bn)
	r1 = yw - Tw @ beta
	w_f = _tukey_weights(r1, c=c)
	Hf = (Tw.T * w_f[None, :]) @ Tw
	snr = float(np.sqrt(max(float(beta @ (Hf @ beta)), 0.0)))
	l0 = float(np.mean(_tukey_loss(yw, c=c)))
	l1 = float(np.mean(_tukey_loss(r1, c=c)))
	gain = (l0 - l1) / max(l0, 1e-12)
	ok = (snr >= float(min_snr)) and (gain >= float(min_gain))
	return (beta if ok else np.zeros(K, dtype=np.float64)), ok, snr, gain


def _split_overlapping_episodes_mjd(frames, mjd, max_gap_min=30.0, max_ep_min=150.0, min_ep_frames=6):
	"""Split sorted frame indices at gaps > max_gap_min, then cover long contiguous stretches
	with 50%-overlapping windows of width max_ep_min with zero orphaned trailing peak frames."""
	idx = np.sort(np.asarray(frames, dtype=np.int64))
	if len(idx) == 0:
		return []
	runs = [[int(idx[0])]]
	for k in range(1, len(idx)):
		dt_m = (float(mjd[idx[k]]) - float(mjd[idx[k - 1]])) * 1440.0
		if not np.isfinite(dt_m) or dt_m > float(max_gap_min):
			runs.append([int(idx[k])])
		else:
			runs[-1].append(int(idx[k]))

	min_f = max(int(min_ep_frames), 4)
	eps = []
	for run in runs:
		r_arr = np.asarray(run, dtype=np.int64)
		t0, t1 = float(mjd[r_arr[0]]), float(mjd[r_arr[-1]])
		dur_m = (t1 - t0) * 1440.0
		if max_ep_min is None or dur_m <= float(max_ep_min) * 1.20 or len(r_arr) <= max(12, 2 * min_f):
			eps.append(r_arr)
			continue
		w_d = float(max_ep_min) / 1440.0
		s_d = 0.5 * w_d
		cur = t0
		run_eps = []
		while cur < t1 - 1e-9:
			if (t1 - cur) <= 1.25 * w_d:
				sub = r_arr[mjd[r_arr] >= cur - 1e-9]
				if len(sub) >= min_f:
					run_eps.append(sub)
				elif run_eps:
					run_eps[-1] = np.unique(np.concatenate([run_eps[-1], sub]))
				else:
					run_eps.append(sub)
				break
			sub = r_arr[(mjd[r_arr] >= cur - 1e-9) & (mjd[r_arr] <= cur + w_d + 1e-9)]
			if len(sub) >= min_f:
				run_eps.append(sub)
			cur += s_d
		eps.extend(run_eps)
	return eps


def _tile_hann_windows_1d(n, tile_w=54, stride=36):
	"""Overlapping 1D Hann windows with positive boundary support."""
	if n <= int(tile_w) + 6:
		return [(0, n, np.ones(n, dtype=np.float64))]
	starts = list(range(0, max(1, n - tile_w + 1), stride))
	if starts[-1] + tile_w < n:
		starts.append(max(0, n - tile_w))
	starts = sorted(set(starts))
	wins = []
	for s in starts:
		e = min(n, s + tile_w)
		L = e - s
		u = (np.arange(L, dtype=np.float64) + 0.5) / float(L)
		w = 0.5 - 0.5 * np.cos(2.0 * np.pi * u)
		if s == 0:
			w[:L // 2] = 1.0
		if e == n:
			w[L // 2:] = 1.0
		wins.append((s, e, np.maximum(w, 0.05)))
	return wins


def _split_contiguous_runs_mjd(frames, mjd, max_gap_min=45.0, min_run_frames=6):
	"""Split sorted frame indices strictly at real time gaps > max_gap_min."""
	idx = np.sort(np.asarray(frames, dtype=np.int64))
	if len(idx) == 0:
		return []
	runs = [[int(idx[0])]]
	for k in range(1, len(idx)):
		dt_m = (float(mjd[idx[k]]) - float(mjd[idx[k - 1]])) * 1440.0
		if (not np.isfinite(dt_m)) or dt_m > float(max_gap_min):
			runs.append([int(idx[k])])
		else:
			runs[-1].append(int(idx[k]))
	return [np.asarray(r, dtype=np.int64) for r in runs if len(r) >= int(min_run_frames)]


def _estimate_inter_orbit_sky_shift_2d(target_2d, donor_2d, mask_2d, max_shift=8):
	"""Estimate inter-orbit optical sky-pattern translation `(dy, dx)` on valid sky pixels."""
	ok = mask_2d & np.isfinite(target_2d) & np.isfinite(donor_2d)
	if int(np.sum(ok)) < 300:
		return 0.0, 0.0, 0.0, 0.0

	def _prep(img):
		v = img[ok]
		med = float(np.median(v))
		mad = max(1.4826 * float(np.median(np.abs(v - med))), 0.25)
		z = np.clip((np.where(ok, img, med) - med) / mad, -5.0, 5.0)
		sm = _masked_gauss_2d(z, ok, 1.4)
		sm_med = float(np.median(sm[ok]))
		return np.where(ok, sm - sm_med, 0.0)

	t_s = _prep(target_2d)
	d_s = _prep(donor_2d)
	if float(np.linalg.norm(t_s[ok])) < 1e-6 or float(np.linalg.norm(d_s[ok])) < 1e-6:
		return 0.0, 0.0, 0.0, 0.0

	ny, nx = target_2d.shape
	ms = int(max_shift)
	scores = np.full((2 * ms + 1, 2 * ms + 1), -1.0, dtype=np.float64)
	for iy_i, dy in enumerate(range(-ms, ms + 1)):
		y0t, y1t = max(0, dy), min(ny, ny + dy)
		y0d, y1d = y0t - dy, y1t - dy
		for ix_i, dx in enumerate(range(-ms, ms + 1)):
			x0t, x1t = max(0, dx), min(nx, nx + dx)
			x0d, x1d = x0t - dx, x1t - dx
			m_sub = ok[y0t:y1t, x0t:x1t] & ok[y0d:y1d, x0d:x1d]
			if int(np.sum(m_sub)) < 250:
				continue
			ts = t_s[y0t:y1t, x0t:x1t][m_sub]
			ds = d_s[y0d:y1d, x0d:x1d][m_sub]
			ts = ts - np.mean(ts)
			ds = ds - np.mean(ds)
			den = float(np.linalg.norm(ts) * np.linalg.norm(ds))
			if den > 1e-8:
				scores[iy_i, ix_i] = float(np.dot(ts, ds) / den)

	c00 = float(scores[ms, ms])
	iy, ix = np.unravel_index(int(np.argmax(scores)), scores.shape)
	c_best = float(scores[iy, ix])
	if c_best < 0.45 or (c_best - c00) < 0.012:
		return 0.0, 0.0, c00, c_best

	dy_f, dx_f = float(iy - ms), float(ix - ms)
	if 0 < iy < 2 * ms and scores[iy - 1, ix] > -0.5 and scores[iy + 1, ix] > -0.5:
		den = scores[iy - 1, ix] - 2.0 * scores[iy, ix] + scores[iy + 1, ix]
		if den < -1e-8:
			dy_f += float(np.clip(0.5 * (scores[iy - 1, ix] - scores[iy + 1, ix]) / den, -0.5, 0.5))
	if 0 < ix < 2 * ms and scores[iy, ix - 1] > -0.5 and scores[iy, ix + 1] > -0.5:
		den = scores[iy, ix - 1] - 2.0 * scores[iy, ix] + scores[iy, ix + 1]
		if den < -1e-8:
			dx_f += float(np.clip(0.5 * (scores[iy, ix - 1] - scores[iy, ix + 1]) / den, -0.5, 0.5))
	return dy_f, dx_f, c00, c_best


def fit_stage2_orbit_svd(
	R_in,
	sig2_3d,
	bad_3d,
	eval_mask_2d,
	mjd,
	sky_1d,
	frames,
	svd_k=6,
	local_win=18,
	max_shift_px=8,
	min_dmjd=6.0,
	orb_dmjd_lo=11.5,
	orb_dmjd_hi=15.0,
	max_gap_min=45.0,
	max_ep_min=150.0,
	min_ep_frames=6,
	tukey_c=4.685,
	min_snr=4.0,
	min_gain=0.004,
	ridge=1e-3,
	max_norm=50.0,
	blind_r_h=6.0,
	block_sz=6,
	quad_refine=True,
	donor_ok_2d=None,
	hunted_3d=None,
	full_cube=None,
	full_mjd=None,
	full_sky_1d=None,
	full_valid_f=None,
	hi_global_idx=None,
	intra_orbit_fallback=True,
	intra_guard_days=0.375,
):
	"""Phase-local, translation-aware, block leave-disk-out (`r < 6.0 px`) other-orbit SVD
	Stage-2c cleaner with sign-invariant checkerboard donor selection and long-episode
	(`|t'-t| >= 9.0 h`) bracketing-shoulder point-source-masked intra-orbit SVD refinement."""
	frames = np.sort(np.asarray(frames, dtype=np.int64))
	B_out = np.zeros_like(R_in, dtype=np.float64)
	empty_d = dict(
		n_active_frames=0, n_intra_frames=0, n_episodes=0,
		med_gain=0.0, med_snr=0.0, matched_pairs=[],
	)
	if mjd is None or sky_1d is None or len(frames) < int(min_ep_frames):
		return B_out, empty_d
	mjd_a = np.asarray(mjd, dtype=np.float64)
	sky_a = np.asarray(sky_1d, dtype=np.float64)

	runs = _split_contiguous_runs_mjd(frames, mjd_a, max_gap_min=max_gap_min, min_run_frames=min_ep_frames)
	if len(runs) == 0:
		return B_out, dict(empty_d, n_episodes=0)

	ny, nx = R_in.shape[1:]
	N_pix = ny * nx
	bad_a = np.asarray(bad_3d, dtype=bool)
	ev_base = np.asarray(eval_mask_2d, dtype=bool)
	don_base = np.asarray(donor_ok_2d, dtype=bool) if donor_ok_2d is not None else ev_base
	hnt_a = np.asarray(hunted_3d, dtype=bool) if hunted_3d is not None else None
	sig_all = np.sqrt(np.maximum(np.nan_to_num(sig2_3d, nan=1.0), 0.25))

	yy, xx = np.mgrid[:ny, :nx]
	chk_a = (((yy + xx) % 2) == 0) & ev_base
	chk_b = (((yy + xx) % 2) == 1) & ev_base
	bsz = max(1, int(block_sz))
	rh2 = float(blind_r_h) ** 2
	blks = []
	for by0 in range(0, ny, bsz):
		by1 = min(ny, by0 + bsz)
		cy_b = 0.5 * (by0 + by1 - 1.0)
		for bx0 in range(0, nx, bsz):
			bx1 = min(nx, bx0 + bsz)
			cx_b = 0.5 * (bx0 + bx1 - 1.0)
			blks.append((slice(by0, by1), slice(bx0, bx1), (((yy - cy_b) ** 2 + (xx - cx_b) ** 2) < rh2).ravel()))

	quads = []
	if quad_refine and ny >= 48 and nx >= 48:
		wy_l = _tile_hann_windows_1d(ny, tile_w=54, stride=36)
		wx_l = _tile_hann_windows_1d(nx, tile_w=54, stride=36)
		for (y0, y1, wy) in wy_l:
			for (x0, x1, wx) in wx_l:
				qh, qw = y1 - y0, x1 - x0
				yq, xq = np.mgrid[:qh, :qw]
				qblks = []
				for by0 in range(0, qh, bsz):
					by1 = min(qh, by0 + bsz)
					cy_b = 0.5 * (by0 + by1 - 1.0)
					for bx0 in range(0, qw, bsz):
						bx1 = min(qw, bx0 + bsz)
						cx_b = 0.5 * (bx0 + bx1 - 1.0)
						qblks.append((slice(by0, by1), slice(bx0, bx1), (((yq - cy_b) ** 2 + (xq - cx_b) ** 2) < rh2).ravel()))
				quads.append((y0, y1, x0, x1, wy[:, None] * wx[None, :], qblks))

	def _lp_sky_vec(img2d):
		ok = ev_base & np.isfinite(img2d)
		if int(np.sum(ok)) < 80:
			return np.zeros(int(np.sum(ev_base)), dtype=np.float32)
		v = img2d[ok]
		med = float(np.median(v))
		mad = max(1.4826 * float(np.median(np.abs(v - med))), 0.25)
		zc = np.where(ok, np.clip((img2d - med) / mad, -5.0, 5.0), 0.0)
		sm = _masked_gauss_2d(zc, ok, 2.5)[ev_base]
		sm = sm - float(np.mean(sm))
		nrm = float(np.linalg.norm(sm))
		return (sm / nrm).astype(np.float32) if nrm > 1e-8 else np.zeros(len(sm), dtype=np.float32)

	run_meta = []
	for rid, e in enumerate(runs):
		mv = np.isfinite(mjd_a[e]) & np.isfinite(sky_a[e])
		if int(np.sum(mv)) < int(min_ep_frames):
			continue
		t_e = mjd_a[e[mv]]
		sky_e = sky_a[e[mv]]
		hi_mask = sky_e >= np.percentile(sky_e, 40.0) if len(sky_e) >= 10 else np.ones(len(sky_e), dtype=bool)
		t_h, s_h = t_e[hi_mask], sky_e[hi_mask]
		slope = float(np.polyfit((t_h - t_h[0]) * 24.0, s_h, 1)[0]) if (len(s_h) >= 4 and np.ptp(t_h) > 1e-6) else 0.0
		dt_arr = np.diff(t_e) * 86400.0
		dt_med_s = float(np.median(dt_arr[dt_arr > 0])) if np.any(dt_arr > 0) else 200.0

		R_e = np.where((~bad_a[e]) & np.isfinite(R_in[e]), R_in[e], np.nan)
		n_e = len(e)
		if n_e >= 16:
			n_lo_e = max(8, n_e // 2)
		else:
			n_lo_e = max(2, min(n_e // 3, max(2, n_e - 3)))
		q_ord = np.argsort(np.nan_to_num(sky_a[e], nan=1e18))[:n_lo_e]
		R_ref_sub = R_e[q_ord]
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			ctr_low = np.nanmedian(R_ref_sub, axis=0)
			ctr_full = np.nanmedian(R_e, axis=0)
		ctr_low = np.where(np.isfinite(ctr_low), ctr_low, np.nan_to_num(ctr_full, nan=0.0))
		sig_med_e = np.maximum(np.nanmedian(sig_all[e], axis=(1, 2)), 0.5)
		R_zm = np.nan_to_num(R_e - ctr_low[None, :, :], nan=0.0)
		lp_vecs = np.array([_lp_sky_vec(R_zm[j]) for j in range(n_e)], dtype=np.float32)

		run_meta.append(dict(
			run_id=rid,
			frames=e,
			mjd_med=float(np.median(t_e)),
			mjd_span=float(np.max(t_e) - np.min(t_e)),
			mjd_vec=mjd_a[e].copy(),
			dt_med_s=dt_med_s,
			slope=slope,
			sign=1 if slope >= 0.0 else -1,
			sky_med=float(np.median(sky_e)),
			sky_max=float(np.max(sky_e)),
			sky_vec=np.maximum(np.nan_to_num(sky_a[e], nan=1.0), 1.0),
			R_e=R_e,
			ctr_low=ctr_low,
			R_zm_sky=R_zm,
			lp_vecs=lp_vecs,
			sig_med=sig_med_e,
		))

	if len(run_meta) == 0:
		return B_out, empty_d

	has_inter_orbit = len(run_meta) >= 2 and any(
		abs(a['mjd_med'] - b['mjd_med']) >= float(min_dmjd) for a in run_meta for b in run_meta
	)
	has_intra_cand = bool(intra_orbit_fallback) and any(
		rm['mjd_span'] >= 2.0 * float(intra_guard_days) and len(rm['frames']) >= max(16, 2 * int(min_ep_frames))
		for rm in run_meta
	)
	if (not has_inter_orbit) and (not has_intra_cand):
		return B_out, dict(empty_d, n_episodes=len(run_meta))

	gains, snrs, pairs, shifts_used = [], [], [], []
	n_act = 0
	n_intra = 0
	n_qref = 0

	def _checkerboard_subspace_gain(med_t_2d, d_cand, dy_c, dx_c):
		"""Sign-invariant held-out checkerboard Tukey gain of candidate donor's top-sky rank-K basis."""
		ma = chk_a & np.isfinite(med_t_2d)
		mb = chk_b & np.isfinite(med_t_2d)
		if int(np.sum(ma)) < 80 or int(np.sum(mb)) < 80:
			return 0.0
		n_dc = len(d_cand['frames'])
		n_top = max(3, min(18, max(n_dc // 2, min(n_dc, 8))))
		top_i = np.argsort(d_cand['sky_vec'])[-n_top:]
		X_d = (d_cand['R_zm_sky'][top_i] / d_cand['sig_med'][top_i, None, None]).reshape(len(top_i), N_pix)
		try:
			_, s_d, vt_d = np.linalg.svd(X_d, full_matrices=False)
		except np.linalg.LinAlgError:
			return 0.0
		kc = min(4, max(1, len(top_i) - 1), vt_d.shape[0])
		cols = [vt_d[m] for m in range(kc) if s_d[m] > 1e-6]
		if not cols:
			return 0.0
		if np.hypot(dy_c, dx_c) >= 0.35:
			c0_sh = nd_shift(_masked_gauss_2d(cols[0].reshape(ny, nx), ev_base, 1.4), [dy_c, dx_c], order=1, mode='nearest').ravel()
			if float(np.linalg.norm(c0_sh)) > 1e-6:
				cols.append(c0_sh)
		U_c, _ = np.linalg.qr(np.column_stack(cols), mode='reduced')
		ya = med_t_2d[ma]
		yb = med_t_2d[mb]
		mad_t = max(1.4826 * float(np.median(np.abs(ya - np.median(ya)))), 0.25)
		sc_a = mad_t * np.sqrt(float(len(ya)))
		Ta = U_c[ma.ravel(), :] * sc_a
		Tb = U_c[mb.ravel(), :] * sc_a
		ba, act_a, _, _ = _fit_tukey_irls_basis(
			ya, Ta, np.full(len(ya), mad_t), c=tukey_c, n_iter=3, ridge=1e-2,
			min_snr=2.0, min_gain=0.001, max_norm=max_norm,
		)
		if not act_a:
			return 0.0
		l0_b = float(np.mean(_tukey_loss(yb / mad_t, c=tukey_c)))
		l1_b = float(np.mean(_tukey_loss((yb - Tb @ ba) / mad_t, c=tukey_c)))
		return float((l0_b - l1_b) / max(l0_b, 1e-12))

	def _project_blind_blocks(y2d, ev, sd, U, c_tuk, reg_val, min_s, min_g, n_win_cand=1):
		n_ev = int(np.sum(ev))
		K_m = U.shape[1]
		y = y2d[ev]
		scale_f = float(np.median(sd)) * np.sqrt(float(n_ev))
		ev_flat = ev.ravel()
		T_flux = U[ev_flat, :] * scale_f
		beta0, act0, _, _ = _fit_tukey_irls_basis(
			y, T_flux, sd, c=max(float(c_tuk), 9.0), n_iter=3, ridge=reg_val,
			min_snr=0.5 * min_s, min_gain=0.25 * min_g, max_norm=max_norm,
		)
		reg_I = float(reg_val) * np.eye(K_m)
		inv_s0 = 1.0 / np.maximum(sd, 1e-6)
		Tw = T_flux * inv_s0[:, None]
		yw = y * inv_s0
		beta = beta0.copy() if act0 else np.zeros(K_m, dtype=np.float64)
		if not act0:
			try:
				beta = np.linalg.solve(Tw.T @ Tw + reg_I, Tw.T @ yw)
			except np.linalg.LinAlgError:
				return None, 0.0, 0.0
		p0_scale = np.abs(T_flux @ beta)
		sd_het = np.sqrt(sd * sd + (0.08 * p0_scale) ** 2)
		inv_s = 1.0 / np.maximum(sd_het, 1e-6)
		Tw = T_flux * inv_s[:, None]
		yw = y * inv_s
		for _ in range(4):
			wf = _tukey_weights(yw - Tw @ beta, c=c_tuk)
			try:
				beta = np.linalg.solve((Tw.T * wf[None, :]) @ Tw + reg_I, Tw.T @ (wf * yw))
			except np.linalg.LinAlgError:
				return None, 0.0, 0.0
		bn = float(np.linalg.norm(beta))
		if not np.isfinite(bn):
			return None, 0.0, 0.0
		if bn > float(max_norm):
			beta = beta * (float(max_norm) / bn)
		r1 = yw - Tw @ beta
		wf = _tukey_weights(r1, c=c_tuk)
		Hf = (Tw.T * wf[None, :]) @ Tw
		snr = float(np.sqrt(max(float(beta @ (Hf @ beta)), 0.0)))
		win_pen = float(np.sqrt(2.0 * np.log(float(n_win_cand)))) if int(n_win_cand) > 1 else 0.0
		eff_min_s = max(float(min_s), float(np.sqrt(K_m)) + 3.0 + win_pen)
		eff_min_g = max(float(min_g), 3.5 * float(K_m) / max(float(n_ev), 1.0))
		l0 = float(np.mean(_tukey_loss(yw, c=c_tuk)))
		l1 = float(np.mean(_tukey_loss(r1, c=c_tuk)))
		gain = (l0 - l1) / max(l0, 1e-12)
		if snr < eff_min_s or gain < eff_min_g:
			return None, snr, gain

		g_ramp = _smooth_step_ramp(gain, 0.75 * eff_min_g, 1.5 * eff_min_g) * _smooth_step_ramp(snr, 0.90 * eff_min_s, 1.25 * eff_min_s)
		Tw_w = Tw * wf[:, None]
		H_full = Tw.T @ Tw_w + reg_I
		rhs_full = Tw.T @ (wf * yw)

		Tw_all = np.zeros((N_pix, K_m), dtype=np.float64)
		Tww_all = np.zeros((N_pix, K_m), dtype=np.float64)
		wyw_all = np.zeros(N_pix, dtype=np.float64)
		Tw_all[ev_flat] = Tw
		Tww_all[ev_flat] = Tw_w
		wyw_all[ev_flat] = wf * yw

		pred_2d = np.empty((ny, nx), dtype=np.float64)
		U_3d = (U * scale_f).reshape(ny, nx, K_m)
		for (bys, bxs, excl_flat) in blks:
			n_rem = n_ev - int(np.sum(ev_flat & excl_flat))
			if n_rem < max(40, K_m + 4):
				b_blk = beta
			else:
				Tw_d = Tw_all[excl_flat]
				H_sub = H_full - (Tw_d.T @ Tww_all[excl_flat])
				rhs_sub = rhs_full - (Tw_d.T @ wyw_all[excl_flat])
				try:
					b_blk = np.linalg.solve(H_sub, rhs_sub)
					bn_b = float(np.linalg.norm(b_blk))
					if not np.isfinite(bn_b):
						b_blk = beta
					elif bn_b > float(max_norm):
						b_blk = b_blk * (float(max_norm) / bn_b)
				except np.linalg.LinAlgError:
					b_blk = beta
			pred_2d[bys, bxs] = g_ramp * (U_3d[bys, bxs, :] @ b_blk)
		return pred_2d, snr, gain

	def _quad_modulate(y2d, ev, sd2d, sd_ev, mad_f, pred_2d):
		nonlocal n_qref
		r2d = y2d - pred_2d
		p_sm = gaussian_filter(pred_2d, 1.0)
		gpy, gpx = np.gradient(p_sm)
		dp_acc = np.zeros((ny, nx), dtype=np.float64)
		dw_acc = np.zeros((ny, nx), dtype=np.float64)
		any_q = False
		for (y0, y1, x0, x1, w2d_q, qblks) in quads:
			ev_q = ev[y0:y1, x0:x1]
			n_eq = int(np.sum(ev_q))
			if n_eq < 120:
				dw_acc[y0:y1, x0:x1] += w2d_q
				continue
			rq_v = r2d[y0:y1, x0:x1][ev_q]
			p_abs_q = np.abs(pred_2d[y0:y1, x0:x1][ev_q])
			mad_q = max(1.4826 * float(np.median(np.abs(rq_v - np.median(rq_v)))), 0.6 * mad_f, 0.25)
			sd_q = np.sqrt(np.maximum(sd2d[y0:y1, x0:x1][ev_q], mad_q) ** 2 + (0.10 * p_abs_q) ** 2)
			B3 = np.stack([pred_2d[y0:y1, x0:x1], gpy[y0:y1, x0:x1], gpx[y0:y1, x0:x1]], axis=-1)
			qh, qw = y1 - y0, x1 - x0
			B3_f = B3.reshape(qh * qw, 3)
			cnorms = np.maximum(np.linalg.norm(B3_f[ev_q.ravel()], axis=0), 1e-6)
			Uq = B3_f / cnorms[None, :]
			scale_q = float(np.median(sd_q)) * np.sqrt(float(n_eq))
			Tq_ev = Uq[ev_q.ravel(), :] * scale_q
			bq, act_q, snr_q, gain_q = _fit_tukey_irls_basis(
				rq_v, Tq_ev, sd_q, c=max(tukey_c, 6.5), ridge=1e-2,
				min_snr=5.5, min_gain=0.015, max_norm=20.0,
			)
			if not act_q:
				dw_acc[y0:y1, x0:x1] += w2d_q
				continue
			qramp = _smooth_step_ramp(gain_q, 0.015, 0.030) * _smooth_step_ramp(snr_q, 5.5, 7.5)
			inv_sq = 1.0 / np.maximum(sd_q, 1e-6)
			Twq = Tq_ev * inv_sq[:, None]
			ywq = rq_v * inv_sq
			wfq = _tukey_weights(ywq - Twq @ bq, c=max(tukey_c, 6.5))
			Twq_w = Twq * wfq[:, None]
			Hq = Twq.T @ Twq_w + 1e-2 * np.eye(3)
			rhsq = Twq.T @ (wfq * ywq)

			Nq = qh * qw
			evq_flat = ev_q.ravel()
			Twa = np.zeros((Nq, 3), dtype=np.float64)
			Twwa = np.zeros((Nq, 3), dtype=np.float64)
			wywa = np.zeros(Nq, dtype=np.float64)
			Twa[evq_flat] = Twq
			Twwa[evq_flat] = Twq_w
			wywa[evq_flat] = wfq * ywq
			Uq_3d = (Uq * scale_q).reshape(qh, qw, 3)
			dp_q = np.empty((qh, qw), dtype=np.float64)
			for (bys, bxs, exf) in qblks:
				Twd = Twa[exf]
				Hs = Hq - (Twd.T @ Twwa[exf])
				rs = rhsq - (Twd.T @ wywa[exf])
				try:
					bb = np.linalg.solve(Hs, rs)
				except np.linalg.LinAlgError:
					bb = bq
				dp_q[bys, bxs] = qramp * (Uq_3d[bys, bxs, :] @ bb)
			dp_acc[y0:y1, x0:x1] += w2d_q * dp_q
			dw_acc[y0:y1, x0:x1] += w2d_q
			any_q = True
		if any_q:
			dp_2d = np.where(dw_acc > 1e-8, dp_acc / np.maximum(dw_acc, 1e-8), 0.0)
			yv = y2d[ev]
			l_pre = float(np.mean(_tukey_loss((yv - pred_2d[ev]) / sd_ev, c=tukey_c)))
			l_post = float(np.mean(_tukey_loss((yv - pred_2d[ev] - dp_2d[ev]) / sd_ev, c=tukey_c)))
			if l_post < l_pre:
				n_qref += 1
				return pred_2d + dp_2d
		return pred_2d

	ep_window_d = max(float(max_ep_min), 120.0) / 1440.0 if max_ep_min is not None else (160.0 / 1440.0)
	yr_d4, xr_d4 = np.ogrid[-4:5, -4:5]
	disk4 = (xr_d4 * xr_d4 + yr_d4 * yr_d4) <= 16

	for rm in run_meta:
		cands = [d for d in run_meta if abs(d['mjd_med'] - rm['mjd_med']) >= float(min_dmjd)]
		matched_inter = False
		if cands:
			orb_cands = [d for d in cands if float(orb_dmjd_lo) <= abs(d['mjd_med'] - rm['mjd_med']) <= float(orb_dmjd_hi)]
			used_fallback_dmjd = len(orb_cands) == 0
			c_pool = orb_cands if orb_cands else cands
			same_sign = [d for d in c_pool if d['sign'] == rm['sign']]
			if same_sign:
				pool = same_sign
			else:
				pool = [d for d in c_pool if not (abs(rm['slope']) > 150.0 and abs(d['slope']) > 150.0 and (rm['slope'] * d['slope'] < 0.0))]

			if pool:
				donor = min(pool, key=lambda d: abs(d['sky_max'] - rm['sky_max']) * 0.25 + abs(d['sky_med'] - rm['sky_med']))
				n_rm = len(rm['frames'])
				n_dc = len(donor['frames'])
				top_t = np.argsort(rm['sky_vec'])[-min(15, n_rm):]
				top_d = np.argsort(donor['sky_vec'])[-min(15, n_dc):]
				med_t_hi = np.median(rm['R_zm_sky'][top_t], axis=0)
				med_d_hi = np.median(donor['R_zm_sky'][top_d], axis=0)
				if int(max_shift_px) > 0:
					dy_opt, dx_opt, c00, c_sh = _estimate_inter_orbit_sky_shift_2d(med_t_hi, med_d_hi, ev_base, max_shift=max_shift_px)
				else:
					dy_opt, dx_opt, c00, c_sh = 0.0, 0.0, 0.0, 0.0
				if used_fallback_dmjd:
					g_chk_fb = _checkerboard_subspace_gain(med_t_hi, donor, dy_opt, dx_opt)
					matched_inter = g_chk_fb >= 0.04
				else:
					matched_inter = True

		n_inter_ep = 0
		if matched_inter:
			pairs.append((int(rm['run_id']), int(donor['run_id']), round(abs(donor['mjd_med'] - rm['mjd_med']), 2)))
			has_opt_shift = (np.hypot(dy_opt, dx_opt) >= 0.35)
			shifts_used.append((int(rm['run_id']), int(donor['run_id']), round(dy_opt, 2), round(dx_opt, 2), round(c00, 3), round(c_sh, 3)))

			log_sky_d = np.log(donor['sky_vec'])
			n_don_tot = len(donor['frames'])
			w_loc = min(int(local_win), n_don_tot)
			svd_win_cache = {}

			def _get_dual_basis(target_sky_val):
				ls_t = float(np.log(max(target_sky_val, 1.0)))
				d_idx = np.sort(np.argsort(np.abs(log_sky_d - ls_t))[:w_loc])
				key = tuple(d_idx.tolist())
				if key in svd_win_cache:
					return svd_win_cache[key]
				t_mid_d = float(np.nanmedian(donor['mjd_vec'][d_idx]))
				near_d = np.flatnonzero(np.abs(donor['mjd_vec'] - t_mid_d) <= ep_window_d)
				if len(near_d) < min(12, n_don_tot):
					near_d = np.arange(n_don_tot)
				n_qn = max(6, len(near_d) // 2) if len(near_d) >= 16 else max(2, min(len(near_d) // 3, max(2, len(near_d) - 3)))
				q_near = near_d[np.argsort(donor['sky_vec'][near_d])[:n_qn]]
				with warnings.catch_warnings():
					warnings.simplefilter('ignore', RuntimeWarning)
					ctr_loc = np.nanmedian(donor['R_e'][q_near], axis=0)
				ctr_eff = np.where(np.isfinite(ctr_loc), ctr_loc, donor['ctr_low'])
				R_sub0 = np.nan_to_num(donor['R_e'][d_idx] - ctr_eff[None, :, :], nan=0.0)

				w_snr = 1.0 / donor['sig_med'][d_idx, None, None]
				X0 = (R_sub0 * w_snr).reshape(len(d_idx), N_pix)
				try:
					_, s0, vt0 = np.linalg.svd(X0, full_matrices=False)
				except np.linalg.LinAlgError:
					svd_win_cache[key] = None
					return None
				k_cap = min(int(svd_k), 3) if (len(d_idx) <= 14 or donor['dt_med_s'] >= 400.0) else int(svd_k)
				k0 = min(k_cap, max(1, len(d_idx) - 2), vt0.shape[0])
				cols = [vt0[m] for m in range(k0) if s0[m] > 1e-6]
				if not cols:
					svd_win_cache[key] = None
					return None
				if has_opt_shift and len(d_idx) >= 8:
					R_sh_sub = np.empty_like(R_sub0)
					for j in range(len(d_idx)):
						sky_sm = _masked_gauss_2d(R_sub0[j], ev_base, 1.4)
						R_sh_sub[j] = nd_shift(sky_sm, [dy_opt, dx_opt], order=1, mode='nearest')
					Xsh = (R_sh_sub * w_snr).reshape(len(d_idx), N_pix)
					try:
						_, ssh, vtsh = np.linalg.svd(Xsh, full_matrices=False)
						k_sh = min(3, max(1, len(d_idx) - k0 - 2), vtsh.shape[0])
						for m in range(k_sh):
							if ssh[m] > 1e-6:
								cols.append(vtsh[m])
					except np.linalg.LinAlgError:
						pass
				Q, _ = np.linalg.qr(np.column_stack(cols), mode='reduced')
				svd_win_cache[key] = Q
				return Q

			for li_t, fi in enumerate(rm['frames']):
				y2d = R_in[fi]
				sd2d = sig_all[fi]
				ev = (~bad_a[fi]) & ev_base & np.isfinite(y2d) & np.isfinite(sd2d)
				if int(np.sum(ev)) < 150:
					continue
				U = _get_dual_basis(float(rm['sky_vec'][li_t]))
				if U is None:
					continue
				y_ev_cur = y2d[ev]
				mad_f = max(1.4826 * float(np.median(np.abs(y_ev_cur - np.median(y_ev_cur)))), 0.25)
				sd_ev = np.maximum(sd2d[ev], mad_f)

				pred_2d, snr, gain = _project_blind_blocks(y2d, ev, sd_ev, U, tukey_c, ridge, min_snr, min_gain)
				if pred_2d is None:
					continue
				if quads and float(rm['sky_vec'][li_t]) > 1500.0:
					pred_2d = _quad_modulate(y2d, ev, sd2d, sd_ev, mad_f, pred_2d)

				B_out[fi] = np.where((~bad_a[fi]) & np.isfinite(y2d), pred_2d, 0.0)
				gains.append(gain)
				snrs.append(snr)
				n_act += 1
				n_inter_ep += 1

		# Intra-orbit long-episode template + spatial-gradient + quadrant-modulated refinement
		# (`mjd_span >= 2 * intra_guard_days = 18.0 hr`, `|t' - t| >= intra_guard_days = 9.0 hr`)
		# so every frame in the episode has distant donors without mid-episode step edges.
		if (not intra_orbit_fallback) or rm['mjd_span'] < 2.0 * float(intra_guard_days):
			continue
		e_loc = rm['frames']
		n_e = len(e_loc)
		if n_e < max(16, 2 * int(min_ep_frames)):
			continue
		inter_frac = float(n_inter_ep) / max(float(n_e), 1.0)

		R_rem_e = np.where((~bad_a[e_loc]) & np.isfinite(R_in[e_loc]), R_in[e_loc] - B_out[e_loc], np.nan)
		n_lo_i = max(8, n_e // 2) if n_e >= 16 else max(3, n_e // 3)
		q_ord_i = np.argsort(rm['sky_vec'])[:n_lo_i]
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			ctr_rem = np.nan_to_num(np.nanmedian(R_rem_e[q_ord_i], axis=0), nan=0.0)

		# 1. Bracketing quiet-shoulder linear baseline C_lin(t', p) across the glare surge
		C_lin = np.broadcast_to(ctr_rem[None, :, :], (n_e, ny, nx)).copy()
		if (
			full_cube is not None and full_mjd is not None
			and full_sky_1d is not None and hi_global_idx is not None and len(hi_global_idx) == R_in.shape[0]
		):
			f_mjd = np.asarray(full_mjd, dtype=np.float64)
			f_sky = np.asarray(full_sky_1d, dtype=np.float64)
			f_val = np.asarray(full_valid_f, dtype=bool) if full_valid_f is not None else (np.isfinite(f_mjd) & np.isfinite(f_sky))
			g_start = int(hi_global_idx[e_loc[0]])
			g_end = int(hi_global_idx[e_loc[-1]])
			t_start, t_end = float(f_mjd[g_start]), float(f_mjd[g_end])
			q_cut_sh = min(float(np.min(rm['sky_vec'])) * 1.10, max(160.0, 0.25 * float(rm['sky_med'])))
			pre_cand = np.flatnonzero(f_val & (f_mjd < t_start) & (f_mjd >= t_start - 1.8) & (f_sky <= q_cut_sh))[-20:]
			post_cand = np.flatnonzero(f_val & (f_mjd > t_end) & (f_mjd <= t_end + 1.8) & (f_sky <= q_cut_sh))[:20]
			with warnings.catch_warnings():
				warnings.simplefilter('ignore', RuntimeWarning)
				has_pre = len(pre_cand) >= 4
				has_post = len(post_cand) >= 4
				if has_pre and has_post:
					R_pre = np.nan_to_num(np.nanmedian(np.asarray(full_cube[pre_cand], dtype=np.float64), axis=0), nan=0.0)
					R_post = np.nan_to_num(np.nanmedian(np.asarray(full_cube[post_cand], dtype=np.float64), axis=0), nan=0.0)
					t_pre = float(np.median(f_mjd[pre_cand]))
					t_post = float(np.median(f_mjd[post_cand]))
					al_t = np.clip((rm['mjd_vec'] - t_pre) / max(t_post - t_pre, 1e-4), 0.0, 1.0)[:, None, None]
					C_lin = (1.0 - al_t) * R_pre[None, :, :] + al_t * R_post[None, :, :]
				elif has_pre:
					C_lin[:] = np.nan_to_num(np.nanmedian(np.asarray(full_cube[pre_cand], dtype=np.float64), axis=0), nan=0.0)[None, :, :]
				elif has_post:
					C_lin[:] = np.nan_to_num(np.nanmedian(np.asarray(full_cube[post_cand], dtype=np.float64), axis=0), nan=0.0)[None, :, :]

		# 2. Strip stars, hunted sources, and per-donor-frame + distant-donor-stack DoG compact cores
		# strictly on `far_use` (`|t' - t| >= intra_guard_days`, >= 9.0 hr).
		R_det = np.nan_to_num(R_rem_e - C_lin, nan=0.0)
		don_ok_e = (~bad_a[e_loc]) & don_base[None, :, :] & np.isfinite(R_rem_e)
		if hnt_a is not None:
			don_ok_e &= (~hnt_a[e_loc])

		sky_base = float(np.min(rm['sky_vec'])) * 0.85
		dsky_vec = np.maximum(rm['sky_vec'] - sky_base, 25.0)
		intra_cache = {}
		min_chk_gain = 0.015 if inter_frac >= 0.50 else 0.008

		for li_t, fi in enumerate(e_loc):
			t_cur = float(rm['mjd_vec'][li_t])
			far_idx = np.flatnonzero(np.abs(rm['mjd_vec'] - t_cur) >= float(intra_guard_days))
			if len(far_idx) < max(6, int(min_ep_frames)):
				continue
			if len(far_idx) > 20:
				ord_d = np.argsort(rm['sky_vec'][far_idx])
				far_use = np.sort(far_idx[np.unique(np.concatenate([ord_d[:8], ord_d[-12:]]))])
			else:
				far_use = far_idx
			if float(np.percentile(rm['sky_vec'][far_use], 85.0)) < 0.08 * float(rm['sky_vec'][li_t]):
				continue
			key_i = tuple(far_use.tolist())
			if key_i in intra_cache:
				U_in = intra_cache[key_i]
			else:
				don_fu = don_ok_e[far_use]
				y_fu = R_det[far_use]
				x_fu = dsky_vec[far_use, None, None]
				sig_fu = np.maximum(sig_all[e_loc[far_use]], 0.25)
				ivar_fu = np.where(don_fu, 1.0 / (sig_fu * sig_fu), 0.0)
				x_1d = dsky_vec[far_use]
				use_2param = (float(np.max(x_1d) - np.min(x_1d)) >= max(100.0, 0.22 * float(np.max(x_1d))))

				def _solve_c0_slope(wt_3d):
					sw = np.sum(wt_3d, axis=0)
					sx = np.sum(wt_3d * x_fu, axis=0)
					sxx = np.sum(wt_3d * x_fu * x_fu, axis=0)
					sy = np.sum(wt_3d * y_fu, axis=0)
					sxy = np.sum(wt_3d * x_fu * y_fu, axis=0)
					if use_2param:
						det = sw * sxx - sx * sx
						ok_d = (sw > 1e-6) & (det > 0.12 * np.maximum(sw * sxx, 1e-6))
						sl = np.where(ok_d, (sw * sxy - sx * sy) / np.maximum(det, 1e-6), np.where(sxx > 1e-6, sxy / np.maximum(sxx, 1e-6), 0.0))
						c0 = np.where(ok_d, (sy - sx * sl) / np.maximum(sw, 1e-6), 0.0)
						var_c0 = np.where(ok_d, sxx / np.maximum(det, 1e-6), 1e6)
					else:
						ok_d = sxx > 1e-6
						sl = np.where(ok_d, sxy / np.maximum(sxx, 1e-6), 0.0)
						c0 = np.zeros_like(sl)
						var_c0 = np.where(sw > 1e-6, 1.0 / np.maximum(sw, 1e-6), 1e6)
					return c0, sl, np.sqrt(np.maximum(var_c0, 1e-4)), ok_d

				c0_2d, t_flat, sig_c0, t_flat_ok = _solve_c0_slope(ivar_fu)
				for _ in range(3):
					res_fu = y_fu - (c0_2d[None, :, :] + t_flat[None, :, :] * x_fu)
					hw_fu = np.minimum(1.0, (2.5 * sig_fu) / np.maximum(np.abs(res_fu), 1e-6))
					c0_2d, t_flat, sig_c0, t_flat_ok = _solve_c0_slope(ivar_fu * hw_fu)

				# `c0_2d` absorbs any constant/plateau source at `t_flat_ok` pixels (`Cov(const, dsky) = 0`),
				# and 4-sigma per-(frame, pixel) residual gating on `rem_j` rejects transient flares in `R_sm_f`
				# without punching a dead spatial hole in `wave2` SVD modes.
				if np.any(t_flat_ok) and (not np.all(t_flat_ok)):
					t_flat = np.where(t_flat_ok, t_flat, _masked_gauss_2d(t_flat, t_flat_ok, 2.2))
				t_sm = _masked_gauss_2d(t_flat, don_base, 1.2)
				gty, gtx = np.gradient(t_sm)
				cols_in = [t_flat.ravel()]
				if float(np.linalg.norm(gty)) > 1e-9 and float(np.linalg.norm(gtx)) > 1e-9:
					cols_in.extend([gty.ravel(), gtx.ravel()])

				R_sm_f = np.zeros((len(far_use), ny, nx), dtype=np.float64)
				for jf, j in enumerate(far_use):
					rem_j = R_det[j] - c0_2d - dsky_vec[j] * t_flat
					ok_cj = don_fu[jf] & (np.abs(rem_j) <= 4.0 * sig_fu[jf])
					if int(np.sum(ok_cj)) >= 120:
						R_sm_f[jf] = _masked_gauss_2d(np.where(ok_cj, rem_j, 0.0), ok_cj, 1.6)
				try:
					_, s_in, vt_in = np.linalg.svd(R_sm_f.reshape(len(far_use), N_pix), full_matrices=False)
					k_rem = 2 if inter_frac >= 0.50 else 3
					for m in range(min(k_rem, max(1, len(far_use) - 3), vt_in.shape[0])):
						if s_in[m] > 1e-6:
							cols_in.append(vt_in[m])
				except np.linalg.LinAlgError:
					pass
				cols_in = [c for c in cols_in if float(np.linalg.norm(c)) > 1e-9]
				U_in = np.linalg.qr(np.column_stack(cols_in), mode='reduced')[0] if cols_in else None
				intra_cache[key_i] = U_in
			if U_in is None:
				continue

			y2d = R_in[fi] - B_out[fi]
			sd2d = sig_all[fi]
			ev = (~bad_a[fi]) & ev_base & np.isfinite(y2d) & np.isfinite(sd2d)
			if int(np.sum(ev)) < 150:
				continue
			y_ev_cur = y2d[ev]
			mad_f = max(1.4826 * float(np.median(np.abs(y_ev_cur - np.median(y_ev_cur)))), 0.25)
			sd_ev = np.maximum(sd2d[ev], mad_f)
			# Held-out checkerboard validation prevents low-sky donor overfitting
			ma_f = ev & chk_a
			mb_f = ev & chk_b
			if int(np.sum(ma_f)) >= 75 and int(np.sum(mb_f)) >= 75:
				sc_f = float(np.median(sd_ev)) * np.sqrt(float(np.sum(ma_f)))
				sda_f = np.maximum(sd2d[ma_f], mad_f)
				sdb_f = np.maximum(sd2d[mb_f], mad_f)
				ba_f, act_af, _, _ = _fit_tukey_irls_basis(
					y2d[ma_f], U_in[ma_f.ravel(), :] * sc_f, sda_f, c=tukey_c,
					n_iter=3, ridge=max(float(ridge), 5e-3), min_snr=3.8, min_gain=0.006, max_norm=max_norm,
				)
				if not act_af:
					continue
				l0_bf = float(np.mean(_tukey_loss(y2d[mb_f] / sdb_f, c=tukey_c)))
				l1_bf = float(np.mean(_tukey_loss((y2d[mb_f] - (U_in[mb_f.ravel(), :] * sc_f) @ ba_f) / sdb_f, c=tukey_c)))
				if (l0_bf - l1_bf) / max(l0_bf, 1e-12) < min_chk_gain:
					continue
			pred_2d, snr, gain = _project_blind_blocks(
				y2d, ev, sd_ev, U_in, tukey_c, max(float(ridge), 2e-3),
				max(float(min_snr), 5.2), max(float(min_gain), 0.008),
			)
			if pred_2d is None:
				continue
			if quads and float(rm['sky_vec'][li_t]) > 1200.0:
				pred_2d = _quad_modulate(y2d, ev, sd2d, sd_ev, mad_f, pred_2d)
			was_zero = not bool(np.any(B_out[fi] != 0.0))
			B_out[fi] += np.where((~bad_a[fi]) & np.isfinite(y2d), pred_2d, 0.0)
			gains.append(gain)
			snrs.append(snr)
			if was_zero:
				n_act += 1
			n_intra += 1

	return B_out, dict(
		n_active_frames=int(n_act),
		n_intra_frames=int(n_intra),
		n_episodes=len(run_meta),
		med_gain=round(float(np.median(gains)), 4) if gains else 0.0,
		med_snr=round(float(np.median(snrs)), 2) if snrs else 0.0,
		matched_pairs=pairs,
		shifts_used=shifts_used,
		n_quad_refined=int(n_qref),
	)


@lru_cache(maxsize=8)
def _rolling_2d_spline_geom(ny, nx, knot_step_m=6500, lam_m=20000, b_blk=3, r_h_m=5000):
	"""Cached 2D B-spline basis and disjoint block leave-disk-out (`min_d2 >= r_h^2`) indices."""
	ny, nx = int(ny), int(nx)
	knot_step = float(knot_step_m) * 1e-3
	lam = float(lam_m) * 1e-3
	r_h = float(r_h_m) * 1e-3
	r_h2 = r_h * r_h
	b = max(int(b_blk), 1)

	By, Bx, P_pen = build_separable_2d_spline(ny, nx, knot_step=knot_step, lam=lam)
	Phi = np.kron(By, Bx)
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)

	blocks = []
	min_d2 = np.inf
	for y0 in range(0, ny, b):
		y1 = min(ny, y0 + b)
		dy = np.maximum(0.0, np.maximum(float(y0) - yy, yy - float(y1 - 1)))
		for x0 in range(0, nx, b):
			x1 = min(nx, x0 + b)
			dx = np.maximum(0.0, np.maximum(float(x0) - xx, xx - float(x1 - 1)))
			d2 = dy * dy + dx * dx
			e_mask = np.zeros((ny, nx), dtype=bool)
			e_mask[y0:y1, x0:x1] = True
			d_mask = d2 < (r_h2 - 1e-9)
			out_d2 = d2[~d_mask]
			if len(out_d2) > 0:
				min_d2 = min(min_d2, float(np.min(out_d2)))
			blocks.append((
				np.flatnonzero(e_mask.ravel()).astype(np.int32),
				np.flatnonzero(d_mask.ravel()).astype(np.int32),
			))
	return By, Bx, P_pen, Phi, tuple(blocks), (float(min_d2) if np.isfinite(min_d2) else 999.0)


def _solve_rolling_2d_woodbury_frame(wr_2d, w_2d, geom):
	"""Exact block leave-disk-out 2D penalized B-spline prediction via Woodbury downdates."""
	By, Bx, P_pen, Phi, blocks, _ = geom
	ny, nx = w_2d.shape
	H = separable_normal_matrix(By, Bx, w_2d, P_pen)
	cf = cho_factor(H, lower=True)
	rhs = _proj_spline_batch_cpu(By, Bx, np.asarray(wr_2d, dtype=np.float64)[None, :, :])[0]
	a_full = cho_solve(cf, rhs)
	f_full = _eval_spline_batch_cpu(By, Bx, a_full[None, :])[0].ravel()
	G = cho_solve(cf, Phi.T).T

	w_flat = np.asarray(w_2d, dtype=np.float64).ravel()
	wr_flat = np.asarray(wr_2d, dtype=np.float64).ravel()
	sw_flat = np.sqrt(np.maximum(w_flat, 0.0))
	f_jk = np.empty(ny * nx, dtype=np.float64)

	for E_idx, D_idx in blocks:
		act = w_flat[D_idx] > 1e-11
		if not np.any(act):
			f_jk[E_idx] = f_full[E_idx]
			continue
		D = D_idx[act]
		m_d = len(D)
		Phi_D_T = Phi[D].T
		S_DD = G[D] @ Phi_D_T
		sw = sw_flat[D]
		M = -(sw[:, None] * S_DD) * sw[None, :]
		M.flat[::m_d + 1] += 1.0
		q_w = sw * f_full[D] - wr_flat[D] / sw
		try:
			u = cho_solve(cho_factor(M, lower=True), q_w)
		except np.linalg.LinAlgError:
			M.flat[::m_d + 1] += 1e-12
			u = np.linalg.solve(M, q_w)
		f_jk[E_idx] = f_full[E_idx] + (G[E_idx] @ Phi_D_T) @ (sw * u)

	return f_jk.reshape(ny, nx)


def fit_stage2_rolling_2d_spline(
	R_in,
	sig2_3d,
	bad_3d,
	donor_ok_2d,
	eval_mask_2d,
	frames,
	mjd=None,
	knot_step=5.5,
	lam=6.0,
	b_blk=3,
	r_h=5.0,
	tukey_c=5.5,
	min_excess=1.22,
	min_rel_gain=0.0025,
	n_jobs=1,
):
	"""Temporally pooled block leave-disk-out (`min_d2 >= r_h^2`) penalized 2D B-spline
	refinement for `15-40 px` curved and rolling scattered-light mounds."""
	T, ny, nx = R_in.shape
	frames = np.sort(np.asarray(frames, dtype=np.int64))
	nt = len(frames)
	B_out = np.zeros_like(R_in, dtype=np.float64)
	if nt < 1 or ny < 20 or nx < 20:
		return B_out, dict(n_active_frames=0, n_candidates=0, med_gain=0.0, med_snr=0.0, min_d2=999.0)

	geom = _rolling_2d_spline_geom(
		int(ny), int(nx),
		int(round(float(knot_step) * 1000.0)),
		int(round(float(lam) * 1000.0)),
		int(b_blk),
		int(round(float(r_h) * 1000.0)),
	)
	min_d2 = geom[5]

	R_f = np.asarray(R_in[frames], dtype=np.float64)
	sig_f = np.sqrt(np.maximum(np.nan_to_num(sig2_3d[frames], nan=1.0), 0.25))
	ok_f = (~bad_3d[frames]) & donor_ok_2d[None, :, :] & np.isfinite(R_f)
	ev_f = (~bad_3d[frames]) & eval_mask_2d[None, :, :] & np.isfinite(R_f)
	R_clean = np.nan_to_num(R_f, nan=0.0)

	mjd_f = np.asarray(mjd, dtype=np.float64) if mjd is not None else None
	if mjd_f is not None and len(mjd_f) != nt:
		mjd_f = mjd_f[frames] if len(mjd_f) == T else None
	if mjd_f is not None and nt >= 2:
		dts = np.diff(mjd_f)
		pos_dt = dts[np.isfinite(dts) & (dts > 0.0) & (dts <= 0.10)]
		med_dt = float(np.median(pos_dt)) if len(pos_dt) > 0 else 0.0208
	else:
		med_dt = 0.0208
	max_pool_dt = min(max(0.05, 2.3 * med_dt), 0.09)

	med_t = np.zeros(nt, dtype=np.float64)
	mad_t = np.ones(nt, dtype=np.float64)
	n_ev = np.sum(ev_f, axis=(1, 2)).astype(np.int64)
	for ti in range(nt):
		if n_ev[ti] >= 30:
			vals = R_clean[ti][ev_f[ti]]
			med = float(np.median(vals))
			med_t[ti] = med
			mad_t[ti] = max(1.4826 * float(np.median(np.abs(vals - med))), 0.25)
	sd_f = np.maximum(sig_f, mad_t[:, None, None])

	# Compact DoG point-source core mask so >4-sigma transients/stars never act as outer donors
	# to their surrounding 5..9 px sky annulus even when frame-wide glare inflates mad_t.
	yr_d, xr_d = np.ogrid[-3:4, -3:4]
	disk3 = (xr_d * xr_d + yr_d * yr_d) <= 9
	ps_mask = np.zeros((nt, ny, nx), dtype=bool)
	z_raw_all = (R_clean - med_t[:, None, None]) / sig_f
	for ti in range(nt):
		if n_ev[ti] < 80:
			continue
		valid_i = ok_f[ti] | ev_f[ti]
		zc_i = np.where(valid_i, np.clip(z_raw_all[ti], -25.0, 25.0), 0.0)
		dog_i = _masked_gauss_2d(zc_i, valid_i, 0.9) - _masked_gauss_2d(zc_i, valid_i, 3.2)
		dv = dog_i[ev_f[ti]]
		mad_dog = max(1.4826 * float(np.median(np.abs(dv - np.median(dv)))), 0.35) if len(dv) >= 40 else 0.6
		peaks_i = valid_i & (dog_i > 4.2 * mad_dog)
		if np.any(peaks_i):
			ps_mask[ti] = binary_dilation(peaks_i, structure=disk3)

	# Standardized 8x8 block-excess ratio against identical-formula adjacent-difference floor.
	# Use soft clip [-12, 12] on point-source-cleaned sky `ev_clean` so >5-sigma 2D glare cliffs
	# contribute at full strength instead of being zeroed by zero-centered Tukey.
	b_sz = 8
	blk_slices = [
		(slice(y0, min(ny, y0 + b_sz)), slice(x0, min(nx, x0 + b_sz)))
		for y0 in range(0, ny, b_sz)
		for x0 in range(0, nx, b_sz)
	]
	ev_clean = ev_f & (~ps_mask)
	z_blk_in = np.where(ev_clean, np.clip(z_raw_all, -12.0, 12.0), 0.0)
	s_t = np.zeros(nt, dtype=np.float64)
	for ti in range(nt):
		zb2 = []
		for sy, sx in blk_slices:
			m_b = ev_clean[ti, sy, sx]
			nb = int(np.sum(m_b))
			if nb >= 10:
				val_b = float(np.sum(z_blk_in[ti, sy, sx][m_b])) / np.sqrt(float(nb))
				zb2.append(val_b * val_b)
		if len(zb2) >= 4:
			s_t[ti] = float(np.sqrt(np.mean(zb2)))

	s_diffs = []
	for ti in range(nt - 1):
		if mjd_f is not None:
			dt_i = float(mjd_f[ti + 1] - mjd_f[ti])
			if (not np.isfinite(dt_i)) or dt_i <= 0.0 or dt_i > max_pool_dt:
				continue
		dzb2 = []
		for sy, sx in blk_slices:
			m_b = ev_clean[ti, sy, sx] & ev_clean[ti + 1, sy, sx]
			nb = int(np.sum(m_b))
			if nb >= 10:
				dv = (z_blk_in[ti + 1, sy, sx][m_b] - z_blk_in[ti, sy, sx][m_b]) / np.sqrt(2.0)
				val_d = float(np.sum(dv)) / np.sqrt(float(nb))
				dzb2.append(val_d * val_d)
		if len(dzb2) >= 4:
			s_diffs.append(float(np.sqrt(np.mean(dzb2))))
	s_floor = float(np.clip(np.median(s_diffs), 0.95, 1.40)) if len(s_diffs) >= 3 else 1.0
	ex_t = s_t / s_floor

	cands = np.flatnonzero((ex_t > float(min_excess)) & (n_ev >= 120))
	if len(cands) == 0:
		return B_out, dict(
			n_active_frames=0,
			n_candidates=0,
			s_floor=round(s_floor, 4),
			max_excess=round(float(np.max(ex_t)) if nt > 0 else 0.0, 4),
			med_gain=0.0,
			med_snr=0.0,
			min_d2=round(min_d2, 4),
		)

	# Hollow-annulus (4.5 <= r <= 7.5 px) relative Tukey donor weights + DoG point-source core mask:
	# retains +30 e-/s (>10 sigma) extended 2D glare cliffs/mounds at full weight while assigning
	# exact 0.0 weight to compact point sources/cosmic rays.
	ok_clean = ok_f & (~ps_mask)
	yk, xk = np.ogrid[-8:9, -8:9]
	rk2 = xk * xk + yk * yk
	k_ring = ((rk2 >= 20.25) & (rk2 <= 56.25)).astype(np.float64)
	k_ring /= np.sum(k_ring)
	ok_fl = ok_clean.astype(np.float64)
	ring_den = fftconvolve(ok_fl, k_ring[None, :, :], mode='same', axes=(1, 2))
	ring_num = fftconvolve(np.where(ok_clean, R_clean, 0.0), k_ring[None, :, :], mode='same', axes=(1, 2))
	m_ring = np.where(ring_den > 0.15, ring_num / np.maximum(ring_den, 0.15), med_t[:, None, None])
	sd_ring = np.ones((nt, 1, 1), dtype=np.float64)
	for ti in range(nt):
		if int(np.sum(ok_clean[ti])) >= 40:
			rv = np.abs(R_clean[ti] - m_ring[ti])[ok_clean[ti]]
			sd_ring[ti, 0, 0] = max(1.4826 * float(np.median(rv)), 0.25)
	sd_loc = np.maximum(sig_f, sd_ring)
	tw_don = _tukey_weights(np.abs(R_clean - m_ring) / sd_loc, c=float(tukey_c))
	w_all = np.where(ok_clean, tw_don / (sig_f * sig_f), 0.0)
	wr_all = np.where(ok_clean, w_all * R_clean, 0.0)
	z_clip = np.where(ev_clean, np.clip(z_raw_all, -8.0, 8.0), 0.0).reshape(nt, ny * nx)
	ev_flat = ev_clean.reshape(nt, ny * nx)

	def _solve_one_cand(ci):
		i = int(ci)
		w_bar = w_all[i].copy()
		wr_bar = wr_all[i].copy()
		for dj in (-2, -1, 1, 2):
			j = i + dj
			if j < 0 or j >= nt:
				continue
			if mjd_f is not None:
				lo_k, hi_k = (j, i) if j < i else (i, j)
				dts_k = np.diff(mjd_f[lo_k:hi_k + 1])
				if np.any((~np.isfinite(dts_k)) | (dts_k <= 0.0) | (dts_k > max_pool_dt)):
					continue
			om = ev_flat[i] & ev_flat[j]
			if int(np.sum(om)) < 80:
				continue
			vi = z_clip[i, om]
			vj = z_clip[j, om]
			vi = vi - np.mean(vi)
			vj = vj - np.mean(vj)
			dn = float(np.sqrt(np.sum(vi * vi) * np.sum(vj * vj)))
			c_ij = (float(np.sum(vi * vj)) / dn) if dn > 1e-12 else 0.0
			if c_ij <= 0.15:
				continue
			alpha = float(np.exp(-0.5 * (float(dj) / 1.4) ** 2)) * (c_ij * c_ij)
			w_bar += alpha * w_all[j]
			wr_bar += alpha * wr_all[j]

		pos_w = w_bar[w_bar > 1e-11]
		if len(pos_w) < 120:
			return i, None, 0.0, 0.0
		# Normalize median donor weight to 1.0 so thin-plate penalty `lam` is dimensionless
		# and scale-invariant across 100..50,000 e-/s sky regimes.
		w_scale = max(float(np.median(pos_w)), 1e-11)
		p_2d = _solve_rolling_2d_woodbury_frame(wr_bar / w_scale, w_bar / w_scale, geom)
		m = ev_clean[i] & np.isfinite(R_f[i]) & (p_2d != 0.0)
		if int(np.sum(m)) < 100:
			return i, None, 0.0, 0.0

		ye = R_clean[i][m]
		pe = p_2d[m]
		se = sig_f[i][m]
		inv_v = 1.0 / (se * se)
		g = 0.90
		den = 0.0
		num = 0.0
		for _ in range(3):
			res_e = np.abs(ye - g * pe) / se
			hw = inv_v * np.minimum(1.0, 3.0 / np.maximum(res_e, 1e-6))
			den = float(np.sum(hw * pe * pe))
			num = float(np.sum(hw * pe * ye))
			if den <= 1e-10:
				return i, None, 0.0, 0.0
			g = float(np.clip(num / den, 0.0, 1.35))
		if den <= 1e-10 or g <= 0.0:
			return i, None, 0.0, 0.0
		snr_g = num / np.sqrt(den)
		if snr_g <= 4.0:
			return i, None, 0.0, 0.0
		l0 = float(np.mean(_huber_loss(ye / se, c=3.0)))
		l1 = float(np.mean(_huber_loss((ye - g * pe) / se, c=3.0)))
		rel_gain = (l0 - l1) / max(l0, 1e-12)
		if rel_gain <= float(min_rel_gain):
			return i, None, 0.0, 0.0
		ramp = (
			_smooth_step_ramp(float(ex_t[i]), float(min_excess), float(min_excess) + 0.35)
			* _smooth_step_ramp(snr_g, 4.0, 5.2)
			* _smooth_step_ramp(rel_gain, float(min_rel_gain), 2.5 * float(min_rel_gain))
		)
		g_eff = g * ramp
		if g_eff <= 1e-6:
			return i, None, 0.0, 0.0
		return i, g_eff * p_2d, rel_gain, snr_g

	nw = max(1, min(int(n_jobs or 1), len(cands)))
	if nw > 1 and len(cands) > 1:
		res_list = Parallel(n_jobs=nw, backend='threading')(
			delayed(_solve_one_cand)(ci) for ci in cands
		)
	else:
		res_list = [_solve_one_cand(ci) for ci in cands]

	n_act = 0
	gains = []
	snrs = []
	for i, pred_2d, rg, snr in res_list:
		if pred_2d is None:
			continue
		fi = int(frames[i])
		B_out[fi] = np.where((~bad_3d[fi]) & np.isfinite(R_f[i]), pred_2d, 0.0)
		n_act += 1
		gains.append(float(rg))
		snrs.append(float(snr))

	return B_out, dict(
		n_active_frames=int(n_act),
		n_candidates=int(len(cands)),
		s_floor=round(s_floor, 4),
		max_excess=round(float(np.max(ex_t)), 4),
		med_gain=round(float(np.median(gains)), 4) if gains else 0.0,
		med_snr=round(float(np.median(snrs)), 2) if snrs else 0.0,
		min_d2=round(min_d2, 4),
	)


def _refine_shift_outliers_from_s1(
	flux_raw,
	B_final,
	ref_clean,
	sh_arr,
	valid_f,
	q_idx,
	mjd,
	thr_px=0.25,
	max_shift=5,
	min_corr_gain=0.05,
	min_corr=0.12,
):
	"""Detect pointing-shift outliers relative to quiet/local median shift and re-measure
	`(dy, dx)` from high-pass Stage-1 subtracted star images only when correlation improves."""
	from scipy.ndimage import gaussian_filter
	T, ny, nx = flux_raw.shape
	sh_out = np.asarray(sh_arr, dtype=np.float64).copy()
	q_ok = np.asarray(q_idx, dtype=np.int64)
	q_ok = q_ok[(q_ok >= 0) & (q_ok < T) & np.all(np.isfinite(sh_out[q_ok]), axis=1)]
	if len(q_ok) < 3:
		v_ok = np.flatnonzero(valid_f & np.all(np.isfinite(sh_out), axis=1))
		if len(v_ok) < 3:
			return sh_out, []
		sh_q = np.median(sh_out[v_ok], axis=0)
	else:
		sh_q = np.median(sh_out[q_ok], axis=0)

	gap_near = np.zeros(T, dtype=bool)
	v_idx = np.flatnonzero(valid_f)
	if mjd is not None and len(v_idx) >= 4:
		mjd_a = np.asarray(mjd, dtype=np.float64)
		dts_h = np.diff(mjd_a[v_idx]) * 24.0
		pos_dt = dts_h[np.isfinite(dts_h) & (dts_h > 0.0)]
		med_dt_h = float(np.median(pos_dt)) if len(pos_dt) > 0 else 1e9
		gap_thr_h = max(1.0, 4.0 * med_dt_h)
		for k in range(1, len(v_idx)):
			dt_h = float(dts_h[k - 1])
			if (not np.isfinite(dt_h)) or dt_h >= gap_thr_h:
				for j in range(max(0, k - 2), min(len(v_idx), k + 2)):
					gap_near[int(v_idx[j])] = True

	cands = []
	for t in v_idx:
		if not np.all(np.isfinite(sh_out[t])):
			continue
		if gap_near[t] or float(np.hypot(sh_out[t, 0] - sh_q[0], sh_out[t, 1] - sh_q[1])) > float(thr_px):
			cands.append(int(t))

	if not cands:
		return sh_out, []

	mask = np.zeros((ny, nx), dtype=bool)
	b_px = 3
	mask[b_px:ny - b_px, b_px:nx - b_px] = True
	ref_f = np.nan_to_num(np.asarray(ref_clean, dtype=np.float64), nan=0.0)
	ref_hp = np.clip(ref_f - gaussian_filter(ref_f, 4.0), 0.0, 50000.0)
	rm_all = ref_hp[mask]
	if float(np.std(rm_all)) < 1e-6:
		return sh_out, []
	mad_rhp = max(1.4826 * float(np.median(np.abs(rm_all - np.median(rm_all)))), 0.25)
	yr_s3, xr_s3 = np.ogrid[-3:4, -3:4]
	star_cores = mask & (ref_hp > max(6.0 * mad_rhp, 15.0))
	star_sup = binary_dilation(star_cores, structure=((xr_s3 * xr_s3 + yr_s3 * yr_s3) <= 9)) & mask
	if int(np.sum(star_sup)) < 45:
		return sh_out, []
	rm = ref_hp[star_sup]
	if float(np.std(rm)) < 1e-6:
		return sh_out, []
	py, px = ny + 2 * int(max_shift), nx + 2 * int(max_shift)
	ref_fft = np.fft.rfft2(np.where(star_sup, ref_hp, 0.0), s=(py, px))
	nr = float(np.sqrt(np.sum(np.where(star_sup, ref_hp, 0.0) ** 2)))
	if nr < 1e-6:
		return sh_out, []

	eff_min_corr = float(min_corr)
	fixed = []
	for t in cands:
		star_t = np.nan_to_num(np.asarray(flux_raw[t], dtype=np.float64) - np.asarray(B_final[t], dtype=np.float64), nan=0.0)
		star_hp = np.clip(star_t - gaussian_filter(star_t, 4.0), 0.0, 50000.0)
		sa = np.where(mask, star_hp, 0.0)
		ns = float(np.sqrt(np.sum(sa * sa)))
		if ns < 1e-6:
			continue
		# Correlation at original shift evaluated strictly on reference star support
		s_old = nd_shift(star_hp, [float(sh_out[t, 0]), float(sh_out[t, 1])], order=1, mode='constant', cval=0.0)
		so = s_old[star_sup]
		if float(np.std(so)) < 1e-8:
			r_old = 0.0
		else:
			r_old = float(np.corrcoef(so, rm)[0, 1])
			if not np.isfinite(r_old):
				r_old = 0.0
		# Sub-pixel FFT cross-correlation
		cc = np.fft.irfft2(ref_fft * np.conj(np.fft.rfft2(sa, s=(py, px))), s=(py, px))
		sub = np.roll(np.roll(cc, max_shift, axis=0), max_shift, axis=1)[:2 * max_shift + 1, :2 * max_shift + 1] / (nr * ns)
		iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
		dy_s, dx_s = float(iy - max_shift), float(ix - max_shift)
		if 0 < iy < sub.shape[0] - 1:
			den = sub[iy - 1, ix] - 2.0 * sub[iy, ix] + sub[iy + 1, ix]
			if den < -1e-8:
				dy_s += float(np.clip(0.5 * (sub[iy - 1, ix] - sub[iy + 1, ix]) / den, -0.5, 0.5))
		if 0 < ix < sub.shape[1] - 1:
			den = sub[iy, ix - 1] - 2.0 * sub[iy, ix] + sub[iy, ix + 1]
			if den < -1e-8:
				dx_s += float(np.clip(0.5 * (sub[iy, ix - 1] - sub[iy, ix + 1]) / den, -0.5, 0.5))
		s_new = nd_shift(star_hp, [dy_s, dx_s], order=1, mode='constant', cval=0.0)
		sn = s_new[star_sup]
		r_new = float(np.corrcoef(sn, rm)[0, 1]) if float(np.std(sn)) > 1e-8 else 0.0
		if not np.isfinite(r_new):
			r_new = 0.0
		is_sub_gap = gap_near[t] and (float(np.hypot(sh_out[t, 0] - sh_q[0], sh_out[t, 1] - sh_q[1])) <= float(thr_px))
		if is_sub_gap:
			accept_sh = (r_new >= max(eff_min_corr, 0.70)) and ((r_new - r_old) >= 0.005) and ((1.0 - r_new) <= 0.65 * (1.0 - r_old))
		elif r_old >= 0.60:
			accept_sh = (r_new >= max(eff_min_corr, 0.45)) and ((r_new - r_old) >= float(min_corr_gain)) and ((1.0 - r_new) <= 0.65 * (1.0 - r_old))
		else:
			accept_sh = (r_new >= eff_min_corr) and ((r_new - r_old) >= float(min_corr_gain))
		if accept_sh:
			sh_out[t] = [dy_s, dx_s]
			fixed.append(int(t))
	return sh_out, fixed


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
	raw_nan_mask=None,
	holdout_mask_2d=None,
	texp_seconds=None,
	prnu_frac=5.5e-4,
	fullwell_counts=7.2e4,
	conv_strap=True,
	glare_flat=False,
	glare_flat_min_blocks=3,
	glare_flat_include_straps=True,
	strap_resid_frac=2.5e-4,
	strap_col_shrink_tau=0.0,
	strap_jackknife=True,
	stage2_refine=True,
	stage2_mode='radon',
	stage2_streamline=True,
	stage2_orbit_template=True,
	stage2_rolling_2d=False,
	refine_shift_outliers=True,
	prnu_flat=None,
	prnu_gain='auto',
	return_prnu_diff=False,
):
	"""Fit raw-detector-coordinate penalized cubic tensor B-spline + physical `tess_straps.csv`
	additive sky strap background, subtract in raw coordinates, and shift to aligned reference."""
	t0 = time.perf_counter()
	T, ny, nx = flux_raw.shape
	_s2_mode = str(stage2_mode).lower()
	if _s2_mode not in ('radon', 'v3', 'radon_v3', 'none'):
		raise ValueError(f"stage2_mode must be 'radon', 'v3', 'radon_v3', or 'none', got {stage2_mode!r}")
	if prnu_flat is not None and np.asarray(prnu_flat).shape != (ny, nx):
		raise ValueError(f'prnu_flat shape {np.asarray(prnu_flat).shape} does not match frame shape {(ny, nx)}')
	if isinstance(prnu_gain, str):
		if prnu_gain.lower() != 'auto':
			raise ValueError(f"prnu_gain must be 'auto' or a non-negative finite float, got {prnu_gain!r}")
		_prnu_gain_mode = 'auto'
		_prnu_gain_val = None
	else:
		_pg = float(prnu_gain)
		if (not np.isfinite(_pg)) or (_pg < 0.0):
			raise ValueError(f"prnu_gain must be 'auto' or a non-negative finite float, got {prnu_gain!r}")
		_prnu_gain_mode = 'fixed'
		_prnu_gain_val = _pg
	sh_arr = np.asarray(shift_arr, dtype=np.float64).copy()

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
		c_step = 32 if (ny * nx > 32768) else (64 if (ny * nx > 16384) else 512)

	valid_f = ~bad_frames
	always_zero_2d, trans_nan_3d = _detect_off_ccd_and_raw_nans(
		flux_raw, eflux, valid_f, raw_nan_mask=raw_nan_mask, use_gpu=use_gpu, chunk=c_step
	)
	# Reject partial-zero corrupted frames (e.g. QUALITY=18432 cliff frames where >25% of CCD is zeroed)
	# before imaging component classification so cliff edges cannot split the CCD.
	n_partial_zero = 0
	on_any_2d = ~always_zero_2d
	if int(np.sum(on_any_2d)) >= 100 and np.any(valid_f):
		fz_t = np.zeros(T, dtype=np.float64)
		im_flat_idx = np.flatnonzero(on_any_2d.ravel())
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			sub_im = np.asarray(flux_raw[s0:s1]).reshape(s1 - s0, ny * nx)[:, im_flat_idx]
			fz_t[s0:s1] = np.mean((sub_im == 0.0) | (~np.isfinite(sub_im)), axis=1)
		if float(np.median(fz_t[valid_f])) < 0.10:
			partial_zero_f = valid_f & (fz_t > 0.25)
			n_partial_zero = int(np.sum(partial_zero_f))
			if n_partial_zero > 0:
				bad_frames = bad_frames | partial_zero_f
				valid_f = ~bad_frames
	imaging_mask_2d, comps = _classify_imaging_components(flux_raw, valid_f, always_zero_2d)
	non_imaging_2d = ~imaging_mask_2d
	has_non_imaging = bool(np.any(non_imaging_2d))
	has_off_ccd = bool(np.any(always_zero_2d))
	multi_comp = (len(comps) > 1) or bool(np.any((~always_zero_2d) & non_imaging_2d))

	By, Bx, P_pen = build_separable_2d_spline(ny, nx, knot_step=knot_step, lam=lam)
	ky_n, kx_n = By.shape[1], Bx.shape[1]
	K = ky_n * kx_n

	col_1 = int(column_1based or 0)
	strap_half_w = 5
	strap_0 = physical_strap_columns(nx, col_1, expand=0, flux_cube=flux_raw if col_1 <= 0 else None)
	if col_1 > 0:
		strap_cols = physical_strap_columns(nx, col_1, expand=1, flux_cube=None)
		strap_3 = physical_strap_columns(nx, col_1, expand=3, flux_cube=None)
		strap_5 = physical_strap_columns(nx, col_1, expand=strap_half_w, flux_cube=None)
	elif len(strap_0) > 0:
		strap_cols = np.array(sorted({int(c + d) for c in strap_0 for d in range(-1, 2) if 0 <= c + d < nx}), dtype=int)
		strap_3 = np.array(sorted({int(c + d) for c in strap_0 for d in range(-3, 4) if 0 <= c + d < nx}), dtype=int)
		strap_5 = np.array(sorted({int(c + d) for c in strap_0 for d in range(-strap_half_w, strap_half_w + 1) if 0 <= c + d < nx}), dtype=int)
	else:
		strap_cols = np.array([], dtype=int)
		strap_3 = np.array([], dtype=int)
		strap_5 = np.array([], dtype=int)
	strap_2d = np.zeros((ny, nx), dtype=bool)
	strap_3_2d = np.zeros((ny, nx), dtype=bool)
	if len(strap_cols) > 0:
		strap_2d[:, strap_cols] = True
	if len(strap_3) > 0:
		strap_3_2d[:, strap_3] = True

	q_idx = quiet_ref_indices(
		flux_raw, mjd, ref_ind, time_window=0.85, max_frames=300,
		ref_start=ref_start, ref_stop=ref_stop, use_gpu=use_gpu
	)
	if n_partial_zero > 0 and len(q_idx) > 0:
		q_keep = q_idx[valid_f[q_idx]]
		if len(q_keep) > 0:
			q_idx = q_keep
		elif np.any(valid_f):
			q_idx = np.flatnonzero(valid_f)[:min(30, int(np.sum(valid_f)))]
	if has_non_imaging or has_off_ccd or (trans_nan_3d is not None and np.any(trans_nan_3d[q_idx])):
		q_sh = []
		for i in q_idx:
			bad_q = non_imaging_2d | (trans_nan_3d[i] if trans_nan_3d is not None else False)
			im_q = np.where(bad_q, np.nan, np.asarray(flux_raw[i], dtype=np.float64))
			med_qi = float(np.nanmedian(im_q)) if np.isfinite(im_q).any() else 0.0
			sh_im = _shift_one(np.where(np.isfinite(im_q), im_q, med_qi), sh_arr[i])
			if np.any(~np.isfinite(im_q)):
				bad_qs = nd_shift((~np.isfinite(im_q)).astype(np.float64), [float(sh_arr[i, 0]), float(sh_arr[i, 1])], mode='constant', cval=1.0, order=1) > 0.15
				sh_im[bad_qs] = np.nan
			q_sh.append(sh_im)
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			ref_0 = np.nanmedian(np.stack(q_sh, axis=0), axis=0)
		del q_sh
		on_ccd_ref = np.isfinite(ref_0) & imaging_mask_2d
	elif use_gpu:
		q_shifted = gpu_shift_star_only_and_nan(
			flux_raw[q_idx], np.zeros((len(q_idx), ny, nx), dtype=np.float32),
			sh_arr[q_idx], bad_frames[q_idx], out_dtype=np.float64, chunk=c_step
		)
		ref_0 = np.nanmedian(q_shifted, axis=0)
		del q_shifted
		on_ccd_ref = np.isfinite(ref_0)
	else:
		q_shifted = np.array([_shift_one(np.nan_to_num(flux_raw[i]), sh_arr[i]) for i in q_idx], dtype=np.float64)
		ref_0 = np.nanmedian(q_shifted, axis=0)
		del q_shifted
		on_ccd_ref = np.isfinite(ref_0)

	ref_for_w = np.where(on_ccd_ref, ref_0, np.nan)
	w_static, R_star, sigma_q, sat_mask, exclude_hunt_al = build_spline_static_weights(
		ref_for_w, eflux, gaia_df, wcs, strap_cols, center_xy=center_xy,
		center_half=center_half, min_sky_frac=min_sky_frac, use_gpu=use_gpu
	)
	if not np.all(on_ccd_ref):
		w_static = np.where(on_ccd_ref, w_static, 0.0)
		exclude_hunt_al = exclude_hunt_al | (~on_ccd_ref)
	if holdout_mask_2d is not None:
		hm_2d = np.asarray(holdout_mask_2d, dtype=bool)
		w_static = np.where(hm_2d, 0.0, w_static)
		exclude_hunt_al = exclude_hunt_al | hm_2d
	w_off_2d = w_static * (~(strap_3_2d if conv_strap else strap_2d))
	edge_left_strap = False
	edge_right_strap = False
	bw = min(10, nx // 4) if nx >= 24 else 0
	ebw = min(5, nx // 6) if nx >= 24 else 0
	s0_2d = np.zeros((ny, nx), dtype=bool)
	if len(strap_0) > 0:
		s0_2d[:, strap_0] = True
	if conv_strap and len(strap_0) > 0 and bw > 0 and ebw > 0:
		# Prevent unconstrained 9-px B-spline boundary extrapolation when `strap_3` wipes out
		# the outermost `ebw` columns of a cutout edge (e.g. `strap_3 = 81..89` on a 90x90 cutout).
		if int(np.sum((w_off_2d[:, :ebw] > 0.10) & on_ccd_ref[:, :ebw])) < 2 * ebw:
			edge_left_strap = True
			w_off_2d[:, :bw] = np.maximum(w_off_2d[:, :bw], 0.35 * w_static[:, :bw] * (~s0_2d[:, :bw]))
		if int(np.sum((w_off_2d[:, nx - ebw:] > 0.10) & on_ccd_ref[:, nx - ebw:])) < 2 * ebw:
			edge_right_strap = True
			w_off_2d[:, nx - bw:] = np.maximum(w_off_2d[:, nx - bw:], 0.35 * w_static[:, nx - bw:] * (~s0_2d[:, nx - bw:]))
	if np.mean(w_off_2d > 0) < 0.20:
		w_off_2d = w_static * (~strap_2d) if np.mean(w_static * (~strap_2d) > 0) >= 0.20 else w_static

	if conv_strap and multi_comp:
		comp_objs_off = []
		comp_objs_all = []
		b_ref0 = np.zeros((ny, nx), dtype=np.float64)
		for cm, cy0, cy1, cx0, cx1 in comps:
			By_i, Bx_i, P_i = build_separable_2d_spline(cy1 - cy0, cx1 - cx0, knot_step=knot_step, lam=lam)
			cm_sub = cm[cy0:cy1, cx0:cx1]
			w_oi = w_off_2d[cy0:cy1, cx0:cx1] * cm_sub
			w_ai = w_static[cy0:cy1, cx0:cx1] * cm_sub
			cf_oi = cho_factor(separable_normal_matrix(By_i, Bx_i, w_oi, P_i), lower=True)
			cf_ai = cho_factor(separable_normal_matrix(By_i, Bx_i, w_ai, P_i), lower=True)
			if use_gpu:
				By_ig = cp.asarray(By_i, dtype=cp.float64)
				Bx_ig = cp.asarray(Bx_i, dtype=cp.float64)
				P_ig = cp.asarray(P_i, dtype=cp.float64)
				g_oi = (By_ig, Bx_ig, P_ig, cp.asarray(cf_oi[0], dtype=cp.float64))
				g_ai = (By_ig, Bx_ig, P_ig, cp.asarray(cf_ai[0], dtype=cp.float64))
			else:
				g_oi = None
				g_ai = None
			comp_objs_off.append((By_i, Bx_i, P_i, cf_oi, g_oi))
			comp_objs_all.append((By_i, Bx_i, P_i, cf_ai, g_ai))
			r_sub = np.nan_to_num(ref_0[cy0:cy1, cx0:cx1], nan=0.0)
			rhs_i = _proj_spline_batch_cpu(By_i, Bx_i, (w_oi * r_sub)[None, :, :])[0]
			bi = _eval_spline_batch_cpu(By_i, Bx_i, cho_solve(cf_oi, rhs_i)[None, :])[0]
			b_ref0[cy0:cy1, cx0:cx1] = np.where(cm_sub, bi, b_ref0[cy0:cy1, cx0:cx1])
	else:
		H_off = separable_normal_matrix(By, Bx, w_off_2d, P_pen)
		H_all = separable_normal_matrix(By, Bx, w_static, P_pen)
		cf_off = cho_factor(H_off, lower=True)
		cf_all = cho_factor(H_all, lower=True)

		rhs_ref = _proj_spline_batch_cpu(By, Bx, (w_off_2d * np.nan_to_num(ref_0, nan=0.0))[None, :, :])[0]
		b_ref0 = _eval_spline_batch_cpu(By, Bx, cho_solve(cf_off, rhs_ref)[None, :])[0]
	eps_ref0 = np.zeros(nx, dtype=np.float64)
	ref_strap_cols = strap_5 if conv_strap else strap_cols
	if len(ref_strap_cols) > 0:
		for c in ref_strap_cols:
			rows_ok = (w_static[:, c] > 0.20) & on_ccd_ref[:, c] & (b_ref0[:, c] > 3.0 * sigma_q)
			if rows_ok.sum() >= 4:
				ratios = (ref_0[rows_ok, c] - b_ref0[rows_ok, c]) / b_ref0[rows_ok, c]
				eps_ref0[c] = np.clip(float(np.nanmedian(ratios)), -0.02, 0.12)

	# Anchor Pass-1 off-strap B-spline all the way to the cutout edge when a strap bundle touches
	# a boundary (e.g. X=84..89), pre-dividing boundary columns by (1 + eps_ref0) at 0.35 * w_static.
	p1_edge_sfac = None
	if conv_strap and (edge_left_strap or edge_right_strap):
		edge_mask_x = np.zeros(nx, dtype=bool)
		if edge_left_strap:
			edge_mask_x[:bw] = True
		if edge_right_strap:
			edge_mask_x[nx - bw:] = True
		p1_edge_sfac = np.where(edge_mask_x, np.maximum(1.0 + eps_ref0, 0.85), 1.0)
		w_off_2d = np.where(edge_mask_x[None, :] & (~s0_2d), np.maximum(w_off_2d, 0.35 * w_static), w_off_2d)
		if multi_comp:
			for ci, (cm, cy0, cy1, cx0, cx1) in enumerate(comps):
				By_i, Bx_i, P_i, _, g_oi = comp_objs_off[ci]
				w_oi = w_off_2d[cy0:cy1, cx0:cx1] * cm[cy0:cy1, cx0:cx1]
				cf_oi = cho_factor(separable_normal_matrix(By_i, Bx_i, w_oi, P_i), lower=True)
				if use_gpu and g_oi is not None:
					g_oi = (g_oi[0], g_oi[1], g_oi[2], cp.asarray(cf_oi[0], dtype=cp.float64))
				comp_objs_off[ci] = (By_i, Bx_i, P_i, cf_oi, g_oi)
		else:
			cf_off = cho_factor(separable_normal_matrix(By, Bx, w_off_2d, P_pen), lower=True)
	b_ref0_tot = b_ref0 * (1.0 + eps_ref0[None, :])
	ref_star0 = np.where(on_ccd_ref, np.nan_to_num(ref_0 - b_ref0_tot, nan=0.0), 0.0)
	t_exp_eff = estimate_effective_texp(flux_raw, eflux, mjd, on_ccd_ref, texp_seconds=texp_seconds)

	# 1. Back-shift static star template into raw detector coordinates -> compact float32 D_work
	if use_gpu:
		D_work = gpu_backshift_single_ref(flux_raw, ref_star0, sh_arr, bad_frames, out_dtype=np.float32, chunk=c_step)
	else:
		D_work = _cpu_backshift_single_ref(flux_raw, ref_star0, sh_arr, bad_frames, n_jobs=n_jobs, out_dtype=np.float32)

	dyn_bleed_3d = grow_dynamic_bleed_mask(flux_raw, D_work, sat_thresh=fullwell_counts)
	n_dyn_bleed_frames = int(np.sum(np.any(dyn_bleed_3d, axis=(1, 2)))) if dyn_bleed_3d is not None else 0
	if dyn_bleed_3d is not None and trans_nan_3d is not None:
		dyn_bleed_3d |= trans_nan_3d
		dyn_bad_3d = dyn_bleed_3d
	elif dyn_bleed_3d is not None:
		dyn_bad_3d = dyn_bleed_3d
	else:
		dyn_bad_3d = trans_nan_3d
	del dyn_bleed_3d

	# 2. Convolutional shifting strap path (default) vs legacy static strap path
	eps_tc = None
	strap_diag = dict(rank_used=0, tap_var_r2=0.0, tap_var_r3=0.0, n_hi_frames=0, fallback_static=False)
	flat_tier = 'OFF'
	flat_diag = {}
	eps_col = np.zeros(nx, dtype=np.float64)
	gamma_t = np.ones(T, dtype=np.float64)
	multi_comp_done = False
	sky_med = None

	if conv_strap and multi_comp:
		multi_comp_done = True
		# Component-isolated path: never bridges zero gaps or isolated collateral strips;
		# stores only per-component spline coefficients `A_comp[ci]` in RAM.
		inv_texp = 1.0 / max(float(t_exp_eff), 1.0)
		sig_q2 = float(sigma_q) ** 2
		prnu2 = float(prnu_frac) ** 2
		star_var_2d = (0.035 * R_star) ** 2
		irls_tol = 0.15 * float(sigma_q)
		strap_var_frac2 = float(strap_resid_frac) ** 2
		has_strap_1 = len(strap_cols) > 0
		A_comp = [
			np.empty((T, comp_objs_off[ci][0].shape[1] * comp_objs_off[ci][1].shape[1]), dtype=np.float64)
			for ci in range(len(comps))
		]
		sky_med = np.empty(T, dtype=np.float64)
		cm_primary = comps[0][0]

		# Pass 1: off-strap Huber IRLS per component
		p1_sf_mc = np.broadcast_to(p1_edge_sfac[None, None, :], (1, 1, nx)) if p1_edge_sfac is not None else None
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			d_c = np.asarray(D_work[s0:s1], dtype=np.float64)
			z_c = (~np.isfinite(d_c)) | (~on_ccd_ref[None, :, :]) | bad_frames[s0:s1, None, None]
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
				z_c = z_c | dyn_bad_3d[s0:s1]
			sf_mc = np.broadcast_to(p1_sf_mc, (s1 - s0, 1, nx)) if p1_sf_mc is not None else None
			b_c, a_news = _solve_component_splines_batch(
				d_c, z_c, w_off_2d, comps, comp_objs_off, n_cg=n_cg, irls_k=(3.5, 2.5),
				inv_texp=inv_texp, sig_q2=sig_q2, prnu2=prnu2, star_var_2d=star_var_2d,
				sfac_c=sf_mc, max_irls=8, irls_tol=irls_tol, valid_mask=valid_f[s0:s1],
				use_gpu=use_gpu, cp=cp if use_gpu else None,
			)
			for ci in range(len(comps)):
				A_comp[ci][s0:s1] = a_news[ci]
			sky_med[s0:s1] = np.nanmedian(b_c[:, cm_primary], axis=1)

		# Pass 2: convolutional strap model per component intersecting `strap_0`
		blk_for_strap, _ = _find_glare_blocks(mjd, sky_med, valid_f, min_hi_frames=8)
		eps_tc = np.zeros((T, nx), dtype=np.float64)
		comp_strap_bases = [None] * len(comps)
		comp_strap_local = [np.array([], dtype=int)] * len(comps)
		if len(strap_0) > 0:
			best_rank = 0
			n_hi_max = 0
			eps_set_p2 = np.zeros(nx, dtype=bool)
			for ci, (cm, cy0, cy1, cx0, cx1) in enumerate(comps):
				s0_loc = strap_0[(strap_0 >= cx0) & (strap_0 < cx1)] - cx0
				if len(s0_loc) == 0:
					continue
				comp_strap_local[ci] = s0_loc
				cm_sub = cm[cy0:cy1, cx0:cx1]
				By_i, Bx_i = comp_objs_off[ci][0], comp_objs_off[ci][1]
				dyn_sub = dyn_bad_3d[:, cy0:cy1, cx0:cx1] if dyn_bad_3d is not None else None
				ep_i, sd_i = fit_convolutional_strap_model(
					D_work[:, cy0:cy1, cx0:cx1], A_comp[ci], By_i, Bx_i, sky_med, mjd, valid_f,
					s0_loc, w_static[cy0:cy1, cx0:cx1] * cm_sub, sat_mask[cy0:cy1, cx0:cx1],
					on_ccd_ref[cy0:cy1, cx0:cx1] & cm_sub, dyn_sub, sigma_q,
					block_id=blk_for_strap, half_w=strap_half_w, n_alt=4, use_gpu=use_gpu, q_idx=q_idx,
				)
				comp_strap_bases[ci] = sd_i.get('_basis')
				best_rank = max(best_rank, int(sd_i.get('rank_used', 0)))
				n_hi_max = max(n_hi_max, int(sd_i.get('n_hi_frames', 0)))
				aff_loc = sorted({int(c0 + d) for c0 in s0_loc for d in range(-strap_half_w, strap_half_w + 1) if 0 <= c0 + d < (cx1 - cx0)})
				for lc in aff_loc:
					gc = cx0 + lc
					if np.any(cm_sub[:, lc]) and (not eps_set_p2[gc]):
						eps_tc[:, gc] = ep_i[:, lc]
						eps_set_p2[gc] = True
				if sd_i.get('rank_used', 0) >= strap_diag.get('rank_used', 0):
					strap_diag = {k: v for k, v in sd_i.items() if k != '_basis'}
			strap_diag['rank_used'] = best_rank
			strap_diag['n_hi_frames'] = n_hi_max
		if valid_f.any():
			eps_col = np.median(eps_tc[valid_f], axis=0)

		# Pass 3: pre-hunt 6-mode zero-sum PSF-wing breathing clean (evaluating components per chunk)
		sh_spread = float(np.nanstd(sh_arr[valid_f])) if valid_f.any() else 0.0
		fit_pix_w = np.isfinite(ref_star0) & (ref_star0 > 12.0 * sigma_q) & (ref_star0 < 8.5e4) & (~strap_3_2d) & (~sat_mask) & on_ccd_ref
		if center_xy is not None:
			yy, xx = np.mgrid[:ny, :nx]
			fit_pix_w &= np.hypot(xx - center_xy[0], yy - center_xy[1]) > 6.0
		if sh_spread < 0.12 and fit_pix_w.sum() >= 60:
			modes6 = build_zero_sum_6modes()
			B6 = np.column_stack([fftconvolve(ref_star0, m, mode='same').ravel() for m in modes6])
			fp_idx = np.flatnonzero(fit_pix_w.ravel())
			pinv_A6_6 = np.linalg.pinv(np.column_stack([B6[fp_idx], np.ones(len(fp_idx), dtype=np.float64)]))[:6]
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				C = s1 - s0
				d_c = np.asarray(D_work[s0:s1], dtype=np.float64)
				bsp_c = np.zeros((C, ny, nx), dtype=np.float64)
				for ci, (cm, cy0, cy1, cx0, cx1) in enumerate(comps):
					By_i, Bx_i = comp_objs_off[ci][0], comp_objs_off[ci][1]
					bi = _eval_spline_batch_cpu(By_i, Bx_i, A_comp[ci][s0:s1])
					bsp_c[:, cy0:cy1, cx0:cx1] = np.where(cm[None, cy0:cy1, cx0:cx1], bi, bsp_c[:, cy0:cy1, cx0:cx1])
				sfac_c = np.maximum(1.0 + eps_tc[s0:s1, None, :], 0.85)
				raw_pres_c = np.nan_to_num(d_c - bsp_c * sfac_c, nan=0.0)
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					raw_pres_c = np.where(dyn_bad_3d[s0:s1], 0.0, raw_pres_c)
				c6_c = raw_pres_c.reshape(C, ny * nx)[:, fp_idx] @ pinv_A6_6.T
				wmod_c = (c6_c @ B6.T).reshape(C, ny, nx)
				wmod_c -= np.median(wmod_c, axis=(1, 2), keepdims=True)
				D_work[s0:s1] = (d_c - wmod_c).astype(np.float32)

		# Pass 4a: segment-bounded matched-filter hunt strictly inside each component bbox
		hunted_3d = np.zeros((T, ny, nx), dtype=bool)
		if enable_hunt and prf_2d is not None:
			for ci, (cm, cy0, cy1, cx0, cx1) in enumerate(comps):
				By_i, Bx_i = comp_objs_off[ci][0], comp_objs_off[ci][1]
				h_sub = adaptive_segment_hunt(
					D_work[:, cy0:cy1, cx0:cx1], A_comp[ci], By_i, Bx_i, gamma_t,
					eps_col[cx0:cx1], mjd, prf_2d,
					exclude_hunt_al[cy0:cy1, cx0:cx1] | (~cm[cy0:cy1, cx0:cx1]),
					sigma_q, sigma_thresh=5.8, use_gpu=use_gpu, chunk=c_step,
					eps_tc=eps_tc[:, cx0:cx1],
				)
				hunted_3d[:, cy0:cy1, cx0:cx1] |= (h_sub & cm[None, cy0:cy1, cx0:cx1])
		if moving_mask is not None:
			hunted_3d |= np.asarray(moving_mask, dtype=bool)

		# Pass 4b: final joint active-subset Huber IRLS per component
		core_ok_2d = w_static > 0.0
		strap_var_2d = (strap_var_frac2 * strap_2d.astype(np.float64)) if has_strap_1 else None
		n_cg_chunk = 12 if bool(np.any(hunted_3d)) else n_cg
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			d_c = np.asarray(D_work[s0:s1], dtype=np.float64)
			z_c = hunted_3d[s0:s1] | (~np.isfinite(d_c)) | (~core_ok_2d[None, :, :]) | bad_frames[s0:s1, None, None]
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
				z_c = z_c | dyn_bad_3d[s0:s1]
			sfac_c = np.maximum(1.0 + eps_tc[s0:s1, None, :], 0.85)
			inits_c = [A_comp[ci][s0:s1] for ci in range(len(comps))]
			b_c, a_news = _solve_component_splines_batch(
				d_c, z_c, w_static, comps, comp_objs_all, n_cg=n_cg_chunk, irls_k=2.5,
				inv_texp=inv_texp, sig_q2=sig_q2, prnu2=prnu2, star_var_2d=star_var_2d,
				strap_var_2d=strap_var_2d, sfac_c=sfac_c, A_inits=inits_c,
				max_irls=8, irls_tol=irls_tol, valid_mask=valid_f[s0:s1],
				use_gpu=use_gpu, cp=cp if use_gpu else None,
			)
			for ci in range(len(comps)):
				A_comp[ci][s0:s1] = a_news[ci]
			sky_med[s0:s1] = np.nanmedian(b_c[:, cm_primary], axis=1)

		# Post-Pass-4 strap polish + opt-in Q2c column shrinkage per component + ALS closure
		if len(strap_0) > 0:
			eps_tc_pre_mc = eps_tc.copy()
			eps_set_p4 = np.zeros(nx, dtype=bool)
			for ci, (cm, cy0, cy1, cx0, cx1) in enumerate(comps):
				s0_loc = comp_strap_local[ci]
				if len(s0_loc) == 0:
					continue
				cm_sub = cm[cy0:cy1, cx0:cx1]
				By_i, Bx_i = comp_objs_off[ci][0], comp_objs_off[ci][1]
				dyn_sub = dyn_bad_3d[:, cy0:cy1, cx0:cx1] if dyn_bad_3d is not None else None
				h_sub = hunted_3d[:, cy0:cy1, cx0:cx1]
				ep_i = eps_tc[:, cx0:cx1]
				if comp_strap_bases[ci] is not None:
					fb_i = None if bool(np.any(h_sub)) else comp_strap_bases[ci]
					ep_i, sd_i = fit_convolutional_strap_model(
						D_work[:, cy0:cy1, cx0:cx1], A_comp[ci], By_i, Bx_i, sky_med, mjd, valid_f,
						s0_loc, w_static[cy0:cy1, cx0:cx1] * cm_sub, sat_mask[cy0:cy1, cx0:cx1],
						on_ccd_ref[cy0:cy1, cx0:cx1] & cm_sub, dyn_sub, sigma_q,
						block_id=blk_for_strap, half_w=strap_half_w, n_alt=4,
						hunted_3d=h_sub, fixed_basis=fb_i, use_gpu=use_gpu, q_idx=q_idx,
					)
					sd_i.pop('_basis', None)
				if float(strap_col_shrink_tau) > 0.0:
					ep_i = _apply_strap_column_shrinkage(
						ep_i, D_work[:, cy0:cy1, cx0:cx1], A_comp[ci], By_i, Bx_i, sky_med, valid_f,
						s0_loc, w_static[cy0:cy1, cx0:cx1] * cm_sub, sat_mask[cy0:cy1, cx0:cx1],
						on_ccd_ref[cy0:cy1, cx0:cx1] & cm_sub, dyn_sub, h_sub, sigma_q,
						t_exp_eff, tau=float(strap_col_shrink_tau), half_w=strap_half_w, use_gpu=use_gpu,
					)
				aff_loc = sorted({int(c0 + d) for c0 in s0_loc for d in range(-strap_half_w, strap_half_w + 1) if 0 <= c0 + d < (cx1 - cx0)})
				for lc in aff_loc:
					gc = cx0 + lc
					if np.any(cm_sub[:, lc]) and (not eps_set_p4[gc]):
						eps_tc[:, gc] = ep_i[:, lc]
						eps_set_p4[gc] = True
			deps_mc = np.max(np.abs(eps_tc - eps_tc_pre_mc), axis=1) * np.maximum(np.nan_to_num(sky_med, nan=0.0), 1.0)
			upd_mc = valid_f & (deps_mc > 0.05 * float(sigma_q))
			if np.any(upd_mc):
				upd_idx_mc = np.flatnonzero(upd_mc)
				for b0 in range(0, len(upd_idx_mc), c_step):
					sub_u = upd_idx_mc[b0:b0 + c_step]
					d_u = np.asarray(D_work[sub_u], dtype=np.float64)
					z_u = hunted_3d[sub_u] | (~np.isfinite(d_u)) | (~core_ok_2d[None, :, :]) | bad_frames[sub_u, None, None]
					if dyn_bad_3d is not None and np.any(dyn_bad_3d[sub_u]):
						z_u = z_u | dyn_bad_3d[sub_u]
					sfac_u = np.maximum(1.0 + eps_tc[sub_u, None, :], 0.85)
					inits_u = [A_comp[ci][sub_u] for ci in range(len(comps))]
					b_u, a_u = _solve_component_splines_batch(
						d_u, z_u, w_static, comps, comp_objs_all, n_cg=n_cg_chunk, irls_k=2.5,
						inv_texp=inv_texp, sig_q2=sig_q2, prnu2=prnu2, star_var_2d=star_var_2d,
						strap_var_2d=strap_var_2d, sfac_c=sfac_u, A_inits=inits_u,
						max_irls=2, irls_tol=irls_tol, valid_mask=valid_f[sub_u],
						use_gpu=use_gpu, cp=cp if use_gpu else None,
					)
					for ci in range(len(comps)):
						A_comp[ci][sub_u] = a_u[ci]
					sky_med[sub_u] = np.nanmedian(b_u[:, cm_primary], axis=1)
		if valid_f.any():
			eps_col = np.median(eps_tc[valid_f], axis=0)

		if glare_flat:
			flat_tier = 'T2'
			flat_diag = dict(skipped_reason='multi_comp')

		hunted_pix = hunted_3d.sum(axis=(1, 2))
		D_strap_orig = None
		B_final = np.empty((T, ny, nx), dtype=bkg_dtype)
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			b_st_c = np.zeros((s1 - s0, ny, nx), dtype=np.float64)
			for ci, (cm, cy0, cy1, cx0, cx1) in enumerate(comps):
				By_i, Bx_i = comp_objs_off[ci][0], comp_objs_off[ci][1]
				bi = _eval_spline_batch_cpu(By_i, Bx_i, A_comp[ci][s0:s1])
				b_st_c[:, cy0:cy1, cx0:cx1] = np.where(cm[None, cy0:cy1, cx0:cx1], bi, b_st_c[:, cy0:cy1, cx0:cx1])
			b_st_c *= np.maximum(1.0 + eps_tc[s0:s1, None, :], 0.85)
			if has_non_imaging:
				raw_ni_c = np.nan_to_num(np.asarray(flux_raw[s0:s1], dtype=np.float64)[:, non_imaging_2d], nan=0.0)
				b_st_c[:, non_imaging_2d] = raw_ni_c
			B_final[s0:s1] = b_st_c.astype(bkg_dtype, copy=False)
	elif conv_strap:
		A_cur = np.empty((T, K), dtype=np.float64)
		sky_med = np.empty(T, dtype=np.float64)
		inv_texp = 1.0 / max(float(t_exp_eff), 1.0)
		sig_q2 = float(sigma_q) ** 2
		prnu2 = float(prnu_frac) ** 2
		star_var_2d = (0.035 * R_star) ** 2
		irls_tol = 0.15 * float(sigma_q)
		pos_off_idx = np.flatnonzero((w_off_2d > 0.0).ravel())
		if len(pos_off_idx) == 0:
			pos_off_idx = np.flatnonzero(on_ccd_ref.ravel())

		if use_gpu:
			By_g = cp.asarray(By, dtype=np.float64)
			Bx_g = cp.asarray(Bx, dtype=np.float64)
			P_pen_g = cp.asarray(P_pen, dtype=np.float64)
			L_off_g = cp.asarray(cf_off[0], dtype=np.float64)
			L_all_g = cp.asarray(cf_all[0], dtype=np.float64)
			w_off_g = cp.asarray(w_off_2d, dtype=np.float64)
			w_static_g = cp.asarray(w_static, dtype=np.float64)
			on_ccd_g = cp.asarray(on_ccd_ref, dtype=cp.bool_)[None, :, :]
			star_var_g = cp.asarray(star_var_2d, dtype=np.float64)[None, :, :]
			pos_off_g = cp.asarray(pos_off_idx, dtype=cp.int64)
			p1_sf_g = cp.asarray(p1_edge_sfac, dtype=cp.float64)[None, None, :] if p1_edge_sfac is not None else None
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				C = s1 - s0
				d_raw_g = cp.asarray(D_work[s0:s1], dtype=np.float64)
				if p1_sf_g is not None:
					d_raw_g = d_raw_g / p1_sf_g
				zero_g = (~cp.isfinite(d_raw_g)) | (~on_ccd_g) | cp.asarray(bad_frames[s0:s1], dtype=cp.bool_)[:, None, None]
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					zero_g = zero_g | cp.asarray(dyn_bad_3d[s0:s1], dtype=cp.bool_)
				d_g = cp.where(zero_g, 0.0, d_raw_g)
				rhs_off_g = cp.matmul(cp.matmul(By_g.T[None, :, :], d_g * w_off_g[None, :, :]), Bx_g[None, :, :]).reshape(C, K)
				a_g = _gpu_cho_solve(L_off_g, rhs_off_g)
				if bool(cp.any(zero_g)):
					w_sub_g = cp.where(zero_g, 0.0, w_off_g[None, :, :])
					a_g = batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_off_g, w_sub_g, d_g, a_g, n_cg=4)
				bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g.reshape(C, ky_n, kx_n)), Bx_g.T[None, :, :])
				act_idx = np.flatnonzero(valid_f[s0:s1])
				for it_h in range(8):
					if len(act_idx) == 0:
						break
					k_eff = 3.5 if it_h == 0 else 2.5
					idx_g = cp.asarray(act_idx, dtype=cp.int64)
					ba_g = bsp_g[idx_g]
					da_g = d_g[idx_g]
					za_g = zero_g[idx_g]
					res_g = cp.where(za_g, 0.0, da_g - ba_g)
					rpos_g = cp.where(za_g, cp.nan, res_g).reshape(len(act_idx), ny * nx)[:, pos_off_g]
					med_r = cp.nan_to_num(cp.nanmedian(rpos_g, axis=1), nan=0.0)[:, None, None]
					sig_p_g = cp.sqrt(cp.maximum(ba_g, 0.0) * inv_texp + sig_q2 + prnu2 * (ba_g ** 2) + star_var_g)
					hw_g = cp.minimum(1.0, (k_eff * sig_p_g) / cp.maximum(cp.abs(res_g - med_r), 1e-6))
					wa_g = cp.where(za_g, 0.0, w_off_g[None, :, :] * hw_g)
					aa_new = batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_off_g, wa_g, da_g, a_g[idx_g], n_cg=n_cg)
					ba_new = cp.matmul(cp.matmul(By_g[None, :, :], aa_new.reshape(len(act_idx), ky_n, kx_n)), Bx_g.T[None, :, :])
					a_g[idx_g] = aa_new
					bsp_g[idx_g] = ba_new
					if it_h >= 1:
						act_idx = act_idx[cp.asnumpy(cp.max(cp.abs(ba_new - ba_g), axis=(1, 2))) > irls_tol]
				A_cur[s0:s1] = cp.asnumpy(a_g)
				sky_med[s0:s1] = cp.asnumpy(cp.nanmedian(bsp_g, axis=(1, 2)))
		else:
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				d_raw_c = np.asarray(D_work[s0:s1], dtype=np.float64)
				if p1_edge_sfac is not None:
					d_raw_c = d_raw_c / p1_edge_sfac[None, None, :]
				zero_c = (~np.isfinite(d_raw_c)) | (~on_ccd_ref[None, :, :]) | bad_frames[s0:s1, None, None]
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					zero_c = zero_c | dyn_bad_3d[s0:s1]
				d_c = np.where(zero_c, 0.0, d_raw_c)
				rhs_off = _proj_spline_batch_cpu(By, Bx, d_c * w_off_2d[None, :, :])
				a_c = cho_solve(cf_off, rhs_off.T).T
				if np.any(zero_c):
					w_sub_c = np.where(zero_c, 0.0, w_off_2d[None, :, :])
					a_c = batched_separable_pcg_cpu(By, Bx, P_pen, cf_off, w_sub_c, d_c, a_c, n_cg=4)
				bsp_c = _eval_spline_batch_cpu(By, Bx, a_c)
				act_idx = np.flatnonzero(valid_f[s0:s1])
				for it_h in range(8):
					if len(act_idx) == 0:
						break
					k_eff = 3.5 if it_h == 0 else 2.5
					ba_c = bsp_c[act_idx]
					da_c = d_c[act_idx]
					za_c = zero_c[act_idx]
					res_c = np.where(za_c, 0.0, da_c - ba_c)
					rpos_c = np.where(za_c, np.nan, res_c).reshape(len(act_idx), ny * nx)[:, pos_off_idx]
					with warnings.catch_warnings():
						warnings.simplefilter('ignore', RuntimeWarning)
						med_r = np.nan_to_num(np.nanmedian(rpos_c, axis=1), nan=0.0)[:, None, None]
					sig_p = np.sqrt(np.maximum(ba_c, 0.0) * inv_texp + sig_q2 + prnu2 * (ba_c ** 2) + star_var_2d[None, :, :])
					hw_c = np.minimum(1.0, (k_eff * sig_p) / np.maximum(np.abs(res_c - med_r), 1e-6))
					wa_c = np.where(za_c, 0.0, w_off_2d[None, :, :] * hw_c)
					aa_new = batched_separable_pcg_cpu(By, Bx, P_pen, cf_off, wa_c, da_c, a_c[act_idx], n_cg=n_cg)
					ba_new = _eval_spline_batch_cpu(By, Bx, aa_new)
					a_c[act_idx] = aa_new
					bsp_c[act_idx] = ba_new
					if it_h >= 1:
						act_idx = act_idx[np.max(np.abs(ba_new - ba_c), axis=(1, 2)) > irls_tol]
				A_cur[s0:s1] = a_c
				sky_med[s0:s1] = np.nanmedian(bsp_c, axis=(1, 2))

		blk_for_strap, _ = _find_glare_blocks(mjd, sky_med, valid_f, min_hi_frames=8)
		if len(strap_0) > 0:
			eps_tc, strap_diag = fit_convolutional_strap_model(
				D_work, A_cur, By, Bx, sky_med, mjd, valid_f, strap_0, w_static, sat_mask, on_ccd_ref,
				dyn_bad_3d, sigma_q, block_id=blk_for_strap, half_w=strap_half_w, n_alt=4,
				use_gpu=use_gpu, q_idx=q_idx,
			)
		else:
			eps_tc = np.zeros((T, nx), dtype=np.float64)
		if valid_f.any():
			eps_col = np.median(eps_tc[valid_f], axis=0)
	else:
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
				d_raw_g = cp.asarray(D_work[s0:s1], dtype=np.float64)
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					db_g = cp.asarray(dyn_bad_3d[s0:s1], dtype=cp.bool_)
					d_g = cp.where(db_g | (~cp.isfinite(d_raw_g)), 0.0, d_raw_g)
				else:
					db_g = None
					d_g = cp.nan_to_num(d_raw_g, nan=0.0)
				s_g = cp.matmul(By_g.T[None, :, :], d_g * w_static_g[None, :, :])
				S_all[s0:s1] = cp.asnumpy(s_g)
				rhs_off_g = cp.matmul(s_g * off_col_g[None, None, :], Bx_g[None, :, :]).reshape(s1 - s0, K)
				a_g = _gpu_cho_solve(L_off_g, rhs_off_g)
				if db_g is not None:
					w_sub_g = cp.where(db_g, 0.0, w_static_g[None, :, :] * off_col_g[None, None, :])
					a_g = batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_off_g, w_sub_g, d_g, a_g, n_cg=4)
				A_cur[s0:s1] = cp.asnumpy(a_g)
				bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g.reshape(s1 - s0, ky_n, kx_n)), Bx_g.T[None, :, :])
				sky_med[s0:s1] = cp.asnumpy(cp.nanmedian(bsp_g, axis=(1, 2)))
		else:
			off_col = (~strap_2d)[0, :].astype(np.float64)
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				d_raw_c = np.asarray(D_work[s0:s1], dtype=np.float64)
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					db_c = dyn_bad_3d[s0:s1]
					d_c = np.where(db_c | (~np.isfinite(d_raw_c)), 0.0, d_raw_c)
				else:
					db_c = None
					d_c = np.nan_to_num(d_raw_c, nan=0.0)
				s_c = np.matmul(By.T[None, :, :], d_c * w_static[None, :, :])
				S_all[s0:s1] = s_c
				rhs_off = np.matmul(s_c * off_col[None, None, :], Bx[None, :, :]).reshape(s1 - s0, K)
				a_c = cho_solve(cf_off, rhs_off.T).T
				if db_c is not None:
					w_sub_c = np.where(db_c, 0.0, w_off_2d[None, :, :])
					a_c = batched_separable_pcg_cpu(By, Bx, P_pen, cf_off, w_sub_c, d_c, a_c, n_cg=4)
				A_cur[s0:s1] = a_c
				bsp_c = _eval_spline_batch_cpu(By, Bx, a_c)
				sky_med[s0:s1] = np.nanmedian(bsp_c, axis=(1, 2))

		if len(strap_cols) > 0:
			D_strap_orig = np.asarray(D_work[:, :, strap_cols], dtype=np.float64)
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[:, :, strap_cols]):
				D_strap_orig = np.where(dyn_bad_3d[:, :, strap_cols], np.nan, D_strap_orig)
		else:
			D_strap_orig = None
		if len(strap_cols) > 0 and valid_f.any():
			hi_f = valid_f & (sky_med > np.nanpercentile(sky_med[valid_f], 70))
			if hi_f.sum() < 10:
				hi_f = valid_f
			Bx_strap = Bx[strap_cols, :]
			D_strap_hi = D_strap_orig[hi_f]
			A_hi = A_cur[hi_f]
			for _ in range(3):
				B_strap_hi = np.matmul(np.matmul(By[None, :, :], A_hi.reshape(-1, ky_n, kx_n)), Bx_strap.T[None, :, :])
				for ci, c in enumerate(strap_cols):
					wy = w_static[:, c]
					rows_ok = wy > 0.20
					if rows_ok.sum() < 4:
						continue
					bs = B_strap_hi[:, rows_ok, ci]
					rc = D_strap_hi[:, rows_ok, ci] - bs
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
				if dyn_bad_3d is not None:
					bad_f_dyn = np.flatnonzero(valid_f & np.any(dyn_bad_3d, axis=(1, 2)))
					for b0 in range(0, len(bad_f_dyn), c_step):
						bf_sub = bad_f_dyn[b0:b0 + c_step]
						if use_gpu:
							db_g = cp.asarray(dyn_bad_3d[bf_sub], dtype=cp.bool_)
							w_dyn_g = cp.where(db_g, 0.0, w_static_g[None, :, :])
							d_dyn_g = cp.nan_to_num(cp.asarray(D_work[bf_sub], dtype=cp.float64), nan=0.0)
							y_dyn_g = cp.where(db_g, 0.0, d_dyn_g / (1.0 + cp.asarray(eps_col, dtype=cp.float64)[None, None, :]))
							a_dyn_g = batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_all_g, w_dyn_g, y_dyn_g, cp.asarray(A_cur[bf_sub], dtype=cp.float64), n_cg=4)
							A_cur[bf_sub] = cp.asnumpy(a_dyn_g)
						else:
							w_dyn = np.where(dyn_bad_3d[bf_sub], 0.0, w_static[None, :, :])
							y_dyn = np.where(dyn_bad_3d[bf_sub], 0.0, np.nan_to_num(np.asarray(D_work[bf_sub], dtype=np.float64), nan=0.0) / (1.0 + eps_col[None, None, :]))
							A_cur[bf_sub] = batched_separable_pcg_cpu(By, Bx, P_pen, cf_all, w_dyn, y_dyn, A_cur[bf_sub], n_cg=4)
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
	fit_pix_w = np.isfinite(ref_star0) & (ref_star0 > 12.0 * sigma_q) & (ref_star0 < 8.5e4) & (~(strap_3_2d if conv_strap else strap_2d)) & (~sat_mask)
	if center_xy is not None:
		yy, xx = np.mgrid[:ny, :nx]
		fit_pix_w &= np.hypot(xx - center_xy[0], yy - center_xy[1]) > 6.0
	if (not multi_comp_done) and sh_spread < 0.12 and fit_pix_w.sum() >= 60:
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
				if conv_strap:
					sfac_g = cp.maximum(1.0 + cp.asarray(eps_tc[s0:s1], dtype=cp.float64)[:, None, :], 0.85)
				else:
					sfac_g = 1.0 + cp.asarray(gamma_t[s0:s1], dtype=np.float64)[:, None, None] * eps_g[None, None, :]
				raw_pres_g = cp.nan_to_num(d_g - bsp_g * sfac_g, nan=0.0)
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					raw_pres_g = cp.where(cp.asarray(dyn_bad_3d[s0:s1], dtype=cp.bool_), 0.0, raw_pres_g)
				pres_g = raw_pres_g.reshape(C, ny * nx)[:, fp_g]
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
				if conv_strap:
					sfac_c = np.maximum(1.0 + eps_tc[s0:s1, None, :], 0.85)
				else:
					sfac_c = 1.0 + gamma_t[s0:s1, None, None] * eps_col[None, None, :]
				raw_pres_c = np.nan_to_num(d_c - bsp_c * sfac_c, nan=0.0)
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					raw_pres_c = np.where(dyn_bad_3d[s0:s1], 0.0, raw_pres_c)
				pres_c = raw_pres_c.reshape(C, ny * nx)[:, fp_idx]
				c6_c = pres_c @ pinv_A6_6.T
				wmod_c = (c6_c @ B6.T).reshape(C, ny, nx)
				wmod_c -= np.median(wmod_c, axis=(1, 2), keepdims=True)
				D_work[s0:s1] = (d_c - wmod_c).astype(np.float32)

	# 4. Segment-bounded local-peak matched-filter transient & mover hunt
	if not multi_comp_done:
		if enable_hunt and prf_2d is not None:
			hunted_3d = adaptive_segment_hunt(
				D_work, A_cur, By, Bx, gamma_t, eps_col, mjd, prf_2d,
				exclude_hunt_al, sigma_q, sigma_thresh=5.8, use_gpu=use_gpu, chunk=c_step,
				eps_tc=eps_tc if conv_strap else None,
			)
		else:
			hunted_3d = np.zeros((T, ny, nx), dtype=bool)

		if moving_mask is not None:
			hunted_3d |= np.asarray(moving_mask, dtype=bool)

	# 5. Re-estimate static eps_col once (legacy conv_strap=False path only)
	if (not conv_strap) and len(strap_cols) > 0 and np.any(hunted_3d[:, :, strap_cols]) and valid_f.any():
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

	# 6. Chunked joint per-pixel Poisson+PRNU+star-wing Huber IRLS via Separable PCG
	pos_w_idx = np.flatnonzero(w_static.ravel() > 0.25)
	if len(pos_w_idx) == 0:
		pos_w_idx = np.flatnonzero(on_ccd_ref.ravel())
	core_ok_2d = w_static > 0.0
	star_var_2d = (0.035 * R_star) ** 2
	inv_texp = 1.0 / max(float(t_exp_eff), 1.0)
	prnu2 = float(prnu_frac) ** 2
	sig_q2 = float(sigma_q) ** 2
	strap_var_frac2 = float(strap_resid_frac) ** 2
	max_irls = 8
	irls_tol = 0.15 * float(sigma_q)
	if not multi_comp_done:
		hunted_pix = None

	if multi_comp_done:
		pass
	elif conv_strap:
		has_strap_1 = len(strap_cols) > 0
		any_hunt = bool(np.any(hunted_3d))
		if use_gpu:
			pos_idx_g = cp.asarray(pos_w_idx, dtype=cp.int64)
			core_ok_g = cp.asarray(core_ok_2d, dtype=cp.bool_)[None, :, :]
			star_var_g = cp.asarray(star_var_2d, dtype=np.float64)[None, :, :]
			strap_1_g = cp.asarray(strap_2d, dtype=cp.bool_)[None, :, :] if has_strap_1 else None
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				C = s1 - s0
				d_g = cp.asarray(D_work[s0:s1], dtype=np.float64)
				h_c = hunted_3d[s0:s1]
				zero_g = cp.asarray(h_c, dtype=cp.bool_) | (~cp.isfinite(d_g)) | (~core_ok_g) | cp.asarray(bad_frames[s0:s1], dtype=cp.bool_)[:, None, None]
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					zero_g = zero_g | cp.asarray(dyn_bad_3d[s0:s1], dtype=cp.bool_)
				sfac_g = cp.maximum(1.0 + cp.asarray(eps_tc[s0:s1], dtype=cp.float64)[:, None, :], 0.85)
				ysky_g = cp.where(zero_g, 0.0, cp.nan_to_num(d_g / sfac_g, nan=0.0))
				a_g = cp.asarray(A_cur[s0:s1], dtype=np.float64)
				bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g.reshape(C, ky_n, kx_n)), Bx_g.T[None, :, :])
				n_cg_chunk = 12 if any_hunt else n_cg

				act_idx = np.flatnonzero(valid_f[s0:s1])
				for it_h in range(max_irls):
					if len(act_idx) == 0:
						break
					k_eff = 2.5
					ca = len(act_idx)
					idx_g = cp.asarray(act_idx, dtype=cp.int64)
					da_g = d_g[idx_g]
					ya_g = ysky_g[idx_g]
					za_g = zero_g[idx_g]
					sa_g = sfac_g[idx_g]
					ba_g = bsp_g[idx_g]
					btot_g = cp.maximum(ba_g * sa_g, 0.0)
					res_g = cp.where(za_g, 0.0, cp.nan_to_num(da_g - ba_g * sa_g, nan=0.0))
					rpos_g = cp.where(za_g, cp.nan, res_g).reshape(ca, ny * nx)[:, pos_idx_g]
					med_r = cp.nan_to_num(cp.nanmedian(rpos_g, axis=1), nan=0.0)[:, None, None]
					base_v = btot_g * inv_texp + sig_q2 + prnu2 * (btot_g ** 2) + star_var_g
					extra_v = (strap_var_frac2 * (btot_g ** 2)) * strap_1_g if has_strap_1 else 0.0
					sig_p_g = cp.sqrt(base_v + extra_v)
					hw_g = cp.minimum(1.0, (k_eff * sig_p_g) / cp.maximum(cp.abs(res_g - med_r), 1e-6))
					wa_g = cp.where(za_g, 0.0, w_static_g[None, :, :] * hw_g)
					if has_strap_1:
						wa_g = wa_g * cp.where(strap_1_g, base_v / cp.maximum(base_v + extra_v, 1e-6), 1.0)
					aa_new = batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_all_g, wa_g, ya_g, a_g[idx_g], n_cg=n_cg_chunk)
					ba_new = cp.matmul(cp.matmul(By_g[None, :, :], aa_new.reshape(ca, ky_n, kx_n)), Bx_g.T[None, :, :])
					a_g[idx_g] = aa_new
					bsp_g[idx_g] = ba_new
					if it_h >= 1:
						act_idx = act_idx[cp.asnumpy(cp.max(cp.abs(ba_new - ba_g), axis=(1, 2))) > irls_tol]
				A_cur[s0:s1] = cp.asnumpy(a_g)
				sky_med[s0:s1] = cp.asnumpy(cp.nanmedian(bsp_g, axis=(1, 2)))
		else:
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				d_c = np.asarray(D_work[s0:s1], dtype=np.float64)
				h_c = hunted_3d[s0:s1]
				zero_c = h_c | (~np.isfinite(d_c)) | (~core_ok_2d[None, :, :]) | bad_frames[s0:s1, None, None]
				if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
					zero_c = zero_c | dyn_bad_3d[s0:s1]
				sfac_c = np.maximum(1.0 + eps_tc[s0:s1, None, :], 0.85)
				ysky_c = np.where(zero_c, 0.0, np.nan_to_num(d_c / sfac_c, nan=0.0))
				a_c = A_cur[s0:s1].copy()
				bsp_c = _eval_spline_batch_cpu(By, Bx, a_c)
				n_cg_chunk = 12 if any_hunt else n_cg

				act_idx = np.flatnonzero(valid_f[s0:s1])
				for it_h in range(max_irls):
					if len(act_idx) == 0:
						break
					k_eff = 2.5
					ca = len(act_idx)
					da_c = d_c[act_idx]
					ya_c = ysky_c[act_idx]
					za_c = zero_c[act_idx]
					sa_c = sfac_c[act_idx]
					ba_c = bsp_c[act_idx]
					btot_c = np.maximum(ba_c * sa_c, 0.0)
					res_c = np.where(za_c, 0.0, np.nan_to_num(da_c - ba_c * sa_c, nan=0.0))
					rpos_c = np.where(za_c, np.nan, res_c).reshape(ca, ny * nx)[:, pos_w_idx]
					with warnings.catch_warnings():
						warnings.simplefilter('ignore', RuntimeWarning)
						med_r = np.nan_to_num(np.nanmedian(rpos_c, axis=1), nan=0.0)[:, None, None]
					base_v = btot_c * inv_texp + sig_q2 + prnu2 * (btot_c ** 2) + star_var_2d[None, :, :]
					extra_v = (strap_var_frac2 * (btot_c ** 2)) * strap_2d[None, :, :] if has_strap_1 else 0.0
					sig_p_c = np.sqrt(base_v + extra_v)
					hw_c = np.minimum(1.0, (k_eff * sig_p_c) / np.maximum(np.abs(res_c - med_r), 1e-6))
					wa_c = np.where(za_c, 0.0, w_static[None, :, :] * hw_c)
					if has_strap_1:
						wa_c = wa_c * np.where(strap_2d[None, :, :], base_v / np.maximum(base_v + extra_v, 1e-6), 1.0)
					aa_new = batched_separable_pcg_cpu(By, Bx, P_pen, cf_all, wa_c, ya_c, a_c[act_idx], n_cg=n_cg_chunk)
					ba_new = _eval_spline_batch_cpu(By, Bx, aa_new)
					a_c[act_idx] = aa_new
					bsp_c[act_idx] = ba_new
					if it_h >= 1:
						act_idx = act_idx[np.max(np.abs(ba_new - ba_c), axis=(1, 2)) > irls_tol]
				A_cur[s0:s1] = a_c
				sky_med[s0:s1] = np.nanmedian(bsp_c, axis=(1, 2))

		# Post-Pass-4 strap polish: re-fit `g_r(t)` against updated `A_cur` excluding `hunted_3d`,
		# then close the `(A_cur, eps_tc)` ALS loop with one warm-started PCG polish on changed frames.
		eps_tc_pre = eps_tc.copy()
		if len(strap_0) > 0 and strap_diag.get('_basis') is not None:
			fb_use = None if (len(strap_5) > 0 and bool(np.any(hunted_3d[:, :, strap_5]))) else strap_diag['_basis']
			eps_tc, strap_diag = fit_convolutional_strap_model(
				D_work, A_cur, By, Bx, sky_med, mjd, valid_f, strap_0, w_static, sat_mask, on_ccd_ref,
				dyn_bad_3d, sigma_q, block_id=blk_for_strap, half_w=strap_half_w, n_alt=4,
				hunted_3d=hunted_3d, fixed_basis=fb_use, use_gpu=use_gpu, q_idx=q_idx,
			)
		strap_diag.pop('_basis', None)
		strap_diag['edge_left_strap'] = bool(edge_left_strap)
		strap_diag['edge_right_strap'] = bool(edge_right_strap)
		if len(strap_0) > 0 and float(strap_col_shrink_tau) > 0.0:
			eps_tc = _apply_strap_column_shrinkage(
				eps_tc, D_work, A_cur, By, Bx, sky_med, valid_f, strap_0, w_static, sat_mask,
				on_ccd_ref, dyn_bad_3d, hunted_3d, sigma_q, t_exp_eff,
				tau=float(strap_col_shrink_tau), half_w=strap_half_w, use_gpu=use_gpu,
			)
		if len(strap_0) > 0:
			n_cg_u = 12 if any_hunt else 6
			deps_t = np.max(np.abs(eps_tc - eps_tc_pre), axis=1) * np.maximum(np.nan_to_num(sky_med, nan=0.0), 1.0)
			upd_f = np.flatnonzero(valid_f & (deps_t > 0.05 * float(sigma_q)))
			if len(upd_f) > 0:
				if use_gpu:
					for b0 in range(0, len(upd_f), c_step):
						sub_u = upd_f[b0:b0 + c_step]
						cu = len(sub_u)
						du_g = cp.asarray(D_work[sub_u], dtype=np.float64)
						zu_g = cp.asarray(hunted_3d[sub_u], dtype=cp.bool_) | (~cp.isfinite(du_g)) | (~core_ok_g) | cp.asarray(bad_frames[sub_u], dtype=cp.bool_)[:, None, None]
						if dyn_bad_3d is not None and np.any(dyn_bad_3d[sub_u]):
							zu_g = zu_g | cp.asarray(dyn_bad_3d[sub_u], dtype=cp.bool_)
						su_g = cp.maximum(1.0 + cp.asarray(eps_tc[sub_u], dtype=cp.float64)[:, None, :], 0.85)
						yu_g = cp.where(zu_g, 0.0, cp.nan_to_num(du_g / su_g, nan=0.0))
						au_g = cp.asarray(A_cur[sub_u], dtype=np.float64)
						bu_g = cp.matmul(cp.matmul(By_g[None, :, :], au_g.reshape(cu, ky_n, kx_n)), Bx_g.T[None, :, :])
						for _ in range(2):
							bt_g = cp.maximum(bu_g * su_g, 0.0)
							ru_g = cp.where(zu_g, 0.0, cp.nan_to_num(du_g - bu_g * su_g, nan=0.0))
							rp_g = cp.where(zu_g, cp.nan, ru_g).reshape(cu, ny * nx)[:, pos_idx_g]
							mr_g = cp.nan_to_num(cp.nanmedian(rp_g, axis=1), nan=0.0)[:, None, None]
							bv_g = bt_g * inv_texp + sig_q2 + prnu2 * (bt_g ** 2) + star_var_g
							ev_g = (strap_var_frac2 * (bt_g ** 2)) * strap_1_g if has_strap_1 else 0.0
							sp_g = cp.sqrt(bv_g + ev_g)
							hw_g = cp.minimum(1.0, (2.5 * sp_g) / cp.maximum(cp.abs(ru_g - mr_g), 1e-6))
							wu_g = cp.where(zu_g, 0.0, w_static_g[None, :, :] * hw_g)
							if has_strap_1:
								wu_g = wu_g * cp.where(strap_1_g, bv_g / cp.maximum(bv_g + ev_g, 1e-6), 1.0)
							au_g = batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_all_g, wu_g, yu_g, au_g, n_cg=n_cg_u)
							bu_g = cp.matmul(cp.matmul(By_g[None, :, :], au_g.reshape(cu, ky_n, kx_n)), Bx_g.T[None, :, :])
						A_cur[sub_u] = cp.asnumpy(au_g)
						sky_med[sub_u] = cp.asnumpy(cp.nanmedian(bu_g, axis=(1, 2)))
				else:
					for b0 in range(0, len(upd_f), c_step):
						sub_u = upd_f[b0:b0 + c_step]
						cu = len(sub_u)
						du_c = np.asarray(D_work[sub_u], dtype=np.float64)
						zu_c = hunted_3d[sub_u] | (~np.isfinite(du_c)) | (~core_ok_2d[None, :, :]) | bad_frames[sub_u, None, None]
						if dyn_bad_3d is not None and np.any(dyn_bad_3d[sub_u]):
							zu_c = zu_c | dyn_bad_3d[sub_u]
						su_c = np.maximum(1.0 + eps_tc[sub_u, None, :], 0.85)
						yu_c = np.where(zu_c, 0.0, np.nan_to_num(du_c / su_c, nan=0.0))
						au_c = A_cur[sub_u].copy()
						bu_c = _eval_spline_batch_cpu(By, Bx, au_c)
						for _ in range(2):
							bt_c = np.maximum(bu_c * su_c, 0.0)
							ru_c = np.where(zu_c, 0.0, np.nan_to_num(du_c - bu_c * su_c, nan=0.0))
							rp_c = np.where(zu_c, np.nan, ru_c).reshape(cu, ny * nx)[:, pos_w_idx]
							with warnings.catch_warnings():
								warnings.simplefilter('ignore', RuntimeWarning)
								mr_c = np.nan_to_num(np.nanmedian(rp_c, axis=1), nan=0.0)[:, None, None]
							bv_c = bt_c * inv_texp + sig_q2 + prnu2 * (bt_c ** 2) + star_var_2d[None, :, :]
							ev_c = (strap_var_frac2 * (bt_c ** 2)) * strap_2d[None, :, :] if has_strap_1 else 0.0
							sp_c = np.sqrt(bv_c + ev_c)
							hw_c = np.minimum(1.0, (2.5 * sp_c) / np.maximum(np.abs(ru_c - mr_c), 1e-6))
							wu_c = np.where(zu_c, 0.0, w_static[None, :, :] * hw_c)
							if has_strap_1:
								wu_c = wu_c * np.where(strap_2d[None, :, :], bv_c / np.maximum(bv_c + ev_c, 1e-6), 1.0)
							au_c = batched_separable_pcg_cpu(By, Bx, P_pen, cf_all, wu_c, yu_c, au_c, n_cg=n_cg_u)
							bu_c = _eval_spline_batch_cpu(By, Bx, au_c)
						A_cur[sub_u] = au_c
						sky_med[sub_u] = np.nanmedian(bu_c, axis=(1, 2))
		if valid_f.any():
			eps_col = np.median(eps_tc[valid_f], axis=0)

		e_per_block = None
		block_id = None
		if glare_flat:
			base_valid_2d = on_ccd_ref & (~sat_mask) & (~always_zero_2d)
			if holdout_mask_2d is not None:
				base_valid_2d = base_valid_2d & (~np.asarray(holdout_mask_2d, dtype=bool))
			e_per_block, block_id, flat_tier, flat_diag = fit_crossfit_glare_flat(
				D_work, A_cur, By, Bx, eps_tc, base_valid_2d, hunted_3d, dyn_bad_3d,
				mjd, sky_med, valid_f, t_exp_eff, sigma_q, R_star,
				strap_3, always_zero_2d | (~on_ccd_ref), eta_star=0.035, sigma_pi_off=1.2e-3,
				n_irls=2, k_huber=2.5, chunk=c_step, include_straps=bool(glare_flat_include_straps),
				strap_demean_col=True, min_t1_blocks=int(glare_flat_min_blocks), use_gpu=use_gpu,
			)

		hunted_pix = hunted_3d.sum(axis=(1, 2))
		D_strap_orig = None
		B_final = np.empty((T, ny, nx), dtype=bkg_dtype)

		# Stream final background directly from (A_cur, eps_tc, e_per_block, b_ref0_tot)
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			if use_gpu:
				a_g = cp.asarray(A_cur[s0:s1], dtype=np.float64).reshape(s1 - s0, ky_n, kx_n)
				b_st_c = cp.asnumpy(cp.matmul(cp.matmul(By_g[None, :, :], a_g), Bx_g.T[None, :, :])) * np.maximum(1.0 + eps_tc[s0:s1, None, :], 0.85)
			else:
				b_st_c = _eval_spline_batch_cpu(By, Bx, A_cur[s0:s1]) * np.maximum(1.0 + eps_tc[s0:s1, None, :], 0.85)
			if e_per_block is not None and block_id is not None:
				bid_c = block_id[s0:s1]
				for b_val in set(bid_c.tolist()):
					eb_2d = e_per_block.get(b_val)
					if eb_2d is None:
						continue
					bm = bid_c == b_val
					b_st_c[bm] = b_st_c[bm] + eb_2d[None, :, :] * (b_st_c[bm] - b_ref0_tot[None, :, :])
			if has_off_ccd:
				raw_az_c = np.nan_to_num(np.asarray(flux_raw[s0:s1], dtype=np.float64)[:, always_zero_2d], nan=0.0)
				b_st_c[:, always_zero_2d] = raw_az_c
			B_final[s0:s1] = b_st_c.astype(bkg_dtype, copy=False)
	elif use_gpu:
		B_final = np.empty((T, ny, nx), dtype=bkg_dtype)
		pos_idx_g = cp.asarray(pos_w_idx, dtype=cp.int64)
		core_ok_g = cp.asarray(core_ok_2d, dtype=cp.bool_)[None, :, :]
		star_var_g = cp.asarray(star_var_2d, dtype=cp.float64)[None, :, :]
		always_zero_g = cp.asarray(always_zero_2d, dtype=cp.bool_)[None, :, :] if has_off_ccd else None
		eps_g = cp.asarray(eps_col, dtype=np.float64)
		strap_idx_g = cp.asarray(strap_cols, dtype=cp.int64) if len(strap_cols) > 0 else None
		has_straps = (len(strap_cols) > 0) and bool(np.any(np.abs(eps_col) > 1e-5))

		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			C = s1 - s0
			d_g = cp.asarray(D_work[s0:s1], dtype=np.float64)
			d_orig_s_g = cp.asarray(D_strap_orig[s0:s1], dtype=np.float64) if has_straps else None
			zero_g = cp.asarray(hunted_3d[s0:s1], dtype=cp.bool_) | (~cp.isfinite(d_g)) | (~core_ok_g)
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
				zero_g = zero_g | cp.asarray(dyn_bad_3d[s0:s1], dtype=cp.bool_)
			a_g = cp.asarray(A_cur[s0:s1], dtype=np.float64)
			gam_g = cp.asarray(gamma_t[s0:s1], dtype=np.float64)
			bsp_g = cp.matmul(cp.matmul(By_g[None, :, :], a_g.reshape(C, ky_n, kx_n)), Bx_g.T[None, :, :])
			w_g = cp.zeros((C, ny, nx), dtype=cp.float64)

			act_idx = np.arange(C, dtype=np.int64)
			for it_h in range(max_irls):
				if len(act_idx) == 0:
					break
				k_eff = 3.5 if it_h == 0 else 2.5
				ca = len(act_idx)
				idx_g = cp.asarray(act_idx, dtype=cp.int64)
				da_g = d_g[idx_g]
				za_g = zero_g[idx_g]
				aa_g = a_g[idx_g]
				ga_g = gam_g[idx_g]
				ba_g = bsp_g[idx_g]

				sfac_g = 1.0 + ga_g[:, None, None] * eps_g[None, None, :]
				btot_g = cp.maximum(ba_g * sfac_g, 0.0)
				res_g = cp.where(za_g, 0.0, cp.nan_to_num(da_g - ba_g * sfac_g, nan=0.0))
				rpos_g = cp.where(za_g, cp.nan, res_g).reshape(ca, ny * nx)[:, pos_idx_g]
				med_r = cp.nan_to_num(cp.nanmedian(rpos_g, axis=1), nan=0.0)[:, None, None]

				sig_pix_g = cp.sqrt(btot_g * inv_texp + sig_q2 + prnu2 * (btot_g ** 2) + star_var_g)
				hw_g = cp.minimum(1.0, (k_eff * sig_pix_g) / cp.maximum(cp.abs(res_g - med_r), 1e-6))
				wa_g = cp.where(za_g, 0.0, w_static_g[None, :, :] * hw_g)

				if has_straps:
					bs_s = ba_g[:, :, strap_idx_g]
					u_s = bs_s * eps_g[None, None, strap_idx_g]
					r_s = cp.nan_to_num(d_orig_s_g[idx_g] - bs_s, nan=0.0)
					w_s = wa_g[:, :, strap_idx_g]
					s_uu = cp.sum(w_s * (u_s ** 2), axis=(1, 2))
					tau2 = 0.04 * s_uu + (25.0 * sigma_q) ** 2
					ga_g = cp.clip((cp.sum(w_s * r_s * u_s, axis=(1, 2)) + tau2) / cp.maximum(s_uu + tau2, 1e-12), 0.65, 1.45)

				sfac_g = 1.0 + ga_g[:, None, None] * eps_g[None, None, :]
				ysky_g = cp.where(za_g, 0.0, cp.nan_to_num(da_g / sfac_g, nan=0.0))
				aa_new = batched_separable_pcg_gpu(By_g, Bx_g, P_pen_g, L_all_g, wa_g, ysky_g, aa_g, n_cg=n_cg)
				ba_new = cp.matmul(cp.matmul(By_g[None, :, :], aa_new.reshape(ca, ky_n, kx_n)), Bx_g.T[None, :, :])

				a_g[idx_g] = aa_new
				gam_g[idx_g] = ga_g
				bsp_g[idx_g] = ba_new
				w_g[idx_g] = wa_g

				if it_h >= 1:
					max_db = cp.asnumpy(cp.max(cp.abs(ba_new - ba_g), axis=(1, 2)))
					act_idx = act_idx[max_db > irls_tol]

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
			if always_zero_g is not None:
				raw_az_g = cp.nan_to_num(cp.asarray(flux_raw[s0:s1], dtype=cp.float64), nan=0.0)
				bf_g = cp.where(always_zero_g, raw_az_g, bf_g)
			B_final[s0:s1] = cp.asnumpy(bf_g.astype(cp.float32) if bkg_dtype == np.float32 else bf_g)
			A_cur[s0:s1] = cp.asnumpy(a_g)
			gamma_t[s0:s1] = cp.asnumpy(gam_g)
	else:
		B_final = np.empty((T, ny, nx), dtype=bkg_dtype)
		has_straps = (len(strap_cols) > 0) and bool(np.any(np.abs(eps_col) > 1e-5))
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			C = s1 - s0
			d_c = np.asarray(D_work[s0:s1], dtype=np.float64)
			zero_c = hunted_3d[s0:s1] | (~np.isfinite(d_c)) | (~core_ok_2d[None, :, :])
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[s0:s1]):
				zero_c = zero_c | dyn_bad_3d[s0:s1]
			a_c = A_cur[s0:s1].copy()
			gam_c = gamma_t[s0:s1].copy()
			bsp_c = _eval_spline_batch_cpu(By, Bx, a_c)
			w_c = np.zeros((C, ny, nx), dtype=np.float64)

			act_idx = np.arange(C, dtype=np.int64)
			for it_h in range(max_irls):
				if len(act_idx) == 0:
					break
				k_eff = 3.5 if it_h == 0 else 2.5
				ca = len(act_idx)
				da_c = d_c[act_idx]
				za_c = zero_c[act_idx]
				aa_c = a_c[act_idx]
				ga_c = gam_c[act_idx]
				ba_c = bsp_c[act_idx]

				sfac_c = 1.0 + ga_c[:, None, None] * eps_col[None, None, :]
				btot_c = np.maximum(ba_c * sfac_c, 0.0)
				res_c = np.where(za_c, 0.0, np.nan_to_num(da_c - ba_c * sfac_c, nan=0.0))
				rpos_c = np.where(za_c, np.nan, res_c).reshape(ca, ny * nx)[:, pos_w_idx]
				with warnings.catch_warnings():
					warnings.simplefilter('ignore', RuntimeWarning)
					med_r = np.nan_to_num(np.nanmedian(rpos_c, axis=1), nan=0.0)[:, None, None]

				sig_pix_c = np.sqrt(btot_c * inv_texp + sig_q2 + prnu2 * (btot_c ** 2) + star_var_2d[None, :, :])
				hw_c = np.minimum(1.0, (k_eff * sig_pix_c) / np.maximum(np.abs(res_c - med_r), 1e-6))
				wa_c = np.where(za_c, 0.0, w_static[None, :, :] * hw_c)

				if has_straps:
					bs_s = ba_c[:, :, strap_cols]
					u_s = bs_s * eps_col[None, None, strap_cols]
					r_s = np.nan_to_num(D_strap_orig[s0 + act_idx] - bs_s, nan=0.0)
					w_s = wa_c[:, :, strap_cols]
					s_uu = np.sum(w_s * (u_s ** 2), axis=(1, 2))
					tau2 = 0.04 * s_uu + (25.0 * sigma_q) ** 2
					ga_c = np.clip((np.sum(w_s * r_s * u_s, axis=(1, 2)) + tau2) / np.maximum(s_uu + tau2, 1e-12), 0.65, 1.45)

				sfac_c = 1.0 + ga_c[:, None, None] * eps_col[None, None, :]
				ysky_c = np.where(za_c, 0.0, np.nan_to_num(da_c / sfac_c, nan=0.0))
				aa_new = batched_separable_pcg_cpu(By, Bx, P_pen, cf_all, wa_c, ysky_c, aa_c, n_cg=n_cg)
				ba_new = _eval_spline_batch_cpu(By, Bx, aa_new)

				a_c[act_idx] = aa_new
				gam_c[act_idx] = ga_c
				bsp_c[act_idx] = ba_new
				w_c[act_idx] = wa_c

				if it_h >= 1:
					max_db = np.max(np.abs(ba_new - ba_c), axis=(1, 2))
					act_idx = act_idx[max_db > irls_tol]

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
			if has_off_ccd:
				raw_az_c = np.nan_to_num(np.asarray(flux_raw[s0:s1], dtype=np.float64)[:, always_zero_2d], nan=0.0)
				bf_c[:, always_zero_2d] = raw_az_c
			B_final[s0:s1] = bf_c.astype(bkg_dtype, copy=False)
			A_cur[s0:s1] = a_c
			gamma_t[s0:s1] = gam_c

	if not conv_strap:
		del D_work, D_strap_orig

	# 6b. Detector-coordinate residual strap row-jackknife (K1 Huber)
	strap_jk_diag = dict(enabled=False, n_strap_cols=0, n_active_frames=0, K_s=0)
	if conv_strap:
		if strap_jackknife and len(strap_5) > 0:
			B_jk, strap_jk_diag = _fit_strap_row_jackknife_huber(
				D_work, B_final, sky_med, q_idx, valid_f, strap_5, w_static,
				on_ccd_ref, sat_mask, dyn_bad_3d, t_exp_eff, sigma_q, r_h=5, huber_c=2.5,
				mjd=mjd, hunted_3d=hunted_3d,
			)
			strap_jk_diag['enabled'] = True
			if strap_jk_diag.get('K_s', 0) != 0:
				s3_ok = on_ccd_ref & (~non_imaging_2d)
				for s0 in range(0, T, c_step):
					s1 = min(T, s0 + c_step)
					bf_s = np.asarray(B_final[s0:s1], dtype=np.float64)
					bf_s[:, s3_ok] += B_jk[s0:s1][:, s3_ok]
					if has_off_ccd:
						raw_az_c = np.nan_to_num(np.asarray(flux_raw[s0:s1], dtype=np.float64)[:, always_zero_2d], nan=0.0)
						bf_s[:, always_zero_2d] = raw_az_c
					B_final[s0:s1] = bf_s.astype(bkg_dtype, copy=False)
			del B_jk
		del D_work

	# 7. Subtract background + straps in raw detector coordinates prior to order-5 shifting
	flux_for_shift = _MaskedRawCubeView(flux_raw, trans_nan_3d) if trans_nan_3d is not None else flux_raw
	shift_isolate_3d = dyn_bad_3d if n_dyn_bleed_frames > 0 else None
	if use_gpu:
		aligned_clean = gpu_shift_star_only_and_nan(
			flux_for_shift, B_final, sh_arr, bad_frames, out_dtype=out_dtype, chunk=c_step,
			isolate_mask_3d=shift_isolate_3d,
		)
	else:
		aligned_clean = _cpu_shift_star_only_and_nan(
			flux_for_shift, B_final, sh_arr, bad_frames, n_jobs=n_jobs, out_dtype=out_dtype,
			isolate_mask_3d=shift_isolate_3d,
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

	# 7a. Re-measure Earthshine-corrupted pointing-shift outliers strictly when star correlation improves
	shift_outlier_frames = []
	if refine_shift_outliers and ny >= 16 and nx >= 16 and np.any(valid_f):
		sh_arr, shift_outlier_frames = _refine_shift_outliers_from_s1(
			flux_for_shift, B_final, ref_clean, sh_arr, valid_f, q_idx, mjd,
			thr_px=0.25, max_shift=5, min_corr_gain=0.05, min_corr=0.12,
		)
		if shift_outlier_frames:
			fi_arr = np.asarray(shift_outlier_frames, dtype=np.int64)
			iso_sub = shift_isolate_3d[fi_arr] if shift_isolate_3d is not None else None
			if use_gpu:
				al_fix = gpu_shift_star_only_and_nan(
					flux_for_shift[fi_arr], B_final[fi_arr], sh_arr[fi_arr], bad_frames[fi_arr],
					out_dtype=out_dtype, chunk=c_step, isolate_mask_3d=iso_sub,
				)
			else:
				al_fix = _cpu_shift_star_only_and_nan(
					flux_for_shift[fi_arr], B_final[fi_arr], sh_arr[fi_arr], bad_frames[fi_arr],
					n_jobs=n_jobs, out_dtype=out_dtype, isolate_mask_3d=iso_sub,
				)
			aligned_clean[fi_arr] = al_fix
			aligned_clean[bad_frames] = np.nan

	# Prepare lag-verified PRNU gain `alpha_hat` on star-backshifted `D_work`, then free `D_work` prior to Stage-2
	prnu_flat_applied = False
	prnu_gain_diag = dict(mode='off', alpha=0.0)
	prnu_diff_3d = None
	pf_proj = None
	pf_ok = None
	sky_prnu_2d = None
	b_ref_prnu_2d = None
	alpha_hat = 0.0
	if prnu_flat is not None:
		pf_ok = on_ccd_ref & (~non_imaging_2d)
		pf_proj = _sanitize_and_project_prnu_flat(
			prnu_flat, pf_ok, w_static, By, Bx, P_pen,
			strap_5 if conv_strap else strap_cols,
		)
		if np.any(pf_proj != 0.0) and np.any(valid_f):
			with warnings.catch_warnings():
				warnings.simplefilter('ignore', RuntimeWarning)
				b_ref_prnu_2d = (
					np.nanmedian(np.asarray(B_final[q_idx], dtype=np.float64), axis=0)
					if len(q_idx) > 0 else np.zeros((ny, nx), dtype=np.float64)
				)
			b_ref_prnu_2d = np.nan_to_num(b_ref_prnu_2d, nan=0.0)
			min_prnu_pix = min(150, max(48, int(0.15 * ny * nx)))
			n_pf_avail = int(np.sum(pf_ok & (~sat_mask)))
			sky_prnu_2d = pf_ok & (~sat_mask) & (w_static > 0.55)
			if int(np.sum(sky_prnu_2d)) < max(min_prnu_pix, int(0.45 * n_pf_avail)):
				ref_v = ref_clean[pf_ok & (~sat_mask) & np.isfinite(ref_clean)]
				if ref_v.size >= 16:
					med_rc = float(np.median(ref_v))
					mad_rc = max(1.4826 * float(np.median(np.abs(ref_v - med_rc))), float(sigma_q))
					sky_prnu_2d = sky_prnu_2d | (
						pf_ok & (~sat_mask) & np.isfinite(ref_clean) & ((ref_clean - med_rc) <= 4.0 * mad_rc)
					)
			if int(np.sum(sky_prnu_2d)) < min_prnu_pix:
				sky_prnu_2d = pf_ok & (~sat_mask) & (w_static > 0.25)
			if int(np.sum(sky_prnu_2d)) < min_prnu_pix:
				sky_prnu_2d = pf_ok & (~sat_mask)
			if _prnu_gain_mode == 'fixed':
				alpha_hat = float(_prnu_gain_val)
				prnu_gain_diag = dict(mode='fixed', alpha=round(alpha_hat, 4))
			else:
				s1_sky_1d = sky_med if sky_med is not None else np.nanmedian(B_final, axis=(1, 2))
				alpha_hat, prnu_gain_diag = _estimate_prnu_scalar_gain_eb(
					flux_for_shift, ref_clean, sh_arr, bad_frames, B_final, b_ref_prnu_2d,
					s1_sky_1d, q_idx, valid_f, pf_proj, sky_prnu_2d, hunted_3d, dyn_bad_3d,
					trans_nan_3d, t_exp_eff, sigma_q, fullwell_counts, By, Bx, P_pen,
					use_gpu=use_gpu, n_jobs=n_jobs, chunk=c_step,
				)
		else:
			prnu_gain_diag = dict(mode=_prnu_gain_mode, alpha=0.0, reason='zero_prnu_flat')

	if diff:
		aligned_clean -= ref_clean.astype(out_dtype)[None, :, :]
		aligned_clean[bad_frames] = np.nan
	if has_non_imaging:
		non_img_non_zero = non_imaging_2d & (~always_zero_2d)
		if np.any(non_img_non_zero):
			aligned_clean[:, non_img_non_zero] = np.nan

	# 7b. Stage-2 zero-leak blind-spot refinement on elevated-sky aligned difference frames
	s2_hi_frames = None
	B_s2_for_prnu = None
	s2_strap_raw_upd = None
	stage2_diag = dict(mode=_s2_mode, enabled=bool(diff and stage2_refine and _s2_mode != 'none' and (not multi_comp)), n_active_frames=0)
	if diff and stage2_refine and _s2_mode != 'none' and (not multi_comp) and ny >= 25 and nx >= 25 and np.any(valid_f):
		sky_q = float(np.nanmedian(sky_med[q_idx])) if len(q_idx) > 0 else float(np.nanmedian(sky_med[valid_f]))
		if not np.isfinite(sky_q):
			sky_q = 0.0
		with warnings.catch_warnings():
			warnings.simplefilter('ignore', RuntimeWarning)
			mad_q = float(1.4826 * np.nanmedian(np.abs(sky_med[q_idx] - sky_q))) if len(q_idx) > 0 else 0.0
		if not np.isfinite(mad_q):
			mad_q = 0.0
		sky_q_hi, mad_q_hi = sky_q, mad_q
		sky_v = sky_med[valid_f & np.isfinite(sky_med)]
		if len(sky_v) >= 20:
			q60_sub = sky_v[sky_v <= float(np.percentile(sky_v, 60.0))]
			if len(q60_sub) >= 10:
				q60_med = float(np.median(q60_sub))
				if q60_med <= 1.5 * max(sky_q, 1.0):
					q60_mad = float(1.4826 * np.median(np.abs(q60_sub - q60_med)))
					sky_q_hi = max(sky_q_hi, q60_med)
					mad_q_hi = max(mad_q_hi, q60_mad)
		sky_q_hi_eff = min(sky_q_hi, 450.0)
		mad_q_hi_eff = min(mad_q_hi, max(3.0 * float(sigma_q), 25.0))
		hi_thresh = max(sky_q_hi_eff + 5.0 * max(mad_q_hi_eff, float(sigma_q)), 150.0)
		hi_frames = np.flatnonzero(valid_f & np.isfinite(sky_med) & (sky_med > hi_thresh))
		stage2_diag['n_active_frames'] = int(len(hi_frames))
		stage2_diag['n_hi_frames'] = int(len(hi_frames))
		stage2_diag['hi_thresh'] = round(float(hi_thresh), 2)
		if len(hi_frames) >= 4:
			R_hi = np.asarray(aligned_clean[hi_frames], dtype=np.float64).copy()
			if use_gpu:
				B_hi_al = gpu_shift_star_only_and_nan(
					np.maximum(np.asarray(B_final[hi_frames], dtype=np.float64), 0.0),
					np.zeros((len(hi_frames), ny, nx), dtype=np.float64),
					sh_arr[hi_frames], bad_frames[hi_frames], out_dtype=np.float64, chunk=c_step,
				)
			else:
				B_hi_al = _cpu_shift_star_only_and_nan(
					np.maximum(np.asarray(B_final[hi_frames], dtype=np.float64), 0.0),
					np.zeros((len(hi_frames), ny, nx), dtype=np.float64),
					sh_arr[hi_frames], bad_frames[hi_frames], n_jobs=n_jobs, out_dtype=np.float64,
				)
			b_med_fill = float(np.nanmedian(B_final[hi_frames]))
			if not np.isfinite(b_med_fill):
				b_med_fill = 0.0
			B_hi_al = np.maximum(np.nan_to_num(B_hi_al, nan=b_med_fill), 0.0)
			sig2_hi = B_hi_al / max(float(t_exp_eff), 1.0) + float(sigma_q) ** 2

			border = np.zeros((ny, nx), dtype=bool)
			border[:2, :] = True
			border[-2:, :] = True
			border[:, :2] = True
			border[:, -2:] = True
			bad_hi = (~np.isfinite(R_hi)) | border[None, :, :] | non_imaging_2d[None, :, :]
			if dyn_bad_3d is not None and np.any(dyn_bad_3d[hi_frames]):
				for li, gi in enumerate(hi_frames):
					db_i = dyn_bad_3d[gi]
					if np.any(db_i):
						bad_hi[li] |= nd_shift(db_i.astype(np.float64), [float(sh_arr[gi, 0]), float(sh_arr[gi, 1])], mode='nearest', order=1) > 0.15
			on_ccd_al = (~np.all(bad_hi, axis=0)) & on_ccd_ref & (~border) & (~non_imaging_2d)

			max_dx = int(np.ceil(np.nanmax(np.abs(sh_arr[:, 1])))) if np.isfinite(sh_arr).any() else 1
			s_eval_cols = physical_strap_columns(nx, col_1, expand=max(3, 1 + max_dx)) if col_1 > 0 else np.array([], dtype=int)
			s_eval_2d = np.zeros((ny, nx), dtype=bool)
			if len(s_eval_cols) > 0:
				s_eval_2d[:, s_eval_cols] = True
			elif len(strap_3) > 0:
				s_eval_2d[:, strap_3] = True

			sky_al = on_ccd_al & (~s_eval_2d) & (~sat_mask) & (w_static > 0.55)
			n_valid_ccd = int(np.sum(on_ccd_al & (~sat_mask)))
			ref_sky_ok = on_ccd_al & (~sat_mask) & np.isfinite(ref_clean) & (np.abs(ref_clean) < max(45.0, 3.5 * float(sigma_q)))
			if int(np.sum(sky_al)) < max(200, int(0.50 * n_valid_ccd)):
				sky_al = sky_al | (ref_sky_ok & (~s_eval_2d))
			if int(np.sum(sky_al)) < 200:
				sky_al = on_ccd_al & (~sat_mask) & ((w_static > 0.30) | ref_sky_ok)
			donor_ok = on_ccd_al & (~sat_mask) & (~s_eval_2d) & (w_static > 0.25)
			if int(np.sum(donor_ok)) < max(200, int(0.50 * n_valid_ccd)):
				donor_ok = donor_ok | (ref_sky_ok & (~s_eval_2d))
			if int(np.sum(donor_ok)) < 200:
				donor_ok = on_ccd_al & (~sat_mask) & ((w_static > 0.15) | ref_sky_ok)
			ws_v3 = np.where(on_ccd_al & (~sat_mask) & (~s_eval_2d) & (w_static > 0.10), np.maximum(w_static, 0.30), 0.0)
			if int(np.sum(ws_v3 > 0.25)) < 200:
				ws_v3 = np.where(on_ccd_al & (~sat_mask) & (w_static > 0.10), np.maximum(w_static, 0.30), 0.0)

			# Keep full star-free donor coverage across cleaned strap columns so Stage-2 solvers
			# never suffer an 18-px donor gap across multi-strap bundles.
			if conv_strap and strap_jackknife:
				rad_sky_al = on_ccd_al & (~sat_mask) & (w_static > 0.55)
				if int(np.sum(rad_sky_al)) < max(200, int(0.50 * n_valid_ccd)):
					rad_sky_al = rad_sky_al | ref_sky_ok
				if int(np.sum(rad_sky_al)) < 200:
					rad_sky_al = on_ccd_al & (~sat_mask) & ((w_static > 0.30) | ref_sky_ok)
				rad_donor_ok = on_ccd_al & (~sat_mask) & (w_static > 0.25)
				if int(np.sum(rad_donor_ok)) < max(200, int(0.50 * n_valid_ccd)):
					rad_donor_ok = rad_donor_ok | ref_sky_ok
				if int(np.sum(rad_donor_ok)) < 200:
					rad_donor_ok = on_ccd_al & (~sat_mask) & ((w_static > 0.15) | ref_sky_ok)
			else:
				rad_sky_al = sky_al
				rad_donor_ok = donor_ok
			hunted_hi = None
			if hunted_3d is not None and np.any(hunted_3d[hi_frames]):
				hunted_hi = np.zeros_like(bad_hi)
				for li, gi in enumerate(hi_frames):
					hb_i = hunted_3d[gi]
					if np.any(hb_i):
						hunted_hi[li] = nd_shift(hb_i.astype(np.float64), [float(sh_arr[gi, 0]), float(sh_arr[gi, 1])], mode='nearest', order=1) > 0.15

			local_f = np.arange(len(hi_frames), dtype=np.int64)
			B_s2_tot = np.zeros_like(R_hi)
			if stage2_orbit_template and _s2_mode != 'none' and mjd is not None:
				_ts = time.perf_counter()
				mjd_hi = np.asarray(mjd, dtype=np.float64)[hi_frames]
				sky_hi_1d = np.nanmedian(B_hi_al, axis=(1, 2))
				B_orb, orb_diag = fit_stage2_orbit_svd(
					R_hi, sig2_hi, bad_hi, rad_sky_al, mjd_hi, sky_hi_1d, local_f,
					donor_ok_2d=rad_donor_ok, hunted_3d=hunted_hi,
					full_cube=aligned_clean, full_mjd=mjd, full_sky_1d=sky_med,
					full_valid_f=valid_f, hi_global_idx=hi_frames,
				)
				B_s2_tot += B_orb
				stage2_diag['t_orbit_s'] = round(time.perf_counter() - _ts, 2)
				stage2_diag['orbit_svd'] = orb_diag
				del B_orb
			if _s2_mode in ('radon', 'radon_v3'):
				_ts = time.perf_counter()
				mjd_hi = np.asarray(mjd, dtype=np.float64)[hi_frames] if mjd is not None else None
				B_rad, rad_diag = fit_stage2_radon_curv_jackknife(
					R_hi - B_s2_tot, sig2_hi, bad_hi, rad_donor_ok, rad_sky_al, local_f,
					mjd=mjd_hi, r_h=5.0, n_jobs=n_jobs,
				)
				B_s2_tot += B_rad
				stage2_diag['t_radon_s'] = round(time.perf_counter() - _ts, 2)
				stage2_diag['radon'] = rad_diag
				del B_rad
			if _s2_mode in ('v3', 'radon_v3'):
				B_v3, v3_diag = fit_stage2_outward_arc_v3(
					R_hi - B_s2_tot, sig2_hi, bad_hi, on_ccd_al, sat_mask, ws_v3, sky_al,
					local_f, r_h=4, n_jobs=n_jobs,
				)
				B_s2_tot += B_v3
				stage2_diag['v3'] = v3_diag
				del B_v3
			if stage2_streamline and _s2_mode != 'none':
				_ts = time.perf_counter()
				mjd_sl = np.asarray(mjd, dtype=np.float64)[hi_frames] if mjd is not None else None
				B_sl, sl_diag = fit_stage2_donut_streamline(
					R_hi - B_s2_tot, sig2_hi, bad_hi, rad_donor_ok, sky_al, local_f, mjd=mjd_sl, n_jobs=n_jobs,
				)
				B_s2_tot += B_sl
				stage2_diag['t_streamline_s'] = round(time.perf_counter() - _ts, 2)
				stage2_diag['streamline'] = sl_diag
				del B_sl
			if stage2_rolling_2d and _s2_mode != 'none':
				_ts = time.perf_counter()
				mjd_r2 = np.asarray(mjd, dtype=np.float64)[hi_frames] if mjd is not None else None
				B_r2, r2_diag = fit_stage2_rolling_2d_spline(
					R_hi - B_s2_tot, sig2_hi, bad_hi, rad_donor_ok, rad_sky_al, local_f, mjd=mjd_r2, r_h=5.0, n_jobs=n_jobs,
				)
				B_s2_tot += B_r2
				stage2_diag['t_rolling2d_s'] = round(time.perf_counter() - _ts, 2)
				stage2_diag['rolling_2d'] = r2_diag
				del B_r2

			if np.any(B_s2_tot != 0.0):
				upd_mask = (~bad_hi) & np.isfinite(aligned_clean[hi_frames])
				ac_hi = aligned_clean[hi_frames]
				ac_hi[upd_mask] -= B_s2_tot[upd_mask].astype(out_dtype, copy=False)
				aligned_clean[hi_frames] = ac_hi
				if conv_strap and strap_jackknife and len(strap_3) > 0:
					s2_act_local = np.flatnonzero(np.any(B_s2_tot != 0.0, axis=(1, 2)))
					if len(s2_act_local) >= 3:
						s2_act_g = hi_frames[s2_act_local]
						mjd_p2 = np.asarray(mjd, dtype=np.float64)[s2_act_g] if mjd is not None else None
						dyn_p2 = dyn_bad_3d[s2_act_g] if dyn_bad_3d is not None else None
						hnt_p2 = hunted_3d[s2_act_g] if hunted_3d is not None else None
						dB_al_p2, dB_raw_p2, p2_diag = _reconcile_post_stage2_straps(
							aligned_clean[s2_act_g], B_final[s2_act_g], sh_arr[s2_act_g], mjd_p2,
							strap_3, strap_5, w_static, on_ccd_ref, sat_mask, dyn_p2, hnt_p2,
							t_exp_eff, sigma_q, r_h=5, huber_c=2.5,
						)
						stage2_diag['post_strap_reconcile'] = p2_diag
						if dB_al_p2 is not None:
							ac_sub = aligned_clean[s2_act_g]
							ok_sub = np.isfinite(ac_sub)
							ac_sub[ok_sub] -= dB_al_p2[ok_sub].astype(out_dtype, copy=False)
							aligned_clean[s2_act_g] = ac_sub
							if alpha_hat > 0.0:
								B_s2_tot[s2_act_local] += np.where(np.isfinite(dB_al_p2), dB_al_p2, 0.0)
								s2_strap_raw_upd = (s2_act_g, dB_raw_p2)
							else:
								bf_sub = np.asarray(B_final[s2_act_g], dtype=np.float64) + dB_raw_p2
								if has_off_ccd:
									bf_sub[:, always_zero_2d] = np.nan_to_num(
										np.asarray(flux_raw[s2_act_g], dtype=np.float64)[:, always_zero_2d], nan=0.0
									)
								B_final[s2_act_g] = bf_sub.astype(bkg_dtype, copy=False)
				if alpha_hat > 0.0:
					s2_hi_frames = hi_frames
					B_s2_for_prnu = B_s2_tot.astype(np.float32, copy=False)
				del B_s2_tot
			else:
				del B_s2_tot
			del R_hi, B_hi_al, sig2_hi, bad_hi

	# 7c. First-order post-Stage-2 residual PRNU projection `(alpha_hat - gamma_S2(t)) * P_al(t)`
	if alpha_hat > 0.0 and pf_proj is not None and b_ref_prnu_2d is not None:
		beta0_use = float(prnu_gain_diag.get('beta0', 0.0)) if (not stage2_diag.get('enabled', False)) else 0.0
		pf_unit_2d = (
			pf_proj + (beta0_use / max(alpha_hat, 1e-12)) * pf_ok.astype(np.float64)
			if abs(beta0_use) > 0.0 else pf_proj
		)
		if ref_image is not None:
			p_ref_al = np.zeros((ny, nx), dtype=np.float64)
		elif str(ref_type).lower() == 'single':
			p_raw_r = np.zeros((1, ny, nx), dtype=np.float64)
			p_raw_r[0, pf_ok] = pf_unit_2d[pf_ok] * (np.asarray(B_final[ref_ind], dtype=np.float64)[pf_ok] - b_ref_prnu_2d[pf_ok])
			if use_gpu:
				p_sh_r = gpu_shift_star_only_and_nan(
					p_raw_r, np.zeros_like(p_raw_r), sh_arr[ref_ind:ref_ind + 1],
					bad_frames[ref_ind:ref_ind + 1], out_dtype=np.float64, chunk=c_step,
				)
			else:
				p_sh_r = _cpu_shift_star_only_and_nan(
					p_raw_r, np.zeros_like(p_raw_r), sh_arr[ref_ind:ref_ind + 1],
					bad_frames[ref_ind:ref_ind + 1], n_jobs=1, out_dtype=np.float64,
				)
			p_ref_al = np.nan_to_num(p_sh_r[0], nan=0.0)
		elif len(q_idx) > 0:
			p_raw_q = np.zeros((len(q_idx), ny, nx), dtype=np.float64)
			p_raw_q[:, pf_ok] = pf_unit_2d[None, pf_ok] * (np.asarray(B_final[q_idx], dtype=np.float64)[:, pf_ok] - b_ref_prnu_2d[None, pf_ok])
			p_raw_q[bad_frames[q_idx]] = 0.0
			if use_gpu:
				p_sh_q = gpu_shift_star_only_and_nan(
					p_raw_q, np.zeros_like(p_raw_q), sh_arr[q_idx], bad_frames[q_idx],
					out_dtype=np.float64, chunk=c_step,
				)
			else:
				p_sh_q = _cpu_shift_star_only_and_nan(
					p_raw_q, np.zeros_like(p_raw_q), sh_arr[q_idx], bad_frames[q_idx],
					n_jobs=n_jobs, out_dtype=np.float64,
				)
			with warnings.catch_warnings():
				warnings.simplefilter('ignore', RuntimeWarning)
				p_ref_al = np.nan_to_num(np.nanmedian(p_sh_q, axis=0), nan=0.0)
			del p_raw_q, p_sh_q
		else:
			p_ref_al = np.zeros((ny, nx), dtype=np.float64)

		gamma_s2 = np.zeros(T, dtype=np.float64)
		hi_pos = None
		ev_m = None
		if s2_hi_frames is not None and B_s2_for_prnu is not None:
			hi_pos = np.full(T, -1, dtype=np.int32)
			hi_pos[s2_hi_frames] = np.arange(len(s2_hi_frames), dtype=np.int32)
			bdr3 = np.zeros((ny, nx), dtype=bool)
			if ny > 10 and nx > 10:
				bdr3[:3, :] = True
				bdr3[-3:, :] = True
				bdr3[:, :3] = True
				bdr3[:, -3:] = True
			ev_m = sky_prnu_2d & (~bdr3)
			if int(np.sum(ev_m)) < 32:
				ev_m = sky_prnu_2d

		if return_prnu_diff:
			prnu_diff_3d = np.zeros((T, ny, nx), dtype=np.float32)
		any_applied = False
		z_c_buf = np.zeros((min(c_step, T), ny, nx), dtype=np.float64)
		for s0 in range(0, T, c_step):
			s1 = min(T, s0 + c_step)
			if not np.any(valid_f[s0:s1]):
				continue
			bf_s = np.asarray(B_final[s0:s1], dtype=np.float64)
			p_raw_c = np.zeros_like(bf_s)
			p_raw_c[:, pf_ok] = pf_unit_2d[None, pf_ok] * (bf_s[:, pf_ok] - b_ref_prnu_2d[None, pf_ok])
			p_raw_c[bad_frames[s0:s1]] = 0.0
			if use_gpu:
				p_al_c = gpu_shift_star_only_and_nan(
					p_raw_c, z_c_buf[:s1 - s0], sh_arr[s0:s1], bad_frames[s0:s1],
					out_dtype=np.float64, chunk=c_step,
				)
			else:
				p_al_c = _cpu_shift_star_only_and_nan(
					p_raw_c, z_c_buf[:s1 - s0], sh_arr[s0:s1], bad_frames[s0:s1],
					n_jobs=n_jobs, out_dtype=np.float64,
				)
			p_al_c = np.nan_to_num(p_al_c, nan=0.0)
			if diff:
				p_al_c -= p_ref_al[None, :, :]
			if hi_pos is not None:
				hp_c = hi_pos[s0:s1]
				loc_hi = np.flatnonzero(hp_c >= 0)
				if len(loc_hi) > 0:
					bs2_sub = np.asarray(B_s2_for_prnu[hp_c[loc_hi]], dtype=np.float64)
					act_sub = np.flatnonzero(np.any(bs2_sub != 0.0, axis=(1, 2)))
					if len(act_sub) > 0:
						loc_act = loc_hi[act_sub]
						b_lt4_h = _b3_atrous_lt4(bs2_sub[act_sub])
						p_lt4_h = _b3_atrous_lt4(p_al_c[loc_act])
						for ii, ki in enumerate(loc_act):
							gi = s0 + int(ki)
							ok_t = ev_m & np.isfinite(aligned_clean[gi])
							den = float(np.sum(p_lt4_h[ii][ok_t] ** 2))
							if den > 1e-6:
								gamma_s2[gi] = float(
									np.clip(np.sum(b_lt4_h[ii][ok_t] * p_lt4_h[ii][ok_t]) / den, 0.0, alpha_hat)
								)
			rem_c = np.where(valid_f[s0:s1], np.maximum(alpha_hat - gamma_s2[s0:s1], 0.0), 0.0)
			if not np.any(rem_c > 0.0):
				continue
			any_applied = True
			dB_al_c = rem_c[:, None, None] * p_al_c
			ac_c = aligned_clean[s0:s1]
			fin_c = np.isfinite(ac_c)
			ac_c[fin_c] -= dB_al_c[fin_c].astype(out_dtype, copy=False)
			aligned_clean[s0:s1] = ac_c
			if prnu_diff_3d is not None:
				prnu_diff_3d[s0:s1] = np.where(fin_c, dB_al_c, 0.0).astype(np.float32)
			bf_s += rem_c[:, None, None] * p_raw_c
			if has_off_ccd:
				bf_s[:, always_zero_2d] = np.nan_to_num(
					np.asarray(flux_raw[s0:s1], dtype=np.float64)[:, always_zero_2d], nan=0.0
				)
			B_final[s0:s1] = bf_s.astype(bkg_dtype, copy=False)
		del z_c_buf
		if B_s2_for_prnu is not None:
			del B_s2_for_prnu
			act_gam = gamma_s2[s2_hi_frames]
			prnu_gain_diag['gamma_s2_med_hi'] = round(float(np.median(act_gam)), 4) if len(act_gam) > 0 else 0.0
		else:
			prnu_gain_diag['gamma_s2_med_hi'] = 0.0
		if any_applied:
			if ref_image is None:
				ref_clean = ref_clean - alpha_hat * p_ref_al
			prnu_flat_applied = True
		else:
			prnu_diff_3d = None

	if s2_strap_raw_upd is not None:
		s2_act_g, dB_raw_p2 = s2_strap_raw_upd
		bf_sub = np.asarray(B_final[s2_act_g], dtype=np.float64) + dB_raw_p2
		if has_off_ccd:
			bf_sub[:, always_zero_2d] = np.nan_to_num(
				np.asarray(flux_raw[s2_act_g], dtype=np.float64)[:, always_zero_2d], nan=0.0
			)
		B_final[s2_act_g] = bf_sub.astype(bkg_dtype, copy=False)
		del s2_strap_raw_upd

	# Lightweight streaming empirical white-noise & residual-excess diagnostics (<= 30 peak frames)
	sigma_diff_counts = np.nan
	bkg_excess_rms_counts = np.nan
	bkg_mad_over_sigma_diff = np.nan
	if np.any(valid_f):
		sky_diag = on_ccd_ref & (~strap_3_2d) & (~sat_mask) & (w_static > 0.55)
		if int(np.sum(sky_diag)) < 120:
			sky_diag = on_ccd_ref & (~sat_mask) & (w_static > 0.25)
		if int(np.sum(sky_diag)) >= 120:
			_sky_d = sky_med if sky_med is not None else np.nanmedian(B_final, axis=(1, 2))
			sky_v = np.where(valid_f & np.isfinite(_sky_d), _sky_d, -np.inf)
			n_pk = min(30, int(np.sum(np.isfinite(sky_v) & (sky_v > -np.inf))))
			if n_pk >= 2:
				top_ord = np.sort(np.argsort(sky_v)[::-1][:n_pk])
				d_sub_r = _cpu_backshift_single_ref(
					flux_raw[top_ord], ref_star0, sh_arr[top_ord], bad_frames[top_ord],
					n_jobs=min(int(n_jobs or 1), 4), out_dtype=np.float64,
				)
				r_sub = d_sub_r - np.asarray(B_final[top_ord], dtype=np.float64)
				raw_top = np.asarray(flux_raw[top_ord], dtype=np.float64)
				bad_top = (raw_top > fullwell_counts) | non_imaging_2d[None, :, :]
				if trans_nan_3d is not None:
					bad_top = bad_top | trans_nan_3d[top_ord]
				r_sub[bad_top] = np.nan
				m_pk = []
				for ki in range(n_pk):
					vk = r_sub[ki][sky_diag]
					vk = vk[np.isfinite(vk)]
					if len(vk) >= 120:
						m_pk.append(float(1.4826 * np.median(np.abs(vk - np.median(vk)))))
				mjd_arr = np.asarray(mjd, dtype=np.float64)
				fin_dt = np.diff(mjd_arr)
				fin_dt = fin_dt[np.isfinite(fin_dt) & (fin_dt > 0)]
				med_dt = float(np.median(fin_dt)) if len(fin_dt) > 0 else 1e9
				sd_list = []
				for ki in range(n_pk - 1):
					dt_k = float(mjd_arr[top_ord[ki + 1]] - mjd_arr[top_ord[ki]])
					if np.isfinite(dt_k) and dt_k < 1.8 * med_dt:
						dv = (r_sub[ki + 1] - r_sub[ki])[sky_diag]
						dv = dv[np.isfinite(dv)]
						if len(dv) >= 120:
							sd_list.append(float(1.4826 * np.median(np.abs(dv - np.median(dv))) / np.sqrt(2.0)))
				if sd_list:
					sigma_diff_counts = float(np.median(sd_list))
				if m_pk and np.isfinite(sigma_diff_counts) and sigma_diff_counts > 0.0:
					mad_pk = float(np.median(m_pk))
					bkg_excess_rms_counts = float(np.sqrt(max(mad_pk ** 2 - sigma_diff_counts ** 2, 0.0)))
					bkg_mad_over_sigma_diff = float(mad_pk / sigma_diff_counts)

	elapsed = time.perf_counter() - t0
	if hunted_pix is None:
		hunted_pix = hunted_3d.sum(axis=(1, 2))
	del hunted_3d
	diag = dict(
		runtime_seconds=float(elapsed),
		sigma_quiet_counts=float(sigma_q),
		sigma_diff_counts=sigma_diff_counts,
		bkg_excess_rms_counts=bkg_excess_rms_counts,
		bkg_mad_over_sigma_diff=bkg_mad_over_sigma_diff,
		imaging_mask_2d=imaging_mask_2d,
		n_imaging_components=int(len(comps)),
		t_exp_eff_seconds=float(t_exp_eff),
		off_ccd_ref_pixels=int(np.sum(~on_ccd_ref)),
		partial_zero_frames=int(n_partial_zero),
		dynamic_bleed_frames=n_dyn_bleed_frames,
		shift_outliers_fixed=len(shift_outlier_frames),
		shift_outlier_frames=shift_outlier_frames,
		shifts=sh_arr,
		positive_weight_sky_frac=float(np.mean(w_static > 0)),
		n_physical_strap_cols=int(len(strap_0 if conv_strap else strap_cols)),
		strap_cols=(strap_0 if conv_strap else strap_cols).tolist(),
		strap_eps_col=eps_col,
		strap_gamma_t=gamma_t,
		strap_eps_max_ppt=float(1e3 * np.max(eps_col)) if len(eps_col) else 0.0,
		strap_rank=int(strap_diag.get('rank_used', 0)),
		strap_fallback_static=bool(strap_diag.get('fallback_static', False)),
		strap_diag=strap_diag,
		strap_jackknife_diag=strap_jk_diag,
		stage2_diag=stage2_diag,
		prnu_flat_applied=bool(prnu_flat_applied),
		prnu_gain_diag=prnu_gain_diag,
		flat_tier=flat_tier,
		flat_diag=flat_diag,
		hunted_frame_frac=float(np.mean(hunted_pix > 0)),
		hunted_median_pix_when_active=float(np.median(hunted_pix[hunted_pix > 0])) if np.any(hunted_pix > 0) else 0.0,
		sat_mask=sat_mask,
	)
	if return_prnu_diff and prnu_diff_3d is not None:
		diag['_prnu_diff_3d'] = prnu_diff_3d
	return aligned_clean, ref_clean, B_final, diag


def _c1_hermite_ramp(x, lo, hi):
	"""Smooth C1 Hermite ramp `3 u^2 - 2 u^3` on `[lo, hi]`."""
	if x <= lo:
		return 0.0
	if x >= hi:
		return 1.0
	u = (x - lo) / max(hi - lo, 1e-12)
	return float(u * u * (3.0 - 2.0 * u))


def _b3_atrous_lt4(arr):
	"""Stationary 2-level B3 Starlet `< 4 px` high-pass (`w_1 + w_2`) on `(..., ny, nx)`."""
	work = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0)
	h1 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
	h2 = np.array([1.0, 0.0, 4.0, 0.0, 6.0, 0.0, 4.0, 0.0, 1.0], dtype=np.float64) / 16.0
	c1 = convolve1d(convolve1d(work, h1, axis=-1, mode='nearest'), h1, axis=-2, mode='nearest')
	c2 = convolve1d(convolve1d(c1, h2, axis=-1, mode='nearest'), h2, axis=-2, mode='nearest')
	return work - c2


def _project_out_spline_2d(e_2d, w_2d, By, Bx, P_pen):
	"""Project out the cutout Stage-1 B-spline basis `(By, Bx, P_pen)` with normalized weights."""
	ok = np.isfinite(e_2d) & np.isfinite(w_2d) & (w_2d > 0.0)
	if int(np.sum(ok)) < 32:
		return np.where(np.isfinite(e_2d), e_2d, 0.0)
	wn = np.where(ok, w_2d / max(float(np.median(w_2d[ok])), 1e-12), 0.0)
	wn = np.clip(wn, 0.0, 20.0)
	H = separable_normal_matrix(By, Bx, wn, P_pen + 1e-6 * np.eye(P_pen.shape[0], dtype=np.float64))
	cf = cho_factor(H, lower=True)
	rhs = _proj_spline_batch_cpu(By, Bx, (wn * np.where(ok, e_2d, 0.0))[None, :, :])[0]
	s_fit = _eval_spline_batch_cpu(By, Bx, cho_solve(cf, rhs)[None, :])[0]
	return np.where(np.isfinite(e_2d), e_2d - s_fit, np.nan)


def _sanitize_and_project_prnu_flat(pf_in, pf_ok_2d, w_static_2d, By, Bx, P_pen, strap_cols_zero):
	"""Clean `prnu_flat` NaNs/outliers (`D2` `1.5%` spike gate on real PRNU maps), project out
	Stage-1 B-spline modes, and zero strap column medians."""
	pf = np.asarray(pf_in, dtype=np.float64)
	fin_pf = pf_ok_2d & np.isfinite(pf) & (np.abs(pf) <= 0.05)
	if not np.any(fin_pf):
		return np.zeros_like(pf)
	vals_pf = pf[fin_pf]
	mad_pf = 1.4826 * float(np.median(np.abs(vals_pf - np.median(vals_pf))))
	pf_cap = min(0.035, max(0.015, 8.0 * mad_pf))
	valid_pf = fin_pf & (np.abs(pf) <= pf_cap)
	if not np.any(valid_pf):
		return np.zeros_like(pf)
	pf_clean = np.where(valid_pf, pf, np.nan)
	w_uni = valid_pf.astype(np.float64)
	pf_proj = _project_out_spline_2d(pf_clean, w_uni, By, Bx, P_pen)
	w_col = np.where(valid_pf, np.maximum(w_static_2d, 0.0), 0.0)
	if int(np.sum(w_col > 0.0)) < 32:
		w_col = w_uni
	for c in strap_cols_zero:
		col_v = pf_proj[:, c]
		col_w = w_col[:, c]
		if int(np.sum(np.isfinite(col_v) & (col_w > 0.0))) < 6:
			col_w = w_uni[:, c]
		ok_c = np.isfinite(col_v) & (col_w > 0.0)
		if int(np.sum(ok_c)) >= 6:
			vv = col_v[ok_c]
			ww = col_w[ok_c]
			order = np.argsort(vv)
			cdf = np.cumsum(ww[order]) / max(float(np.sum(ww)), 1e-12)
			med_c = float(vv[order[min(int(np.searchsorted(cdf, 0.5)), len(vv) - 1)]])
			pf_proj[:, c] = np.where(np.isfinite(col_v), col_v - med_c, np.nan)
	return np.where(valid_pf & np.isfinite(pf_proj) & (np.abs(pf_proj) <= pf_cap), pf_proj, 0.0)


def _estimate_prnu_scalar_gain_eb(
	flux_for_shift, ref_clean_2d, sh_arr, bad_frames, B_s1, b_ref_2d, sky_med_1d, q_idx,
	valid_f, pf_proj, sky_mask_2d, hunted_3d, dyn_bad_3d, trans_nan_3d, texp_s, sigma_q,
	fullwell_counts, By, Bx, P_pen, use_gpu=False, n_jobs=1, chunk=256,
):
	"""Lag-verified 1-scalar Empirical-Bayes Huber target PRNU gain estimator (`alpha_hat`)."""
	_, ny, nx = B_s1.shape
	if len(q_idx) == 0:
		return 0.0, dict(mode='auto', alpha=0.0, reason='empty_q_idx')
	q_valid = q_idx[valid_f[q_idx]]
	if len(q_valid) == 0:
		return 0.0, dict(mode='auto', alpha=0.0, reason='empty_valid_q_idx')
	b_ref_med = float(np.nanmedian(b_ref_2d[sky_mask_2d])) if np.any(sky_mask_2d) else float(np.nanmedian(b_ref_2d))
	if not np.isfinite(b_ref_med):
		b_ref_med = 0.0
	d1d = np.asarray(sky_med_1d, dtype=np.float64) - b_ref_med
	hi_cut = max(120.0, 5.0 * float(sigma_q))
	hi = np.flatnonzero(valid_f & np.isfinite(d1d) & (d1d > hi_cut))
	if len(hi) < 12:
		reason_hi = 'quiet_sector' if len(hi) == 0 else 'insufficient_elevated_frames'
		return 0.0, dict(mode='auto', alpha=0.0, reason=reason_hi, n_hi=int(len(hi)))
	if len(hi) > 360:
		top_sub = np.argsort(d1d[hi])[::-1][:360]
		hi = np.sort(hi[top_sub])

	min_pix = min(150, max(48, int(0.15 * ny * nx)))
	m_pix = sky_mask_2d & np.isfinite(pf_proj) & (np.abs(pf_proj) > 1e-7)
	if int(np.sum(m_pix)) < min_pix:
		return 0.0, dict(mode='auto', alpha=0.0, reason='too_few_sky_pixels', n_pix=int(np.sum(m_pix)))

	# Back-shift aligned `ref_clean_2d` onto ONLY the `q_sub union hi` frames (free of Pass-3 `wmod_c` mutation)
	q_sub = q_valid if len(q_valid) <= 80 else q_valid[np.linspace(0, len(q_valid) - 1, 80, dtype=int)]
	sub_idx = np.unique(np.r_[q_sub, hi])
	ref_star_clean = np.nan_to_num(np.asarray(ref_clean_2d, dtype=np.float64), nan=0.0)
	if use_gpu:
		from .gpu_backend import gpu_backshift_single_ref
		d_sub_all = gpu_backshift_single_ref(
			flux_for_shift[sub_idx], ref_star_clean, sh_arr[sub_idx], bad_frames[sub_idx],
			out_dtype=np.float64, chunk=chunk,
		)
	else:
		d_sub_all = _cpu_backshift_single_ref(
			flux_for_shift[sub_idx], ref_star_clean, sh_arr[sub_idx], bad_frames[sub_idx],
			n_jobs=n_jobs, out_dtype=np.float64,
		)
	pos_q = np.searchsorted(sub_idx, q_sub)
	pos_hi = np.searchsorted(sub_idx, hi)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		q_med = np.nan_to_num(
			np.nanmedian(d_sub_all[pos_q] - np.asarray(B_s1[q_sub], dtype=np.float64), axis=0),
			nan=0.0,
		)

	ys, xs = np.where(m_pix)
	d_hi = np.asarray(d_sub_all[pos_hi][:, ys, xs], dtype=np.float64)
	del d_sub_all
	b_hi = np.asarray(B_s1[hi][:, ys, xs], dtype=np.float64)
	den_hi = b_hi - b_ref_2d[ys, xs][None, :]
	res_hi = d_hi - b_hi - q_med[ys, xs][None, :]
	ok = (
		np.isfinite(res_hi) & np.isfinite(den_hi)
		& (den_hi > max(80.0, 3.0 * float(sigma_q)))
		& (d_hi < 0.94 * float(fullwell_counts))
	)
	if hunted_3d is not None:
		ok &= (~hunted_3d[hi][:, ys, xs])
	if dyn_bad_3d is not None:
		ok &= (~dyn_bad_3d[hi][:, ys, xs])
	if trans_nan_3d is not None:
		ok &= (~trans_nan_3d[hi][:, ys, xs])
	var_hi = np.maximum(b_hi, 0.0) / max(float(texp_s), 1.0) + float(sigma_q) ** 2
	ivar = np.where(ok, 1.0 / np.maximum(var_hi, 0.25), 0.0)

	num_p = np.sum(ivar * den_hi * res_hi, axis=0)
	den_p = np.sum(ivar * den_hi * den_hi, axis=0)
	min_f_pix = max(3, min(10, len(hi) // 2))
	good_p = (den_p > 1e3) & (np.sum(ok, axis=0) >= min_f_pix)
	if int(np.sum(good_p)) < min_pix:
		return 0.0, dict(mode='auto', alpha=0.0, reason='insufficient_pixel_support', n_good=int(np.sum(good_p)))

	sl_2d = np.full((ny, nx), np.nan, dtype=np.float64)
	sl_2d[ys[good_p], xs[good_p]] = num_p[good_p] / den_p[good_p]
	p_2d = np.zeros((ny, nx), dtype=np.float64)
	p_2d[ys[good_p], xs[good_p]] = den_p[good_p]
	sl_proj = _project_out_spline_2d(sl_2d, p_2d, By, Bx, P_pen)
	pf_fit_2d = _project_out_spline_2d(np.where(p_2d > 0.0, pf_proj, np.nan), p_2d, By, Bx, P_pen)

	# Symmetrically match both slope and flat in the `< 4 px` B3 Starlet band (after rejecting
	# `|sl_proj| >= 0.020` star-edge shift dipoles) so `4-10 px` scattered-light mounds cannot
	# attenuate `r_00` or bias `alpha`.
	valid_sl = (p_2d > 0.0) & np.isfinite(sl_proj) & np.isfinite(pf_fit_2d) & (np.abs(sl_proj) < 0.020)
	if int(np.sum(valid_sl)) < min_pix:
		valid_sl = (p_2d > 0.0) & np.isfinite(sl_proj) & np.isfinite(pf_fit_2d) & (np.abs(sl_proj) < 0.045)
	sl_lt4_2d = np.where(valid_sl & m_pix, _b3_atrous_lt4(np.where(valid_sl, sl_proj, 0.0)), np.nan)
	pf_lt4_2d = np.where(valid_sl & m_pix, _b3_atrous_lt4(np.where(valid_sl, pf_fit_2d, 0.0)), np.nan)

	min_lag_pix = min(120, max(36, int(0.12 * ny * nx)))
	lags = {}
	for dy in (-1, 0, 1):
		for dx in (-1, 0, 1):
			ya0, ya1 = max(0, dy), min(ny, ny + dy)
			xa0, xa1 = max(0, dx), min(nx, nx + dx)
			yb0, yb1 = max(0, -dy), min(ny, ny - dy)
			xb0, xb1 = max(0, -dx), min(nx, nx - dx)
			a = pf_lt4_2d[ya0:ya1, xa0:xa1]
			b = sl_lt4_2d[yb0:yb1, xb0:xb1]
			m = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-7) & (np.abs(b) < 0.020)
			if int(np.sum(m)) >= min_lag_pix:
				sa = float(np.std(a[m]))
				sb_v = float(np.std(b[m]))
				lags[(dy, dx)] = float(np.corrcoef(a[m], b[m])[0, 1]) if (sa > 1e-12 and sb_v > 1e-12) else 0.0
			else:
				lags[(dy, dx)] = None

	r00 = lags[(0, 0)]
	valid_lags = {k: v for k, v in lags.items() if v is not None and np.isfinite(v)}
	best_k = max(valid_lags, key=valid_lags.get) if valid_lags else None
	best_lag_str = f'dy{best_k[0]:+d}_dx{best_k[1]:+d}' if best_k is not None else None
	off_vals = [v for k, v in lags.items() if k != (0, 0) and v is not None and np.isfinite(v)]
	if (r00 is None) or (not np.isfinite(r00)) or (len(off_vals) < 4):
		return 0.0, dict(
			mode='auto', alpha=0.0, r_00=(round(float(r00), 4) if (r00 is not None and np.isfinite(r00)) else None),
			best_lag=best_lag_str, n_valid_off_lags=len(off_vals), reason='lag_gate_rejected',
		)
	max_off = max(off_vals)
	if r00 <= 0.25 or r00 < max(2.0 * max_off, max_off + 0.10):
		return 0.0, dict(
			mode='auto', alpha=0.0, r_00=round(float(r00), 4),
			max_off_r=round(float(max_off), 4), best_lag=best_lag_str, reason='lag_gate_rejected',
		)

	sl_v = sl_lt4_2d[ys[good_p], xs[good_p]]
	pf_g = pf_lt4_2d[ys[good_p], xs[good_p]]
	wp_g = den_p[good_p]
	ok_g = np.isfinite(sl_v) & np.isfinite(pf_g) & (np.abs(pf_g) > 1e-8) & (np.abs(sl_v) < 0.020)
	if int(np.sum(ok_g)) < min_pix:
		return 0.0, dict(mode='auto', alpha=0.0, reason='no_clean_slopes')

	sl_c, pf_c, wp_c = sl_v[ok_g], pf_g[ok_g], wp_g[ok_g]
	sig_sl = np.sqrt(0.8553 / np.maximum(wp_c, 1.0) + (2.5e-4) ** 2)
	alpha = 1.0
	s_xx = 0.0
	for _ in range(4):
		rz = (sl_c - alpha * pf_c) / sig_sl
		hw = np.minimum(1.0, 2.5 / np.maximum(np.abs(rz), 1e-6))
		w = hw / (sig_sl * sig_sl)
		s_xx = float(np.sum(w * pf_c * pf_c))
		s_xy = float(np.sum(w * pf_c * sl_c))
		if s_xx <= 1e-18:
			return 0.0, dict(mode='auto', alpha=0.0, reason='singular')
		alpha = s_xy / s_xx

	se_a = 1.0 / float(np.sqrt(max(s_xx, 1e-18)))
	snr_a = alpha / max(se_a, 1e-9)
	if alpha <= 0.0 or snr_a < 4.0 or alpha > 2.60:
		return 0.0, dict(
			mode='auto', alpha=0.0, raw_alpha=round(float(alpha), 4),
			snr=round(float(snr_a), 2), r_00=round(float(r00), 4),
			reason='snr_or_mismatch_rejected',
		)

	tau2 = 0.45 ** 2
	var_a = se_a ** 2
	alpha_eb = (alpha / var_a + 1.0 / tau2) / (1.0 / var_a + 1.0 / tau2)
	ramp = _c1_hermite_ramp(r00, 0.25, 0.40) * _c1_hermite_ramp(snr_a, 4.0, 7.0)
	alpha_use = float(np.clip(ramp * alpha_eb, 0.0, 2.30))

	# Measure residual scalar sky-slope offset `beta0` (one-sided `R_emp` bias when Stage-2 is off)
	sl_raw_c = sl_2d[ys[good_p], xs[good_p]][ok_g]
	pf_raw_c = pf_proj[ys[good_p], xs[good_p]][ok_g]
	res_b0 = sl_raw_c - alpha_use * pf_raw_c
	fin_b0 = np.isfinite(res_b0)
	beta0_use = 0.0
	if int(np.sum(fin_b0)) >= 32:
		rb = res_b0[fin_b0]
		sb = sig_sl[fin_b0]
		b0 = float(np.median(rb))
		for _ in range(3):
			hw_b = np.minimum(1.0, 2.5 * sb / np.maximum(np.abs(rb - b0), 1e-6))
			wb = hw_b / (sb * sb)
			sw = float(np.sum(wb))
			if sw <= 1e-18:
				break
			b0 = float(np.sum(wb * rb) / sw)
		se_b0 = 1.0 / float(np.sqrt(max(float(np.sum(wb)), 1e-18)))
		if abs(b0) >= 3.0 * se_b0:
			beta0_use = float(np.clip(ramp * b0, -0.004, 0.004))

	return alpha_use, dict(
		mode='auto',
		alpha=round(alpha_use, 4),
		beta0=round(beta0_use, 6),
		raw_alpha=round(float(alpha), 4),
		se_alpha=round(float(se_a), 4),
		snr=round(float(snr_a), 2),
		r_00=round(float(r00), 4),
		max_off_r=round(float(max_off), 4),
		best_lag=best_lag_str,
		ramp=round(float(ramp), 4),
		n_hi=int(len(hi)),
		n_pix=int(np.sum(ok_g)),
	)


MASTER_PRNU_NO_DATA_I16 = -32768
_MASTER_PRNU_CACHE = {}
_WARNED_MISSING_MASTER_PRNU = set()


def _ang_sep_deg_prnu(ra1, dec1, ra2, dec2):
	if not (np.isfinite(ra1) and np.isfinite(dec1) and np.isfinite(ra2) and np.isfinite(dec2)):
		return 180.0
	r1, d1, r2, d2 = map(np.radians, (float(ra1), float(dec1), float(ra2), float(dec2)))
	cos_d = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
	return float(np.degrees(np.arccos(np.clip(cos_d, -1.0, 1.0))))


def _load_master_prnu_npz(npz_path, exp_cam=None, exp_ccd=None):
	"""Load and cache one `2048 x 2048` master PRNU `.npz` per process (`A2, A3, A4`)."""
	import hashlib
	abs_p = os.path.abspath(os.fspath(npz_path))
	st_mtime = os.path.getmtime(abs_p)
	cached = _MASTER_PRNU_CACHE.get(abs_p)
	if cached is not None and cached['mtime'] == st_mtime:
		entry = cached
	else:
		h_sha = hashlib.sha256()
		with open(abs_p, 'rb') as fh:
			while True:
				blk = fh.read(1 << 20)
				if not blk:
					break
				h_sha.update(blk)
		sha12 = h_sha.hexdigest()[:12]
		with np.load(abs_p, allow_pickle=False) as z:
			if 'prnu_ppm_i16' in z.files:
				prnu_i16 = np.asarray(z['prnu_ppm_i16'], dtype=np.int16)
				scale = float(z['scale_ppm']) if 'scale_ppm' in z.files else 1e-6
			elif 'prnu_lt4' in z.files:
				f_arr = np.asarray(z['prnu_lt4'], dtype=np.float64)
				prnu_i16 = np.where(
					np.isfinite(f_arr),
					np.clip(np.round(f_arr * 1e6), -32767, 32767),
					MASTER_PRNU_NO_DATA_I16,
				).astype(np.int16)
				scale = 1e-6
			else:
				raise ValueError(f'Master PRNU file {abs_p} lacks prnu_ppm_i16 or prnu_lt4 array')
			if prnu_i16.shape != (2048, 2048):
				raise ValueError(f'Master PRNU array in {abs_p} has shape {prnu_i16.shape}, expected (2048, 2048)')
			n_don = np.asarray(z['n_donors_u8'], dtype=np.uint8) if 'n_donors_u8' in z.files else None
			f_cam = int(z['camera']) if 'camera' in z.files else None
			f_ccd = int(z['ccd']) if 'ccd' in z.files else None
			don_sec = np.asarray(z['donor_sectors'], dtype=np.int64) if 'donor_sectors' in z.files else np.empty(0, dtype=np.int64)
			don_cid = np.asarray(z['donor_cluster_ids'], dtype=np.int64) if 'donor_cluster_ids' in z.files else np.empty(0, dtype=np.int64)
			cl_ra = np.asarray(z['cluster_ra_deg'], dtype=np.float64) if 'cluster_ra_deg' in z.files else np.empty(0, dtype=np.float64)
			cl_dec = np.asarray(z['cluster_dec_deg'], dtype=np.float64) if 'cluster_dec_deg' in z.files else np.empty(0, dtype=np.float64)
			excl_sec = np.asarray(z['excluded_sectors'], dtype=np.int64) if 'excluded_sectors' in z.files else np.empty(0, dtype=np.int64)
			excl_cid = int(z['excluded_cluster_id']) if 'excluded_cluster_id' in z.files else None
		if len(_MASTER_PRNU_CACHE) >= 32:
			_MASTER_PRNU_CACHE.pop(next(iter(_MASTER_PRNU_CACHE)))
		entry = dict(
			mtime=st_mtime, sha256_12=sha12, prnu_i16=prnu_i16, scale=scale, n_donors_u8=n_don,
			camera=f_cam, ccd=f_ccd, donor_sectors=don_sec, donor_cluster_ids=don_cid,
			cluster_ra_deg=cl_ra, cluster_dec_deg=cl_dec, excluded_sectors=excl_sec,
			excluded_cluster_id=excl_cid,
		)
		_MASTER_PRNU_CACHE[abs_p] = entry

	if exp_cam is not None and entry['camera'] is not None and int(entry['camera']) != int(exp_cam):
		raise ValueError(f"Master PRNU file {abs_p} camera={entry['camera']} does not match camera={exp_cam}")
	if exp_ccd is not None and entry['ccd'] is not None and int(entry['ccd']) != int(exp_ccd):
		raise ValueError(f"Master PRNU file {abs_p} ccd={entry['ccd']} does not match ccd={exp_ccd}")
	return entry


def slice_master_prnu_cutout(
	camera, ccd, col_1based, row_1based, ny, nx,
	sector=None, wcs=None, prnu_spec='auto', prnu_path=None,
):
	"""Slice active-CCD `(2048, 2048)` master PRNU flat at 1-based FFI `(col_1based, row_1based)`
	(`idx_y = row_1based - 1`, `idx_x = col_1based - 45`, collateral zero-filled) with automatic
	pointing-cluster out-of-sample lookup (`Q1-Q5, O1-O2, A1-A4`)."""
	from .catalog_tools import cache_dir
	is_auto = isinstance(prnu_spec, str) and (prnu_spec.strip().lower() == 'auto')
	explicit = not is_auto

	try:
		cam = int(camera) if camera is not None else 0
		ccd_i = int(ccd) if ccd is not None else 0
	except (TypeError, ValueError):
		cam, ccd_i = 0, 0
	if cam not in (1, 2, 3, 4) or ccd_i not in (1, 2, 3, 4):
		if explicit:
			raise ValueError(f'Valid camera (1..4) and ccd (1..4) required for master PRNU slice, got ({camera}, {ccd})')
		return None, dict(status='missing_camera_or_ccd', camera=camera, ccd=ccd)

	col_1b = int(col_1based or 0)
	row_1b = int(row_1based or 0)
	sec_int = None
	if sector is not None:
		try:
			sv = int(np.ravel(sector)[0])
			if 0 < sv < 999:
				sec_int = sv
		except (TypeError, ValueError, IndexError):
			sec_int = None

	if (col_1b < 1 or row_1b < 1) and sec_int is not None and wcs is not None:
		try:
			import logging
			import tesswcs
			from astropy.coordinates import SkyCoord
			lvl = tesswcs.log.level
			tesswcs.log.setLevel(logging.ERROR)
			try:
				w_full = tesswcs.WCS.from_sector(sec_int, cam, ccd_i)
				ra0, dec0 = wcs.all_pix2world(0, 0, 0)
				x0, y0 = w_full.world_to_pixel(SkyCoord(float(ra0), float(dec0), unit='deg'))
			finally:
				tesswcs.log.setLevel(lvl)
			if col_1b < 1 and np.isfinite(float(x0)):
				col_1b = int(np.round(float(x0))) + 1
			if row_1b < 1 and np.isfinite(float(y0)):
				row_1b = int(np.round(float(y0))) + 1
		except Exception:
			pass

	if col_1b < 1 or row_1b < 1:
		if explicit:
			raise ValueError(
				f'Master PRNU slice requires col_1based >= 1 and row_1based >= 1, got ({col_1b}, {row_1b})'
			)
		return None, dict(status='missing_ccd_origin', col_1based=col_1b, row_1based=row_1b)

	base_npz = None
	search_dir = None
	if explicit:
		p_exp = os.fspath(prnu_spec)
		if os.path.isfile(p_exp):
			base_npz = os.path.abspath(p_exp)
			search_dir = os.path.dirname(base_npz)
		elif os.path.isdir(p_exp):
			search_dir = os.path.abspath(p_exp)
			base_npz = os.path.join(search_dir, f'master_prnu_cam{cam}_ccd{ccd_i}.npz')
			if not os.path.isfile(base_npz):
				raise FileNotFoundError(f'Master PRNU flat not found for Cam{cam}-CCD{ccd_i} in {search_dir}')
		else:
			raise FileNotFoundError(f'Master PRNU path does not exist: {p_exp}')
	else:
		cand_dirs = []
		if prnu_path is not None:
			pp = os.fspath(prnu_path)
			if os.path.isfile(pp):
				base_npz = os.path.abspath(pp)
				search_dir = os.path.dirname(base_npz)
			elif os.path.isdir(pp):
				cand_dirs.append(os.path.abspath(pp))
			else:
				raise FileNotFoundError(f'bkg_prnu_path does not exist: {pp}')
		if base_npz is None:
			env_d = os.environ.get('TESSREDUCE_PRNU_DIR', '').strip()
			if env_d:
				cand_dirs.append(os.path.abspath(env_d))
			cand_dirs.append(os.path.abspath(cache_dir('prnu')))
			for d in cand_dirs:
				fp = os.path.join(d, f'master_prnu_cam{cam}_ccd{ccd_i}.npz')
				if os.path.isfile(fp):
					base_npz = fp
					search_dir = d
					break
		if base_npz is None:
			key_w = (cam, ccd_i)
			if key_w not in _WARNED_MISSING_MASTER_PRNU:
				_WARNED_MISSING_MASTER_PRNU.add(key_w)
				warnings.warn(
					f"bkg_prnu_flat='auto': no master PRNU map found for Cam{cam}-CCD{ccd_i}; proceeding without PRNU flat.",
					UserWarning,
				)
			return None, dict(status='master_not_found', camera=cam, ccd=ccd_i)

	entry = _load_master_prnu_npz(base_npz, exp_cam=cam, exp_ccd=ccd_i)
	used_npz = base_npz
	don_sec = entry['donor_sectors']
	don_cid = entry['donor_cluster_ids']
	cl_ra = entry['cluster_ra_deg']
	cl_dec = entry['cluster_dec_deg']

	sector_in_donors = bool(sec_int is not None and len(don_sec) > 0 and np.any(don_sec == sec_int))
	matched_cid = None
	min_cluster_sep_deg = None
	if sector_in_donors and len(don_cid) == len(don_sec):
		idx_m = int(np.flatnonzero(don_sec == sec_int)[0])
		matched_cid = int(don_cid[idx_m])
		min_cluster_sep_deg = 0.0
	elif len(cl_ra) > 0 and len(cl_dec) == len(cl_ra):
		ra_chip, dec_chip = np.nan, np.nan
		if sec_int is not None:
			try:
				import logging
				import tesswcs
				lvl = tesswcs.log.level
				tesswcs.log.setLevel(logging.ERROR)
				try:
					wf = tesswcs.WCS.from_sector(sec_int, cam, ccd_i)
					sc = wf.pixel_to_world(1067.5, 1023.5)
					ra_chip, dec_chip = float(sc.ra.deg), float(sc.dec.deg)
				finally:
					tesswcs.log.setLevel(lvl)
			except Exception:
				pass
		if (not np.isfinite(ra_chip)) and wcs is not None:
			try:
				rc, dc = wcs.all_pix2world(float(1068 - col_1b), float(1024 - row_1b), 0)
				ra_chip, dec_chip = float(rc), float(dc)
			except Exception:
				pass
		if np.isfinite(ra_chip) and np.isfinite(dec_chip):
			seps = [_ang_sep_deg_prnu(ra_chip, dec_chip, cl_ra[k], cl_dec[k]) for k in range(len(cl_ra))]
			if seps:
				min_cluster_sep_deg = round(float(min(seps)), 3)
				if min_cluster_sep_deg <= 4.0:
					matched_cid = int(np.argmin(seps))
		else:
			warnings.warn(
				f'Master PRNU flat {os.path.basename(used_npz)}: could not resolve target chip center '
				f'to check pointing-cluster overlap; skipping flat.',
				UserWarning,
			)
			return None, dict(
				status='cluster_check_unresolved',
				file=os.path.basename(used_npz),
				sector=sec_int,
				in_sample=None,
			)

	if matched_cid is not None and entry['excluded_cluster_id'] != matched_cid and search_dir is not None:
		lco_p = os.path.join(search_dir, f'master_prnu_cam{cam}_ccd{ccd_i}_excl_cluster{matched_cid}.npz')
		if os.path.isfile(lco_p):
			entry = _load_master_prnu_npz(lco_p, exp_cam=cam, exp_ccd=ccd_i)
			used_npz = lco_p
			sector_in_donors = bool(
				sec_int is not None and len(entry['donor_sectors']) > 0 and np.any(entry['donor_sectors'] == sec_int)
			)

	cluster_in_sample = bool(matched_cid is not None and entry['excluded_cluster_id'] != matched_cid)
	if sector_in_donors or cluster_in_sample:
		if matched_cid is not None:
			msg_w = (
				f'Master PRNU flat {os.path.basename(used_npz)} overlaps target pointing cluster {matched_cid} '
				f'(Sector {sec_int}) with no leave-cluster-out file; skipping flat.'
			)
		else:
			msg_w = f'Master PRNU flat {os.path.basename(used_npz)} includes target Sector {sec_int}; skipping flat.'
		warnings.warn(msg_w, UserWarning)
		return None, dict(
			status='in_sample_donor_rejected',
			file=os.path.basename(used_npz),
			sector=sec_int,
			cluster_id=matched_cid,
			min_cluster_sep_deg=min_cluster_sep_deg,
			in_sample=True,
		)

	pf_cut = np.zeros((int(ny), int(nx)), dtype=np.float64)
	r0_m = row_1b - 1
	c0_m = col_1b - 45
	r1_m = r0_m + int(ny)
	c1_m = c0_m + int(nx)

	ir0 = max(0, r0_m)
	ir1 = min(2048, r1_m)
	ic0 = max(0, c0_m)
	ic1 = min(2048, c1_m)
	n_cov = 0
	if ir1 > ir0 and ic1 > ic0:
		sub_i16 = entry['prnu_i16'][ir0:ir1, ic0:ic1]
		valid_m = sub_i16 != MASTER_PRNU_NO_DATA_I16
		n_cov = int(np.sum(valid_m))
		oy0, oy1 = ir0 - r0_m, ir1 - r0_m
		ox0, ox1 = ic0 - c0_m, ic1 - c0_m
		pf_cut[oy0:oy1, ox0:ox1] = np.where(valid_m, sub_i16.astype(np.float64) * entry['scale'], 0.0)

	return pf_cut, dict(
		status='ok',
		file=os.path.basename(used_npz),
		sha256_12=entry['sha256_12'],
		camera=cam,
		ccd=ccd_i,
		sector=sec_int,
		slice_bbox_1based=[col_1b, col_1b + int(nx) - 1, row_1b, row_1b + int(ny) - 1],
		n_covered_pix=n_cov,
		frac_covered=round(float(n_cov) / max(float(int(ny) * int(nx)), 1.0), 4),
		matched_cluster_id=matched_cid,
		min_cluster_sep_deg=min_cluster_sep_deg,
		excluded_cluster_id=entry['excluded_cluster_id'],
		excluded_sectors=entry['excluded_sectors'].tolist(),
		in_sample=False,
	)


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
	col_1based = int(getattr(tess, 'column', 0) or getattr(tess, '_col_offset', 0) or 0)
	row_1based = int(getattr(tess, 'row', 0) or 0)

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
		valid_al = (np.nansum(tess.flux_raw, axis=(1, 2)) != 0)
		az0_2d, _ = _detect_off_ccd_and_raw_nans(
			tess.flux_raw, tess.eflux, valid_al,
			raw_nan_mask=getattr(tess, '_raw_nan_mask', None), use_gpu=use_gpu
		)
		ref_al0 = np.where(az0_2d, np.nan, np.asarray(tess.ref, dtype=np.float64))
		By0, Bx0, P0 = build_separable_2d_spline(ny, nx, knot_step=tess._bkg_knot_step, lam=tess._bkg_lam)
		w_st0, _, _, _, _ = build_spline_static_weights(
			ref_al0, tess.eflux, gaia_df, tess.wcs, strap_cols,
			center_xy=center_xy, center_half=center_half, min_sky_frac=tess._bkg_min_sky_frac, use_gpu=use_gpu
		)
		w_st0 = np.where(az0_2d, 0.0, w_st0)
		w_off0 = w_st0 * (~strap_2d)
		cf_off0 = cho_factor(separable_normal_matrix(By0, Bx0, w_off0, P0), lower=True)
		rhs_r0 = _proj_spline_batch_cpu(By0, Bx0, (w_off0 * np.nan_to_num(ref_al0, nan=0.0))[None, :, :])[0]
		b_r0 = _eval_spline_batch_cpu(By0, Bx0, cho_solve(cf_off0, rhs_r0)[None, :])[0]
		if np.any(az0_2d):
			b_r0[az0_2d] = 0.0
		tess.ref = np.asarray(tess.ref, dtype=np.float64) - b_r0
		tess.flux = prelim_smooth_sky_subtract(tess.flux_raw, w_off0, By0, Bx0, cf_off0, use_gpu=use_gpu, out_dtype=np.float32)
		if np.any(az0_2d):
			tess.flux[:, az0_2d] = 0.0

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
	raw_prnu_spec = getattr(tess, '_bkg_prnu_flat', None)
	prnu_gain_cfg = getattr(tess, '_bkg_prnu_gain', 'auto')
	master_prnu_diag = None
	if isinstance(raw_prnu_spec, (str, os.PathLike)):
		if not (isinstance(prnu_gain_cfg, str) and prnu_gain_cfg.lower() == 'auto'):
			raise ValueError("bkg_prnu_gain must be 'auto' when bkg_prnu_flat is 'auto' or a master flat path")
		pf_use, master_prnu_diag = slice_master_prnu_cutout(
			getattr(tess, 'camera', None), getattr(tess, 'ccd', None),
			col_1based, row_1based, ny, nx,
			sector=getattr(tess, 'sector', None), wcs=getattr(tess, 'wcs', None),
			prnu_spec=raw_prnu_spec, prnu_path=getattr(tess, '_bkg_prnu_path', None),
		)
	else:
		pf_use = raw_prnu_spec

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
		raw_nan_mask=getattr(tess, '_raw_nan_mask', None),
		texp_seconds=getattr(tess, '_texp_seconds', None),
		conv_strap=bool(getattr(tess, '_bkg_conv_strap', True)),
		glare_flat=bool(getattr(tess, '_bkg_glare_flat', False)),
		strap_jackknife=bool(getattr(tess, '_bkg_strap_jackknife', True)),
		stage2_refine=bool(getattr(tess, '_bkg_stage2', True)),
		stage2_mode=str(getattr(tess, '_bkg_stage2_mode', 'radon')),
		stage2_streamline=bool(getattr(tess, '_bkg_stage2_streamline', True)),
		stage2_orbit_template=bool(getattr(tess, '_bkg_stage2_orbit_template', True)),
		stage2_rolling_2d=bool(getattr(tess, '_bkg_stage2_rolling_2d', False)),
		refine_shift_outliers=bool(getattr(tess, '_bkg_refine_shift_outliers', True)),
		prnu_flat=pf_use,
		prnu_gain=prnu_gain_cfg,
		return_prnu_diff=bool(tess.diff and tess.kernel_match and pf_use is not None),
	)
	if master_prnu_diag is not None:
		diag['master_prnu_diag'] = master_prnu_diag
	if test_seed is not None:
		flux_out = flux_out + test_seed

	tess.flux = flux_out
	tess.ref = ref_clean
	tess.bkg = bkg_final
	if tess.align and diag.get('shift_outliers_fixed', 0) > 0 and 'shifts' in diag:
		tess.shift = np.asarray(diag['shifts'], dtype=np.float32)
	tess.qe = None
	tess._raw_nan_mask = None
	tess._prnu_diff_3d = diag.pop('_prnu_diff_3d', None)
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

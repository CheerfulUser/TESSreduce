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
	npad = 12
	ref_clean = np.nan_to_num(np.asarray(ref_star0, dtype=np.float64), nan=0.0)
	ref_pad = np.pad(ref_clean, npad, mode='edge')
	c_pad = spline_filter(ref_pad, order=5, mode='nearest')
	out = np.empty((T, ny, nx), dtype=out_dtype)

	def _one(i):
		if bad_frames[i]:
			out[i] = np.asarray(flux_raw[i], dtype=out_dtype)
			return
		sh = shift_arr[i]
		shifted = nd_shift(c_pad, [-float(sh[0]), -float(sh[1])], mode='nearest', order=5, prefilter=False)[npad:npad + ny, npad:npad + nx]
		out[i] = (np.asarray(flux_raw[i], dtype=np.float64) - shifted).astype(out_dtype, copy=False)

	if n_jobs is not None and int(n_jobs) != 1:
		Parallel(n_jobs=n_jobs, backend='threading')(delayed(_one)(i) for i in range(T))
	else:
		for i in range(T):
			_one(i)
	return out


def _cpu_shift_star_only_and_nan(flux_raw, bkg_cube, shift_arr, bad_frames, n_jobs=1, out_dtype=np.float64):
	"""Subtract `bkg_cube` in raw coordinates (filling isolated NaNs prior to order=5 shifting)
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
		star_i = np.where(nan_i, 0.0, raw_i - bkg_i)
		out_i = _shift_one(star_i, shift_arr[i])
		if nan_i.any():
			bad_s = nd_shift(nan_i.astype(np.float64), [float(shift_arr[i, 0]), float(shift_arr[i, 1])], mode='nearest', order=1) > 0.2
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


def fit_convolutional_strap_model(
	D_work, A_cur, By, Bx, sky_1d, mjd, valid_f, strap_0, w_static, sat_mask, on_ccd_ref,
	dyn_bad_3d, sigma_q, block_id=None, half_w=3, n_alt=4, hunted_3d=None,
	fixed_basis=None, use_gpu=False,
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
		_basis=None,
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
	diag_s['hi_cut'] = hi_cut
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
		c_step = 32 if (ny * nx > 32768) else (64 if (ny * nx > 16384) else 512)

	valid_f = ~bad_frames
	always_zero_2d, trans_nan_3d = _detect_off_ccd_and_raw_nans(
		flux_raw, eflux, valid_f, raw_nan_mask=raw_nan_mask, use_gpu=use_gpu, chunk=c_step
	)
	has_off_ccd = bool(np.any(always_zero_2d))

	By, Bx, P_pen = build_separable_2d_spline(ny, nx, knot_step=knot_step, lam=lam)
	ky_n, kx_n = By.shape[1], Bx.shape[1]
	K = ky_n * kx_n

	col_1 = int(column_1based or 0)
	strap_0 = physical_strap_columns(nx, col_1, expand=0, flux_cube=flux_raw if col_1 <= 0 else None)
	if col_1 > 0:
		strap_cols = physical_strap_columns(nx, col_1, expand=1, flux_cube=None)
		strap_3 = physical_strap_columns(nx, col_1, expand=3, flux_cube=None)
	elif len(strap_0) > 0:
		strap_cols = np.array(sorted({int(c + d) for c in strap_0 for d in range(-1, 2) if 0 <= c + d < nx}), dtype=int)
		strap_3 = np.array(sorted({int(c + d) for c in strap_0 for d in range(-3, 4) if 0 <= c + d < nx}), dtype=int)
	else:
		strap_cols = np.array([], dtype=int)
		strap_3 = np.array([], dtype=int)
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
	if has_off_ccd or (trans_nan_3d is not None and np.any(trans_nan_3d[q_idx])):
		q_sh = []
		for i in q_idx:
			bad_q = always_zero_2d | (trans_nan_3d[i] if trans_nan_3d is not None else False)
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
		on_ccd_ref = np.isfinite(ref_0) & (~always_zero_2d)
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
	if np.mean(w_off_2d > 0) < 0.20:
		w_off_2d = w_static * (~strap_2d) if np.mean(w_static * (~strap_2d) > 0) >= 0.20 else w_static
	H_off = separable_normal_matrix(By, Bx, w_off_2d, P_pen)
	H_all = separable_normal_matrix(By, Bx, w_static, P_pen)
	cf_off = cho_factor(H_off, lower=True)
	cf_all = cho_factor(H_all, lower=True)

	rhs_ref = _proj_spline_batch_cpu(By, Bx, (w_off_2d * np.nan_to_num(ref_0, nan=0.0))[None, :, :])[0]
	b_ref0 = _eval_spline_batch_cpu(By, Bx, cho_solve(cf_off, rhs_ref)[None, :])[0]
	eps_ref0 = np.zeros(nx, dtype=np.float64)
	ref_strap_cols = strap_3 if conv_strap else strap_cols
	if len(ref_strap_cols) > 0:
		for c in ref_strap_cols:
			rows_ok = (w_static[:, c] > 0.20) & on_ccd_ref[:, c] & (b_ref0[:, c] > 3.0 * sigma_q)
			if rows_ok.sum() >= 4:
				ratios = (ref_0[rows_ok, c] - b_ref0[rows_ok, c]) / b_ref0[rows_ok, c]
				eps_ref0[c] = np.clip(float(np.nanmedian(ratios)), -0.01, 0.12)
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

	if conv_strap:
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
			for s0 in range(0, T, c_step):
				s1 = min(T, s0 + c_step)
				C = s1 - s0
				d_raw_g = cp.asarray(D_work[s0:s1], dtype=np.float64)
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
				dyn_bad_3d, sigma_q, block_id=blk_for_strap, half_w=3, n_alt=4, use_gpu=use_gpu,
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
	hunted_pix = None

	if conv_strap:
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

		# Post-Pass-4 strap polish: re-fit `g_r(t)` against updated `A_cur` excluding `hunted_3d`
		if len(strap_0) > 0 and strap_diag.get('_basis') is not None:
			eps_tc, strap_diag = fit_convolutional_strap_model(
				D_work, A_cur, By, Bx, sky_med, mjd, valid_f, strap_0, w_static, sat_mask, on_ccd_ref,
				dyn_bad_3d, sigma_q, block_id=blk_for_strap, half_w=3, n_alt=4,
				hunted_3d=hunted_3d, fixed_basis=strap_diag['_basis'], use_gpu=use_gpu,
			)
		strap_diag.pop('_basis', None)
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
		del D_work, hunted_3d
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

	# 7. Subtract background + straps in raw detector coordinates prior to order-5 shifting
	flux_for_shift = _MaskedRawCubeView(flux_raw, trans_nan_3d) if trans_nan_3d is not None else flux_raw
	if use_gpu:
		aligned_clean = gpu_shift_star_only_and_nan(
			flux_for_shift, B_final, sh_arr, bad_frames, out_dtype=out_dtype, chunk=c_step
		)
	else:
		aligned_clean = _cpu_shift_star_only_and_nan(
			flux_for_shift, B_final, sh_arr, bad_frames, n_jobs=n_jobs, out_dtype=out_dtype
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
	if hunted_pix is None:
		hunted_pix = hunted_3d.sum(axis=(1, 2))
	diag = dict(
		runtime_seconds=float(elapsed),
		sigma_quiet_counts=float(sigma_q),
		t_exp_eff_seconds=float(t_exp_eff),
		off_ccd_ref_pixels=int(np.sum(~on_ccd_ref)),
		dynamic_bleed_frames=n_dyn_bleed_frames,
		positive_weight_sky_frac=float(np.mean(w_static > 0)),
		n_physical_strap_cols=int(len(strap_0 if conv_strap else strap_cols)),
		strap_cols=(strap_0 if conv_strap else strap_cols).tolist(),
		strap_eps_col=eps_col,
		strap_gamma_t=gamma_t,
		strap_eps_max_ppt=float(1e3 * np.max(eps_col)) if len(eps_col) else 0.0,
		strap_rank=int(strap_diag.get('rank_used', 0)),
		strap_fallback_static=bool(strap_diag.get('fallback_static', False)),
		strap_diag=strap_diag,
		flat_tier=flat_tier,
		flat_diag=flat_diag,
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
	)
	if test_seed is not None:
		flux_out = flux_out + test_seed

	tess.flux = flux_out
	tess.ref = ref_clean
	tess.bkg = bkg_final
	tess.qe = None
	tess._raw_nan_mask = None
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

import os
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.ndimage import shift as cpu_shift
from scipy.signal import savgol_filter
from skimage.restoration.inpaint import inpaint_biharmonic

import tessreduce as tr
from tessreduce.adaptive_background import savgol_smooth_3d
from tessreduce.delta_function_fitting import match_kernels, match_kernels_spatial_eb
from tessreduce.gpu_backend import (
	_block_sigma_gather_indices,
	_build_biharmonic_sparse_split,
	_savgol_edge_matrices,
	_shepard_idw_weights_cpu,
	gpu_available,
	gpu_background2d_cube,
	gpu_blend_dynamic_background,
	gpu_calc_qe,
	gpu_fix_background_anomalies,
	gpu_match_kernels,
	gpu_match_kernels_spatial_eb,
	gpu_orbit_ref_subtract,
	gpu_psf_source_mask,
	gpu_rerun_diff_resid_mask,
	gpu_savgol_smooth_3d,
	gpu_sep_align_composites,
	gpu_shift_images,
	gpu_smooth_bkg_biharmonic,
	gpu_smooth_bkg_linear,
	gpu_stack_ref,
	vectorized_correlation_cor,
)
from tessreduce.helpers import (
	Smooth_bkg,
	blend_dynamic_background,
	fix_background_anomalies,
	orbit_ref_subtract,
	par_psf_source_mask,
	parallel_background2d,
	smooth_bkg_cube,
)
from tessreduce.lastpercent import _correct_pixel_correlation, _find_bkg_cor
from tessreduce.scene_photom import fit_scene_lightcurve
from tessreduce.sep_aligner import SepAligner


def _legacy_multi_correlation_cor(tess, limit=0.8):
	"""Reference pre-vectorization implementation from lastpercent.py."""
	cors = _find_bkg_cor(tess, 1)
	mask2d = tess.mask[0] if tess.mask.ndim == 3 else tess.mask
	src_pix = (mask2d & 3) > 0
	y, x = np.where((cors > limit) & src_pix)
	flux = tess.flux.copy()
	bkg = tess.bkg.copy()
	for yi, xi in zip(y, x):
		flux[:, yi, xi] = _correct_pixel_correlation(flux[:, yi, xi], bkg[:, yi, xi])
	return flux, bkg


class TestCpuMathematicalIdentities(unittest.TestCase):
	"""Offline CPU tests verifying exact algebraic operators shared with the GPU backend."""

	def test_vectorized_correlation_cor_matches_legacy_cpu(self):
		rng = np.random.default_rng(42)
		T, NY, NX = 120, 14, 16
		bkg = 100.0 + 200.0 * np.exp(-((np.linspace(0, 6, T) - 2.5) ** 2) / 0.4)[:, None, None]
		bkg = bkg + rng.normal(0.0, 0.4, (T, NY, NX))
		flux = rng.normal(0.0, 0.6, (T, NY, NX))

		mask = np.zeros((NY, NX), dtype=int)
		mask[3:6, 4:7] = 1   # source bit
		mask[9:11, 10:12] = 2  # saturated bit
		mask[:, 8] = 4       # strap bit (not source: must NOT be modified)

		# Inject realistic post-reference-subtraction scattered-light correlation (|r| > 0.95)
		flux[:, 4, 5] += 0.06 * (bkg[:, 4, 5] - 100.0)
		flux[:, 10, 11] -= 0.08 * (bkg[:, 10, 11] - 100.0)
		flux[:, 1, 1] += 0.09 * (bkg[:, 1, 1] - 100.0)  # unmasked bkg pixel -> untouched

		# Inject partial NaNs into one correlated source column to exercise fallback branch
		flux[:, 3, 4] += 0.07 * (bkg[:, 3, 4] - 100.0)
		flux[[5, 19, 77], 3, 4] = np.nan

		dummy = object.__new__(tr.tessreduce)
		dummy.flux = flux.copy()
		dummy.bkg = bkg.copy()
		dummy.mask = mask.copy()
		dummy.ref = np.nanmedian(flux, axis=0)
		dummy.ref[0, 0] = np.nan
		dummy.backend = 'threading'
		dummy.verbose = 0

		f_ref, b_ref = _legacy_multi_correlation_cor(dummy, limit=0.8)
		f_vec, b_vec = vectorized_correlation_cor(dummy, limit=0.8, use_gpu=False)

		assert_allclose(f_vec, f_ref, rtol=1e-13, atol=1e-13)
		assert_allclose(b_vec, b_ref, rtol=1e-14, atol=1e-14)
		# Verify correlated background pixel (1, 1) was untouched while source (4, 5) changed
		assert_allclose(f_vec[:, 1, 1], flux[:, 1, 1], rtol=0, atol=0)
		self.assertGreater(np.nanmax(np.abs(f_vec[:, 4, 5] - flux[:, 4, 5])), 0.1)

	def test_reflect_biharmonic_sparse_split_matches_skimage(self):
		from scipy.sparse.linalg import factorized

		rng = np.random.default_rng(123)
		ny, nx = 28, 32
		yy, xx = np.mgrid[:ny, :nx]
		img = 120.0 + 0.4 * yy - 0.25 * xx + 0.015 * yy * xx + rng.normal(0.0, 0.2, (ny, nx))

		mask = np.zeros((ny, nx), dtype=bool)
		mask[8:15, 10:18] = True   # interior region
		mask[0:3, 4:9] = True      # top border-touching region
		mask[25:28, 28:32] = True  # bottom-right corner-touching region

		sk_out = inpaint_biharmonic(img, mask)

		A_unk, A_kn, m_idx, k_idx = _build_biharmonic_sparse_split(mask)
		solve_lu = factorized(A_unk.tocsc())
		flat = img.ravel().copy()
		rhs = -(A_kn @ flat[k_idx])
		flat[m_idx] = solve_lu(rhs)
		sp_out = flat.reshape(ny, nx)

		assert_allclose(sp_out, sk_out, rtol=1e-11, atol=1e-11)

	def test_savgol_edge_matrices_match_scipy_interp_mode(self):
		from scipy.ndimage import convolve1d

		rng = np.random.default_rng(7)
		arr = rng.normal(50.0, 3.0, (73, 19))
		for wl, po in [(7, 2), (25, 2), (31, 1)]:
			ref = savgol_filter(arr, wl, po, axis=0, mode='interp')
			coeffs, Pl, Pr = _savgol_edge_matrices(wl, po)
			out = convolve1d(arr, coeffs, axis=0, mode='nearest')
			half = wl // 2
			out[:half] = Pl @ arr[:wl]
			out[-half:] = Pr @ arr[-wl:]
			assert_allclose(out, ref, rtol=1e-12, atol=1e-12)

	def test_shepard_idw_and_separable_zoom_match_photutils_background2d(self):
		from photutils.background import Background2D, MedianBackground
		from astropy.stats import SigmaClip
		from scipy.ndimage import zoom

		rng = np.random.default_rng(707)
		NY, NX, box = 48, 52, 9
		yy, xx = np.mgrid[:NY, :NX]
		frame = 110.0 + 0.25 * yy - 0.15 * xx + rng.normal(0.0, 0.5, (NY, NX))
		mask = np.zeros((NY, NX), dtype=bool)
		mask[15:23, 18:26] = True

		ref_b2d = Background2D(
			frame, box_size=box, filter_size=3, sigma_clip=SigmaClip(sigma=3, maxiters=5),
			bkg_estimator=MedianBackground(), mask=mask, fill_value=0.0, exclude_percentile=50,
		)
		# Verify _shepard_idw_weights_cpu reproduces Background2D._interpolate_grid to <1e-13
		raw_stats = ref_b2d._calculate_stats()[0] if hasattr(ref_b2d, '_data') else None
		# Construct mesh NaN pattern directly and check against photutils ShepardIDWInterpolator
		from photutils.utils import ShepardIDWInterpolator
		mesh_test = np.arange(36, dtype=float).reshape(6, 6) + 100.0
		mesh_test[2, 2] = np.nan
		mesh_test[5, :] = np.nan
		bad_m = np.isnan(mesh_test)
		b_idx, g_ord, w_norm = _shepard_idw_weights_cpu(bad_m, n_neighbors=10)
		filled = mesh_test.ravel().copy()
		filled[b_idx] = np.sum(filled[g_ord] * w_norm, axis=1)

		good_yx = np.column_stack(np.where(~bad_m))
		bad_yx = np.column_stack(np.where(bad_m))
		phot_vals = ShepardIDWInterpolator(good_yx, mesh_test[~bad_m])(bad_yx, n_neighbors=10)
		assert_allclose(filled[b_idx], phot_vals, rtol=1e-13, atol=1e-13)

		# Verify separable zoom matrices Zy, Zx reproduce BkgZoomInterpolator (within scipy 1.17 spline float32 precision ~1e-5)
		Zy = zoom(np.eye(6), (box, 1), order=3, mode='reflect', grid_mode=True)[:NY, :]
		Zx = zoom(np.eye(6), (box, 1), order=3, mode='reflect', grid_mode=True)[:NX, :]
		bg_sep = np.clip(Zy @ ref_b2d.background_mesh @ Zx.T, ref_b2d.background_mesh.min(), ref_b2d.background_mesh.max())
		assert_allclose(bg_sep, ref_b2d.background, rtol=1e-6, atol=2e-5)

	def test_astropy_interpolate_replace_nans_matches_normalized_convolution(self):
		from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans
		from scipy.ndimage import convolve

		rng = np.random.default_rng(99)
		w = np.clip(rng.normal(0.1, 0.3, (28, 30)), 0.0, 1.0)
		w_zero = w == 0
		w_med = convolve(w_zero.astype(int), np.ones((7, 7), dtype=int), mode='reflect') >= 25
		diff_mask = w_zero & (~w_med)
		w1 = w.copy()
		w1[w_med] = 0.0
		w_ref = w1.copy()
		w_ref[diff_mask] = np.nan
		w_ref = np.where(np.isfinite(w_ref_conv := interpolate_replace_nans(w_ref, Gaussian2DKernel(1.0))), w_ref_conv, 0.0)

		gk = Gaussian2DKernel(1.0).array.astype(np.float64)
		valid_w = ~diff_mask
		w_num = convolve(np.where(valid_w, w1, 0.0), gk, mode='constant', cval=0.0)
		w_den = convolve(valid_w.astype(np.float64), gk, mode='constant', cval=1.0)
		w_rep = np.where(w_den > 1e-12, w_num / np.where(w_den > 1e-12, w_den, 1.0), 0.0)
		w_out = np.where(diff_mask, w_rep, w1)
		assert_allclose(w_out, w_ref, rtol=1e-12, atol=1e-12)

	def test_vectorized_block_sigma_matches_nested_loop_bit_identically(self):
		rng = np.random.default_rng(1234)
		for NY, NX, box in [(48, 52, 9), (90, 90, 4), (90, 90, 30), (67, 71, 8)]:
			B = 4
			r = rng.normal(0.0, 2.0, (B, NY, NX))
			vm = rng.uniform(0.0, 1.0, (B, NY, NX)) > 0.25
			vm[1, -box:, -box:] = False  # force cnt < 4 on bottom-right overlap block!

			# Reference loop
			eff_box = min(box, NY, NX)
			ref_sig = np.full((B, NY, NX), np.inf, dtype=np.float64)
			row_starts = [min(r0, NY - eff_box) for r0 in range(0, NY, eff_box)]
			col_starts = [min(c0, NX - eff_box) for c0 in range(0, NX, eff_box)]
			for b in range(B):
				for r0 in row_starts:
					for c0 in col_starts:
						vals = r[b, r0:r0 + eff_box, c0:c0 + eff_box][vm[b, r0:r0 + eff_box, c0:c0 + eff_box]]
						if vals.size >= 4:
							m = np.nanmedian(vals)
							ref_sig[b, r0:r0 + eff_box, c0:c0 + eff_box] = 1.4826 * np.nanmedian(np.abs(vals - m))

			# Vectorized 4-slice gather/scatter
			blk_pix, nr, nc = _block_sigma_gather_indices(NY, NX, eff_box)
			masked_r = np.where(vm, r, np.nan)
			blks = masked_r.reshape(B, NY * NX)[:, blk_pix]
			cnt = np.sum(~np.isnan(blks), axis=2)
			med = np.nanmedian(blks, axis=2, keepdims=True)
			mad = 1.4826 * np.nanmedian(np.abs(blks - med), axis=2)
			ok = (cnt >= 4).reshape(B, nr, nc)
			val_3d = np.where(ok, mad.reshape(B, nr, nc), np.inf)

			has_rem_r = (NY % eff_box != 0) and (nr > 1)
			has_rem_c = (NX % eff_box != 0) and (nc > 1)
			nr_core = (nr - 1) if has_rem_r else nr
			nc_core = (nc - 1) if has_rem_c else nc
			sigma = np.full((B, NY, NX), np.inf, dtype=np.float64)
			r_core_end = nr_core * eff_box
			c_core_end = nc_core * eff_box
			if nr_core > 0 and nc_core > 0:
				sigma[:, :r_core_end, :c_core_end] = np.repeat(np.repeat(val_3d[:, :nr_core, :nc_core], eff_box, axis=1), eff_box, axis=2)
			if has_rem_c and nr_core > 0:
				c0 = NX - eff_box
				rc_val = np.repeat(np.repeat(val_3d[:, :nr_core, nc - 1:nc], eff_box, axis=1), eff_box, axis=2)
				rc_ok = np.repeat(np.repeat(ok[:, :nr_core, nc - 1:nc], eff_box, axis=1), eff_box, axis=2)
				sigma[:, :r_core_end, c0:NX] = np.where(rc_ok, rc_val, sigma[:, :r_core_end, c0:NX])
			if has_rem_r and nc_core > 0:
				r0 = NY - eff_box
				rr_val = np.repeat(np.repeat(val_3d[:, nr - 1:nr, :nc_core], eff_box, axis=1), eff_box, axis=2)
				rr_ok = np.repeat(np.repeat(ok[:, nr - 1:nr, :nc_core], eff_box, axis=1), eff_box, axis=2)
				sigma[:, r0:NY, :c_core_end] = np.where(rr_ok, rr_val, sigma[:, r0:NY, :c_core_end])
			if has_rem_r and has_rem_c:
				r0, c0 = NY - eff_box, NX - eff_box
				sigma[:, r0:NY, c0:NX] = np.where(ok[:, nr - 1:nr, nc - 1:nc], val_3d[:, nr - 1:nr, nc - 1:nc], sigma[:, r0:NY, c0:NX])

			assert_allclose(sigma, ref_sig, rtol=0, atol=0)

	def test_sep_lap_slice_matches_legacy_full_frame_loop_bit_identically(self):
		"""Cropped 15x15 searchsorted+bincount SEP radial check must match legacy full-frame range(2,20) bit-for-bit."""
		import sep as _sep
		from tessreduce.gpu_backend import _sep_lap_slice

		rng = np.random.default_rng(2026)
		T, NY, NX = 8, 90, 96
		yy, xx = np.mgrid[:NY, :NX]
		lap_cube = np.abs(rng.normal(0.0, 1.5, (T, NY, NX)))
		# Inject compact spikes (true_r in 2..5), single-pixel spikes (true_r=1), and broad structures (true_r > 5)
		for f in range(T):
			lap_cube[f, 20 + f:23 + f, 30:33] += 40.0
			lap_cube[f, 55, 62] += 90.0
			lap_cube[f, 60:76, 10:26] += 35.0
			lap_cube[f, 1:4, 2:5] += 50.0  # near border

		fast = _sep_lap_slice(lap_cube, xx, yy, 3.0, 2.0)

		legacy = np.zeros_like(fast)
		for k in range(T):
			la = np.ascontiguousarray(lap_cube[k], dtype=np.float64)
			_b = _sep.Background(la)
			lap_sub = la - _b.back()
			lap_err = _b.rms()
			snr_map = lap_sub / (lap_err + 1e-10)
			objects = _sep.extract(lap_sub, thresh=3.0, err=lap_err)
			noise = np.nanmedian(lap_err)
			for obj in objects:
				ap_mask = np.zeros((NY, NX), dtype=bool)
				_sep.mask_ellipse(ap_mask, obj['x'], obj['y'], obj['a'], obj['b'], obj['theta'], r=3.0)
				if ap_mask.sum() == 0 or snr_map[ap_mask].mean() <= 2.0:
					continue
				cx, cy = obj['x'], obj['y']
				dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
				true_r = None
				for r in range(2, 20):
					ann = (dist >= r - 0.5) & (dist < r + 0.5)
					if ann.sum() == 0:
						break
					if lap_sub[ann].mean() < noise:
						true_r = r - 1
						break
				else:
					true_r = 19
				if true_r is None or true_r < 2 or true_r > 5:
					continue
				legacy[k] |= dist <= true_r

		self.assertTrue(int(fast.sum()) > 0)
		assert_allclose(fast, legacy, rtol=0, atol=0)

	def test_separable_spline_matches_dense_kronecker_and_pcg(self):
		"""Separable 2D Kronecker normal matrix and PCG must match dense kron(By, Bx) direct solve."""
		from tessreduce.spline_background import (
			_eval_spline_batch_cpu,
			_proj_spline_batch_cpu,
			batched_separable_pcg_cpu,
			build_separable_2d_spline,
			separable_normal_matrix,
		)
		from scipy.linalg import cho_factor, cho_solve

		rng = np.random.default_rng(2027)
		NY, NX = 42, 46
		By, Bx, P_pen = build_separable_2d_spline(NY, NX, knot_step=10.0, lam=25.0)
		Phi_dense = np.kron(By, Bx)
		w_2d = rng.uniform(0.0, 1.0, (NY, NX))
		w_2d[10:15, 12:18] = 0.0

		H_sep = separable_normal_matrix(By, Bx, w_2d, P_pen)
		H_dense = Phi_dense.T @ (w_2d.ravel()[:, None] * Phi_dense) + P_pen
		assert_allclose(H_sep, H_dense, rtol=1e-12, atol=1e-12)

		# Verify PCG with dynamic zero-weight hunted pixels against exact per-frame direct solve
		C = 6
		Y_3d = rng.normal(150.0, 20.0, (C, NY, NX))
		W_3d = np.repeat(w_2d[None], C, axis=0) * rng.uniform(0.4, 1.0, (C, NY, NX))
		W_3d[2, 20:27, 22:29] = 0.0  # hunted transient hole

		cf_pre = cho_factor(H_sep, lower=True)
		rhs0 = _proj_spline_batch_cpu(By, Bx, Y_3d * w_2d[None])
		A_init = cho_solve(cf_pre, rhs0.T).T
		A_pcg = batched_separable_pcg_cpu(By, Bx, P_pen, cf_pre, W_3d, Y_3d, A_init, n_cg=10)
		B_pcg = _eval_spline_batch_cpu(By, Bx, A_pcg)

		for c in range(C):
			wc = W_3d[c].ravel()
			Hc = Phi_dense.T @ (wc[:, None] * Phi_dense) + P_pen
			bc = Phi_dense.T @ (wc * Y_3d[c].ravel())
			ac_exact = np.linalg.solve(Hc, bc)
			bc_exact = (Phi_dense @ ac_exact).reshape(NY, NX)
			rel_err = np.linalg.norm(B_pcg[c] - bc_exact) / np.linalg.norm(bc_exact)
			self.assertLess(rel_err, 1e-8)

	def test_spline_strap_zero_star_notch_and_transient_preservation(self):
		"""Constant star on a physical strap column must suffer zero glare notch, and uncatalogued
		transients must be hunted with >99% flux preservation."""
		import pandas as pd
		from astropy.wcs import WCS
		from tessreduce.spline_background import fit_spline_strap_background, physical_strap_columns

		rng = np.random.default_rng(2028)
		T, NY, NX = 48, 90, 90
		col1 = 100
		strap_cols = physical_strap_columns(NX, col1, expand=1)
		self.assertTrue(len(strap_cols) > 0)
		sc_center = int(strap_cols[len(strap_cols) // 2])

		yy, xx = np.mgrid[:NY, :NX]
		prf_y, prf_x = np.mgrid[:11, :11]
		prf_2d = np.exp(-((prf_x - 5.0) ** 2 + (prf_y - 5.0) ** 2) / (2.0 * 1.05 ** 2))
		prf_2d /= np.sum(prf_2d)

		mjd = np.linspace(59000.0, 59012.0, T)
		ref_ind = 5
		shifts = rng.uniform(-0.18, 0.18, (T, 2))
		shifts[ref_ind] = 0.0

		# Static star scene including a bright constant star directly on sc_center
		stars_xyf = [
			(float(sc_center), 32.0, 4200.0, 10.5),
			(22.4, 25.1, 3500.0, 10.7),
			(64.2, 60.8, 2800.0, 11.0),
			(28.0, 68.5, 1900.0, 11.4),
		]
		star_scene = np.zeros((NY, NX), dtype=np.float64)
		for sx, sy, flux0, _ in stars_xyf:
			star_scene += flux0 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.05 ** 2)) / (2.0 * np.pi * 1.05 ** 2)

		eps_true = np.zeros(NX, dtype=np.float64)
		eps_true[sc_center] = 0.055
		if sc_center - 1 >= 0:
			eps_true[sc_center - 1] = 0.022
		if sc_center + 1 < NX:
			eps_true[sc_center + 1] = 0.022

		glare_amp = 110.0 + 1400.0 * np.exp(-0.5 * ((np.arange(T) - 34.0) / 4.0) ** 2)
		gamma_true = 0.95 + 0.20 * (glare_amp / np.max(glare_amp))

		flux_raw = np.empty((T, NY, NX), dtype=np.float64)
		b_raw_true = np.empty((T, NY, NX), dtype=np.float64)
		for t in range(T):
			b_smooth_t = glare_amp[t] * (1.0 + 0.18 * (xx - 45.0) / 45.0 - 0.12 * (yy - 45.0) / 45.0 + 0.06 * ((xx - 45.0) / 45.0) ** 2)
			b_raw_t = b_smooth_t * (1.0 + gamma_true[t] * eps_true[None, :])
			b_raw_true[t] = b_raw_t
			star_raw_t = cpu_shift(star_scene, (-shifts[t, 0], -shifts[t, 1]), order=5, mode='nearest')
			flux_raw[t] = star_raw_t + b_raw_t + rng.normal(0.0, 0.45, (NY, NX))

		# Inject uncatalogued 300-count transient at (54, 24) on frames 28..42 (overlapping glare peak!)
		tx0, ty0 = 54, 24
		inj_amp = 300.0
		p9 = prf_2d[1:10, 1:10] / np.sum(prf_2d[1:10, 1:10])
		flux_inj = flux_raw.copy()
		for t in range(28, 43):
			p_sh = cpu_shift(p9, (-shifts[t, 0], -shifts[t, 1]), order=3, mode='nearest')
			flux_inj[t, ty0 - 4:ty0 + 5, tx0 - 4:tx0 + 5] += inj_amp * p_sh

		# Blank frame 2 and add an isolated NaN
		flux_raw[2] = 0.0
		flux_inj[2] = 0.0
		flux_raw[15, 40, 41] = np.nan
		flux_inj[15, 40, 41] = np.nan

		eflux = np.full((T, NY, NX), 0.5, dtype=np.float32)
		wcs = WCS(naxis=2)
		wcs.wcs.crpix = [45.0, 45.0]
		wcs.wcs.cdelt = [-0.0058, 0.0058]
		wcs.wcs.crval = [100.0, -70.0]
		wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
		gaia_df = pd.DataFrame({
			'x': [s[0] for s in stars_xyf],
			'y': [s[1] for s in stars_xyf],
			'mag': [s[3] for s in stars_xyf],
		})

		diff_clean, _, bkg_clean, diag_clean = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, ref_ind, gaia_df, wcs, col1, prf_2d,
			center_xy=None, center_half=0, enable_hunt=True, n_jobs=1, use_gpu=False
		)
		diff_inj, _, bkg_inj, _ = fit_spline_strap_background(
			flux_inj, eflux, shifts, mjd, ref_ind, gaia_df, wcs, col1, prf_2d,
			center_xy=None, center_half=0, enable_hunt=True, n_jobs=1, use_gpu=False
		)

		self.assertTrue(np.all(np.isnan(diff_clean[2])))
		self.assertGreater(diag_clean['strap_eps_max_ppt'], 48.0)

		# 1. Background model directly underneath the 4,200-count strap star during the 1,510-count/px glare peak
		# must match true raw sky+strap within < 1.5 counts/px (vs an ~85 counts/px error if straps were unmodelled
		# or a -265 count star notch if flux_raw / qe(t) were applied to starlight!)
		bkg_err_under_star = np.abs(bkg_clean[30:39, 30:35, sc_center - 1:sc_center + 2] - b_raw_true[30:39, 30:35, sc_center - 1:sc_center + 2])
		self.assertLess(float(np.median(bkg_err_under_star)), 1.5)
		strap_star_ap = np.nansum(diff_clean[30:39, 30:35, sc_center - 2:sc_center + 3], axis=(1, 2))
		self.assertLess(float(np.nanmedian(np.abs(strap_star_ap))), 15.0)

		# 2. Uncatalogued transient recovery > 99 % across active frames
		dd = diff_inj[28:43, ty0 - 4:ty0 + 5, tx0 - 4:tx0 + 5] - diff_clean[28:43, ty0 - 4:ty0 + 5, tx0 - 4:tx0 + 5]
		yy9, xx9 = np.mgrid[-4:5, -4:5]
		A_sc = np.column_stack([p9.ravel(), np.ones(81), xx9.ravel() / 4.0, yy9.ravel() / 4.0])
		rec = (dd.reshape(-1, 81) @ np.linalg.pinv(A_sc)[0]) / inj_amp
		self.assertGreater(float(np.median(rec)), 0.99)
		self.assertLess(float(np.median(rec)), 1.01)
		self.assertTrue(np.isfinite(bkg_inj[15, 40, 41]))

	def test_spline_off_ccd_bleed_streak_and_texp_guards(self):
		"""Spline background must ignore zero-padded off-CCD borders and dynamic full-well column
		bleeds, clamp sector-sum SPOC EXPOSURE headers, and clip 1-frame streaks with hunt OFF."""
		from tessreduce.spline_background import (
			estimate_effective_texp,
			fit_spline_strap_background,
		)

		rng = np.random.default_rng(2031)
		T, NY, NX = 24, 64, 64
		yy, xx = np.mgrid[:NY, :NX]
		mjd = 60000.0 + np.arange(T, dtype=np.float64) * (600.0 / 86400.0)
		shifts = np.zeros((T, 2), dtype=np.float64)

		# True smooth background (~320 counts/s during glare frames 14..23) with 14 off-CCD zero columns
		true_bkg = np.empty((T, NY, NX), dtype=np.float64)
		flux_raw = np.empty((T, NY, NX), dtype=np.float64)
		for t in range(T):
			amp = 90.0 if t < 14 else 320.0
			b_t = amp + 0.35 * (xx - 32.0) - 0.20 * (yy - 32.0)
			true_bkg[t] = b_t
			flux_raw[t] = b_t + rng.normal(0.0, np.sqrt(np.maximum(b_t, 1.0) / 475.2 + 0.45 ** 2))
		flux_raw[:, :, :7] = -1.8   # smear-subtracted negative collateral columns (like S22 Cam 3-3)
		flux_raw[:, :, 7:14] = 0.0  # TESScut zero-filled off-CCD border

		# Frame 18: dynamic full-well column bleed (> 7.2e4 core + 1.5e4 column trail)
		flux_raw[18, 28:32, 42] = 9.5e4
		flux_raw[18, 16:44, 42] += 1.4e4

		# Frame 20 (quiet sky ~90 counts/s, frame 6): 1-frame 180-count 30-px streak (with enable_hunt=False!)
		dist_line = np.abs((yy - 34.0) - 0.4 * (xx - 38.0)) / np.hypot(1.0, 0.4)
		streak = np.where((xx >= 23) & (xx <= 53), 180.0 * np.exp(-0.5 * (dist_line / 1.1) ** 2), 0.0)
		flux_raw[6] += streak

		eflux = np.sqrt(np.maximum(flux_raw, 1.0) / 475.2 + 0.45 ** 2).astype(np.float32)
		eflux[:, :, :14] = np.nan

		# Zero-filled transient cosmic-ray / missing TPF pixels recorded via `raw_nan_mask`
		raw_nan = np.zeros((T, NY, NX), dtype=bool)
		raw_nan[10, 28, 30] = True
		flux_raw[10, 28, 30] = 0.0

		# Verify SPOC sector-sum EXPOSURE (~20 d = 1.7e6 s) is rejected while differential slope recovers ~475 s
		valid_2d = np.ones((NY, NX), dtype=bool)
		valid_2d[:, :14] = False
		t_spoc = estimate_effective_texp(flux_raw, eflux, mjd, valid_2d, texp_seconds=1.7e6)
		self.assertGreater(t_spoc, 420.0)
		self.assertLess(t_spoc, 530.0)
		t_exact = estimate_effective_texp(flux_raw, eflux, mjd, valid_2d, texp_seconds=475.2)
		self.assertAlmostEqual(t_exact, 475.2, places=5)

		diff_fit, _, bkg_fit, diag = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 3, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, n_jobs=1,
			use_gpu=False, raw_nan_mask=raw_nan, texp_seconds=475.2,
		)
		self.assertGreaterEqual(diag['off_ccd_ref_pixels'], 14 * NY)
		self.assertEqual(diag['dynamic_bleed_frames'], 1)
		self.assertTrue(np.all(bkg_fit[:, :, 7:14] == 0.0))
		assert_allclose(bkg_fit[:, :, :7], -1.8, rtol=0, atol=1e-6)
		self.assertTrue(np.isnan(diff_fit[10, 28, 30]))
		self.assertTrue(np.isfinite(bkg_fit[10, 28, 30]))

		# Illuminated sky near off-CCD edge (x = 16..24) must suffer < 1.5 counts/s RMS pull (vs > 60 unguarded)
		edge_rms = float(np.sqrt(np.mean((bkg_fit[14:18, 6:-6, 16:25] - true_bkg[14:18, 6:-6, 16:25]) ** 2)))
		self.assertLess(edge_rms, 1.5)

		# Dynamic bleed frame 18 sky error outside bleed column must stay < 1.5 counts/s
		bleed_sky_rms = float(np.sqrt(np.mean((bkg_fit[18, 6:-6, 46:58] - true_bkg[18, 6:-6, 46:58]) ** 2)))
		self.assertLess(bleed_sky_rms, 1.5)

		# 1-frame 180-count streak p90 leak on quiet sky must stay < 5.0 counts/s even with enable_hunt=False (vs > 35 unclipped L2)
		streak_leak_p90 = float(np.percentile(np.abs((bkg_fit[6] - true_bkg[6])[streak > 40.0]), 90))
		self.assertLess(streak_leak_p90, 5.0)

	def test_tess_straps_csv_pair_integrity(self):
		"""Verify tess_straps.csv contains the repaired 973/974 pair and no stray 874 entry."""
		from tessreduce.spline_background import _load_straps_csv
		cols = set(int(c) for c in _load_straps_csv())
		self.assertIn(973, cols)
		self.assertIn(974, cols)
		self.assertNotIn(874, cols)
		# Every physical strap entry should belong to a consecutive run of length >= 2
		singles = [c for c in cols if (c - 1) not in cols and (c + 1) not in cols]
		self.assertEqual(singles, [])

	def test_convolutional_strap_shift_and_dark_fallback(self):
		"""Shifting 7-tap convolutional strap model recovers lateral dipole wings to <0.5 ppt,
		and dark sectors fall back cleanly to static column excess (C7)."""
		from scipy.linalg import cho_factor, cho_solve
		from tessreduce.spline_background import (
			_proj_spline_batch_cpu,
			build_separable_2d_spline,
			fit_convolutional_strap_model,
			separable_normal_matrix,
		)

		rng = np.random.default_rng(3031)
		T, NY, NX = 48, 40, 44
		strap_0 = np.array([20, 21, 24, 25], dtype=int)
		By, Bx, P_pen = build_separable_2d_spline(NY, NX, knot_step=10.0, lam=25.0)
		w_st = np.ones((NY, NX), dtype=np.float64)
		sat_m = np.zeros((NY, NX), dtype=bool)
		on_ccd = np.ones((NY, NX), dtype=bool)
		cf = cho_factor(separable_normal_matrix(By, Bx, w_st, P_pen), lower=True)

		# Two glare blocks separated by a >1 d orbit gap (exercises C5 segmented median-5 and C4 fade)
		mjd = np.r_[np.linspace(59000.0, 59001.2, 24), np.linspace(59003.0, 59004.2, 24)]
		sky_1d = np.r_[
			100.0 + 3000.0 * np.exp(-0.5 * ((np.arange(24) - 12.0) / 5.0) ** 2),
			100.0 + 3500.0 * np.exp(-0.5 * ((np.arange(24) - 12.0) / 5.0) ** 2),
		]
		# Lateral shift flips between block 0 (+0.55 px) and block 1 (-0.55 px)
		ds = np.arange(-3, 4, dtype=np.float64)
		rho_true = np.zeros(NX, dtype=np.float64)
		rho_true[strap_0] = 0.045
		eps_true = np.zeros((T, NX), dtype=np.float64)
		for t in range(T):
			shift_t = 0.55 if t < 24 else -0.55
			kt = np.exp(-0.5 * ((ds - shift_t) / 0.85) ** 2)
			kt /= np.sum(kt)
			for c0 in strap_0:
				for ti, d in enumerate(range(-3, 4)):
					if 0 <= c0 + d < NX:
						eps_true[t, c0 + d] += kt[ti] * rho_true[c0]

		D_work = sky_1d[:, None, None] * (1.0 + eps_true[:, None, :]) + rng.normal(0.0, 0.8, (T, NY, NX))
		A_cur = np.repeat(cho_solve(cf, _proj_spline_batch_cpu(By, Bx, np.ones((1, NY, NX)))[0])[None, :], T, axis=0) * sky_1d[:, None]
		blk_id = np.r_[np.zeros(24, dtype=int), np.ones(24, dtype=int)]
		eps_hat, sd = fit_convolutional_strap_model(
			D_work, A_cur, By, Bx, sky_1d, mjd, np.ones(T, dtype=bool),
			strap_0, w_st, sat_m, on_ccd, None, 0.8, block_id=blk_id,
		)
		self.assertFalse(sd['fallback_static'])
		self.assertGreaterEqual(sd['rank_used'], 1)
		hi = sky_1d >= sd['hi_cut']
		max_err_ppt = float(1e3 * np.max(np.abs(eps_hat[hi][:, 17:29] - eps_true[hi][:, 17:29])))
		self.assertLess(max_err_ppt, 0.3)

		# Dark-sector fallback (C7): low sky (< 100 counts) must trigger static fallback cleanly
		sky_dark = np.full(T, 30.0, dtype=np.float64)
		D_dark = sky_dark[:, None, None] * (1.0 + 0.03 * (rho_true[None, None, :] > 0)) + rng.normal(0.0, 0.4, (T, NY, NX))
		A_dark = np.repeat(cho_solve(cf, _proj_spline_batch_cpu(By, Bx, np.ones((1, NY, NX)))[0])[None, :], T, axis=0) * 30.0
		eps_d, sd_d = fit_convolutional_strap_model(
			D_dark, A_dark, By, Bx, sky_dark, mjd, np.ones(T, dtype=bool),
			strap_0, w_st, sat_m, on_ccd, None, 5.0, block_id=blk_id,
		)
		self.assertTrue(sd_d['fallback_static'])
		self.assertGreater(float(np.median(eps_d[:, strap_0])), 0.015)

	def test_crossfit_glare_flat_t1_t2_and_ghost_suppression(self):
		"""Verify 3-block T1 recovers static PRNU, 2-block falls back safely to T2, and
		conservative minmod suppresses single-block flare ghosts below 0.2 sigma_pix."""
		from scipy.linalg import cho_factor, cho_solve
		from tessreduce.spline_background import (
			_proj_spline_batch_cpu,
			build_separable_2d_spline,
			fit_crossfit_glare_flat,
			separable_normal_matrix,
		)

		rng = np.random.default_rng(3032)
		NY, NX = 28, 28
		By, Bx, P_pen = build_separable_2d_spline(NY, NX, knot_step=10.0, lam=25.0)
		cf = cho_factor(separable_normal_matrix(By, Bx, np.ones((NY, NX)), P_pen), lower=True)
		a_unit = cho_solve(cf, _proj_spline_batch_cpu(By, Bx, np.ones((1, NY, NX)))[0])

		def _make_3blk(n_blk=3, inject_flare=False):
			tb = 28
			T = n_blk * tb
			mjd = np.concatenate([np.linspace(59000.0 + 4.0 * k, 59001.0 + 4.0 * k, tb) for k in range(n_blk)])
			one_glare = 100.0 + 6000.0 * np.exp(-0.5 * ((np.arange(tb) - 14.0) / 4.5) ** 2)
			sky_1d = np.tile(one_glare, n_blk)
			e_true = rng.normal(0.0, 2.5e-3, (NY, NX))
			D_work = sky_1d[:, None, None] * (1.0 + e_true[None, :, :]) + rng.normal(0.0, 2.0, (T, NY, NX))
			if inject_flare:
				# Bright flare present across high-sky frames of block 0 at (14, 14)
				hi0 = (np.arange(T) < tb) & (sky_1d >= 2000.0)
				D_work[hi0, 14, 14] += 250.0
			A_cur = sky_1d[:, None] * a_unit[None, :]
			return T, mjd, sky_1d, e_true, D_work, A_cur

		# 2-block -> T2 fallback (min_t1_blocks=3)
		T2, mjd2, sky2, _, D2, A2 = _make_3blk(n_blk=2)
		e_map2, _, tier2, fd2 = fit_crossfit_glare_flat(
			D2, A2, By, Bx, np.zeros((T2, NX)), np.ones((NY, NX), dtype=bool),
			None, None, mjd2, sky2, np.ones(T2, dtype=bool), 158.4, 2.0, np.zeros((NY, NX)),
			np.array([], dtype=int), np.zeros((NY, NX), dtype=bool), min_t1_blocks=3,
		)
		self.assertIsNone(e_map2)
		self.assertEqual(tier2, 'T2')
		self.assertEqual(fd2['n_informative_blocks'], 2)

		# 3-block clean vs single-block flare -> T1, correlated PRNU recovery, ghost <= 0.2 sigma_pix
		T3, mjd3, sky3, e_true, D3, A3 = _make_3blk(n_blk=3, inject_flare=False)
		e_clean, bid3, tier3, fd3 = fit_crossfit_glare_flat(
			D3, A3, By, Bx, np.zeros((T3, NX)), np.ones((NY, NX), dtype=bool),
			None, None, mjd3, sky3, np.ones(T3, dtype=bool), 158.4, 2.0, np.zeros((NY, NX)),
			np.array([6, 7], dtype=int), np.zeros((NY, NX), dtype=bool),
			include_straps=True, strap_demean_col=True, min_t1_blocks=3,
		)
		self.assertEqual(tier3, 'T1')
		self.assertEqual(fd3['n_informative_blocks'], 3)
		corr = float(np.corrcoef(e_clean[0].ravel(), e_true.ravel())[0, 1])
		self.assertGreater(corr, 0.85)
		# Demeaned strap columns have zero median
		self.assertLess(abs(float(np.median(e_clean[0][:, 6]))), 1e-12)

		# Unmasked 40-sigma flares in block 0 on zero-PRNU pixels: conservative minmod keeps ghost <= 0.2 sigma_pix
		# (and on nonzero PRNU pixels, suppresses any +19 sigma naive mean ghost to <= |e_true|)
		D3_z = sky3[:, None, None] + rng.normal(0.0, 2.0, (T3, NY, NX))
		e_z_clean, _, _, _ = fit_crossfit_glare_flat(
			D3_z, A3, By, Bx, np.zeros((T3, NX)), np.ones((NY, NX), dtype=bool),
			None, None, mjd3, sky3, np.ones(T3, dtype=bool), 158.4, 2.0, np.zeros((NY, NX)),
			np.array([], dtype=int), np.zeros((NY, NX), dtype=bool), min_t1_blocks=3,
		)
		D3_zf = D3_z.copy()
		hi0 = (np.arange(T3) < 28) & (sky3 >= 2000.0)
		f_pts = [(r, c) for r in (6, 12, 18, 22) for c in (10, 14, 18, 22)]
		for r0, c0 in f_pts:
			D3_zf[hi0, r0, c0] += 250.0
		e_z_flare, _, _, _ = fit_crossfit_glare_flat(
			D3_zf, A3, By, Bx, np.zeros((T3, NX)), np.ones((NY, NX), dtype=bool),
			None, None, mjd3, sky3, np.ones(T3, dtype=bool), 158.4, 2.0, np.zeros((NY, NX)),
			np.array([], dtype=int), np.zeros((NY, NX), dtype=bool), min_t1_blocks=3,
		)
		ghost_sigs = []
		for bk in (1, 2):
			for r0, c0 in f_pts:
				de = abs(float(e_z_flare[bk][r0, c0] - e_z_clean[bk][r0, c0]))
				ghost_sigs.append(de * 6000.0 / np.sqrt(6000.0 / 158.4 + 4.0))
		self.assertLessEqual(float(np.median(ghost_sigs)), 0.2)
		self.assertLessEqual(float(np.percentile(ghost_sigs, 95)), 0.35)

	def test_fit_spline_strap_conv_and_glare_flat_options(self):
		"""End-to-end check of conv_strap=True, glare_flat=False/True, diff=False/True,
		ref_image, and moving_mask preserving existing diagnostics."""
		from tessreduce.spline_background import fit_spline_strap_background, physical_strap_columns
		rng = np.random.default_rng(3033)
		T, NY, NX = 72, 48, 48
		col1 = 100
		s0 = physical_strap_columns(NX, col1, expand=0)
		mjd = np.concatenate([np.linspace(59000.0 + 3.0 * k, 59000.8 + 3.0 * k, 24) for k in range(3)])
		sky = np.tile(100.0 + 4500.0 * np.exp(-0.5 * ((np.arange(24) - 12.0) / 5.0) ** 2), 3)
		flux_raw = sky[:, None, None] + rng.normal(0.0, 0.6, (T, NY, NX))
		if len(s0):
			flux_raw[:, :, s0] += 0.04 * sky[:, None, None]
		eflux = np.full_like(flux_raw, 0.6)
		shifts = np.zeros((T, 2), dtype=np.float64)
		prf_y, prf_x = np.mgrid[:11, :11]
		prf_2d = np.exp(-((prf_x - 5.0) ** 2 + (prf_y - 5.0) ** 2) / 2.0)
		prf_2d /= np.sum(prf_2d)
		mov = np.zeros((T, NY, NX), dtype=bool)
		mov[5, 20:23, 20:23] = True
		ref_im = np.zeros((NY, NX), dtype=np.float64)

		for cs, gf, exp_tier in [(False, False, 'OFF'), (True, False, 'OFF'), (True, True, 'T1')]:
			out_f, ref_c, bkg, diag = fit_spline_strap_background(
				flux_raw, eflux, shifts, mjd, 2, None, None, col1, prf_2d,
				center_xy=None, center_half=0, enable_hunt=True, moving_mask=mov,
				diff=False, ref_image=ref_im, conv_strap=cs, glare_flat=gf,
			)
			self.assertEqual(out_f.shape, (T, NY, NX))
			self.assertEqual(ref_c.shape, (NY, NX))
			self.assertEqual(bkg.shape, (T, NY, NX))
			for key in ('strap_eps_col', 'strap_gamma_t', 'strap_rank', 'strap_fallback_static', 'flat_tier', 'flat_diag'):
				self.assertIn(key, diag)
			self.assertEqual(diag['flat_tier'], exp_tier)
			self.assertTrue(np.all(np.isfinite(out_f)))

	def test_disconnected_ccd_collateral_strip_classification_and_fit(self):
		"""Isolated virtual/collateral strip separated by zero gap must be excluded from spline
		fitting so science CCD residuals stay near white noise with NaN outside imaging mask."""
		from tessreduce.spline_background import (
			_classify_imaging_components,
			fit_spline_strap_background,
		)
		rng = np.random.default_rng(4041)
		T, NY, NX = 36, 90, 90
		yy, xx = np.mgrid[:NY, :NX]
		mjd = np.linspace(59000.0, 59005.0, T)
		sky = 100.0 + 3800.0 * np.exp(-0.5 * ((np.arange(T) - 24.0) / 4.0) ** 2)
		sigma = 1.0

		flux_raw = np.zeros((T, NY, NX), dtype=np.float64)
		# Cols 10..17: static collateral ramp (beta = 0)
		ramp = np.linspace(-13.0, 26.0, 8)[None, None, :]
		flux_raw[:, :, 10:18] = ramp + rng.normal(0.0, 0.2, (T, NY, 8))
		# Cols 18..20: zero gap; cols 21..89: science CCD with tilted glare
		tilt = 1.0 + 0.15 * ((xx[:, 21:] - 55.0) / 35.0)
		flux_raw[:, :, 21:] = sky[:, None, None] * tilt[None, :, :] + rng.normal(0.0, sigma, (T, NY, NX - 21))
		eflux = np.full((NY, NX), sigma, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		prf_y, prf_x = np.mgrid[:11, :11]
		prf_2d = np.exp(-((prf_x - 5.0) ** 2 + (prf_y - 5.0) ** 2) / 2.0)
		prf_2d /= np.sum(prf_2d)

		always_zero = np.all(flux_raw == 0.0, axis=0)
		im_mask, comps = _classify_imaging_components(flux_raw, np.ones(T, dtype=bool), always_zero)
		self.assertEqual(len(comps), 1)
		self.assertFalse(bool(np.any(im_mask[:, :21])))
		self.assertTrue(bool(np.all(im_mask[:, 21:])))

		dc, _, bkg, diag = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, prf_2d,
			center_xy=None, center_half=0, enable_hunt=False,
			texp_seconds=475.2, conv_strap=True,
		)
		self.assertEqual(diag['n_imaging_components'], 1)
		self.assertFalse(bool(np.any(diag['imaging_mask_2d'][:, :21])))
		# Negative ramp cols 10..12 & zero gaps are in `always_zero_2d` (0.0 within float32 roundoff);
		# positive non-imaging collateral cols 13..17 are NaN.
		self.assertTrue(bool(np.all(np.isnan(dc[:, :, 13:18]))))
		assert_allclose(dc[:, :, :13], 0.0, rtol=0, atol=1e-5)
		assert_allclose(dc[:, :, 18:21], 0.0, rtol=0, atol=1e-5)
		pk = int(np.argmax(sky))
		res_sci = dc[pk, :, 21:]
		mad_sci = 1.4826 * float(np.median(np.abs(res_sci - np.median(res_sci))))
		self.assertLess(mad_sci / sigma, 1.25)

	def test_imaging_classifier_preserves_astrophysical_and_narrow_bleed_pixels(self):
		"""Constant saturated core (3x3), narrow 2-column bleed strip, and bright
		sky-anticorrelated variable inside science CCD must remain imaging (no false NaNs)."""
		from tessreduce.spline_background import (
			_classify_imaging_components,
			fit_spline_strap_background,
		)
		rng = np.random.default_rng(4044)
		T, NY, NX = 36, 90, 90
		mjd = np.linspace(59000.0, 59005.0, T)
		sky = 120.0 + 300.0 * np.sin(np.linspace(0.0, 2.0 * np.pi, T)) ** 2
		flux_raw = sky[:, None, None] + rng.normal(0.0, 1.0, (T, NY, NX))
		# 3x3 constant saturated core
		flux_raw[:, 20:23, 25:28] = 8.0e4
		# 2-column constant bleed strip
		flux_raw[:, :, 50:52] = 7.5e4
		# Bright sky-anticorrelated variable (beta < 0)
		var_lc = 5000.0 - 400.0 * (sky - np.mean(sky)) / max(np.std(sky), 1.0)
		flux_raw[:, 60:63, 65:68] = var_lc[:, None, None]

		always_zero = np.all(flux_raw == 0.0, axis=0)
		im_mask, comps = _classify_imaging_components(flux_raw, np.ones(T, dtype=bool), always_zero)
		self.assertEqual(len(comps), 1)
		self.assertTrue(bool(np.all(im_mask)))

		eflux = np.full((NY, NX), 1.0, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		prf_y, prf_x = np.mgrid[:11, :11]
		prf_2d = np.exp(-((prf_x - 5.0) ** 2 + (prf_y - 5.0) ** 2) / 2.0)
		prf_2d /= np.sum(prf_2d)
		dc, _, _, diag = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, prf_2d,
			center_xy=None, center_half=0, enable_hunt=False,
			texp_seconds=475.2, conv_strap=True,
		)
		self.assertEqual(diag['n_imaging_components'], 1)
		self.assertTrue(bool(np.all(diag['imaging_mask_2d'])))
		self.assertFalse(bool(np.any(np.isnan(dc[:, 60:63, 65:68]))))
		self.assertFalse(bool(np.any(np.isnan(dc[:, 20:23, 25:28]))))

	def test_optin_strap_column_shrinkage_and_hunt_exclusion(self):
		"""strap_col_shrink_tau=0.0 must bit-match default; nonzero tau must shrink a
		column-constant residual while ignoring hunted transient pixels."""
		from tessreduce.spline_background import (
			_apply_strap_column_shrinkage,
			build_separable_2d_spline,
			fit_spline_strap_background,
			physical_strap_columns,
		)
		rng = np.random.default_rng(4042)
		T, NY, NX = 24, 60, 60
		col1 = 100
		s0 = physical_strap_columns(NX, col1, expand=0)
		self.assertTrue(len(s0) > 0)
		sc = int(s0[0])
		By, Bx, _ = build_separable_2d_spline(NY, NX, knot_step=10.0, lam=25.0)
		# Quiet frames 0..11 (100 counts/s) and bright glare frames 12..23 (2000 counts/s)
		sky_arr = np.where(np.arange(T) >= 12, 2000.0, 100.0)
		A_cur = np.repeat(sky_arr[:, None], By.shape[1] * Bx.shape[1], axis=1)
		sky_med = sky_arr.copy()
		valid_f = np.ones(T, dtype=bool)
		w_static = np.ones((NY, NX), dtype=np.float64)
		sat_mask = np.zeros((NY, NX), dtype=bool)
		on_ccd = np.ones((NY, NX), dtype=bool)
		eps_conv = np.zeros((T, NX), dtype=np.float64)

		# Inject +0.008 fractional column excess on sc
		D_work = sky_arr[:, None, None] + rng.normal(0.0, 0.5, (T, NY, NX))
		D_work[:, :, sc] += 0.008 * sky_arr[:, None]
		# Also inject huge unphysical spike on rows 10..25 of bright frame 15 marked as hunted
		hunted = np.zeros((T, NY, NX), dtype=bool)
		D_clean = D_work.copy()
		D_work[15, 10:25, sc] += 500.0
		hunted[15, 10:25, sc] = True

		ep_zero = _apply_strap_column_shrinkage(
			eps_conv, D_work, A_cur, By, Bx, sky_med, valid_f, s0, w_static, sat_mask,
			on_ccd, None, hunted, 1.0, 475.2, tau=0.0, half_w=3,
		)
		assert_allclose(ep_zero, eps_conv, rtol=0, atol=0)

		ep_shrunk = _apply_strap_column_shrinkage(
			eps_conv, D_work, A_cur, By, Bx, sky_med, valid_f, s0, w_static, sat_mask,
			on_ccd, None, hunted, 1.0, 475.2, tau=1.5e-4, half_w=3,
		)
		ep_clean = _apply_strap_column_shrinkage(
			eps_conv, D_clean, A_cur, By, Bx, sky_med, valid_f, s0, w_static, sat_mask,
			on_ccd, None, hunted, 1.0, 475.2, tau=1.5e-4, half_w=3,
		)
		# Analytic omega = S / (S + tau^-2): 60 rows -> 0.562*0.008=0.00450; 45 rows (frame 15) -> 0.491*0.008=0.00393
		self.assertGreater(float(np.median(ep_shrunk[12:, sc])), 0.0038)
		self.assertLess(float(np.median(ep_shrunk[12:, sc])), 0.0055)
		assert_allclose(ep_shrunk[15, sc], ep_clean[15, sc], rtol=0, atol=1e-12)

		# Confirm fit_spline_strap_background default matches explicit strap_col_shrink_tau=0.0
		mjd = np.linspace(59000.0, 59003.0, T)
		eflux = np.full((NY, NX), 1.0, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		prf_y, prf_x = np.mgrid[:11, :11]
		prf_2d = np.exp(-((prf_x - 5.0) ** 2 + (prf_y - 5.0) ** 2) / 2.0)
		prf_2d /= np.sum(prf_2d)
		f_def, _, b_def, _ = fit_spline_strap_background(
			D_clean.astype(np.float32), eflux, shifts, mjd, 1, None, None, col1, prf_2d,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
		)
		f_z, _, b_z, _ = fit_spline_strap_background(
			D_clean.astype(np.float32), eflux, shifts, mjd, 1, None, None, col1, prf_2d,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
			strap_col_shrink_tau=0.0,
		)
		assert_allclose(b_def, b_z, rtol=0, atol=0)
		assert_allclose(f_def, f_z, rtol=0, atol=0)

	def test_empirical_noise_diagnostics_white_noise_cube(self):
		"""diag['sigma_diff_counts'] must match synthetic Gaussian noise within 15% and
		bkg_var_excess_ratio must remain near 1.0 on a smooth-glare pure-noise cube."""
		from tessreduce.spline_background import fit_spline_strap_background
		rng = np.random.default_rng(4043)
		T, NY, NX = 40, 60, 60
		yy, xx = np.mgrid[:NY, :NX]
		mjd = np.linspace(59000.0, 59002.0, T)
		sky = 120.0 + 1800.0 * np.exp(-0.5 * ((np.arange(T) - 25.0) / 5.0) ** 2)
		tilt = 1.0 + 0.12 * ((xx - 30.0) / 30.0) + 0.08 * ((yy - 30.0) / 30.0)
		sig_true = 2.5
		flux_raw = (sky[:, None, None] * tilt[None, :, :] + rng.normal(0.0, sig_true, (T, NY, NX))).astype(np.float32)
		eflux = np.full((NY, NX), sig_true, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		prf_y, prf_x = np.mgrid[:11, :11]
		prf_2d = np.exp(-((prf_x - 5.0) ** 2 + (prf_y - 5.0) ** 2) / 2.0)
		prf_2d /= np.sum(prf_2d)

		_, _, _, diag = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, prf_2d,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
		)
		self.assertTrue(np.isfinite(diag['sigma_diff_counts']))
		self.assertAlmostEqual(diag['sigma_diff_counts'], sig_true, delta=0.15 * sig_true)
		self.assertLess(diag['bkg_mad_over_sigma_diff'], 1.45, msg=f"diag={diag['sigma_diff_counts']:.3f} excess={diag['bkg_excess_rms_counts']:.3f} ratio={diag['bkg_mad_over_sigma_diff']:.3f}")
		self.assertGreaterEqual(diag['bkg_excess_rms_counts'], 0.0)


@unittest.skipUnless(gpu_available(), 'CUDA GPU / CuPy not available on this host')
class TestGpuKernelParity(unittest.TestCase):
	"""Direct numerical parity tests comparing every GPU stage against its CPU counterpart."""

	def test_gpu_shift_images_forward_and_median_ref(self):
		rng = np.random.default_rng(101)
		T, NY, NX = 24, 48, 52
		yy, xx = np.mgrid[:NY, :NX]
		ref = 100.0 + 800.0 * np.exp(-((xx - 24.3) ** 2 + (yy - 21.7) ** 2) / 3.2)
		flux = np.repeat(ref[None], T, axis=0) + rng.normal(0.0, 1.5, (T, NY, NX))
		flux[3] = 0.0  # blanked zero frame
		flux[7, 10, 12] = np.nan
		shifts = rng.uniform(-0.85, 0.85, size=(T, 2))

		# Forward shift
		t_cpu = object.__new__(tr.tessreduce)
		t_cpu.flux = flux.copy()
		t_cpu.shift = shifts.copy()
		t_cpu.ref = ref.copy()
		t_cpu.parallel = False
		t_cpu.gpu = False
		t_cpu.shift_images(median=False)

		g_fwd = gpu_shift_images(flux.copy(), shifts.copy(), ref=ref, median=False)
		assert_allclose(g_fwd, t_cpu.flux, rtol=1e-11, atol=1e-11)

		# Median=True reverse-shifted reference subtraction
		t_cpu2 = object.__new__(tr.tessreduce)
		t_cpu2.flux = flux.copy()
		t_cpu2.shift = shifts.copy()
		t_cpu2.ref = ref.copy()
		t_cpu2.parallel = False
		t_cpu2.gpu = False
		t_cpu2.shift_images(median=True)

		g_med = gpu_shift_images(flux.copy(), shifts.copy(), ref=ref, median=True)
		assert_allclose(g_med, t_cpu2.flux, rtol=1e-11, atol=1e-11)

	def test_gpu_sep_aligner_subpixel_accuracy(self):
		rng = np.random.default_rng(202)
		T, NY, NX = 20, 64, 64
		yy, xx = np.mgrid[:NY, :NX]
		stars = [
			(15.2, 18.4, 4500.0), (45.7, 16.1, 3200.0), (31.4, 33.8, 6000.0),
			(18.9, 49.2, 2800.0), (48.3, 47.6, 5100.0), (28.1, 14.5, 1900.0),
		]
		base = np.full((NY, NX), 120.0, dtype=np.float64)
		for sx, sy, amp in stars:
			base += amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.15 ** 2))

		true_dx = rng.uniform(-0.6, 0.6, T)
		true_dy = rng.uniform(-0.6, 0.6, T)
		true_dx[0] = 0.0
		true_dy[0] = 0.0
		cube = np.empty((T, NY, NX), dtype=np.float64)
		for t in range(T):
			# Scene shifted by (+dy, +dx) -> SepAligner recovers shift (-dx, -dy) or (+dx, +dy) matching CPU
			cube[t] = cpu_shift(base, (true_dy[t], true_dx[t]), order=5, mode='nearest') + rng.normal(0.0, 0.8, (NY, NX))

		al_cpu = SepAligner(cube[0], cube.copy(), n_jobs=2, backend='threading', use_gpu=False).run()
		al_gpu = SepAligner(cube[0], cube.copy(), n_jobs=2, backend='threading', use_gpu=True).run()

		assert_allclose(al_gpu.shift, al_cpu.shift, atol=2e-3)

	def test_gpu_psf_source_mask_matches_cpu(self):
		rng = np.random.default_rng(303)
		T, NY, NX = 16, 50, 54
		yy, xx = np.mgrid[:11, :11]
		prf = np.exp(-((xx - 5.0) ** 2 + (yy - 5.0) ** 2) / (2.0 * 1.1 ** 2))
		prf /= prf.sum()

		data = rng.normal(0.0, 1.2, (T, NY, NX))
		# Inject transient sources at varying SNRs and a catalogued source
		data[3, 20:31, 22:33] += 180.0 * prf
		data[9, 10:21, 35:46] += 900.0 * prf
		data[:, 30:41, 12:23] += 400.0 * prf
		exclude = np.zeros((NY, NX), dtype=bool)
		exclude[33:38, 15:20] = True

		cpu_m = np.array([par_psf_source_mask(data[t], prf, sigma=5.0, exclude=exclude) for t in range(T)])
		gpu_m = gpu_psf_source_mask(data, prf, sigma=5.0, exclude=exclude)
		assert_allclose(gpu_m, cpu_m, rtol=0, atol=0)

	def test_gpu_savgol_smooth_3d_matches_cpu(self):
		rng = np.random.default_rng(404)
		T, X, Y = 90, 18, 20
		time = np.concatenate([np.linspace(0.0, 0.8, 45), np.linspace(4.5, 5.3, 45)])
		trend = (100.0 + 20.0 * np.sin(time * 3.0))[:, None, None]
		cube = (trend + rng.normal(0.0, 0.6, (T, X, Y))).astype(np.float32)
		cube[10, 4, 5] = np.nan
		cube[22, 7, 8] += 40.0  # outlier spike

		cpu_s = savgol_smooth_3d(cube.copy(), time=time, gap_thresh=3.0, window_length=11, polyorder=2, sigma_clip=5.0, use_gpu=False)
		gpu_s = gpu_savgol_smooth_3d(cube.copy(), time=time, gap_thresh=3.0, window_length=11, polyorder=2, sigma_clip=5.0)
		assert_allclose(gpu_s, cpu_s, rtol=2e-5, atol=2e-4)

	def test_gpu_calc_qe_matches_cpu(self):
		rng = np.random.default_rng(505)
		T, NY, NX = 260, 32, 36
		mjd = np.concatenate([np.linspace(59000.0, 59005.0, 130), np.linspace(59006.5, 59011.5, 130)])
		bkg = rng.uniform(80.0, 160.0, (T, NY, NX))
		mask = np.zeros((NY, NX), dtype=int)
		mask[:, [8, 9, 24]] = 4  # straps
		mask[10:15, 7:11] |= 1   # source overlapping strap

		flux = bkg.copy()
		flux[:, :, [8, 9, 24]] *= 1.035
		flux += rng.normal(0.0, 0.3, (T, NY, NX))

		t_cpu = object.__new__(tr.tessreduce)
		t_cpu.flux = flux.copy()
		t_cpu.bkg = bkg.copy()
		t_cpu.mask = mask.copy()
		t_cpu.mjd = mjd.copy()
		t_cpu.gpu = False
		t_cpu._calc_qe()

		g_qe = gpu_calc_qe(flux, bkg, mask, mjd)
		assert_allclose(g_qe, t_cpu.qe, rtol=1e-11, atol=1e-11)

	def test_gpu_smooth_bkg_linear_and_biharmonic(self):
		rng = np.random.default_rng(606)
		T, NY, NX = 16, 36, 40
		yy, xx = np.mgrid[:NY, :NX]
		flux = np.empty((T, NY, NX), dtype=np.float64)
		for t in range(T):
			flux[t] = (90.0 + 5.0 * t) + 0.3 * yy - 0.2 * xx + rng.normal(0.0, 0.25, (NY, NX))

		mask2d = np.ones((NY, NX), dtype=np.float64)
		mask2d[12:19, 14:22] = np.nan
		mask2d[:, 5] = np.nan

		# 1. Linear (Pass 1)
		cpu_lin = smooth_bkg_cube(flux, mask2d, gauss_smooth=2.0, interpolate=True, n_jobs=2, backend='threading', use_gpu=False)
		gpu_lin = gpu_smooth_bkg_linear(flux, mask2d, gauss_smooth=2.0, n_jobs=2, backend='threading')
		assert_allclose(gpu_lin, cpu_lin, rtol=1e-10, atol=1e-10)

		# 2. Biharmonic shared mask + per-frame transient mask (Pass 2)
		mask3d = np.repeat(mask2d[None], T, axis=0)
		mask3d[3, 24:29, 26:31] = np.nan
		mask3d[11, 4:9, 28:33] = np.nan
		cpu_bih = smooth_bkg_cube(flux, mask3d, gauss_smooth=2.0, interpolate=False, n_jobs=2, backend='threading', use_gpu=False)
		gpu_bih = gpu_smooth_bkg_biharmonic(flux, mask3d, gauss_smooth=2.0)
		# Shared-mask frames are exact (<1e-10); PCG transient frames converge to <5e-3 counts (<<0.25 noise)
		assert_allclose(gpu_bih[0], cpu_bih[0], rtol=1e-9, atol=1e-9)
		assert_allclose(gpu_bih, cpu_bih, rtol=2e-4, atol=2e-2)

	def test_gpu_background2d_and_fix_anomalies(self):
		rng = np.random.default_rng(707)
		T, NY, NX = 10, 48, 52
		yy, xx = np.mgrid[:NY, :NX]
		cube = 110.0 + 0.25 * yy - 0.15 * xx + rng.normal(0.0, 0.5, (T, NY, NX))
		mask = np.zeros((NY, NX), dtype=bool)
		mask[15:23, 18:26] = True

		cpu_bg = parallel_background2d(cube, box_size=9, filter_size=3, sigma=3, maxiters=5, n_jobs=2, mask=mask, backend='threading', use_gpu=False)
		gpu_bg = gpu_background2d_cube(cube, box_size=9, filter_size=3, sigma=3, maxiters=5, mask=mask)
		assert_allclose(gpu_bg, cpu_bg, rtol=1e-6, atol=2e-5)

		# Anomaly fixer with injected spike + strap + source bitmask
		bitmask = np.zeros((NY, NX), dtype=int)
		bitmask[15:23, 18:26] = 1
		bitmask[:, 10] = 4
		bkg_in = cube.copy()
		bkg_in[2, 34:37, 36:39] += 60.0  # asteroid/CR leak in background
		flux_in = cube + rng.normal(0.0, 0.4, (T, NY, NX))
		flux_in[:, :, 10] += 4.0
		bkgmask = np.where((bitmask & 5) > 0, np.nan, 1.0)

		cpu_fix, cpu_sh, cpu_bad = fix_background_anomalies(
			bkg_in.copy(), bitmask, flux=flux_in.copy(), bkg_prev=cube.copy(), bkgmask=bkgmask,
			gauss_smooth=2.0, n_jobs=2, backend='threading', use_gpu=False,
		)
		gpu_fix, gpu_sh, gpu_bad = gpu_fix_background_anomalies(
			bkg_in.copy(), bitmask, flux=flux_in.copy(), bkg_prev=cube.copy(), bkgmask=bkgmask,
			gauss_smooth=2.0,
		)
		self.assertEqual(int(gpu_sh.sum()), int(cpu_sh.sum()))
		self.assertEqual(int(gpu_bad.sum()), int(cpu_bad.sum()))
		assert_allclose(gpu_fix, cpu_fix, rtol=1e-5, atol=1e-4)

	def test_gpu_match_kernels_and_post_stages(self):
		rng = np.random.default_rng(808)
		T, NY, NX = 24, 44, 44
		yy, xx = np.mgrid[:NY, :NX]
		ref = np.zeros((NY, NX), dtype=np.float64)
		for sx, sy, amp in [(12.2, 14.7, 3000.0), (29.8, 19.3, 4500.0), (21.5, 31.1, 2500.0), (33.0, 33.4, 3800.0)]:
			ref += amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.2 ** 2))
		fit_pix = ref > 25.0

		images = np.repeat(ref[None], T, axis=0) * rng.uniform(0.98, 1.02, (T, 1, 1)) + rng.normal(0.5, 1.0, (T, NY, NX))
		images[5, 20, 21] += 250.0  # outlier pixel
		images[11, 14, 15] = np.nan  # NaN pixel in fit region

		for conserve in (False, True):
			d_cpu, k_cpu, b_cpu = match_kernels(images, ref, fit_pix, size=5, smooth=3, ridge=1e-3, conserve=conserve, use_gpu=False)
			d_gpu, k_gpu, b_gpu = gpu_match_kernels(images, ref, fit_pix, size=5, smooth=3, ridge=1e-3, conserve=conserve)
			assert_allclose(k_gpu, k_cpu, rtol=1e-8, atol=1e-8)
			assert_allclose(b_gpu, b_cpu, rtol=1e-8, atol=1e-8)
			assert_allclose(d_gpu, d_cpu, rtol=1e-8, atol=1e-7)

		# Stack ref & orbit ref subtract & blend_dynamic & scene_photom
		mjd = np.concatenate([np.linspace(59000.0, 59004.0, 12), np.linspace(59005.5, 59009.5, 12)])
		t_sr = object.__new__(tr.tessreduce)
		t_sr.flux = images.copy()
		t_sr.mjd = mjd
		t_sr.ref_ind = 6
		t_sr._ref_time_window = 2.0
		t_sr._min_ref_frames = 5
		t_sr.verbose = 0
		t_sr.gpu = False
		t_sr.stack_ref()
		g_sr = gpu_stack_ref(images, mjd, 6, 2.0, min_ref_frames=5)
		assert_allclose(g_sr, t_sr.ref, rtol=1e-12, atol=1e-12)

		o_cpu, seg_c, _ = orbit_ref_subtract(images.copy(), mjd, use_gpu=False)
		o_gpu, seg_g, _ = gpu_orbit_ref_subtract(images.copy(), mjd)
		assert_allclose(seg_g, seg_c)
		assert_allclose(o_gpu, o_cpu, rtol=1e-12, atol=1e-12)

		bn = rng.normal(100.0, 2.0, (T, NY, NX))
		bp = rng.normal(100.0, 1.5, (T, NY, NX))
		fl = bp + rng.normal(0.0, 0.5, (T, NY, NX))
		bl_cpu = blend_dynamic_background(bn, bp, fl, n_jobs=2, backend='threading', use_gpu=False)
		bl_gpu = gpu_blend_dynamic_background(bn, bp, fl)
		assert_allclose(bl_gpu, bl_cpu, rtol=1e-6, atol=1e-6)

		# Weighted fit_scene_lightcurve
		A = rng.uniform(0.0, 1.0, (81, 4))
		stamp = rng.normal(50.0, 5.0, (T, 9, 9))
		perr = rng.uniform(1.0, 2.0, (T, 9, 9))
		fc, ec, cc = fit_scene_lightcurve(stamp, A, pixel_err=perr, weighted=True, use_gpu=False)
		fg, eg, cg = fit_scene_lightcurve(stamp, A, pixel_err=perr, weighted=True, use_gpu=True)
		assert_allclose(fg, fc, rtol=1e-11, atol=1e-11)
		assert_allclose(eg, ec, rtol=1e-11, atol=1e-11)
		assert_allclose(cg, cc, rtol=1e-11, atol=1e-11)

	def test_gpu_match_kernels_spatial_eb_matches_cpu(self):
		rng = np.random.default_rng(809)
		T, NY, NX = 48, 56, 56
		yy, xx = np.mgrid[:NY, :NX].astype(np.float64)
		mjd = 59000.0 + np.linspace(0.0, 4.8, T)
		tx, ty = 28.0, 28.0
		stars = [
			(10.3, 11.8, 4200.0), (45.2, 12.4, 5800.0), (11.6, 44.7, 3900.0), (44.8, 45.1, 5100.0),
			(27.5, 11.2, 3100.0), (28.4, 45.6, 3300.0), (11.4, 28.2, 2900.0), (45.1, 27.9, 3400.0),
		]
		sig0 = 0.95
		norm0 = 2.0 * np.pi * (sig0 ** 2)
		ref_static = np.full((NY, NX), 90.0, dtype=np.float64)
		for sx, sy, flx in stars:
			ref_static += (flx / norm0) * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (sig0 ** 2))

		yy9, xx9 = np.mgrid[-4:5, -4:5].astype(np.float64)
		prf9 = np.exp(-0.5 * (xx9 ** 2 + yy9 ** 2) / (sig0 ** 2))
		prf9 /= np.sum(prf9)

		# Inject active in-reference transient in second half so two-step static outburst pass triggers on GPU too
		amp_sn = 280.0
		active = np.arange(T) >= (T // 2)
		ref = ref_static.copy()
		ref[24:33, 24:33] += amp_sn * prf9

		shifts = rng.uniform(-0.18, 0.18, (T, 2))
		bkg = np.broadcast_to((90.0 + 400.0 * np.exp(-0.5 * ((np.arange(T) - 10.0) / 3.0) ** 2))[:, None, None], (T, NY, NX)).copy()
		mask = np.zeros((NY, NX), dtype=int)
		mask[:, 20] = 4

		flux_nok = np.empty((T, NY, NX), dtype=np.float64)
		for fi in range(T):
			sig_t = 1.12 if fi < (T // 2) else sig0
			norm_t = 2.0 * np.pi * (sig_t ** 2)
			im = np.full((NY, NX), 90.0, dtype=np.float64)
			for sx, sy, flx in stars:
				dx_s = 0.12 * np.sin(0.2 * fi) * ((sx - tx) / (0.5 * NX))
				im += (flx / norm_t) * np.exp(-0.5 * ((xx - (sx + dx_s)) ** 2 + (yy - sy) ** 2) / (sig_t ** 2))
			if active[fi]:
				im[24:33, 24:33] += amp_sn * prf9
			flux_nok[fi] = (im - ref) + rng.normal(0.0, 0.4, (NY, NX))

		# Inject cosmic-ray outlier, partial NaN on fit star, NaN in target stamp, NaN bkg frame, slow bleed, and blank frame
		flux_nok[7, 12, 10] += 400.0
		flux_nok[13, 12, 45] = np.nan
		flux_nok[:, 30, 26] = np.nan
		flux_nok[:20, 45, 12] += 180.0
		flux_nok[31] = np.nan
		bkg[5] = np.nan

		for sp_ord, two_st, n_sub in [(1, True, T), (0, False, T), (1, False, 12)]:
			kw = dict(
				bkg=bkg[:n_sub], mask=mask, mjd=mjd[:n_sub], target_xy=(tx, ty), shifts=shifts[:n_sub],
				prf_9x9=prf9, size=5, smooth=3, spatial_order=sp_ord, two_step_static=two_st, chunk=16,
			)
			d_cpu, k_cpu, b_cpu, dr_cpu = match_kernels_spatial_eb(flux_nok[:n_sub], ref, use_gpu=False, **kw)
			d_gpu, k_gpu, b_gpu, dr_gpu = gpu_match_kernels_spatial_eb(flux_nok[:n_sub], ref, **kw)

			if two_st and n_sub == T:
				self.assertGreater(float(np.sum(dr_cpu)), 200.0)
			assert_allclose(dr_gpu, dr_cpu, rtol=1e-8, atol=1e-8)
			assert_allclose(k_gpu, k_cpu, rtol=1e-8, atol=1e-8)
			assert_allclose(b_gpu, b_cpu, rtol=1e-8, atol=1e-8)
			self.assertTrue(np.array_equal(np.isnan(d_gpu), np.isnan(d_cpu)))
			fin = np.isfinite(d_cpu)
			assert_allclose(d_gpu[fin], d_cpu[fin], rtol=1e-7, atol=1e-7)

	def test_gpu_spline_strap_background_matches_cpu(self):
		"""CUDA/CuPy spline + physical strap background must match CPU numerically across
		straps, sub-pixel shifts, uncatalogued hunted transients, NaNs, and blanked frames."""
		import pandas as pd
		from astropy.wcs import WCS
		from tessreduce.spline_background import fit_spline_strap_background, physical_strap_columns

		rng = np.random.default_rng(909)
		T, NY, NX = 40, 90, 90
		col1 = 100
		strap_cols = physical_strap_columns(NX, col1, expand=1)
		sc_center = int(strap_cols[len(strap_cols) // 2])

		yy, xx = np.mgrid[:NY, :NX]
		py, px = np.mgrid[:11, :11]
		prf_2d = np.exp(-((px - 5.0) ** 2 + (py - 5.0) ** 2) / (2.0 * 1.05 ** 2))
		prf_2d /= np.sum(prf_2d)

		mjd = np.linspace(59000.0, 59010.0, T)
		ref_ind = 4
		shifts = rng.uniform(-0.22, 0.22, (T, 2))
		shifts[ref_ind] = 0.0

		stars_xyf = [
			(float(sc_center), 30.0, 3800.0, 10.6),
			(20.3, 24.7, 3200.0, 10.8),
			(66.1, 58.4, 2900.0, 11.0),
			(34.5, 66.2, 2100.0, 11.3),
		]
		star_scene = np.zeros((NY, NX), dtype=np.float64)
		for sx, sy, flux0, _ in stars_xyf:
			star_scene += flux0 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.05 ** 2)) / (2.0 * np.pi * 1.05 ** 2)

		eps_true = np.zeros(NX, dtype=np.float64)
		eps_true[sc_center] = 0.05
		glare_amp = 100.0 + 1200.0 * np.exp(-0.5 * ((np.arange(T) - 28.0) / 3.5) ** 2)

		flux_raw = np.empty((T, NY, NX), dtype=np.float64)
		for t in range(T):
			b_sm = glare_amp[t] * (1.0 + 0.15 * (xx - 45.0) / 45.0 - 0.10 * (yy - 45.0) / 45.0)
			b_rw = b_sm * (1.0 + 1.05 * eps_true[None, :])
			s_rw = cpu_shift(star_scene, (-shifts[t, 0], -shifts[t, 1]), order=5, mode='nearest')
			flux_raw[t] = s_rw + b_rw + rng.normal(0.0, 0.4, (NY, NX))

		# Uncatalogued transient + isolated NaN + zero frame + negative/zero off-CCD border + dynamic bleed + raw_nan_mask
		p9 = prf_2d[1:10, 1:10] / np.sum(prf_2d[1:10, 1:10])
		flux_raw[22:34, 46:55, 50:59] += 260.0 * p9[None, :, :]
		flux_raw[1] = 0.0
		flux_raw[12, 35, 36] = np.nan
		flux_raw[:, :, :2] = -1.5
		flux_raw[:, :, 2:4] = 0.0
		flux_raw[28, 16:26, 70] = 8.5e4
		raw_nan_g = np.zeros((T, NY, NX), dtype=bool)
		raw_nan_g[14, 40, 42] = True
		flux_raw[14, 40, 42] = 0.0

		eflux = np.full((T, NY, NX), 0.45, dtype=np.float32)
		wcs = WCS(naxis=2)
		wcs.wcs.crpix = [45.0, 45.0]
		wcs.wcs.cdelt = [-0.0058, 0.0058]
		wcs.wcs.crval = [100.0, -70.0]
		wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
		gaia_df = pd.DataFrame({
			'x': [s[0] for s in stars_xyf],
			'y': [s[1] for s in stars_xyf],
			'mag': [s[3] for s in stars_xyf],
		})

		d_cpu, r_cpu, b_cpu, diag_cpu = fit_spline_strap_background(
			flux_raw.copy(), eflux, shifts, mjd, ref_ind, gaia_df, wcs, col1, prf_2d,
			center_xy=(45, 45), center_half=3, enable_hunt=True, n_jobs=2, use_gpu=False,
			raw_nan_mask=raw_nan_g, texp_seconds=475.2,
		)
		d_gpu, r_gpu, b_gpu, diag_gpu = fit_spline_strap_background(
			flux_raw.copy(), eflux, shifts, mjd, ref_ind, gaia_df, wcs, col1, prf_2d,
			center_xy=(45, 45), center_half=3, enable_hunt=True, n_jobs=2, use_gpu=True,
			raw_nan_mask=raw_nan_g, texp_seconds=475.2,
		)

		self.assertEqual(diag_gpu['dynamic_bleed_frames'], diag_cpu['dynamic_bleed_frames'])
		self.assertEqual(diag_gpu['off_ccd_ref_pixels'], diag_cpu['off_ccd_ref_pixels'])

		assert_allclose(diag_gpu['strap_eps_col'], diag_cpu['strap_eps_col'], rtol=1e-5, atol=1e-6)
		assert_allclose(diag_gpu['strap_gamma_t'], diag_cpu['strap_gamma_t'], rtol=1e-5, atol=1e-5)
		assert_allclose(b_gpu, b_cpu, rtol=2e-5, atol=5e-4)
		assert_allclose(r_gpu, r_cpu, rtol=2e-5, atol=5e-4)
		self.assertTrue(np.array_equal(np.isnan(d_gpu), np.isnan(d_cpu)))
		fin = np.isfinite(d_cpu)
		assert_allclose(d_gpu[fin], d_cpu[fin], rtol=2e-5, atol=8e-4)

	def test_gpu_end_to_end_reduce_bkg_method_spline_matches_cpu(self):
		"""End-to-end tessreduce.reduce(bkg_method='spline') on GPU must match CPU."""
		import tempfile
		import pandas as pd
		from astropy.wcs import WCS

		rng = np.random.default_rng(1010)
		T, NY, NX = 30, 64, 64
		yy, xx = np.mgrid[:NY, :NX]
		wcs = WCS(naxis=2)
		wcs.wcs.crpix = [32.0, 32.0]
		wcs.wcs.cdelt = [-0.0058, 0.0058]
		wcs.wcs.crval = [100.0, -70.0]
		wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']

		stars = [
			(36.2, 34.1, 14000.0, 9.2),
			(14.3, 16.8, 5200.0, 10.2), (48.6, 15.4, 4100.0, 10.5),
			(17.2, 47.9, 3900.0, 10.6), (49.1, 48.3, 4700.0, 10.3),
			(31.8, 18.5, 3100.0, 10.9), (20.5, 32.4, 2800.0, 11.0),
		]
		base = np.zeros((NY, NX), dtype=np.float64)
		for sx, sy, amp, _ in stars:
			base += amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.1 ** 2))

		true_sh = rng.uniform(-0.20, 0.20, (T, 2))
		true_sh[3] = 0.0
		mjd = np.linspace(59000.0, 59006.0, T)
		cube = np.empty((T, NY, NX), dtype=np.float64)
		for t in range(T):
			sky = (90.0 + 400.0 * (t / T) ** 2) * (1.0 + 0.1 * (xx - 32.0) / 32.0)
			cube[t] = cpu_shift(base, (true_sh[t, 0], true_sh[t, 1]), order=5, mode='nearest') + sky + rng.normal(0.0, 0.35, (NY, NX))

		ra_s, dec_s = wcs.all_pix2world([s[0] for s in stars], [s[1] for s in stars], 0)
		cat_df = pd.DataFrame({
			'Source': np.arange(1, len(stars) + 1),
			'ra': ra_s, 'dec': dec_s,
			'Gmag': [s[3] for s in stars],
			'BPmag': [s[3] + 0.3 for s in stars],
			'RPmag': [s[3] - 0.35 for s in stars],
		})

		with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(__file__))) as tdir:
			cat_csv = os.path.join(tdir, 'gaia_synth.csv')
			cat_df.to_csv(cat_csv, index=False)

			kw = dict(
				mjd=mjd, wcs=wcs, sector=31, camera=4, ccd=3, ref_ind=3,
				reduce=False, calibrate=False, create_lc=False, plot=False, verbose=0,
				kernel_match=False, sourcehunt=False, bkg_method='spline',
				num_cores=2, parallel=True,
			)
			tr_cpu = tr.tessreduce(flux=cube.copy(), gpu=False, **kw)
			tr_cpu.column = 100
			tr_cpu._catalogue_path = cat_csv
			tr_cpu.reduce()

			tr_gpu = tr.tessreduce(flux=cube.copy(), gpu=True, **kw)
			tr_gpu.column = 100
			tr_gpu._catalogue_path = cat_csv
			tr_gpu.reduce()

			self.assertGreater(float(np.nanmax(np.abs(tr_cpu.shift))), 0.05)
			assert_allclose(tr_gpu.shift, tr_cpu.shift, atol=2e-3)
			assert_allclose(tr_gpu.bkg, tr_cpu.bkg, rtol=2e-3, atol=0.15)
			assert_allclose(tr_gpu.flux, tr_cpu.flux, rtol=5e-3, atol=0.35)

	def test_gpu_spline_active_stage2_orbit_bleed_and_shift_repair_matches_cpu(self):
		"""CPU vs GPU parity when Stage-2 Radon, Stage-2c orbit SVD, bleed isolation,
		and Stage-1b shift-outlier repair all actively trigger."""
		import pandas as pd
		from astropy.wcs import WCS
		from tessreduce.spline_background import fit_spline_strap_background, physical_strap_columns

		rng = np.random.default_rng(2029)
		n_ep = 24
		T, NY, NX = 2 * n_ep, 64, 64
		col1 = 100
		strap_cols = physical_strap_columns(NX, col1, expand=0)
		sc = int(strap_cols[0]) if len(strap_cols) else 20

		yy, xx = np.mgrid[:NY, :NX].astype(np.float64)
		py, px = np.mgrid[:11, :11]
		prf_2d = np.exp(-((px - 5.0) ** 2 + (py - 5.0) ** 2) / (2.0 * 1.05 ** 2))
		prf_2d /= np.sum(prf_2d)

		# Two orbits separated by 12.95 d with fine 10-min spacing (<= neighbor_dt_days=0.15 d)
		mjd = np.concatenate([
			59000.0 + np.arange(n_ep, dtype=np.float64) * (600.0 / 86400.0),
			59012.95 + np.arange(n_ep, dtype=np.float64) * (600.0 / 86400.0),
		])
		ref_ind = 3
		shifts = np.zeros((T, 2), dtype=np.float64)
		# Inject one bogus shift outlier on frame 10 (stars did NOT move)
		shifts[10] = [1.4, -1.6]

		stars_xyf = [
			(16.2, 20.4, 4200.0, 10.5),
			(46.8, 18.2, 3600.0, 10.7),
			(22.5, 46.1, 3900.0, 10.6),
			(48.3, 45.7, 3200.0, 10.8),
		]
		star_scene = np.zeros((NY, NX), dtype=np.float64)
		for sx, sy, flux0, _ in stars_xyf:
			star_scene += flux0 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.05 ** 2)) / (2.0 * np.pi * 1.05 ** 2)

		th = np.radians(30.0)
		u = (xx - 32.0) * np.cos(th) + (yy - 32.0) * np.sin(th)
		ridge = (
			36.0 * np.exp(-0.5 * ((u - 1.5) / 1.8) ** 2)
			+ 16.0 * np.cos(2.0 * np.pi * u / 10.0)
			+ 18.0 * np.sin(2.0 * np.pi * xx / 17.0) * np.cos(2.0 * np.pi * yy / 19.0)
		)
		# 15 quiet + 9 bright frames per orbit so median sky stays quiet (~110 e-/s)
		sky_e = np.concatenate([np.full(15, 110.0), np.linspace(1200.0, 4200.0, n_ep - 15)])
		sky = np.concatenate([sky_e, sky_e])

		flux_raw = np.empty((T, NY, NX), dtype=np.float64)
		for t in range(T):
			amp_r = max(0.0, (sky[t] - 110.0) / 4090.0)
			b_t = sky[t] * (1.0 + 0.12 * (xx - 32.0) / 32.0) + amp_r * ridge
			b_t[:, sc] *= 1.04
			flux_raw[t] = star_scene + b_t + rng.normal(0.0, 0.7, (NY, NX))

		# Dynamic column bleed on one bright frame so bleed isolation executes (>0)
		flux_raw[18, 22:34, 32] = 8.8e4
		flux_raw[18, 18:38, 32] += 1.5e4

		eflux = np.full((T, NY, NX), 0.7, dtype=np.float32)
		wcs = WCS(naxis=2)
		wcs.wcs.crpix = [32.0, 32.0]
		wcs.wcs.cdelt = [-0.0058, 0.0058]
		wcs.wcs.crval = [100.0, -70.0]
		wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
		gaia_df = pd.DataFrame({
			'x': [s[0] for s in stars_xyf],
			'y': [s[1] for s in stars_xyf],
			'mag': [s[3] for s in stars_xyf],
		})

		kw = dict(
			center_xy=None, center_half=0, enable_hunt=True, n_jobs=2,
			texp_seconds=475.2, stage2_refine=True, stage2_mode='radon',
			stage2_streamline=True, stage2_orbit_template=True,
			refine_shift_outliers=True,
		)
		d_cpu, r_cpu, b_cpu, diag_cpu = fit_spline_strap_background(
			flux_raw.copy(), eflux, shifts.copy(), mjd, ref_ind, gaia_df, wcs, col1, prf_2d, use_gpu=False, **kw,
		)
		d_gpu, r_gpu, b_gpu, diag_gpu = fit_spline_strap_background(
			flux_raw.copy(), eflux, shifts.copy(), mjd, ref_ind, gaia_df, wcs, col1, prf_2d, use_gpu=True, **kw,
		)

		self.assertGreater(diag_cpu['dynamic_bleed_frames'], 0)
		self.assertGreater(diag_cpu['shift_outliers_fixed'], 0)
		self.assertTrue(diag_cpu['stage2_diag']['enabled'])
		self.assertGreater(diag_cpu['stage2_diag']['n_hi_frames'], 0)
		self.assertGreater(diag_cpu['stage2_diag'].get('radon', {}).get('n_active_frames', 0), 0)
		self.assertGreater(diag_cpu['stage2_diag'].get('orbit_svd', {}).get('n_active_frames', 0), 0)

		self.assertEqual(diag_gpu['dynamic_bleed_frames'], diag_cpu['dynamic_bleed_frames'])
		self.assertEqual(diag_gpu['shift_outliers_fixed'], diag_cpu['shift_outliers_fixed'])
		assert_allclose(diag_gpu['shifts'], diag_cpu['shifts'], atol=1e-4)
		assert_allclose(b_gpu, b_cpu, rtol=5e-5, atol=2e-3)
		assert_allclose(r_gpu, r_cpu, rtol=5e-5, atol=2e-3)
		self.assertTrue(np.array_equal(np.isnan(d_gpu), np.isnan(d_cpu)))
		fin = np.isfinite(d_cpu)
		assert_allclose(d_gpu[fin], d_cpu[fin], rtol=5e-3, atol=0.35)

		# Also verify CPU/GPU parity with post-Stage-2 orthogonal PRNU flat + auto gain enabled
		pf_2d = rng.normal(0.0, 3.0e-3, (NY, NX))
		pf_2d -= np.mean(pf_2d)
		flux_pf = flux_raw.copy() + (sky[:, None, None] - 110.0) * (0.8 * pf_2d)[None, :, :]
		dp_cpu, rp_cpu, bp_cpu, dgp_cpu = fit_spline_strap_background(
			flux_pf.copy(), eflux, shifts.copy(), mjd, ref_ind, gaia_df, wcs, col1, prf_2d,
			use_gpu=False, prnu_flat=pf_2d, prnu_gain='auto', return_prnu_diff=True, **kw,
		)
		dp_gpu, rp_gpu, bp_gpu, dgp_gpu = fit_spline_strap_background(
			flux_pf.copy(), eflux, shifts.copy(), mjd, ref_ind, gaia_df, wcs, col1, prf_2d,
			use_gpu=True, prnu_flat=pf_2d, prnu_gain='auto', return_prnu_diff=True, **kw,
		)
		self.assertTrue(dgp_cpu['prnu_flat_applied'])
		self.assertTrue(dgp_gpu['prnu_flat_applied'])
		assert_allclose(dgp_gpu['prnu_gain_diag']['alpha'], dgp_cpu['prnu_gain_diag']['alpha'], atol=1e-3)
		assert_allclose(bp_gpu, bp_cpu, rtol=5e-5, atol=5e-3)
		assert_allclose(rp_gpu, rp_cpu, rtol=5e-5, atol=5e-3)
		fin_p = np.isfinite(dp_cpu)
		assert_allclose(dp_gpu[fin_p], dp_cpu[fin_p], rtol=5e-3, atol=0.35)
		assert_allclose(dgp_gpu['_prnu_diff_3d'], dgp_cpu['_prnu_diff_3d'], rtol=5e-4, atol=5e-3)


if __name__ == '__main__':
	unittest.main()

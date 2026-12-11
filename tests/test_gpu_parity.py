import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.ndimage import shift as cpu_shift
from scipy.signal import savgol_filter
from skimage.restoration.inpaint import inpaint_biharmonic

import tessreduce as tr
from tessreduce.adaptive_background import savgol_smooth_3d
from tessreduce.delta_function_fitting import match_kernels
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


if __name__ == '__main__':
	unittest.main()

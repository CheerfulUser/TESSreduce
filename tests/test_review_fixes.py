import contextlib
import importlib
import io
import os
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
from astropy.wcs import WCS
from numpy.testing import assert_allclose

import tessreduce as tr
from tessreduce.adaptive_background import savgol_smooth_3d, AdaptiveBackground
from tessreduce.cat_mask import Cat_mask
from tessreduce.catalog_tools import external_load_cat
from tessreduce.delta_function_fitting import match_kernels
from tessreduce.field_calibration import (
	GAIA_RP_AB_OFFSET,
	_binned_zeropoint,
	_calibrate_common,
	gaia_tess_mag,
	zp_from_map,
)
from tessreduce.helpers import _shift_one, _shift_ref_one, par_psf_source_mask
from tessreduce.psf_photom import create_psf
from tessreduce.R_load import R_val
from tessreduce.sep_aligner import SepAligner


class _GaussianPRF:
	def __init__(self, sigma=1.1):
		self.sigma = sigma

	def locate(self, x, y, shape):
		ny, nx = shape
		yy, xx = np.mgrid[0:ny, 0:nx]
		g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * self.sigma ** 2))
		return g / g.sum()


def _tan_wcs(ra=100.0, dec=-50.0, shape=(30, 30)):
	w = WCS(naxis=2)
	w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
	w.wcs.cdelt = np.array([-21.0 / 3600.0, 21.0 / 3600.0])
	w.wcs.crval = [ra, dec]
	w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
	return w


class TestCoordinateAndInitFixes(unittest.TestCase):

	def test_ccd_col_row_uses_corner_for_any_cutout_size(self):
		t = object.__new__(tr.tessreduce)
		t.column = 1000
		t.row = 500
		t._col_offset = 0
		t.size = 266
		self.assertEqual(t._ccd_col_row(0, 0), (1000, 500))
		self.assertEqual(t._ccd_col_row(133, 133), (1133, 633))

	def test_ccd_col_row_honors_col_offset_and_clips_inside_prf_grid(self):
		t = object.__new__(tr.tessreduce)
		t.column = 0
		t.row = 0
		t._col_offset = 310
		self.assertEqual(t._ccd_col_row(15, 20), (325, 21))
		self.assertEqual(t._ccd_col_row(-500, -500), (46, 2))
		self.assertEqual(t._ccd_col_row(5000, 5000), (2091, 2047))

	def test_fix_cutout_position_skips_when_col_offset_supplied(self):
		t = object.__new__(tr.tessreduce)
		t.column = 0
		t.row = 0
		t._col_offset = 44
		t._fix_cutout_position()
		self.assertEqual((t.column, t.row), (0, 0))

	def test_obs_list_populates_event_time_from_list_and_dataframe(self):
		obs = [[10.0, -50.0, 2, True, 58362.5]]
		t = tr.tessreduce(obs_list=obs, reduce=False)
		self.assertEqual(t._event_time, 58362.5)

		df = pd.DataFrame({'RA': [10.0], 'DEC': [-50.0], 'Sector': [2], 'Covers': [True], 'EventMJD': [58370.25]})
		t2 = tr.tessreduce(obs_list=df, reduce=False)
		self.assertEqual(t2._event_time, 58370.25)

	def test_get_gaia_handles_empty_vizier_gracefully(self):
		t = object.__new__(tr.tessreduce)
		t.ra = 10.0
		t.dec = -50.0
		t.flux = np.zeros((2, 20, 20))
		t.wcs = _tan_wcs(shape=(20, 20))
		t._catalogue_path = None
		# The package attribute tessreduce.tessreduce is the class, not the module, and
		# patch() with a string target resolves to the class on Python < 3.11.
		module = importlib.import_module('tessreduce.tessreduce')
		with patch.object(module, 'Get_Catalogue', side_effect=ValueError('Either no sources were found')):
			t._get_gaia()
		self.assertEqual(len(t.gaia), 0)
		self.assertIn('x', t.gaia.columns)

	def test_reduce_reraises_and_cleans_cache_path(self):
		with tempfile.NamedTemporaryFile(delete=False) as tmp:
			tmp_path = tmp.name
		t = object.__new__(tr.tessreduce)
		t._cache_path = tmp_path
		t.verbose = 0
		t.flux = np.zeros((5, 40, 40))  # triggers RuntimeError / ValueError inside reduce
		t.align = False
		t.parallel = False
		t.calibrate = False
		t.plot = False
		t.diff = False
		t.corr_correction = False
		t.imaging = False
		t._force_ref_ind = None
		t._event_time = None
		t.quality = np.zeros(5, dtype=int)
		with patch.object(t, 'get_ref', side_effect=RuntimeError('synthetic failure')):
			with self.assertRaises(RuntimeError):
				t.reduce()
		self.assertFalse(os.path.exists(tmp_path))
		self.assertIsNone(t._cache_path)


class TestPhotometryAndErrorFixes(unittest.TestCase):

	def test_to_flux_propagates_zeropoint_error_with_ln10(self):
		t = object.__new__(tr.tessreduce)
		t.zp = 20.4
		t.zp_e = 0.1
		t.tzp = 20.4
		t.tzp_e = 0.1
		t.lc_units = 'Counts'
		t.lc = np.array([[59000.0], [100.0], [0.0]])
		t.to_flux(flux_type='mjy')
		scale = 10 ** ((20.4 - 16.4) / -2.5)
		expected_flux = 100.0 * scale
		expected_err = expected_flux * (np.log(10) / 2.5) * 0.1
		assert_allclose(t.lc[1, 0], expected_flux, rtol=1e-12)
		assert_allclose(t.lc[2, 0], expected_err, rtol=1e-12)

	def test_r_val_intercept_and_color_dereddening(self):
		rb_none, _ = R_val('g', gr=None, system='ps1')
		self.assertAlmostEqual(rb_none, 3.61562687, places=6)
		rb_zero_ext, _ = R_val('g', gr=np.array([0.5]), ext=0.0, system='ps1')
		rb_with_ext, _ = R_val('g', gr=np.array([0.5]), ext=0.3, system='ps1')
		self.assertNotAlmostEqual(float(rb_zero_ext[0]), float(rb_with_ext[0]))

	def test_shift_ref_one_matches_shift_one_axes(self):
		img = np.zeros((21, 21))
		img[10, 10] = 100.0
		s = [1.0, -2.0]  # +1 row, -2 col
		fwd = _shift_one(img, s)
		rev = _shift_ref_one(fwd, img, s)
		cy, cx = np.unravel_index(np.argmax(rev), rev.shape)
		self.assertEqual((cy, cx), (10, 10))

	def test_diff_lc_aperture_does_not_double_add_ref_when_not_differenced(self):
		t = object.__new__(tr.tessreduce)
		t.flux = np.zeros((8, 25, 25))
		t.flux[:, 12, 12] = 50.0
		t.ref = np.zeros((25, 25))
		t.ref[12, 12] = 50.0
		t.ref_ind = 0
		t.mjd = np.arange(8, dtype=float)
		t.diff = False
		t.phot_method = 'aperture'
		t.diagnostic_plot = False
		t.savename = None
		t._use_error_image = False
		t.orbit_ref = False
		t.bkg = None
		with patch.object(t, '_prf_aperture_fraction', return_value=1.0):
			lc, _ = t.diff_lc(x=12, y=12, diff=False, plot=False)
		assert_allclose(lc[1], 50.0, atol=1e-6)

	def test_dif_diag_plot_does_not_mutate_aperture(self):
		import matplotlib.pyplot as plt
		t = object.__new__(tr.tessreduce)
		t.flux = np.ones((10, 15, 15))
		t.mjd = np.linspace(59000, 59002, 10)
		lc = np.array([t.mjd, np.linspace(1, 10, 10), np.ones(10) * 0.1])
		sky = np.array([t.mjd, np.zeros(10), np.ones(10) * 0.1])
		ap_tar = np.zeros((15, 15))
		ap_tar[6:9, 6:9] = 1.0
		ap_sky = np.zeros((15, 15))
		ap_sky[4:11, 4:11] = 1.0
		ap_sky[5:10, 5:10] = np.nan
		t.dif_diag_plot(ap_tar, ap_sky, lc=lc, sky=sky, data=t.flux)
		plt.close('all')
		self.assertFalse(np.isnan(ap_tar).any())


class TestBackgroundAndSourceHuntFixes(unittest.TestCase):

	def test_savgol_smooth_3d_accepts_sigma_clip_none(self):
		rng = np.random.default_rng(10)
		cube = rng.normal(100.0, 2.0, (25, 6, 6)).astype(np.float32)
		time = np.arange(25) * 0.01
		out = savgol_smooth_3d(cube, time=time, window_length=7, sigma_clip=None)
		self.assertEqual(out.shape, cube.shape)
		self.assertTrue(np.isfinite(out).all())

		ab = AdaptiveBackground.__new__(AdaptiveBackground)
		ab.data = cube
		ab.time = time
		ab.smooth(method='savgol', savgol_window=7, sigma_clip=None)
		assert_allclose(ab.smoothed, out)

	def test_matched_source_hunt_and_multiprocessing_pickling(self):
		prf_obj = _GaussianPRF(sigma=1.1)
		prf_kern = prf_obj.locate(5, 5, (11, 11))
		rng = np.random.default_rng(11)
		frame = rng.normal(0.0, 1.0, (35, 35))
		# Uncatalogued source at (17, 17), catalogued source at (8, 8)
		frame[12:23, 12:23] += 300.0 * prf_kern
		frame[3:14, 3:14] += 300.0 * prf_kern
		exclude = np.zeros((35, 35), dtype=bool)
		exclude[6:11, 6:11] = True
		m = par_psf_source_mask(frame, prf_kern, sigma=5, exclude=exclude)
		self.assertEqual(m[17, 17], 0.0)
		self.assertEqual(m[8, 8], 1.0)

		t = object.__new__(tr.tessreduce)
		t.column = 500
		t.row = 500
		t._col_offset = 0
		t.camera = 1
		t.ccd = 1
		t.sector = 31
		t._prf_path = '/unused'
		t.flux = np.zeros((4, 35, 35))
		t._flux_aligned = np.repeat(frame[None], 4, axis=0)
		t.ref = np.zeros((35, 35))
		t.mask = exclude.astype(int)
		t._sourcehunt_method = 'matched'
		t.parallel = True
		t.num_cores = 2
		t.backend = 'multiprocessing'
		t.verbose = 0
		with patch('tessreduce.scene_photom._prf_cache', return_value=prf_obj):
			cube_mask = t.psf_source_mask(sigma=5)
		self.assertEqual(cube_mask.shape, (4, 35, 35))
		self.assertTrue((cube_mask[:, 17, 17] == 0).all())


class TestUntestedModules(unittest.TestCase):

	def test_cat_mask_short_cube_and_external_load_cat_ab_scale(self):
		w = _tan_wcs(shape=(25, 25))
		ra, dec = w.all_pix2world([12.0], [12.0], 0)
		with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
			f.write('RA_ICRS,DE_ICRS,Gmag,BPmag,RPmag\n')
			f.write(f'{ra[0]},{dec[0]},13.0,13.5,12.5\n')
			cat_path = f.name
		try:
			cat = external_load_cat(cat_path, maglim=18)
			expected = float(gaia_tess_mag([12.5], [13.5])[0])
			self.assertAlmostEqual(float(cat['mag'].iloc[0]), expected, places=6)
			short_flux = np.ones((4, 25, 25))  # fewer than 11 frames
			mask, _ = Cat_mask(100.0, -50.0, short_flux.shape, w, short_flux, column=2100,
							   catalogue_path=cat_path, maglim=18, strapsize=4)
			self.assertEqual(mask.shape, (25, 25))
			self.assertGreater(mask[12, 12] & 1, 0)
		finally:
			os.remove(cat_path)

	def test_delta_function_kernel_matching_conserves_flux(self):
		rng = np.random.default_rng(12)
		ny, nx = 40, 40
		yy, xx = np.mgrid[0:ny, 0:nx]
		ref = np.zeros((ny, nx))
		for cx, cy, amp in ((10.2, 11.4, 2000.0), (28.7, 12.1, 1500.0), (14.5, 29.3, 1800.0), (27.1, 27.8, 2500.0)):
			ref += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.1 ** 2))
		true_k = np.zeros((5, 5))
		true_k[2, 2] = 0.6
		true_k[1, 2] = true_k[3, 2] = true_k[2, 1] = true_k[2, 3] = 0.1
		from scipy.ndimage import convolve
		frames = np.array([convolve(ref, true_k, mode='nearest') + 5.0 + rng.normal(0, 0.2, (ny, nx)) for _ in range(6)])
		fit_pix = ref > 20.0
		diff, kernels, bkg = match_kernels(frames, ref, fit_pix, size=5, conserve=True)
		assert_allclose(kernels.sum(axis=(1, 2)), 1.0, atol=1e-3)
		assert_allclose(bkg, 5.0, atol=0.3)
		self.assertLess(np.std(diff[:, 5:-5, 5:-5]), 1.0)

	def test_field_calibration_helpers_and_synthetic_zeropoint(self):
		# Colour spline + map lookup
		tmag = gaia_tess_mag([12.0], [12.8])
		self.assertTrue(np.isfinite(tmag[0]))
		self.assertAlmostEqual(float(tmag[0]), 12.0 + GAIA_RP_AB_OFFSET, delta=0.1)
		zp_map, zp_sc = zp_from_map(1, 1, 1024, 1024)
		self.assertTrue(20.2 < zp_map < 21.2)
		self.assertGreaterEqual(zp_sc, 0.0)

		mags = np.linspace(11.5, 15.0, 30)
		zps = np.full(30, 20.65)
		z, ze, _ = _binned_zeropoint(mags, zps)
		self.assertAlmostEqual(z, 20.65, places=4)
		self.assertLess(ze, 0.01)

		# Full _calibrate_common recovery on a synthetic reference image
		prf = _GaussianPRF(sigma=1.1)
		ny, nx = 80, 80
		w = _tan_wcs(shape=(ny, nx))
		rng = np.random.default_rng(13)
		xs = np.array([15.2, 30.4, 45.1, 62.3, 18.7, 36.2, 55.8, 16.4, 33.9, 50.6, 64.1, 25.0])
		ys = np.array([15.6, 16.1, 17.3, 18.0, 38.4, 40.1, 39.5, 60.2, 61.8, 59.4, 62.7, 27.5])
		star_mags = np.linspace(11.5, 14.5, len(xs))
		true_zp = 20.70
		ref = rng.normal(0.0, 0.5, (ny, nx))
		for x0, y0, m0 in zip(xs, ys, star_mags):
			xi, yi = int(round(x0)), int(round(y0))
			stamp = prf.locate(6 + (x0 - xi), 6 + (y0 - yi), (13, 13))
			ref[yi - 6:yi + 7, xi - 6:xi + 7] += (10 ** (-0.4 * (m0 - true_zp))) * stamp
		ra, dec = w.all_pix2world(xs, ys, 0)
		mock_tess = object.__new__(tr.tessreduce)
		mock_tess.wcs = w
		mock_tess.ref = ref
		mock_tess.camera = 1
		mock_tess.ccd = 1
		mock_tess.sector = 31
		mock_tess.column = 500
		mock_tess.row = 500
		mock_tess._col_offset = 0
		mock_tess._prf_path = '/unused'
		with patch('tessreduce.scene_photom._prf_cache', return_value=prf):
			zp_fit, zp_err, _ = _calibrate_common(mock_tess, ra, dec, star_mags, 'rp_ab', mag_lo=11.0, mag_hi=15.0)
		self.assertAlmostEqual(zp_fit, true_zp, delta=0.02)
		self.assertLess(zp_err, 0.05)

	def test_sep_aligner_recovers_shift_and_respects_silent_verbose(self):
		from scipy.ndimage import shift as nd_shift
		rng = np.random.default_rng(14)
		ny, nx = 60, 60
		yy, xx = np.mgrid[0:ny, 0:nx]
		ref = rng.normal(0.0, 0.2, (ny, nx))
		ref += 4000.0 * np.exp(-((xx - 8.0) ** 2 + (yy - 8.0) ** 2) / (2 * 1.2 ** 2))
		for cx, cy, amp in ((16.3, 16.2, 1500.0), (42.1, 18.7, 1200.0), (20.4, 41.8, 1800.0), (43.6, 40.2, 1000.0), (30.1, 29.8, 1400.0)):
			ref += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.2 ** 2))
		# Science frame displaced by dx=+0.25, dy=-0.15 relative to ref -> required alignment shift is (-dy, -dx) = (+0.15, -0.25)
		sci = nd_shift(ref, [-0.15, 0.25], order=5, mode='nearest')
		cube = np.stack([ref, sci])
		mock_tr = type('MockTR', (), {'num_cores': 1, 'parallel': False, 'backend': 'loky', 'mask': None,
									  'ref': ref, 'flux': cube, 'verbose': 0, 'diagnostic_plot': False})()
		buf = io.StringIO()
		with contextlib.redirect_stdout(buf):
			aligner = SepAligner.from_tessreduce(mock_tr)
			aligner.run(verbose=0)
		self.assertEqual(buf.getvalue(), '')
		assert_allclose(aligner.shift[0], [0.0, 0.0], atol=0.02)
		assert_allclose(aligner.shift[1], [0.15, -0.25], atol=0.03)

	def test_create_psf_flux_and_error_scale(self):
		prf = _GaussianPRF(sigma=1.1)
		p = create_psf(prf, 7)
		p.source(0.0, 0.0)
		stamp = 500.0 * p.psf + 10.0
		p.psf_flux(stamp, error=np.full((7, 7), 1.0), poly_order=0)
		f1, e1 = p.flux, p.eflux
		p.psf_flux(stamp, error=np.full((7, 7), 4.0), poly_order=0)
		f4, e4 = p.flux, p.eflux
		self.assertAlmostEqual(f1, 500.0, delta=1.0)
		self.assertAlmostEqual(f4, 500.0, delta=1.0)
		self.assertAlmostEqual(e4 / e1, 4.0, delta=0.2)


if __name__ == '__main__':
	unittest.main()

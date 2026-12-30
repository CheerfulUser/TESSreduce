import os
import unittest

import numpy as np
from numpy.testing import assert_allclose

import tessreduce as tr
from tessreduce.spline_background import (
	_apply_one_radon_jackknife,
	_canon_radon_angle,
	_cpu_shift_star_only_and_nan,
	_fit_strap_row_jackknife_huber,
	_refine_shift_outliers_from_s1,
	fit_spline_strap_background,
	fit_stage2_donut_streamline,
	fit_stage2_orbit_svd,
	fit_stage2_outward_arc_v3,
	fit_stage2_radon_curv_jackknife,
	physical_strap_columns,
)


def _gauss_prf9(sigma=0.85):
	yy, xx = np.mgrid[-4:5, -4:5].astype(np.float64)
	p = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma ** 2))
	return p / np.sum(p)


def _bare_ann_frac(prf9, tar_ap=3.0, sky_in=5.0, sky_out=9.0):
	img = np.zeros((25, 25), dtype=np.float64)
	img[8:17, 8:17] = prf9
	ry, rx = np.ogrid[:25, :25]
	rr2 = (ry - 12) ** 2 + (rx - 12) ** 2
	ap = rr2 <= tar_ap ** 2
	ann = (rr2 >= sky_in ** 2) & (rr2 <= sky_out ** 2)
	bg = float(np.median(img[ann]))
	return float(np.sum(img[ap]) - int(np.sum(ap)) * bg)


def _q5_prf_and_ann(R_inj, R_base, prf9, bare_ann, sy, sx, frames, amp, tar_ap=3.0, sky_in=5.0, sky_out=9.0):
	ny, nx = R_inj.shape[1], R_inj.shape[2]
	ry, rx = np.ogrid[:ny, :nx]
	rr2 = (ry - sy) ** 2 + (rx - sx) ** 2
	ap = rr2 <= tar_ap ** 2
	ann = (rr2 >= sky_in ** 2) & (rr2 <= sky_out ** 2)
	p11 = np.zeros((11, 11), dtype=np.float64)
	p11[1:10, 1:10] = prf9
	A = np.column_stack([p11.ravel(), np.ones(121, dtype=np.float64)])
	pinv0 = np.linalg.pinv(A)[0]
	prfs, anns = [], []
	for t in frames:
		a_t = float(amp[t]) if np.ndim(amp) > 0 else float(amp)
		diff = R_inj[t] - R_base[t]
		ann_v = diff[ann]
		ann_v = ann_v[np.isfinite(ann_v)]
		sky_bg = float(np.median(ann_v)) if len(ann_v) > 0 else 0.0
		anns.append((float(np.nansum(diff[ap])) - int(np.sum(ap & np.isfinite(diff))) * sky_bg) / (a_t * bare_ann))
		stamp = diff[sy - 5:sy + 6, sx - 5:sx + 6].ravel()
		prfs.append(float(pinv0 @ stamp) / a_t)
	return float(np.median(prfs)), float(np.median(anns))


def _make_caustic_cube(seed=7123):
	rng = np.random.default_rng(seed)
	T, ny, nx = 24, 90, 90
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
	th = np.radians(32.0)
	v = -(xx - 45.0) * np.sin(th) + (yy - 45.0) * np.cos(th)
	u = (xx - 45.0) * np.cos(th) + (yy - 45.0) * np.sin(th) + 0.004 * v * v
	ray = 18.0 * np.exp(-0.5 * ((u - 2.0) / 1.4) ** 2) + 6.0 * np.cos(2.0 * np.pi * u / 7.5)
	amp_t = 0.6 + 0.04 * np.arange(T, dtype=np.float64)
	bkg_true = amp_t[:, None, None] * ray[None, :, :]
	sig = 1.5
	noise = rng.normal(0.0, sig, (T, ny, nx))
	R_clean = bkg_true + noise

	prf = _gauss_prf9(0.85)
	R_st = R_clean.copy()
	R_st[:, 40:49, 40:49] += 200.0 * prf[None, :, :]
	R_fl = R_clean.copy()
	R_fl[10:13, 26:35, 58:67] += 120.0 * prf[None, :, :]
	R_null = rng.normal(0.0, sig, (T, ny, nx))

	sig2 = np.full((T, ny, nx), sig * sig, dtype=np.float64)
	bad = np.zeros((T, ny, nx), dtype=bool)
	ok = np.ones((ny, nx), dtype=bool)
	ok[:2, :] = False
	ok[-2:, :] = False
	ok[:, :2] = False
	ok[:, -2:] = False
	frames = np.arange(T, dtype=np.int64)
	return R_clean, R_st, R_fl, R_null, bkg_true, noise, prf, sig2, bad, ok, frames


class TestSplineTwoStage(unittest.TestCase):

	def test_editable_source_import(self):
		repo_pkg = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'tessreduce'))
		self.assertTrue(os.path.abspath(tr.__file__).startswith(repo_pkg))

	def test_strap_row_jackknife_huber_recovers_and_preserves_star(self):
		rng = np.random.default_rng(1201)
		T, ny, nx = 24, 64, 64
		sky = np.concatenate([np.full(8, 80.0), np.linspace(300.0, 900.0, 16)])
		strap_3 = np.array([29, 30, 31, 32, 33], dtype=np.int64)
		B_base = np.broadcast_to(sky[:, None, None], (T, ny, nx)).copy()
		true_eps = np.zeros((T, nx), dtype=np.float64)
		true_eps[8:, 31] = 0.035 * np.linspace(0.7, 1.3, 16)
		noise = rng.normal(0.0, 1.2, (T, ny, nx))
		D_work = B_base * (1.0 + true_eps[:, None, :]) + noise
		prf = _gauss_prf9(0.85)
		D_inj = D_work.copy()
		D_inj[:, 28:37, 27:36] += 200.0 * prf[None, :, :]

		on_ccd = np.ones((ny, nx), dtype=bool)
		sat = np.zeros((ny, nx), dtype=bool)
		w_st = np.ones((ny, nx), dtype=np.float64)
		valid_f = np.ones(T, dtype=bool)
		q_idx = np.arange(8, dtype=np.int64)

		B_jk, d_jk = _fit_strap_row_jackknife_huber(
			D_work, B_base, sky, q_idx, valid_f, strap_3, w_st, on_ccd, sat, None, 475.2, 1.2, r_h=4
		)
		B_jk_i, _ = _fit_strap_row_jackknife_huber(
			D_inj, B_base, sky, q_idx, valid_f, strap_3, w_st, on_ccd, sat, None, 475.2, 1.2, r_h=4
		)
		self.assertNotEqual(d_jk['K_s'], 0)
		rms0 = float(np.sqrt(np.mean((D_work[8:, :, 31] - B_base[8:, :, 31]) ** 2)))
		rms1 = float(np.sqrt(np.mean((D_work[8:, :, 31] - B_base[8:, :, 31] - B_jk[8:, :, 31]) ** 2)))
		self.assertLess(rms1, 0.25 * rms0)

		bare_ann = _bare_ann_frac(prf)
		qp, _ = _q5_prf_and_ann(D_inj - B_jk_i, D_work - B_jk, prf, bare_ann, 32, 31, np.arange(8, T), 200.0)
		self.assertGreaterEqual(qp, 0.985)
		self.assertLessEqual(qp, 1.015)

		D_null = B_base + rng.normal(0.0, 1.2, (T, ny, nx))
		B_null, d_null = _fit_strap_row_jackknife_huber(
			D_null, B_base, sky, q_idx, valid_f, strap_3, w_st, on_ccd, sat, None, 475.2, 1.2, r_h=4
		)
		self.assertEqual(d_null['K_s'], 0)
		assert_allclose(B_null, 0.0, atol=0.0)

	def test_stage2_radon_curv_synthetic_and_null(self):
		R_clean, R_st, R_fl, R_null, bkg_true, noise, prf, sig2, bad, ok, frames = _make_caustic_cube()
		# Add a second intersecting wave and a 3000-sigma off-edge bleed to verify bounded Tukey immunity.
		yy, xx = np.mgrid[:90, :90].astype(np.float64)
		th2 = np.radians(74.0)
		u2 = (xx - 45.0) * np.cos(th2) + (yy - 45.0) * np.sin(th2)
		wave2 = 10.0 * np.cos(2.0 * np.pi * u2 / 11.0)
		amp_t = 0.6 + 0.04 * np.arange(len(frames), dtype=np.float64)
		w2_3d = amp_t[:, None, None] * wave2[None, :, :]
		bkg_tot = bkg_true + w2_3d
		R_clean = R_clean + w2_3d
		R_st = R_st + w2_3d
		R_fl = R_fl + w2_3d
		for arr in (R_clean, R_st, R_fl):
			arr[:, 72:88, 14:24] += 4500.0
		eval_ok = ok.copy()
		eval_ok[70:90, 12:26] = False
		mjd = 60000.0 + 0.0055 * np.arange(len(frames), dtype=np.float64)
		bare_ann = _bare_ann_frac(prf)

		B_c, m_c = fit_stage2_radon_curv_jackknife(R_clean, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		B_st, _ = fit_stage2_radon_curv_jackknife(R_st, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		B_fl, _ = fit_stage2_radon_curv_jackknife(R_fl, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		B_nu, m_nu = fit_stage2_radon_curv_jackknife(R_null, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)

		self.assertGreaterEqual(m_c['min_d2'], 25.0)
		self.assertGreater(m_c['n_active_frames'], 0)
		self.assertGreaterEqual(m_c['n_modes_total'], len(frames))
		rms0 = float(np.sqrt(np.mean(bkg_tot[:, eval_ok] ** 2)))
		rms1 = float(np.sqrt(np.mean(((R_clean - B_c)[:, eval_ok] - noise[:, eval_ok]) ** 2)))
		self.assertLess(rms1, 0.55 * rms0)

		qp_st, qa_st = _q5_prf_and_ann(R_st - B_st, R_clean - B_c, prf, bare_ann, 44, 44, frames, 200.0)
		qp_fl, qa_fl = _q5_prf_and_ann(R_fl - B_fl, R_clean - B_c, prf, bare_ann, 30, 62, [10, 11, 12], 120.0)
		for v in (qp_st, qa_st, qp_fl, qa_fl):
			self.assertGreaterEqual(v, 0.985)
			self.assertLessEqual(v, 1.015)

		self.assertEqual(m_nu['n_active_frames'], 0)
		assert_allclose(B_nu, 0.0, atol=0.0)

		# Curvature-sign preservation across canonical [0, 180) wrapping
		dc, kc = _canon_radon_angle(-2.0, 0.012)
		self.assertAlmostEqual(dc, 178.0, places=9)
		self.assertAlmostEqual(kc, -0.012, places=9)
		sf = np.sqrt(sig2[:2])
		ok2 = np.broadcast_to(ok[None, :, :], R_clean[:2].shape).copy()
		dw = ok.astype(np.float64)
		p_neg, _ = _apply_one_radon_jackknife(R_clean[:2], sf, ok2, dw, np.radians(-2.0), 0.012, r_h=5.0, r_max=18.0, min_donors=10)
		p_can, _ = _apply_one_radon_jackknife(R_clean[:2], sf, ok2, dw, np.radians(dc), kc, r_h=5.0, r_max=18.0, min_donors=10)
		assert_allclose(p_neg, p_can, atol=1e-10)

	def test_stage2_outward_v3_synthetic_and_null(self):
		R_clean, R_st, R_fl, R_null, bkg_true, noise, prf, sig2, bad, ok, frames = _make_caustic_cube()
		bare_ann = _bare_ann_frac(prf)
		sat = np.zeros_like(ok)
		ws = ok.astype(np.float64)

		B_c, m_c = fit_stage2_outward_arc_v3(R_clean, sig2, bad, ok, sat, ws, ok, frames, r_h=4, n_jobs=2)
		B_st, _ = fit_stage2_outward_arc_v3(R_st, sig2, bad, ok, sat, ws, ok, frames, r_h=4, n_jobs=2)
		B_fl, _ = fit_stage2_outward_arc_v3(R_fl, sig2, bad, ok, sat, ws, ok, frames, r_h=4, n_jobs=2)
		B_nu, m_nu = fit_stage2_outward_arc_v3(R_null, sig2, bad, ok, sat, ws, ok, frames, r_h=4, n_jobs=2)

		self.assertGreaterEqual(m_c['min_d2'], 16.0)
		rms0 = float(np.sqrt(np.mean(bkg_true[:, ok] ** 2)))
		rms1 = float(np.sqrt(np.mean(((R_clean - B_c)[:, ok] - noise[:, ok]) ** 2)))
		self.assertLess(rms1, 0.45 * rms0)

		qp_st, qa_st = _q5_prf_and_ann(R_st - B_st, R_clean - B_c, prf, bare_ann, 44, 44, frames, 200.0)
		qp_fl, qa_fl = _q5_prf_and_ann(R_fl - B_fl, R_clean - B_c, prf, bare_ann, 30, 62, [10, 11, 12], 120.0)
		for v in (qp_st, qa_st, qp_fl, qa_fl):
			self.assertGreaterEqual(v, 0.985)
			self.assertLessEqual(v, 1.015)

		self.assertEqual(m_nu['active_halves'], 0)
		assert_allclose(B_nu, 0.0, atol=0.0)

	def test_prnu_flat_hook_removes_glare_and_nan_safe(self):
		rng = np.random.default_rng(4242)
		T, ny, nx = 24, 48, 48
		sky = np.concatenate([np.full(12, 100.0), np.full(12, 1100.0)])
		pf_true = rng.uniform(-0.025, 0.025, (ny, nx))
		pf_in = pf_true.copy()
		pf_in[5, 5] = np.nan
		flux_raw = sky[:, None, None] * (1.0 + pf_true[None, :, :]) + rng.normal(0.0, 0.8, (T, ny, nx))
		prf = _gauss_prf9(0.85)
		flux_raw[:, 20:29, 20:29] += 200.0 * prf[None, :, :]
		eflux = np.full((ny, nx), 0.8, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		mjd = np.linspace(60000.0, 60004.0, T)

		diff_no, _, _, d_no = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
			stage2_refine=False, prnu_flat=None,
		)
		diff_pf, _, bkg_pf, d_pf = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
			stage2_refine=False, prnu_flat=pf_in,
		)
		self.assertFalse(d_no['prnu_flat_applied'])
		self.assertTrue(d_pf['prnu_flat_applied'])
		self.assertTrue(np.isfinite(bkg_pf[15, 5, 5]))
		sky_m = np.ones((ny, nx), dtype=bool)
		sky_m[18:31, 18:31] = False
		sky_m[5, 5] = False
		r0 = float(np.sqrt(np.mean(diff_no[12:, sky_m] ** 2)))
		r1 = float(np.sqrt(np.mean(diff_pf[12:, sky_m] ** 2)))
		self.assertLess(r1, 0.25 * r0)

	def test_fit_spline_strap_background_twostage_api(self):
		rng = np.random.default_rng(5151)
		T, ny, nx = 20, 48, 48
		flux_raw = 100.0 + rng.normal(0.0, 1.0, (T, ny, nx))
		flux_raw[:, :, :4] = 0.0
		raw_nan = np.zeros((T, ny, nx), dtype=bool)
		raw_nan[6, 20, 22] = True
		flux_raw[6, 20, 22] = 0.0
		eflux = np.full((ny, nx), 1.0, dtype=np.float64)
		eflux[:, :4] = np.nan
		shifts = np.zeros((T, 2), dtype=np.float64)
		mjd = np.linspace(60000.0, 60002.0, T)
		scols = physical_strap_columns(nx, 100, expand=0)
		if len(scols):
			flux_raw[:, :, scols] += 2.0

		for diff_flag, mode, exp_en in ((True, 'radon', True), (True, 'radon_v3', True), (True, 'none', False), (False, 'radon', False)):
			out, _, bkg, diag = fit_spline_strap_background(
				flux_raw, eflux, shifts, mjd, 1, None, None, 100, None,
				center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
				diff=diff_flag, stage2_mode=mode, raw_nan_mask=raw_nan,
			)
			self.assertIn('strap_jackknife_diag', diag)
			self.assertIn('stage2_diag', diag)
			self.assertIn('prnu_flat_applied', diag)
			self.assertEqual(diag['stage2_diag']['enabled'], exp_en)
			self.assertTrue(np.all(bkg[:, :, :4] == 0.0))
			self.assertTrue(np.isnan(out[6, 20, 22]))

		# Default stage2_mode is 'radon' and invalid modes/shapes fail fast
		_, _, _, d_def = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 1, None, None, 100, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
		)
		self.assertEqual(d_def['stage2_diag']['mode'], 'radon')
		with self.assertRaises(ValueError):
			tr.tessreduce(reduce=False, bkg_method='spline', bkg_stage2_mode='invalid')
		with self.assertRaises(ValueError):
			fit_spline_strap_background(
				flux_raw, eflux, shifts, mjd, 1, None, None, 100, None,
				prnu_flat=np.zeros((10, 10)),
			)

	def test_stage2_disabled_on_multi_comp(self):
		rng = np.random.default_rng(6262)
		T, ny, nx = 20, 64, 64
		sky = np.linspace(100.0, 600.0, T)
		flux_raw = np.zeros((T, ny, nx), dtype=np.float64)
		flux_raw[:, :, 0:24] = sky[:, None, None] + rng.normal(0.0, 1.0, (T, ny, 24))
		flux_raw[:, :, 34:] = 1.2 * sky[:, None, None] + rng.normal(0.0, 1.0, (T, ny, nx - 34))
		eflux = np.full((ny, nx), 1.0, dtype=np.float64)
		eflux[:, 24:34] = np.nan
		shifts = np.zeros((T, 2), dtype=np.float64)
		mjd = np.linspace(60000.0, 60003.0, T)
		_, _, _, diag = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
		)
		self.assertGreater(diag['n_imaging_components'], 1)
		self.assertFalse(diag['stage2_diag']['enabled'])

	def test_radon_irls_gamma_strong_wave_and_null(self):
		rng = np.random.default_rng(8181)
		T, ny, nx = 12, 90, 90
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		th = np.radians(28.9)
		u = (xx - 45.0) * np.cos(th) + (yy - 45.0) * np.sin(th)
		sig = 1.5
		bkg_true = np.broadcast_to((4.0 * sig * np.sin(2.0 * np.pi * u / 20.0))[None, :, :], (T, ny, nx)).copy()
		noise = rng.normal(0.0, sig, (T, ny, nx))
		R_clean = bkg_true + noise

		prf = _gauss_prf9(0.85)
		bare_ann = _bare_ann_frac(prf)
		R_st = R_clean.copy()
		R_st[:, 40:49, 40:49] += 200.0 * prf[None, :, :]
		R_fl = R_clean.copy()
		R_fl[5:8, 26:35, 58:67] += 120.0 * prf[None, :, :]
		R_null = rng.normal(0.0, sig, (T, ny, nx))

		sig2 = np.full((T, ny, nx), sig * sig, dtype=np.float64)
		bad = np.zeros((T, ny, nx), dtype=bool)
		ok = np.ones((ny, nx), dtype=bool)
		ok[:2, :] = False
		ok[-2:, :] = False
		ok[:, :2] = False
		ok[:, -2:] = False
		ok_gap = ok.copy()
		ok_gap[:, 40:47] = False
		frames = np.arange(T, dtype=np.int64)
		mjd = np.linspace(60000.0, 60000.22, T)

		B_c, m_c = fit_stage2_radon_curv_jackknife(R_clean, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		B_st, _ = fit_stage2_radon_curv_jackknife(R_st, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		B_fl, _ = fit_stage2_radon_curv_jackknife(R_fl, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		B_nu, m_nu = fit_stage2_radon_curv_jackknife(R_null, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		B_ng, m_ng = fit_stage2_radon_curv_jackknife(R_null, sig2, bad, ok_gap, ok_gap, frames, mjd=mjd, r_h=5.0)

		self.assertGreaterEqual(m_c['min_d2'], 25.0)
		rms0 = float(np.sqrt(np.mean(bkg_true[:, ok] ** 2)))
		rms1 = float(np.sqrt(np.mean(((R_clean - B_c)[:, ok] - noise[:, ok]) ** 2)))
		self.assertLess(rms1, 0.25 * rms0)

		qp_st, qa_st = _q5_prf_and_ann(R_st - B_st, R_clean - B_c, prf, bare_ann, 44, 44, frames, 200.0)
		qp_fl, qa_fl = _q5_prf_and_ann(R_fl - B_fl, R_clean - B_c, prf, bare_ann, 30, 62, [5, 6, 7], 120.0)
		for v in (qp_st, qa_st, qp_fl, qa_fl):
			self.assertGreaterEqual(v, 0.985)
			self.assertLessEqual(v, 1.015)

		self.assertEqual(m_nu['n_active_frames'], 0)
		self.assertEqual(m_ng['n_active_frames'], 0)
		assert_allclose(B_nu, 0.0, atol=0.0)
		assert_allclose(B_ng, 0.0, atol=0.0)

	def test_conv_strap_half_w5_cleans_dx4_wing(self):
		rng = np.random.default_rng(9191)
		T, ny, nx = 24, 90, 90
		col_1 = 951
		scols = physical_strap_columns(nx, col_1, expand=0)
		self.assertGreater(len(scols), 0)
		wing_col = int(scols[0]) - 4
		self.assertGreaterEqual(wing_col, 2)

		sky = np.concatenate([np.full(10, 80.0), np.full(14, 1000.0)])
		eps_col = np.zeros(nx, dtype=np.float64)
		for c0 in scols:
			for d in range(-4, 5):
				cc = int(c0) + d
				if 0 <= cc < nx:
					eps_col[cc] = max(eps_col[cc], 0.05 if d == -4 else 0.03 * np.exp(-0.5 * (d / 1.5) ** 2))
		flux_raw = sky[:, None, None] * (1.0 + eps_col[None, None, :]) + rng.normal(0.0, 1.0, (T, ny, nx))
		eflux = np.full((ny, nx), 1.0, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		mjd = np.linspace(60000.0, 60002.0, T)

		out, _, _, _ = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 1, None, None, col_1, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
			conv_strap=True, glare_flat=False, strap_jackknife=True, stage2_refine=False,
		)
		rms0 = float(np.sqrt(np.mean((sky[10:, None] * eps_col[wing_col]) ** 2)))
		rms1 = float(np.sqrt(np.mean(out[10:, 2:-2, wing_col] ** 2)))
		self.assertLess(rms1, 0.30 * rms0)

	def test_stage2_radon_cleaned_straps_fallback_when_disabled(self):
		rng = np.random.default_rng(9292)
		T, ny, nx = 24, 64, 64
		sky = np.concatenate([np.full(16, 80.0), np.full(8, 800.0)])
		flux_raw = sky[:, None, None] + rng.normal(0.0, 1.0, (T, ny, nx))
		eflux = np.full((ny, nx), 1.0, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		mjd = np.linspace(60000.0, 60001.0, T)

		for jk_flag in (True, False):
			_, _, _, diag = fit_spline_strap_background(
				flux_raw, eflux, shifts, mjd, 1, None, None, 951, None,
				center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
				conv_strap=True, glare_flat=False, strap_jackknife=jk_flag,
				stage2_refine=True, stage2_mode='radon',
			)
			self.assertTrue(diag['stage2_diag']['enabled'])
			self.assertGreaterEqual(diag['stage2_diag']['n_active_frames'], 4)
			self.assertEqual(diag['stage2_diag']['radon']['n_active_frames'], 0)

	def test_shift_bleed_isolation_suppresses_gibbs_comb(self):
		T, ny, nx = 2, 40, 40
		raw = np.zeros((T, ny, nx), dtype=np.float64)
		raw[0, 30:, 20] = 7.0e4
		bkg = np.zeros_like(raw)
		shifts = np.array([[0.056, -0.064], [0.056, -0.064]], dtype=np.float64)
		bad = np.zeros(T, dtype=bool)
		iso = np.zeros_like(raw, dtype=bool)
		iso[0, 29:, 19:22] = True

		std_out = _cpu_shift_star_only_and_nan(raw, bkg, shifts, bad, n_jobs=1, isolate_mask_3d=None)
		iso_out = _cpu_shift_star_only_and_nan(raw, bkg, shifts, bad, n_jobs=1, isolate_mask_3d=iso)

		# Surrounding columns (dx = 2..6 away from col 20) lose >99% of order=5 Gibbs ringing.
		far_cols = [14, 15, 16, 17, 18, 22, 23, 24, 25, 26]
		ring_std = float(np.max(np.abs(std_out[0, 31:, far_cols])))
		ring_iso = float(np.max(np.abs(iso_out[0, 31:, far_cols])))
		self.assertGreater(ring_std, 100.0)
		self.assertLess(ring_iso, 1e-6)
		# Frame without bleed is bit-identical and isolated column flux is retained (not NaN).
		assert_allclose(iso_out[1], std_out[1], atol=0.0)
		self.assertTrue(np.all(np.isfinite(iso_out[0, 30:, 20])))
		self.assertGreater(float(np.median(iso_out[0, 32:, 20])), 5.0e4)

	def test_stage2_donut_streamline_curved_arc_and_null(self):
		rng = np.random.default_rng(1357)
		T, ny, nx = 4, 80, 80
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		rr = np.sqrt((yy + 10.0) ** 2 + (xx + 10.0) ** 2)
		arc = 18.0 * np.exp(-0.5 * ((rr - 62.0) / 2.2) ** 2) - 18.0 * np.exp(-0.5 * ((rr - 68.0) / 2.2) ** 2)
		noise = rng.normal(0.0, 1.0, (T, ny, nx))
		R_arc = noise + arc[None, :, :]
		sig2 = np.ones_like(R_arc)
		bad = np.zeros_like(R_arc, dtype=bool)
		ok = np.ones((ny, nx), dtype=bool)
		frames = np.arange(T)

		B_arc, d_arc = fit_stage2_donut_streamline(R_arc, sig2, bad, ok, ok, frames)
		B_null, d_null = fit_stage2_donut_streamline(noise, sig2, bad, ok, ok, frames)

		self.assertGreater(d_arc['n_active_frames'], 0)
		rms0 = float(np.sqrt(np.mean(arc ** 2)))
		rms1 = float(np.sqrt(np.mean(((R_arc - B_arc) - noise) ** 2)))
		self.assertLess(rms1, 0.50 * rms0)
		self.assertEqual(d_null['n_active_frames'], 0)
		assert_allclose(B_null, 0.0, atol=0.0)

	def test_stage2_orbit_svd_repeating_ridge_and_null(self):
		rng = np.random.default_rng(2468)
		ny, nx, n_ep = 64, 64, 18
		T = 2 * n_ep
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		# Sky-dependent repeating ridge + PRNU-like pattern at exact same detector pixels
		pat = 14.0 * np.exp(-0.5 * ((yy - 0.65 * xx - 10.0) / 2.3) ** 2) - 9.0 * np.exp(-0.5 * ((yy - 0.65 * xx - 16.0) / 2.5) ** 2)
		sky_e = np.linspace(40000.0, 12000.0, n_ep)
		sky = np.concatenate([sky_e, sky_e])
		amp = (sky - 12000.0) / 28000.0
		mjd = np.concatenate([np.linspace(0.0, 0.05, n_ep), np.linspace(13.0, 13.05, n_ep)])
		mjd_1orb = np.concatenate([np.linspace(0.0, 0.05, n_ep), np.linspace(0.5, 0.55, n_ep)])
		noise = rng.normal(0.0, 1.0, (T, ny, nx))
		ridge = amp[:, None, None] * pat[None, :, :]
		R_clean = noise + ridge
		sig2 = np.ones_like(R_clean)
		bad = np.zeros_like(R_clean, dtype=bool)
		ok = np.ones((ny, nx), dtype=bool)
		frames = np.arange(T, dtype=np.int64)

		# 1. White-noise null and single-orbit early return
		B_null, d_null = fit_stage2_orbit_svd(noise, sig2, bad, ok, mjd, sky, frames)
		self.assertEqual(d_null['n_active_frames'], 0)
		assert_allclose(B_null, 0.0, atol=0.0)
		B_1orb, d_1orb = fit_stage2_orbit_svd(R_clean, sig2, bad, ok, mjd_1orb, sky, frames)
		self.assertEqual(d_1orb['n_active_frames'], 0)
		assert_allclose(B_1orb, 0.0, atol=0.0)

		# 2. Strong suppression on repeating 2-orbit ridge (amp=0 at the 2 quietest frames)
		B_c, d_c = fit_stage2_orbit_svd(R_clean, sig2, bad, ok, mjd, sky, frames)
		self.assertGreaterEqual(d_c['n_active_frames'], T - 2)
		rms0 = float(np.sqrt(np.mean(ridge ** 2)))
		rms1 = float(np.sqrt(np.mean(((R_clean - B_c) - noise) ** 2)))
		self.assertLess(rms1, 0.35 * rms0)

		# 3. Zero leak on constant >13 d static transient, decaying SN, and 3-frame flare
		prf = _gauss_prf9(0.85)
		bare_ann = _bare_ann_frac(prf)
		R_st = R_clean.copy()
		R_st[:, 16:25, 42:51] += 200.0 * prf[None, :, :]
		B_st, _ = fit_stage2_orbit_svd(R_st, sig2, bad, ok, mjd, sky, frames)
		qp_st, _ = _q5_prf_and_ann(R_st - B_st, R_clean - B_c, prf, bare_ann, 20, 46, frames, 200.0)
		self.assertGreaterEqual(qp_st, 0.995)
		self.assertLessEqual(qp_st, 1.005)

		dec_amp = 200.0 * (10.0 ** (-0.4 * 0.15 * mjd))
		R_dec = R_clean.copy()
		R_dec[:, 16:25, 42:51] += dec_amp[:, None, None] * prf[None, :, :]
		B_dec, _ = fit_stage2_orbit_svd(R_dec, sig2, bad, ok, mjd, sky, frames)
		qp_dec, _ = _q5_prf_and_ann(R_dec - B_dec, R_clean - B_c, prf, bare_ann, 20, 46, frames, dec_amp)
		self.assertGreaterEqual(qp_dec, 0.990)
		self.assertLessEqual(qp_dec, 1.010)

		R_fl = R_clean.copy()
		R_fl[22:25, 16:25, 42:51] += 120.0 * prf[None, :, :]
		B_fl, _ = fit_stage2_orbit_svd(R_fl, sig2, bad, ok, mjd, sky, frames)
		qp_fl, _ = _q5_prf_and_ann(R_fl - B_fl, R_clean - B_c, prf, bare_ann, 20, 46, [22, 23, 24], 120.0)
		self.assertGreaterEqual(qp_fl, 0.995)
		self.assertLessEqual(qp_fl, 1.005)

	def test_refine_shift_outliers_fixes_bogus_and_keeps_real_jump(self):
		from scipy.ndimage import shift as nd_shift
		rng = np.random.default_rng(7788)
		T, ny, nx = 14, 60, 60
		base = np.zeros((ny, nx), dtype=np.float64)
		for sy, sx, amp in [(15, 18, 800.0), (28, 42, 1200.0), (44, 22, 600.0), (42, 46, 900.0)]:
			yy, xx = np.mgrid[:ny, :nx]
			base += amp * np.exp(-0.5 * ((yy - sy) ** 2 + (xx - sx) ** 2) / 1.1 ** 2)
		flux = np.broadcast_to(base[None, :, :], (T, ny, nx)).copy()
		# Frame 10 has a real 1.5 px pointing jump (stars actually moved -1.5 px)
		flux[10] = nd_shift(base, [-1.5, 0.5], order=3, mode='constant', cval=0.0)
		flux += rng.normal(0.0, 2.0, flux.shape)
		bkg = np.zeros_like(flux)
		sh = np.zeros((T, 2), dtype=np.float64)
		sh[3] = [1.2, -1.7]  # bogus outlier on unshifted frame
		sh[10] = [1.5, -0.5]  # accurate shift for real jump
		valid = np.ones(T, dtype=bool)
		q_idx = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9], dtype=np.int64)
		mjd = np.linspace(60000.0, 60000.2, T)

		sh_fix, fixed = _refine_shift_outliers_from_s1(flux, bkg, base, sh, valid, q_idx, mjd)
		self.assertEqual(fixed, [3])
		self.assertLess(float(np.hypot(sh_fix[3, 0], sh_fix[3, 1])), 0.05)
		assert_allclose(sh_fix[10], sh[10], atol=0.0)

	def test_stage2_orbit_svd_phase_window_and_episode_cap(self):
		from tessreduce.spline_background import _split_episodes_mjd
		# 6-hour continuous stretch splits cleanly at max_ep_min=150 min
		mjd_long = np.linspace(60000.0, 60000.25, 108)  # 360 min at 3.33 min
		eps = _split_episodes_mjd(np.arange(len(mjd_long)), mjd_long, max_gap_min=30.0, max_ep_min=150.0)
		self.assertGreaterEqual(len(eps), 3)
		for e in eps:
			self.assertLessEqual((mjd_long[e[-1]] - mjd_long[e[0]]) * 1440.0, 150.0 + 1e-6)
		# Prefer 12.95 d orbit repeat over 7.0 d same-orbit episode
		rng = np.random.default_rng(3141)
		n_ep = 12
		ny, nx = 48, 48
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		pat = 12.0 * np.exp(-0.5 * ((yy - 24.0) / 2.2) ** 2)
		sky_e = np.linspace(40000.0, 12000.0, n_ep)
		amp = (sky_e - 12000.0) / 28000.0
		mjd3 = np.concatenate([np.linspace(0.0, 0.04, n_ep), np.linspace(7.0, 7.04, n_ep), np.linspace(12.95, 12.99, n_ep)])
		sky3 = np.concatenate([sky_e, sky_e, sky_e])
		R3 = rng.normal(0.0, 1.0, (3 * n_ep, ny, nx)) + np.concatenate([amp, -0.5 * amp, amp])[:, None, None] * pat[None, :, :]
		_, d3 = fit_stage2_orbit_svd(R3, np.ones_like(R3), np.zeros_like(R3, dtype=bool), np.ones((ny, nx), dtype=bool), mjd3, sky3, np.arange(3 * n_ep))
		# Episode 0 must pair with episode 2 (dmjd=12.95 d), not episode 1 (7.0 d)
		pair0 = [p for p in d3['matched_pairs'] if p[0] == 0]
		self.assertEqual(len(pair0), 1)
		self.assertEqual(pair0[0][1], 2)
		self.assertAlmostEqual(pair0[0][2], 12.95, places=1)

	def test_stage2_radon_and_streamline_njobs_parity(self):
		R_clean, _, _, _, _, _, _, sig2, bad, ok, frames = _make_caustic_cube(seed=9101)
		mjd = 60000.0 + 0.0055 * np.arange(len(frames), dtype=np.float64)
		B1, d1 = fit_stage2_radon_curv_jackknife(R_clean, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0, n_jobs=1)
		B4, d4 = fit_stage2_radon_curv_jackknife(R_clean, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0, n_jobs=4)
		assert_allclose(B4, B1, rtol=1e-12, atol=1e-12)
		self.assertEqual(d4['n_active_frames'], d1['n_active_frames'])
		self.assertEqual(d4['n_modes_total'], d1['n_modes_total'])

		rng = np.random.default_rng(9102)
		T, ny, nx = 6, 80, 80
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		rr = np.sqrt((yy + 10.0) ** 2 + (xx + 10.0) ** 2)
		arc = 18.0 * np.exp(-0.5 * ((rr - 62.0) / 2.2) ** 2) - 18.0 * np.exp(-0.5 * ((rr - 68.0) / 2.2) ** 2)
		R_arc = rng.normal(0.0, 1.0, (T, ny, nx)) + arc[None, :, :]
		s2 = np.ones_like(R_arc)
		b2 = np.zeros_like(R_arc, dtype=bool)
		o2 = np.ones((ny, nx), dtype=bool)
		fr2 = np.arange(T)
		S1, ds1 = fit_stage2_donut_streamline(R_arc, s2, b2, o2, o2, fr2, n_jobs=1)
		S4, ds4 = fit_stage2_donut_streamline(R_arc, s2, b2, o2, o2, fr2, n_jobs=4)
		assert_allclose(S4, S1, rtol=1e-12, atol=1e-12)
		self.assertEqual(ds4['n_active_frames'], ds1['n_active_frames'])

	def test_partial_zero_cliff_frame_and_zodiacal_hi_thresh(self):
		rng = np.random.default_rng(9201)
		T, ny, nx = 40, 48, 48
		# Ecliptic-like zodiacal drift (145..176 e-/s) + 5 genuine Earthshine peaks (2500 e-/s)
		sky = np.linspace(145.0, 176.0, T)
		sky[30:35] = 2500.0
		flux_raw = sky[:, None, None] + rng.normal(0.0, 0.8, (T, ny, nx))
		# Inject one partial-zero corrupted cliff frame (67% zero, 33% 46000 e-/s)
		flux_raw[0, :, :32] = 0.0
		flux_raw[0, :, 32:] = 46000.0
		eflux = np.full((ny, nx), 0.8, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		mjd = 60000.0 + np.arange(T, dtype=np.float64) * (600.0 / 86400.0)
		out, _, _, diag = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 5, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
		)
		self.assertEqual(diag['partial_zero_frames'], 1)
		self.assertTrue(np.all(np.isnan(out[0])))
		self.assertTrue(np.all(np.isfinite(out[5])), msg=f"nan_cnt={int(np.sum(~np.isfinite(out[5])))} hi_thresh={diag['stage2_diag']['hi_thresh']} n_hi={diag['stage2_diag']['n_hi_frames']} dyn={diag['dynamic_bleed_frames']} off={diag['off_ccd_ref_pixels']} n_comp={diag['n_imaging_components']}")
		self.assertGreater(diag['stage2_diag']['hi_thresh'], 180.0)
		self.assertLessEqual(diag['stage2_diag']['n_hi_frames'], 8)

	def test_radon_convex_border_zero_linear_bias(self):
		from tessreduce.spline_background import _apply_one_radon_jackknife
		ny, nx = 90, 90
		yy, _ = np.mgrid[:ny, :nx].astype(np.float64)
		# Steep linear background ramp peaking in interior and falling toward y=89 top border
		ramp = (200.0 - 4.0 * yy)[None, :, :]
		sig = np.ones_like(ramp)
		ok = np.ones_like(ramp, dtype=bool)
		dw = np.ones((ny, nx), dtype=np.float64)
		pred, min_d2 = _apply_one_radon_jackknife(
			ramp, sig, ok, dw, np.radians(15.0), 0.0, r_h=5.0, r_max=32.0, min_donors=8,
		)
		self.assertGreaterEqual(min_d2, 25.0)
		# At y=77 (only 5 donors above vs 32 below), convex centroid balance eliminates linear bias
		err_border_star = abs(float(pred[0, 77, 52] - ramp[0, 77, 52]))
		self.assertLess(err_border_star, 4.0)

	def test_refine_shift_outliers_fixes_multiframe_earthshine_burst(self):
		from scipy.ndimage import shift as nd_shift
		rng = np.random.default_rng(7799)
		T, ny, nx = 24, 60, 60
		yy, xx = np.mgrid[:ny, :nx]
		base = np.zeros((ny, nx), dtype=np.float64)
		for sy, sx, amp in [(15, 18, 900.0), (28, 42, 1300.0), (44, 22, 700.0), (42, 46, 1000.0)]:
			base += amp * np.exp(-0.5 * ((yy - sy) ** 2 + (xx - sx) ** 2) / 1.1 ** 2)
		flux = np.broadcast_to(base[None, :, :], (T, ny, nx)).copy()
		# Frame 21 has a real pointing jump; frames 10..18 (9 consecutive frames > half of 11 neighbors)
		# have bogus [2.7, 0.9] px shifts while stars remained stationary
		flux[21] = nd_shift(base, [-1.4, 0.6], order=3, mode='constant', cval=0.0)
		flux += rng.normal(0.0, 1.5, flux.shape)
		bkg = np.zeros_like(flux)
		sh = np.zeros((T, 2), dtype=np.float64)
		sh[10:19] = [2.7, 0.9]
		sh[21] = [1.4, -0.6]
		valid = np.ones(T, dtype=bool)
		q_idx = np.arange(0, 8, dtype=np.int64)
		mjd = 60000.0 + np.arange(T, dtype=np.float64) * (200.0 / 86400.0)

		sh_fix, fixed = _refine_shift_outliers_from_s1(flux, bkg, base, sh, valid, q_idx, mjd)
		self.assertEqual(fixed, list(range(10, 19)))
		self.assertLess(float(np.max(np.hypot(sh_fix[10:19, 0], sh_fix[10:19, 1]))), 0.05)
		assert_allclose(sh_fix[21], sh[21], atol=0.0)

	def test_stage2_orbit_svd_overlapping_no_orphan_and_600s_rank_cap(self):
		rng = np.random.default_rng(4391)
		n_ep = 31  # 31 * 10 min = 300 min (> 150 min; greedy 15-frame split used to orphan frame 30!)
		T, ny, nx = 2 * n_ep, 56, 56
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		pat = 16.0 * np.exp(-0.5 * ((yy - 0.5 * xx - 14.0) / 2.4) ** 2) - 11.0 * np.exp(-0.5 * ((yy - 0.5 * xx - 21.0) / 2.6) ** 2)
		sky_e = 300.0 + 13000.0 * (np.arange(n_ep, dtype=np.float64) / (n_ep - 1)) ** 3
		sky = np.concatenate([sky_e, sky_e])
		amp = (sky - 300.0) / 13000.0
		mjd = np.concatenate([
			59484.0 + np.arange(n_ep, dtype=np.float64) * (600.0 / 86400.0),
			59497.05 + np.arange(n_ep, dtype=np.float64) * (600.0 / 86400.0),
		])
		noise = rng.normal(0.0, 1.0, (T, ny, nx))
		R_clean = noise + amp[:, None, None] * pat[None, :, :]
		sig2 = np.ones_like(R_clean)
		bad = np.zeros_like(R_clean, dtype=bool)
		ok = np.ones((ny, nx), dtype=bool)
		frames = np.arange(T, dtype=np.int64)

		B_c, d_c = fit_stage2_orbit_svd(R_clean, sig2, bad, ok, mjd, sky, frames)
		# Final peak frame (index T-1, which greedy 150-min splitting orphaned) must be strongly cleaned
		rms_pk0 = float(np.sqrt(np.mean((amp[-1] * pat) ** 2)))
		rms_pk1 = float(np.sqrt(np.mean(((R_clean[-1] - B_c[-1]) - noise[-1]) ** 2)))
		self.assertLess(rms_pk1, 0.35 * rms_pk0)
		B_null, d_null = fit_stage2_orbit_svd(noise, sig2, bad, ok, mjd, sky, frames)
		self.assertEqual(d_null['n_active_frames'], 0)
		assert_allclose(B_null, 0.0, atol=0.0)

	def test_plateau_elevated_hi_thresh_activates_stage2(self):
		rng = np.random.default_rng(6701)
		T, ny, nx = 28, 48, 48
		# Continuous >1200 e-/s plateau peaking at 42000 e-/s (all frames elevated, no <500 quiet baseline)
		sky = 1250.0 + 40750.0 * np.sin(np.linspace(0.0, np.pi, T)) ** 2
		flux_raw = sky[:, None, None] + rng.normal(0.0, 2.0, (T, ny, nx))
		eflux = np.full((ny, nx), 2.0, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		mjd = 60000.0 + np.arange(T, dtype=np.float64) * (200.0 / 86400.0)
		_, _, _, diag = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 0, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=158.4,
		)
		self.assertLessEqual(diag['stage2_diag']['hi_thresh'], 580.0)
		self.assertEqual(diag['stage2_diag']['n_hi_frames'], T)

	def test_radon_lipschitz_perturbation_and_ridge_donor_guard(self):
		rng = np.random.default_rng(6702)
		T, ny, nx = 8, 72, 72
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		th = np.radians(31.0)
		u = (xx - 36.0) * np.cos(th) + (yy - 36.0) * np.sin(th)
		# +9-sigma caustic ridge that old zero-centered c=5 Tukey donor weights completely zeroed
		ridge = 13.5 * np.exp(-0.5 * ((u - 2.0) / 2.2) ** 2)
		noise = rng.normal(0.0, 1.5, (T, ny, nx))
		R_clean = noise + ridge[None, :, :]
		sig = np.full_like(R_clean, 1.5)
		ok = np.ones((ny, nx), dtype=bool)
		ok[:2, :] = ok[-2:, :] = ok[:, :2] = ok[:, -2:] = False
		ok3 = np.broadcast_to(ok, R_clean.shape)
		dw = ok.astype(np.float64)

		p1, min_d2 = _apply_one_radon_jackknife(R_clean, sig, ok3, dw, th, 0.0, r_h=5.0, r_max=18.0)
		eps = rng.normal(0.0, 2e-5, R_clean.shape)
		p2, _ = _apply_one_radon_jackknife(R_clean + eps, sig, ok3, dw, th, 0.0, r_h=5.0, r_max=18.0)
		self.assertGreaterEqual(min_d2, 25.0)
		self.assertLess(float(np.max(np.abs(p1 - p2))), 1e-2)
		# Ridge core must be strongly predicted (not zeroed by c=5 zero-centered donor clip)
		core = ok & (ridge > 10.0)
		self.assertGreater(float(np.median(p1[:, core])), 8.5)

	def test_stage2_orbit_svd_shifted_fringe_and_blind_disk_transient_immunity(self):
		from scipy.ndimage import shift as nd_shift
		rng = np.random.default_rng(6703)
		n_ep = 24
		T, ny, nx = 2 * n_ep, 72, 72
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		wave0 = 18.0 * np.sin(2.0 * np.pi * yy / 15.0) * np.cos(2.0 * np.pi * xx / 24.0)
		wave_sh = nd_shift(wave0, [2.0, 0.0], order=1, mode='nearest')
		sky_e = np.linspace(3000.0, 45000.0, n_ep)
		sky = np.concatenate([sky_e, sky_e])
		amp_e = (sky_e - 3000.0) / 42000.0
		mjd = np.concatenate([
			60000.0 + np.arange(n_ep, dtype=np.float64) * (200.0 / 86400.0),
			60012.95 + np.arange(n_ep, dtype=np.float64) * (200.0 / 86400.0),
		])
		noise = rng.normal(0.0, 1.2, (T, ny, nx))
		bkg = np.concatenate([
			amp_e[:, None, None] * wave0[None, :, :],
			amp_e[:, None, None] * wave_sh[None, :, :],
		], axis=0)
		R_clean = noise + bkg
		sig2 = np.full_like(R_clean, 1.44)
		bad = np.zeros_like(R_clean, dtype=bool)
		ok = np.ones((ny, nx), dtype=bool)
		fr = np.arange(T, dtype=np.int64)

		B_c, d_c = fit_stage2_orbit_svd(R_clean, sig2, bad, ok, mjd, sky, fr)
		rms0 = float(np.sqrt(np.mean(bkg[n_ep:] ** 2)))
		rms1 = float(np.sqrt(np.mean(((R_clean[n_ep:] - B_c[n_ep:]) - noise[n_ep:]) ** 2)))
		self.assertLess(rms1, 0.25 * rms0)
		self.assertGreater(d_c['n_active_frames'], 0)

		prf = _gauss_prf9(0.85)
		bare = _bare_ann_frac(prf)
		R_sn = R_clean.copy()
		R_sn[n_ep:, 30:39, 34:43] += 180.0 * prf[None, :, :]
		B_sn, _ = fit_stage2_orbit_svd(R_sn, sig2, bad, ok, mjd, sky, fr)
		qp_sn, qa_sn = _q5_prf_and_ann(R_sn - B_sn, R_clean - B_c, prf, bare, 34, 38, np.arange(n_ep, T), 180.0)
		self.assertGreaterEqual(qp_sn, 0.990)
		self.assertLessEqual(qp_sn, 1.010)
		self.assertGreaterEqual(qa_sn, 0.990)
		self.assertLessEqual(qa_sn, 1.010)

	def test_refine_shift_outliers_post_gap_subthreshold_settle(self):
		from scipy.ndimage import shift as nd_shift
		rng = np.random.default_rng(6704)
		T, ny, nx = 16, 60, 60
		yy, xx = np.mgrid[:ny, :nx]
		base = np.zeros((ny, nx), dtype=np.float64)
		for sy, sx, amp in [(15, 18, 1100.0), (28, 42, 1500.0), (44, 22, 900.0), (42, 46, 1300.0)]:
			base += amp * np.exp(-0.5 * ((yy - sy) ** 2 + (xx - sx) ** 2) / 0.95 ** 2)
		flux = np.broadcast_to(base[None, :, :], (T, ny, nx)).copy() + rng.normal(0.0, 1.0, (T, ny, nx))
		bkg = np.zeros_like(flux)
		sh = np.zeros((T, 2), dtype=np.float64)
		# Frame 8 sits immediately after a 3.5-hr downlink gap with a bogus 0.22 px shift (< thr_px=0.25)
		sh[8] = [0.16, -0.15]
		mjd = np.concatenate([
			60000.0 + np.arange(8, dtype=np.float64) * (200.0 / 86400.0),
			60000.16 + np.arange(8, dtype=np.float64) * (200.0 / 86400.0),
		])
		sh_fix, fixed = _refine_shift_outliers_from_s1(flux, bkg, base, sh, np.ones(T, dtype=bool), np.arange(6), mjd)
		self.assertIn(8, fixed)
		self.assertLess(float(np.hypot(sh_fix[8, 0], sh_fix[8, 1])), 0.05)


if __name__ == '__main__':
	unittest.main()

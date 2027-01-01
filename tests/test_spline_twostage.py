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

	def test_voronoi_star_weights_splits_crowded_stars_and_caps_diffuse_host(self):
		from tessreduce.delta_function_fitting import build_voronoi_star_weights

		ny, nx = 64, 64
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		ref = np.full((ny, nx), 100.0, dtype=np.float64)
		# Two touching sharp stars (6 px apart -> connected above 3*sig_r)
		s1 = 6500.0 * np.exp(-0.5 * ((xx - 16.0) ** 2 + (yy - 20.0) ** 2) / (0.95 ** 2))
		s2 = 6500.0 * np.exp(-0.5 * ((xx - 22.0) ** 2 + (yy - 20.0) ** 2) / (0.95 ** 2))
		# One isolated identical star for reference weight comparison
		s_iso = 6500.0 * np.exp(-0.5 * ((xx - 48.0) ** 2 + (yy - 20.0) ** 2) / (0.95 ** 2))
		# Extended smooth galaxy disk near (20, 46)
		gal = 1800.0 * np.exp(-0.5 * ((xx - 20.0) ** 2 + (yy - 46.0) ** 2) / (4.8 ** 2))
		rng = np.random.default_rng(8101)
		ref += s1 + s2 + s_iso + gal + rng.normal(0.0, 1.0, (ny, nx))

		mask = np.zeros((ny, nx), dtype=int)
		mask[10, 10] = 2  # saturated bit
		ref[10, 10] = 5000.0
		mask[:, 40] = 4   # strap bit
		ref[35, 40] = 3000.0

		fit_pix, w_vor, _, _ = build_voronoi_star_weights(
			ref, mask=mask, target_xy=(32.0, 32.0), target_radius=6.0,
			star_cap_px=4500.0, star_budget_mult=1.5,
		)
		self.assertFalse(bool(fit_pix[10, 10]))
		self.assertFalse(bool(fit_pix[35, 40]))
		self.assertFalse(bool(fit_pix[32, 32]))
		# Voronoi split gives each touching star nearly the same peak weight as the isolated twin
		assert_allclose(w_vor[20, 16], w_vor[20, 48], rtol=0.15)
		# Extended diffuse galaxy has no sharp stellar peaks so its 400-px footprint is capped as 1 source
		self.assertLess(w_vor[46, 20], 0.65 * w_vor[20, 48])

	def test_spatial_eb_kernel_inref_outburst_and_eb_dip_immunity(self):
		from tessreduce.delta_function_fitting import match_kernels, match_kernels_spatial_eb

		rng = np.random.default_rng(8102)
		T, ny, nx = 64, 64, 64
		mjd = 60000.0 + np.linspace(0.0, 5.2, T)
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		stars = [
			(12.2, 14.3, 4200.0), (50.6, 13.8, 4800.0), (14.4, 50.1, 3900.0), (51.2, 49.4, 4600.0),
			(26.1, 13.5, 2800.0), (38.7, 51.2, 3100.0), (13.2, 32.4, 3400.0), (51.8, 31.7, 3600.0),
		]

		def _scene(sig_psf):
			im = np.zeros((ny, nx), dtype=np.float64)
			norm = 2.0 * np.pi * (sig_psf ** 2)
			for sx, sy, flx in stars:
				im += (flx / norm) * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (sig_psf ** 2))
			return im

		# First half has broader PSF (sig=1.18 px), second half has sharper PSF (sig=0.88 px, reference epoch)
		sig_ref = 0.88
		prf9 = _gauss_prf9(sig_ref)
		ref_static = _scene(sig_ref)
		tx, ty = 32, 32
		amp_sn = 320.0
		active = np.arange(T) >= (T // 2)

		ref_with_sn = ref_static.copy()
		ref_with_sn[ty - 4:ty + 5, tx - 4:tx + 5] += amp_sn * prf9

		images = np.empty((T, ny, nx), dtype=np.float64)
		for fi in range(T):
			sig_t = 1.18 if not active[fi] else sig_ref
			images[fi] = _scene(sig_t) + rng.normal(0.0, 0.35, (ny, nx))
			if active[fi]:
				images[fi, ty - 4:ty + 5, tx - 4:tx + 5] += amp_sn * prf9
		flux_nok = images - ref_with_sn[None, :, :]
		# Inject a permanently NaN pixel inside the 9x9 target stamp and an all-NaN bkg frame
		flux_nok_nan = flux_nok.copy()
		flux_nok_nan[:, ty + 2, tx - 2] = np.nan
		bkg_cube = np.full((T, ny, nx), 95.0, dtype=np.float64)
		bkg_cube[5] = np.nan
		mask = np.zeros((ny, nx), dtype=int)
		fit_classic = (ref_with_sn > 20.0) & (np.hypot(xx - tx, yy - ty) > 6.0)

		d_old, _, _ = match_kernels(images, ref_with_sn, fit_classic, size=5, conserve=True)
		d_new, k_new, _, dR_new = match_kernels_spatial_eb(
			flux_nok, ref_with_sn, bkg=bkg_cube, mask=mask, mjd=mjd, target_xy=(float(tx), float(ty)), prf_9x9=prf9,
		)
		_, _, _, dR_nanstamp = match_kernels_spatial_eb(
			flux_nok_nan, ref_with_sn, bkg=bkg_cube, mask=mask, mjd=mjd, target_xy=(float(tx), float(ty)), prf_9x9=prf9,
		)

		# Frame 5 had all-NaN bkg but valid flux_nok -> output and kernel must remain finite
		self.assertTrue(np.all(np.isfinite(k_new[5])))
		self.assertTrue(np.all(np.isfinite(d_new[5])))
		# Exact flux conservation on every frame
		assert_allclose(np.sum(k_new, axis=(1, 2)), np.ones(T), rtol=0, atol=1e-11)
		# Strict off-target static-star protection: dR == 0 everywhere outside 9x9 target stamp
		far = np.hypot(xx - tx, yy - ty) > 6.5
		self.assertEqual(float(np.max(np.abs(dR_new[far]))), 0.0)
		self.assertGreater(float(np.sum(dR_new[ty - 4:ty + 5, tx - 4:tx + 5])), 0.90 * amp_sn)
		self.assertGreater(float(np.sum(dR_nanstamp[ty - 4:ty + 5, tx - 4:tx + 5])), 0.85 * amp_sn)

		pinv_p = np.linalg.pinv(np.column_stack([prf9.ravel(), np.ones(81)]))[0]
		lc_old = d_old[:, ty - 4:ty + 5, tx - 4:tx + 5].reshape(T, 81) @ pinv_p
		lc_new = d_new[:, ty - 4:ty + 5, tx - 4:tx + 5].reshape(T, 81) @ pinv_p
		step_old = float(np.median(lc_old[active]) - np.median(lc_old[~active]))
		step_new = float(np.median(lc_new[active]) - np.median(lc_new[~active]))
		# Classic kernel matching loses >10% of the step due to -A_ref * (P * dK) pre-explosion leak;
		# two-step spatial_eb recovers 100% within noise (<1.5%)
		self.assertLess(abs(step_old - amp_sn), 0.35 * amp_sn)
		self.assertGreater(abs(step_old - amp_sn), 8.0)
		self.assertLess(abs(step_new - amp_sn), 0.015 * amp_sn)

		# Periodic 12%-duty-cycle eclipsing binary must NOT trigger false dR outburst subtraction
		ref_eb = ref_static.copy()
		ref_eb[ty - 4:ty + 5, tx - 4:tx + 5] += 1000.0 * prf9
		in_ecl = ((mjd - mjd[0]) % 1.1) < 0.13
		fnok_eb = np.empty((T, ny, nx), dtype=np.float64)
		for fi in range(T):
			fnok_eb[fi] = (_scene(1.05 if (fi % 2 == 0) else sig_ref) - ref_static) + rng.normal(0.0, 0.35, (ny, nx))
			if in_ecl[fi]:
				fnok_eb[fi, ty - 4:ty + 5, tx - 4:tx + 5] -= 350.0 * prf9
		_, _, _, dR_eb = match_kernels_spatial_eb(
			fnok_eb, ref_eb, mask=mask, mjd=mjd, target_xy=(float(tx), float(ty)), prf_9x9=prf9,
		)
		self.assertLess(float(np.sum(dR_eb)), 5.0)

	def test_spatial_eb_offaxis_dipole_immunity_and_tessreduce_mode_dispatch(self):
		from astropy.wcs import WCS
		from tessreduce.delta_function_fitting import match_kernels_spatial_eb

		rng = np.random.default_rng(8103)
		T, ny, nx = 60, 64, 64
		mjd = 60000.0 + np.linspace(0.0, 5.0, T)
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		tx, ty = 24.0, 32.0
		# Local stars around target (24, 32) have zero shift; bright off-axis stars at x=54 have a
		# constant + slowly varying shift dipole dx(x, t) = a(t) * max(x - tx, 0)/(0.5*nx) (AT 2020ghq analog,
		# also testing non-zero time-mean spatial gradient preservation!).
		stars = [
			(12.0, 14.0, 3500.0), (12.0, 50.0, 3500.0), (24.0, 14.0, 4200.0), (24.0, 50.0, 4200.0),
			(14.0, 32.0, 3800.0), (34.0, 20.0, 3600.0), (34.0, 44.0, 3600.0),
			(54.0, 14.0, 16000.0), (54.0, 50.0, 15000.0), (54.0, 32.0, 14000.0),
			(24.0, 33.5, 2600.0),  # close static neighbour 1.5 px from target (24, 32)
		]
		sig0 = 1.05
		norm = 2.0 * np.pi * (sig0 ** 2)
		ref = np.full((ny, nx), 80.0, dtype=np.float64) + rng.normal(0.0, 0.25, (ny, nx))
		for sx, sy, flx in stars:
			ref += (flx / norm) * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (sig0 ** 2))

		# Non-zero constant offset + slow drift in linear spatial shift dx(x, t) = a(t) * (x - tx)/(0.5*nx)
		amp_t = 0.14 + 0.05 * np.cos(np.linspace(0.0, np.pi, T))
		flux_nok = np.empty((T, ny, nx), dtype=np.float64)
		for fi in range(T):
			im = np.full((ny, nx), 80.0, dtype=np.float64)
			for sx, sy, flx in stars:
				dx_s = amp_t[fi] * ((sx - tx) / (0.5 * nx))
				im += (flx / norm) * np.exp(-0.5 * ((xx - (sx + dx_s)) ** 2 + (yy - sy) ** 2) / (sig0 ** 2))
			flux_nok[fi] = (im - ref) + rng.normal(0.0, 0.2, (ny, nx))

		d_s0, _, _, _ = match_kernels_spatial_eb(
			flux_nok, ref, mjd=mjd, target_xy=(tx, ty), spatial_order=0,
		)
		d_s1, _, _, _ = match_kernels_spatial_eb(
			flux_nok, ref, mjd=mjd, target_xy=(tx, ty), spatial_order=1,
		)
		rms_s0 = float(np.sqrt(np.mean(d_s0[:, 31:36, 22:27] ** 2)))
		rms_s1 = float(np.sqrt(np.mean(d_s1[:, 31:36, 22:27] ** 2)))
		self.assertLess(rms_s1, 0.35 * rms_s0)

		# Edge cases: short sequence T=12 and target 2.5 px from cutout edge
		d_short, k_short, _, dr_edge = match_kernels_spatial_eb(
			flux_nok[:12], ref, mjd=mjd[:12], target_xy=(2.5, 32.0), spatial_order=1,
		)
		assert_allclose(np.sum(k_short, axis=(1, 2)), np.ones(12), rtol=0, atol=1e-11)
		self.assertTrue(np.all(np.isfinite(d_short)))
		self.assertEqual(float(np.sum(dr_edge)), 0.0)

		# Verify tessreduce.kernel_matching mode='auto', mode='classic', and diff=False preservation
		wcs = WCS(naxis=2)
		wcs.wcs.crpix = [33.0, 33.0]
		wcs.wcs.cdelt = [-0.0058, 0.0058]
		wcs.wcs.crval = [150.0, -30.0]
		wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
		ra0, dec0 = [float(np.ravel(v)[0]) for v in wcs.all_pix2world(tx, ty, 0)]

		obj = object.__new__(tr.tessreduce)
		obj.ra, obj.dec, obj.wcs = ra0, dec0, wcs
		obj.ref = ref.copy()
		obj.flux = flux_nok.copy()
		obj.mjd = mjd.copy()
		obj.bkg = np.full((T, ny, nx), 80.0)
		obj.mask = np.where(ref > 95.0, 1, 0)
		obj.shift = np.zeros((T, 2))
		obj.camera = obj.ccd = obj.sector = None
		obj.gpu = False
		obj._kernel_size = 5
		obj._kernel_smooth = 1
		obj._kernel_min_ref = 0
		obj._kernel_radius = None
		obj._kernel_ridge = 0.0
		obj._kernel_conserve = True
		obj._kernel_mode = 'auto'
		obj._bkg_method = 'spline'

		obj.kernel_matching(diff=True)
		assert_allclose(obj.flux, d_s1, rtol=1e-12, atol=1e-12)

		obj.flux = flux_nok + ref[None, :, :]
		obj.kernel_matching(diff=False)
		assert_allclose(obj.flux, d_s1 + ref[None, :, :], rtol=1e-12, atol=1e-12)

		obj.flux = flux_nok.copy()
		obj.kernel_matching(diff=True, mode='classic')
		self.assertEqual(float(np.sum(obj._kernel_ref_outburst)), 0.0)

	def test_rolling_2d_woodbury_exact_parity_mound_recovery_and_q5_null(self):
		from scipy.linalg import cho_factor, cho_solve
		from tessreduce.spline_background import (
			_rolling_2d_spline_geom,
			_solve_rolling_2d_woodbury_frame,
			fit_stage2_rolling_2d_spline,
		)

		rng = np.random.default_rng(9101)
		ny, nx = 45, 48
		geom = _rolling_2d_spline_geom(ny, nx, 6500, 20000, 3, 5000)
		_, _, P_pen, Phi, blocks, min_d2 = geom
		self.assertGreaterEqual(min_d2, 25.0 - 1e-7)

		w_2d = rng.uniform(0.2, 1.4, (ny, nx))
		w_2d[10:15, 18:23] = 0.0
		w_2d[:2, :] = 0.0
		r_2d = rng.normal(0.0, 3.0, (ny, nx))
		wr_2d = w_2d * r_2d
		f_wb = _solve_rolling_2d_woodbury_frame(wr_2d, w_2d, geom).ravel()

		f_dir = np.empty(ny * nx, dtype=np.float64)
		w_flat = w_2d.ravel()
		wr_flat = wr_2d.ravel()
		for E_idx, D_idx in blocks:
			w_m = w_flat.copy()
			wr_m = wr_flat.copy()
			w_m[D_idx] = 0.0
			wr_m[D_idx] = 0.0
			Hm = Phi.T @ (w_m[:, None] * Phi) + P_pen
			am = cho_solve(cho_factor(Hm, lower=True), Phi.T @ wr_m)
			f_dir[E_idx] = Phi[E_idx] @ am
		assert_allclose(f_wb, f_dir, rtol=1e-11, atol=1e-11)

		# Rolling 2D mound suppression + blind Q5 preservation + white-noise/PRNU NULL
		T, ny2, nx2 = 20, 64, 64
		yy, xx = np.mgrid[:ny2, :nx2].astype(np.float64)
		mjd = 59000.0 + np.arange(T, dtype=np.float64) * 0.0208
		sig = 1.0
		sig2 = np.full((T, ny2, nx2), sig * sig, dtype=np.float64)
		bad = np.zeros((T, ny2, nx2), dtype=bool)
		ok = np.ones((ny2, nx2), dtype=bool)
		ok[:2, :] = False
		ok[-2:, :] = False
		ok[:, :2] = False
		ok[:, -2:] = False
		frames = np.arange(T, dtype=np.int64)

		mound = np.empty((T, ny2, nx2), dtype=np.float64)
		for t in range(T):
			cx_t = 20.0 + 1.2 * t
			cy_t = 22.0 + 0.9 * t
			mound[t] = (
				9.5 * np.exp(-0.5 * (((xx - cx_t) / 11.0) ** 2 + ((yy - cy_t) / 12.0) ** 2))
				- 4.0 * np.exp(-0.5 * (((xx - (60.0 - 0.8 * t)) / 13.0) ** 2 + ((yy - 40.0) / 14.0) ** 2))
			)
		noise = rng.normal(0.0, sig, (T, ny2, nx2))
		R_clean = mound + noise
		B_r2, d_r2 = fit_stage2_rolling_2d_spline(R_clean, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		self.assertGreaterEqual(d_r2['min_d2'], 25.0)
		self.assertGreaterEqual(d_r2['n_active_frames'], 15)
		rms_pre = float(np.sqrt(np.mean(mound[:, ok] ** 2)))
		rms_post = float(np.sqrt(np.mean((mound - B_r2)[:, ok] ** 2)))
		self.assertLess(rms_post, 0.40 * rms_pre)

		prf = _gauss_prf9(0.85)
		bare_ann = _bare_ann_frac(prf)
		R_inj = R_clean.copy()
		R_inj[6:14, 28:37, 28:37] += 200.0 * prf[None, :, :]
		B_inj, _ = fit_stage2_rolling_2d_spline(R_inj, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		qp, qa = _q5_prf_and_ann(R_inj - B_inj, R_clean - B_r2, prf, bare_ann, 32, 32, np.arange(6, 14), 200.0)
		self.assertGreaterEqual(qp, 0.985)
		self.assertLessEqual(qp, 1.015)
		self.assertGreaterEqual(qa, 0.980)

		# Pure white noise + uncorrelated pixel PRNU must stay strictly NULL
		prnu_2d = rng.normal(0.0, 0.25, (ny2, nx2))
		amp_t = np.linspace(0.5, 1.4, T)[:, None, None]
		R_null = rng.normal(0.0, sig, (T, ny2, nx2)) + amp_t * prnu_2d[None, :, :]
		B_null, d_null = fit_stage2_rolling_2d_spline(R_null, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
		self.assertEqual(d_null['n_active_frames'], 0)
		self.assertEqual(float(np.max(np.abs(B_null))), 0.0)

	def test_rts_block_tridiag_and_conv_strap_quiet_pedestal_continuity(self):
		from scipy.linalg import cho_factor, cho_solve
		from tessreduce.spline_background import (
			_proj_spline_batch_cpu,
			_solve_rts_block_tridiag,
			build_separable_2d_spline,
			fit_convolutional_strap_model,
			separable_normal_matrix,
		)

		rng = np.random.default_rng(9102)
		M, R = 18, 3
		A_r = rng.normal(0.0, 1.0, (M, R, R))
		Lam = np.einsum('mij,mkj->mik', A_r, A_r) + 0.15 * np.eye(R)[None, :, :]
		eta = rng.normal(0.0, 2.0, (M, R))
		dt = rng.uniform(0.005, 0.04, M - 1)
		q_rw = 1.7
		g_rts = _solve_rts_block_tridiag(Lam, eta, dt, q_rw)

		K_big = np.zeros((M * R, M * R), dtype=np.float64)
		for m in range(M):
			s = slice(m * R, (m + 1) * R)
			K_big[s, s] += Lam[m]
			if m < M - 1:
				p_m = (1.0 / (q_rw * dt[m])) * np.eye(R)
				s1 = slice((m + 1) * R, (m + 2) * R)
				K_big[s, s] += p_m
				K_big[s1, s1] += p_m
				K_big[s, s1] -= p_m
				K_big[s1, s] -= p_m
		g_dense = np.linalg.solve(K_big, eta.ravel()).reshape(M, R)
		assert_allclose(g_rts, g_dense, rtol=1e-12, atol=1e-12)

		# ConvStrap quiet-reference pedestal zeroing (R1 = 0) across 2 orbits
		T, ny, nx = 40, 40, 44
		strap_0 = np.array([20, 21], dtype=int)
		By, Bx, P_pen = build_separable_2d_spline(ny, nx, knot_step=10.0, lam=25.0)
		w_st = np.ones((ny, nx), dtype=np.float64)
		sat_m = np.zeros((ny, nx), dtype=bool)
		on_ccd = np.ones((ny, nx), dtype=bool)
		cf = cho_factor(separable_normal_matrix(By, Bx, w_st, P_pen), lower=True)

		mjd = np.r_[59000.0 + np.arange(16) * 0.0208, 59013.7 + np.arange(24) * 0.0208]
		sky_1d = np.r_[
			np.full(16, 120.0),
			120.0 + 3200.0 * np.exp(-0.5 * ((np.arange(24) - 12.0) / 5.5) ** 2),
		]
		q_idx = np.arange(12, dtype=int)
		ds = np.arange(-5, 6, dtype=np.float64)
		eps_true = np.zeros((T, nx), dtype=np.float64)
		for t in range(T):
			sh_t = 0.40 if t < 16 else (-0.45 + 0.80 * (t - 16) / 23.0)
			kt = np.exp(-0.5 * ((ds - sh_t) / 0.90) ** 2)
			kt /= np.sum(kt)
			for c0 in strap_0:
				for ti, d in enumerate(range(-5, 6)):
					eps_true[t, c0 + d] += kt[ti] * 0.05
		# Add constant-count zodiacal strap core offset (+1.2 counts = +0.01 * 120) across all frames
		D_work = sky_1d[:, None, None] * (1.0 + eps_true[:, None, :]) + rng.normal(0.0, 0.4, (T, ny, nx))
		D_work[:, :, strap_0] += 1.2
		A_cur = np.repeat(cho_solve(cf, _proj_spline_batch_cpu(By, Bx, np.ones((1, ny, nx)))[0])[None, :], T, axis=0) * sky_1d[:, None]
		eps_hat, sd = fit_convolutional_strap_model(
			D_work, A_cur, By, Bx, sky_1d, mjd, np.ones(T, dtype=bool),
			strap_0, w_st, sat_m, on_ccd, None, 0.4, q_idx=q_idx,
		)
		self.assertGreater(sd['quiet_pedestal_max_counts'], 0.5)
		res_q = D_work[q_idx][:, :, strap_0] - sky_1d[q_idx, None, None] * (1.0 + eps_hat[q_idx][:, None, strap_0])
		self.assertLess(abs(float(np.median(res_q))), 0.15)

	def test_stage2_orbit_svd_short_30min_episode_and_uncorrelated_rejection(self):
		from tessreduce.spline_background import fit_stage2_orbit_svd

		rng = np.random.default_rng(9103)
		T, ny, nx = 20, 64, 64
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		# Two 10-frame (<16 frames, K2a) 30-min FFI glare runs separated by 13.7 d
		mjd = np.r_[59000.0 + np.arange(10) * 0.0208, 59013.7 + np.arange(10) * 0.0208]
		sky_ramp = np.linspace(220.0, 2600.0, 10)
		sky_1d = np.r_[sky_ramp, 1.15 * sky_ramp]
		amp_1d = (sky_1d - 200.0) / 2400.0
		wave_2d = 11.0 * np.sin(2.0 * np.pi * xx / 28.0) * np.cos(2.0 * np.pi * yy / 30.0)

		sig = 1.0
		sig2 = np.full((T, ny, nx), sig * sig, dtype=np.float64)
		bad = np.zeros((T, ny, nx), dtype=bool)
		ok = np.ones((ny, nx), dtype=bool)
		ok[:2, :] = False
		ok[-2:, :] = False
		ok[:, :2] = False
		ok[:, -2:] = False
		frames = np.arange(T, dtype=np.int64)

		noise = rng.normal(0.0, sig, (T, ny, nx))
		R_clean = amp_1d[:, None, None] * wave_2d[None, :, :] + noise
		B_orb, d_orb = fit_stage2_orbit_svd(R_clean, sig2, bad, ok, mjd, sky_1d, frames)
		self.assertGreaterEqual(d_orb['n_active_frames'], 12)
		rms_pre = float(np.sqrt(np.mean((amp_1d[:, None, None] * wave_2d[None, :, :])[4:10, ok] ** 2)))
		rms_post = float(np.sqrt(np.mean((amp_1d[:, None, None] * wave_2d[None, :, :] - B_orb)[4:10, ok] ** 2)))
		self.assertLess(rms_post, 0.35 * rms_pre)

		prf = _gauss_prf9(0.85)
		bare_ann = _bare_ann_frac(prf)
		R_inj = R_clean.copy()
		R_inj[4:10, 28:37, 28:37] += 180.0 * prf[None, :, :]
		B_inj, _ = fit_stage2_orbit_svd(R_inj, sig2, bad, ok, mjd, sky_1d, frames)
		qp, _ = _q5_prf_and_ann(R_inj - B_inj, R_clean - B_orb, prf, bare_ann, 32, 32, np.arange(4, 10), 180.0)
		self.assertGreaterEqual(qp, 0.985)
		self.assertLessEqual(qp, 1.015)

		# Uncorrelated 9.0 d (<11.5 d, K2b) runs must NOT cross-pair
		mjd_bad = np.r_[59000.0 + np.arange(10) * 0.0208, 59009.0 + np.arange(10) * 0.0208]
		wave_orth = 11.0 * np.cos(2.0 * np.pi * xx / 19.0) * np.sin(2.0 * np.pi * yy / 17.0)
		R_uncorr = np.r_[
			amp_1d[:10, None, None] * wave_2d[None, :, :],
			amp_1d[10:, None, None] * wave_orth[None, :, :],
		] + rng.normal(0.0, sig, (T, ny, nx))
		B_uncorr, d_uncorr = fit_stage2_orbit_svd(R_uncorr, sig2, bad, ok, mjd_bad, sky_1d, frames)
		self.assertEqual(d_uncorr['n_active_frames'], 0)
		self.assertEqual(float(np.max(np.abs(B_uncorr))), 0.0)

	def test_scalar_rts_1d_and_intra_orbit_svd_single_episode_q5_and_rising_sn(self):
		from tessreduce.spline_background import _solve_scalar_rts_1d, fit_stage2_orbit_svd

		rng = np.random.default_rng(9104)
		# 1. Exact posterior mean & marginal precision parity for _solve_scalar_rts_1d
		M, P = 24, 5
		obs = rng.normal(0.0, 1.0, (M, P))
		prec = rng.uniform(0.2, 4.0, (M, P))
		prec[6, 2] = 0.0  # missing observation frame
		dt = rng.uniform(0.008, 0.03, M - 1)
		q_vec = rng.uniform(0.3, 2.5, P)
		mu_rts, pr_rts = _solve_scalar_rts_1d(obs, prec, dt, q_vec)
		for j in range(P):
			Kj = np.diag(prec[:, j].copy())
			for m in range(M - 1):
				pm = 1.0 / (q_vec[j] * dt[m])
				Kj[m, m] += pm
				Kj[m + 1, m + 1] += pm
				Kj[m, m + 1] -= pm
				Kj[m + 1, m] -= pm
			Cj = np.linalg.inv(Kj)
			mu_ref = Cj @ (prec[:, j] * obs[:, j])
			pr_ref = 1.0 / np.diag(Cj)
			assert_allclose(mu_rts[:, j], mu_ref, rtol=1e-11, atol=1e-11)
			assert_allclose(pr_rts[:, j], pr_ref, rtol=1e-11, atol=1e-11)

		# 2. Single 80-frame (40 hr) glare surge surrounded by quiet shoulders (s20_c12 topology)
		T_tot, ny, nx = 120, 64, 64
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		mjd_full = 59000.0 + np.arange(T_tot) * (30.0 / 1440.0)
		t_rel = (np.arange(T_tot) - 60.0) / 14.0
		sky_full = 100.0 + 9500.0 * np.exp(-0.5 * t_rel * t_rel)
		hi_idx = np.flatnonzero(sky_full > 180.0)
		amp_full = np.maximum(sky_full - 100.0, 0.0) / 9500.0
		wave1 = 10.5 * np.sin(2.0 * np.pi * xx / 18.5) * np.cos(2.0 * np.pi * yy / 22.0)
		wave2 = 4.2 * np.cos(2.0 * np.pi * (xx - 0.5 * yy) / 24.0) * np.tanh(t_rel)[:, None, None]
		glare_true = amp_full[:, None, None] * wave1[None, :, :] + (amp_full[:, None, None] * wave2)

		sig = 0.85
		noise = rng.normal(0.0, sig, (T_tot, ny, nx))
		R_full = glare_true + noise
		sig2_hi = np.full((len(hi_idx), ny, nx), sig * sig, dtype=np.float64)
		bad_hi = np.zeros((len(hi_idx), ny, nx), dtype=bool)
		ok = np.ones((ny, nx), dtype=bool)
		ok[:2, :] = False
		ok[-2:, :] = False
		ok[:, :2] = False
		ok[:, -2:] = False
		loc_f = np.arange(len(hi_idx), dtype=np.int64)

		B_intra, d_intra = fit_stage2_orbit_svd(
			R_full[hi_idx], sig2_hi, bad_hi, ok, mjd_full[hi_idx], sky_full[hi_idx], loc_f,
			donor_ok_2d=ok, full_cube=R_full, full_mjd=mjd_full, full_sky_1d=sky_full,
			full_valid_f=np.ones(T_tot, dtype=bool), hi_global_idx=hi_idx,
		)
		self.assertEqual(d_intra['n_episodes'], 1)
		self.assertGreaterEqual(d_intra['n_intra_frames'], 30)
		pk_loc = np.flatnonzero(sky_full[hi_idx] > 3500.0)
		rms_pre = float(np.sqrt(np.mean(glare_true[hi_idx][pk_loc][:, ok] ** 2)))
		rms_post = float(np.sqrt(np.mean((glare_true[hi_idx][pk_loc] - B_intra[pk_loc])[:, ok] ** 2)))
		self.assertLess(rms_post, 0.35 * rms_pre)

		# 3. Fable T4a: 17-frame (8.5 hr < 9.0 hr guard) peak-glare transient at BOTH high S/N (180)
		# and undetected low per-frame S/N (amp = 12 counts) must have Q5 ~ 1.000
		prf = _gauss_prf9(0.85)
		bare_ann = _bare_ann_frac(prf)
		inj_g = np.arange(52, 69)  # 17 frames centered on peak frame 60
		inj_loc = np.searchsorted(hi_idx, inj_g)
		for amp_t, tol_q in ((180.0, 0.015), (12.0, 0.025)):
			R_inj = R_full.copy()
			R_inj[inj_g, 28:37, 28:37] += amp_t * prf[None, :, :]
			B_inj, _ = fit_stage2_orbit_svd(
				R_inj[hi_idx], sig2_hi, bad_hi, ok, mjd_full[hi_idx], sky_full[hi_idx], loc_f,
				donor_ok_2d=ok, full_cube=R_inj, full_mjd=mjd_full, full_sky_1d=sky_full,
				full_valid_f=np.ones(T_tot, dtype=bool), hi_global_idx=hi_idx,
			)
			qp, qa = _q5_prf_and_ann(
				R_inj[hi_idx] - B_inj, R_full[hi_idx] - B_intra, prf, bare_ann, 32, 32, inj_loc, amp_t,
			)
			self.assertLess(abs(qp - 1.0), tol_q)
			self.assertLess(abs(qa - 1.0), tol_q + 0.01)

		# 3b. Fable I-b: Episode-long (all `hi_idx` frames, spanning > 9.0 hr into `far_use` donors!)
		# faint un-hunted plateau transient at amp = 10 and 30 counts must be masked by SNR-normalized
		# `dog_stk` in `t_flat` and recover Q5_PRF >= 0.980
		for amp_ep in (10.0, 30.0):
			R_ep = R_full.copy()
			R_ep[hi_idx, 36:45, 16:25] += amp_ep * prf[None, :, :]
			B_ep, _ = fit_stage2_orbit_svd(
				R_ep[hi_idx], sig2_hi, bad_hi, ok, mjd_full[hi_idx], sky_full[hi_idx], loc_f,
				donor_ok_2d=ok, full_cube=R_ep, full_mjd=mjd_full, full_sky_1d=sky_full,
				full_valid_f=np.ones(T_tot, dtype=bool), hi_global_idx=hi_idx,
			)
			qp_ep, qa_ep = _q5_prf_and_ann(
				R_ep[hi_idx] - B_ep, R_full[hi_idx] - B_intra, prf, bare_ann, 40, 20, pk_loc, amp_ep,
			)
			self.assertGreaterEqual(qp_ep, 0.980)
			self.assertLessEqual(qp_ep, 1.020)
			self.assertGreaterEqual(qa_ep, 0.970)

		# 4. Fable T4b: Multi-day linearly rising supernova (+25%/day across the 2.5-day window,
		# unmasked in donor_ok_2d) cancelled by bracketing quiet-shoulder linear detrending
		sn_flux_t = 40.0 + 14.0 * (mjd_full - mjd_full[0])  # ~35% rise across 2.5 days
		R_sn = R_full.copy()
		R_sn[:, 18:27, 40:49] += sn_flux_t[:, None, None] * prf[None, :, :]
		B_sn, _ = fit_stage2_orbit_svd(
			R_sn[hi_idx], sig2_hi, bad_hi, ok, mjd_full[hi_idx], sky_full[hi_idx], loc_f,
			donor_ok_2d=ok, full_cube=R_sn, full_mjd=mjd_full, full_sky_1d=sky_full,
			full_valid_f=np.ones(T_tot, dtype=bool), hi_global_idx=hi_idx,
		)
		# Measure peak-glare flux recovery of the rising SN
		A_p = np.column_stack([prf.ravel(), np.ones(81, dtype=np.float64)])
		pinv0 = np.linalg.pinv(A_p)[0]
		ratios_sn = []
		for li in pk_loc:
			gi = int(hi_idx[li])
			dd = (R_sn[gi] - B_sn[li]) - (R_full[gi] - B_intra[li])
			ratios_sn.append(float(pinv0 @ dd[18:27, 40:49].ravel()) / float(sn_flux_t[gi]))
		q5_sn = float(np.median(ratios_sn))
		self.assertGreaterEqual(q5_sn, 0.990)
		self.assertLessEqual(q5_sn, 1.010)

		# 5. Fable T4c: Pure white-noise NULL = 0
		B_null, d_null = fit_stage2_orbit_svd(
			noise[hi_idx], sig2_hi, bad_hi, ok, mjd_full[hi_idx], sky_full[hi_idx], loc_f,
			donor_ok_2d=ok, full_cube=noise, full_mjd=mjd_full, full_sky_1d=sky_full,
			full_valid_f=np.ones(T_tot, dtype=bool), hi_global_idx=hi_idx,
		)
		self.assertEqual(d_null['n_active_frames'], 0)
		self.assertEqual(float(np.max(np.abs(B_null))), 0.0)

	def test_prnu_auto_gain_recovery_and_lag_noise_rejection(self):
		"""Lag-verified `prnu_gain='auto'` recovers 0.55x scaled PRNU while gating shifted or white-noise maps to 0.0."""
		rng = np.random.default_rng(9191)
		T, ny, nx = 28, 48, 48
		sky = np.concatenate([np.full(14, 100.0), np.linspace(600.0, 2200.0, 14)])
		pf_map = rng.normal(0.0, 3.5e-3, (ny, nx))
		pf_map = np.clip(pf_map - np.mean(pf_map), -0.012, 0.012)
		true_gain = 0.55
		flux_raw = sky[:, None, None] * (1.0 + (true_gain * pf_map)[None, :, :]) + rng.normal(0.0, 0.7, (T, ny, nx))
		prf = _gauss_prf9(0.85)
		flux_raw[:, 20:29, 20:29] += 250.0 * prf[None, :, :]
		eflux = np.full((ny, nx), 0.7, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)
		mjd = np.linspace(60000.0, 60004.0, T)

		dc_no, _, b_no, d_no = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
			stage2_refine=False, prnu_flat=None,
		)
		dc_auto, _, _, d_auto = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
			stage2_refine=False, prnu_flat=pf_map, prnu_gain='auto',
		)
		self.assertTrue(d_auto['prnu_flat_applied'])
		alpha_hat = d_auto['prnu_gain_diag']['alpha']
		self.assertGreaterEqual(alpha_hat, 0.45)
		self.assertLessEqual(alpha_hat, 0.68)
		self.assertLessEqual(abs(d_auto['prnu_gain_diag']['beta0']), 0.004)
		sky_m = np.ones((ny, nx), dtype=bool)
		sky_m[18:31, 18:31] = False
		rms_no = float(np.sqrt(np.mean(dc_no[16:, sky_m] ** 2)))
		rms_auto = float(np.sqrt(np.mean(dc_auto[16:, sky_m] ** 2)))
		self.assertLess(rms_auto, 0.35 * rms_no)

		# D2 in-production hot-pixel spike gate: >1.5% spike on a realistic 0.35% flat is zeroed
		pf_spiked = pf_map.copy()
		pf_spiked[7, 7] = 0.040
		dc_sp, _, b_sp, d_sp = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
			stage2_refine=False, prnu_flat=pf_spiked, prnu_gain='auto',
		)
		self.assertTrue(d_sp['prnu_flat_applied'])
		self.assertLess(abs(float(b_sp[27, 7, 7] - b_no[27, 7, 7])), 5.0)

		# E1 non-vacuous off-lag support: 2-px NaN-separated lattice has 0 valid +-1 off-lags and must reject
		pf_sparse = np.where(
			((np.arange(ny)[:, None] % 2) == 0) & ((np.arange(nx)[None, :] % 2) == 0),
			pf_map,
			np.nan,
		)
		dc_chk, _, b_chk, d_chk = fit_spline_strap_background(
			flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
			center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
			stage2_refine=False, prnu_flat=pf_sparse, prnu_gain='auto',
		)
		self.assertFalse(d_chk['prnu_flat_applied'])
		self.assertEqual(d_chk['prnu_gain_diag']['alpha'], 0.0)
		self.assertEqual(d_chk['prnu_gain_diag']['n_valid_off_lags'], 0)
		assert_allclose(dc_chk, dc_no, rtol=0, atol=0)
		assert_allclose(b_chk, b_no, rtol=0, atol=0)

		# Misregistered (+-1 px col/row and +3 px row) and independent white-noise maps must gate cleanly to alpha == 0.0
		for bad_pf, exp_reason in (
			(np.roll(pf_map, 1, axis=1), 'lag_gate_rejected'),
			(np.roll(pf_map, -1, axis=1), 'lag_gate_rejected'),
			(np.roll(pf_map, 1, axis=0), 'lag_gate_rejected'),
			(np.roll(pf_map, -1, axis=0), 'lag_gate_rejected'),
			(np.roll(pf_map, 3, axis=0), 'lag_gate_rejected'),
			(rng.normal(0.0, 3.5e-3, (ny, nx)), 'lag_gate_rejected'),
		):
			dc_bad, _, b_bad, d_bad = fit_spline_strap_background(
				flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
				center_xy=None, center_half=0, enable_hunt=False, texp_seconds=475.2,
				stage2_refine=False, prnu_flat=bad_pf, prnu_gain='auto',
			)
			self.assertFalse(d_bad['prnu_flat_applied'])
			self.assertEqual(d_bad['prnu_gain_diag']['alpha'], 0.0)
			self.assertEqual(d_bad['prnu_gain_diag']['reason'], exp_reason)
			self.assertIsNotNone(d_bad['prnu_gain_diag'].get('best_lag'))
			assert_allclose(dc_bad, dc_no, rtol=0, atol=0)
			assert_allclose(b_bad, b_no, rtol=0, atol=0)

		for bad_gain in ('bad', -0.1, np.nan):
			with self.assertRaises(ValueError):
				fit_spline_strap_background(
					flux_raw, eflux, shifts, mjd, 2, None, None, 0, None,
					prnu_flat=pf_map, prnu_gain=bad_gain,
				)
			with self.assertRaises(ValueError):
				tr.tessreduce(reduce=False, bkg_method='spline', bkg_prnu_gain=bad_gain)

	def test_orthogonal_post_stage2_prnu_no_double_subtraction_and_q5(self):
		"""Post-Stage-2 `gamma_s2` projection avoids double-subtracting OrbitSVD `t_flat` PRNU while keeping |dQ5| < 1e-3."""
		rng = np.random.default_rng(9292)
		T, ny, nx = 110, 56, 56
		mjd = 60000.0 + np.arange(T, dtype=np.float64) * (0.5 / 24.0)
		t_hr = (mjd - mjd[0]) * 24.0
		sky = 100.0 + 3800.0 * np.exp(-0.5 * ((t_hr - 30.0) / 7.5) ** 2)
		pf_map = rng.normal(0.0, 3.2e-3, (ny, nx))
		pf_map -= np.mean(pf_map)
		prf = _gauss_prf9(0.85)
		prf11 = np.zeros((11, 11), dtype=np.float64)
		prf11[1:10, 1:10] = prf

		flux_base = sky[:, None, None] * (1.0 + pf_map[None, :, :]) + rng.normal(0.0, 0.8, (T, ny, nx))
		flux_base[:, 12:21, 12:21] += 400.0 * prf[None, :, :]
		eflux = np.full((ny, nx), 0.8, dtype=np.float64)
		shifts = np.zeros((T, 2), dtype=np.float64)

		kw = dict(
			center_xy=None, center_half=0, enable_hunt=True, texp_seconds=1425.6,
			stage2_refine=True, stage2_mode='radon', stage2_streamline=True,
			stage2_orbit_template=True,
		)
		dc0, _, _, dg0 = fit_spline_strap_background(
			flux_base.copy(), eflux, shifts, mjd, 4, None, None, 0, prf11, prnu_flat=None, **kw,
		)
		dc1, _, _, dg1 = fit_spline_strap_background(
			flux_base.copy(), eflux, shifts, mjd, 4, None, None, 0, prf11,
			prnu_flat=pf_map, prnu_gain='auto', return_prnu_diff=True, **kw,
		)
		self.assertTrue(dg1['prnu_flat_applied'])
		self.assertIn('_prnu_diff_3d', dg1)
		self.assertGreater(dg1['stage2_diag']['orbit_svd']['n_intra_frames'], 15)
		self.assertGreater(dg1['prnu_gain_diag']['gamma_s2_med_hi'], 0.10)

		pk_f = np.flatnonzero(sky > 2500.0)
		sky_m = np.ones((ny, nx), dtype=bool)
		sky_m[10:23, 10:23] = False
		sky_m[30:43, 30:43] = False
		rms0 = float(np.sqrt(np.mean(dc0[pk_f][:, sky_m] ** 2)))
		rms1 = float(np.sqrt(np.mean(dc1[pk_f][:, sky_m] ** 2)))
		self.assertLessEqual(rms1, rms0)

		# 3-frame 200 e-/s peak-glare flare Q5 invariance (|dQ5| < 1e-3)
		pk_i = int(np.argmax(sky))
		inj_frames = [pk_i - 1, pk_i, pk_i + 1]
		flux_inj = flux_base.copy()
		flux_inj[inj_frames, 32:41, 32:41] += 200.0 * prf[None, :, :]
		dci0, _, _, _ = fit_spline_strap_background(
			flux_inj.copy(), eflux, shifts, mjd, 4, None, None, 0, prf11, prnu_flat=None, **kw,
		)
		dci1, _, _, _ = fit_spline_strap_background(
			flux_inj.copy(), eflux, shifts, mjd, 4, None, None, 0, prf11, prnu_flat=pf_map, **kw,
		)
		bare_ann = _bare_ann_frac(prf)
		q0_p, _ = _q5_prf_and_ann(dci0, dc0, prf, bare_ann, 36, 36, inj_frames, 200.0)
		q1_p, _ = _q5_prf_and_ann(dci1, dc1, prf, bare_ann, 36, 36, inj_frames, 200.0)
		self.assertGreater(q1_p, 0.96)
		self.assertLess(abs(q1_p - q0_p), 1e-3)

	def test_match_kernels_spatial_eb_fit_flux_nokernel_prevents_host_dipole(self):
		"""Passing `fit_flux_nokernel` decouples the `(dK0, dKx, dKy)` kernel solve from PRNU perturbations."""
		from tessreduce.delta_function_fitting import match_kernels_spatial_eb
		rng = np.random.default_rng(9393)
		T, ny, nx = 40, 48, 48
		yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
		ref = np.zeros((ny, nx), dtype=np.float64)
		stars = [(10.3, 11.2, 6500.0), (36.7, 12.4, 5800.0), (11.6, 37.1, 6100.0), (37.4, 36.5, 5400.0)]
		for sx, sy, amp in stars:
			ref += amp * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (1.05 ** 2)) / (2.0 * np.pi * 1.05 ** 2)
		# Steep vertical host-galaxy gradient across target at (24, 24)
		ref += 9000.0 * np.exp(-0.5 * ((xx - 24.0) ** 2 + (yy - 21.2) ** 2) / (2.1 ** 2))
		mask = (ref > 25.0).astype(int)
		mjd = 60000.0 + np.arange(T, dtype=np.float64) * (10.0 / 1440.0)
		bkg_1d = np.concatenate([np.full(20, 100.0), np.linspace(1200.0, 4000.0, 20)])

		flux_unpert = rng.normal(0.0, 0.6, (T, ny, nx))
		# Perturb star upper/lower wings proportionally to glare (mimicking raw PRNU dipole on star pixels)
		prnu_delta = np.zeros((T, ny, nx), dtype=np.float64)
		g_ramp = (bkg_1d[20:] - 100.0) / 3900.0
		for sx, sy, _ in stars:
			iy, ix = int(round(sy)), int(round(sx))
			prnu_delta[20:, iy - 1, ix - 1:ix + 2] = 28.0 * g_ramp[:, None]
			prnu_delta[20:, iy + 1, ix - 1:ix + 2] = -28.0 * g_ramp[:, None]
		flux_pert = flux_unpert - prnu_delta

		d_clean, k_clean, _, _ = match_kernels_spatial_eb(
			flux_unpert, ref, bkg=bkg_1d, mask=mask, mjd=mjd, target_xy=(24.0, 24.0),
		)
		d_coupled, k_coupled, _, _ = match_kernels_spatial_eb(
			flux_pert, ref, bkg=bkg_1d, mask=mask, mjd=mjd, target_xy=(24.0, 24.0),
		)
		d_decoupled, k_decoupled, _, _ = match_kernels_spatial_eb(
			flux_pert, ref, bkg=bkg_1d, mask=mask, mjd=mjd, target_xy=(24.0, 24.0),
			fit_flux_nokernel=flux_pert + prnu_delta,
		)
		assert_allclose(k_decoupled, k_clean, rtol=0, atol=1e-12)
		self.assertGreater(float(np.max(np.abs(k_coupled - k_clean))), 1e-3)
		tar_coupled = float(np.std(np.sum(d_coupled[:, 23:26, 23:26], axis=(1, 2))))
		tar_decoupled = float(np.std(np.sum(d_decoupled[:, 23:26, 23:26], axis=(1, 2))))
		self.assertLess(tar_decoupled, 0.4 * tar_coupled)

	def test_master_prnu_slicer_coords_collateral_and_cluster_oos(self):
		"""Master PRNU slicer enforces 1-based FFI coordinates, collateral zero-fill, OOS cluster lookup, and API guards."""
		import tempfile
		import warnings
		import tessreduce as tr
		from tessreduce.spline_background import MASTER_PRNU_NO_DATA_I16, slice_master_prnu_cutout

		rng = np.random.default_rng(7711)
		with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(__file__))) as tdir:
			i16_all = rng.integers(-2500, 2500, size=(2048, 2048), dtype=np.int16)
			i16_all[10:15, 20:25] = MASTER_PRNU_NO_DATA_I16
			i16_lco = (i16_all // 2).astype(np.int16)
			i16_lco[10:15, 20:25] = MASTER_PRNU_NO_DATA_I16

			p_main = os.path.join(tdir, 'master_prnu_cam3_ccd2.npz')
			np.savez_compressed(
				p_main,
				prnu_ppm_i16=i16_all,
				scale_ppm=np.float64(1e-6),
				n_donors_u8=np.full((2048, 2048), 8, dtype=np.uint8),
				camera=np.int32(3),
				ccd=np.int32(2),
				donor_sectors=np.array([42, 43, 69], dtype=np.int32),
				donor_cluster_ids=np.array([0, 1, 0], dtype=np.int32),
				cluster_ra_deg=np.array([120.0, 210.0], dtype=np.float64),
				cluster_dec_deg=np.array([-30.0, 15.0], dtype=np.float64),
			)

			# 1. Cutout straddling prescan cols 40..44 (5 cols -> 0.0) and active cols 45..84, rows 11..50
			pf_c, dg_c = slice_master_prnu_cutout(
				3, 2, col_1based=40, row_1based=11, ny=40, nx=45, sector=94, prnu_spec=tdir,
			)
			self.assertEqual(dg_c['status'], 'ok')
			self.assertFalse(dg_c['in_sample'])
			assert_allclose(pf_c[:, :5], 0.0, rtol=0, atol=0)
			exp_act = np.where(i16_all[10:50, 0:40] != MASTER_PRNU_NO_DATA_I16, i16_all[10:50, 0:40] * 1e-6, 0.0)
			assert_allclose(pf_c[:, 5:], exp_act, rtol=0, atol=1e-12)
			self.assertEqual(dg_c['n_covered_pix'], 40 * 40 - 25)

			# 2. Missing row_1based (e.g. _col_offset != 0 with row == 0 and no WCS) must NOT silently slice row 1
			pf_miss, dg_miss = slice_master_prnu_cutout(
				3, 2, col_1based=100, row_1based=0, ny=32, nx=32, sector=None, prnu_spec='auto', prnu_path=tdir,
			)
			self.assertIsNone(pf_miss)
			self.assertEqual(dg_miss['status'], 'missing_ccd_origin')

			# 3. In-sample target sector (S42 -> cluster 0) rejected without LCO file, switches cleanly once LCO exists
			with warnings.catch_warnings(record=True):
				warnings.simplefilter('always')
				pf_in, dg_in = slice_master_prnu_cutout(
					3, 2, col_1based=50, row_1based=20, ny=30, nx=30, sector=42, prnu_spec='auto', prnu_path=tdir,
				)
			self.assertIsNone(pf_in)
			self.assertEqual(dg_in['status'], 'in_sample_donor_rejected')

			p_lco = os.path.join(tdir, 'master_prnu_cam3_ccd2_excl_cluster0.npz')
			np.savez_compressed(
				p_lco,
				prnu_ppm_i16=i16_lco,
				scale_ppm=np.float64(1e-6),
				camera=np.int32(3),
				ccd=np.int32(2),
				donor_sectors=np.array([43], dtype=np.int32),
				donor_cluster_ids=np.array([1], dtype=np.int32),
				excluded_cluster_id=np.int32(0),
				excluded_sectors=np.array([42, 69], dtype=np.int32),
			)
			pf_lco, dg_lco = slice_master_prnu_cutout(
				3, 2, col_1based=50, row_1based=20, ny=30, nx=30, sector=42, prnu_spec='auto', prnu_path=tdir,
			)
			self.assertEqual(dg_lco['status'], 'ok')
			self.assertEqual(dg_lco['excluded_cluster_id'], 0)
			assert_allclose(pf_lco, i16_lco[19:49, 5:35] * 1e-6, rtol=0, atol=1e-12)

			# 3b. Repeat-visit pointing match (non-donor sector whose WCS sits within <=4 deg of cluster 1)
			# must ALSO reject when excl_cluster1.npz is absent (O1 repeat-visit guard)
			from astropy.wcs import WCS
			w_rep = WCS(naxis=2)
			w_rep.wcs.crpix = [1069.0 - 50.0, 1025.0 - 20.0]
			w_rep.wcs.cdelt = [-0.0058, 0.0058]
			w_rep.wcs.crval = [210.4, 15.3]
			w_rep.wcs.ctype = ['RA---TAN', 'DEC--TAN']
			with warnings.catch_warnings(record=True):
				warnings.simplefilter('always')
				pf_rep, dg_rep = slice_master_prnu_cutout(
					3, 2, col_1based=50, row_1based=20, ny=30, nx=30,
					sector=None, wcs=w_rep, prnu_spec='auto', prnu_path=tdir,
				)
			self.assertIsNone(pf_rep)
			self.assertEqual(dg_rep['status'], 'in_sample_donor_rejected')
			self.assertEqual(dg_rep['cluster_id'], 1)
			self.assertTrue(dg_rep['in_sample'])
			self.assertLessEqual(dg_rep['min_cluster_sep_deg'], 4.0)

			# 3c. Fail-closed when target chip center is unresolved (sector=None and wcs=None with cluster manifest)
			with warnings.catch_warnings(record=True):
				warnings.simplefilter('always')
				pf_unres, dg_unres = slice_master_prnu_cutout(
					3, 2, col_1based=50, row_1based=20, ny=30, nx=30,
					sector=None, wcs=None, prnu_spec='auto', prnu_path=tdir,
				)
			self.assertIsNone(pf_unres)
			self.assertEqual(dg_unres['status'], 'cluster_check_unresolved')

			# 3d. _extract_tpf_ccd_origin recovers 1CRV4P / 2CRV4P 1-based FFI coords when lightkurve leaves column=row=0
			from astropy.io import fits
			from types import SimpleNamespace
			h1 = fits.Header()
			h1['1CRV4P'] = 677
			h1['2CRV4P'] = 1386
			mock_tpf = SimpleNamespace(hdu=[SimpleNamespace(header=fits.Header()), SimpleNamespace(header=h1)])
			obj_o = tr.tessreduce(reduce=False)
			obj_o.column = 0
			obj_o.row = 0
			obj_o._extract_tpf_ccd_origin(mock_tpf)
			self.assertEqual(obj_o.column, 677)
			self.assertEqual(obj_o.row, 1386)
			self.assertEqual(obj_o._ccd_origin_source, 'header_1CRV4P')

			# 4. API guards: fixed gain with master flat raises ValueError; explicit missing path raises; wrong cam raises
			with self.assertRaises(ValueError):
				tr.tessreduce(reduce=False, bkg_method='spline', bkg_prnu_flat='auto', bkg_prnu_gain=1.0)
			with self.assertRaises(FileNotFoundError):
				slice_master_prnu_cutout(3, 2, 50, 20, 30, 30, prnu_spec=os.path.join(tdir, 'nonexistent.npz'))
			with self.assertRaises(ValueError):
				slice_master_prnu_cutout(1, 2, 50, 20, 30, 30, prnu_spec=p_main)


if __name__ == '__main__':
	unittest.main()

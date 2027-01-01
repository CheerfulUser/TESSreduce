import numpy as np


def _shifted(reference, size):
	"""Stack of the reference shifted by every (dy, dx) in a size x size box; edges that wrap are set to NaN."""
	h = size // 2
	ny, nx = reference.shape
	out = np.full((size * size, ny, nx), np.nan)
	k = 0
	for dy in range(-h, h + 1):
		for dx in range(-h, h + 1):
			out[k, max(dy, 0):ny + min(dy, 0), max(dx, 0):nx + min(dx, 0)] = \
				reference[max(-dy, 0):ny + min(-dy, 0), max(-dx, 0):nx + min(-dx, 0)]
			k += 1
	return out


def match_kernels(images, reference, fit_pix, size=5, clip=5, weights=None, smooth=1, segments=None, ridge=0.0, conserve=False, use_gpu=False):
	"""
	Delta-function basis kernel matching (Bramich 2008). For each frame the kernel K and a constant b minimise
	sum w (image - reference*K - b)^2 over the fit pixels, which is linear in the size*size kernel values.
	The design matrix is the same for every frame, so all frames are solved together; pixels with a residual
	beyond `clip` sigma in a frame (variable stars, cosmic rays) are rejected and that frame is re-solved.

	Parameters
	----------
	images : array (n, ny, nx)
		Frames aligned to the reference.
	reference : array (ny, nx)
	fit_pix : bool array (ny, nx)
		Pixels that constrain the kernel: stars in the reference, away from the target and the edges.
	size : int
		Kernel width in pixels (odd).
	weights : array (ny, nx), optional
		Pixel weights. The default is uniform: the PSF mismatch is largest on bright stars, which Poisson
		weighting suppresses (on SN 2020kyx S25 it left the orbit-2 star residuals unchanged).
	smooth : int, optional
		Running-median window (frames, odd) applied to the fitted kernel values and background along the
		frame sequence, within each segment: the PSF changes on timescales of hours (jitter regime, orbit
		start), so the per-frame kernels can be averaged against their noise without losing a step. 1 = none.
	segments : int array (n,), optional
		Segment label per frame (e.g. orbits); the smoothing never crosses a boundary.
	ridge : float, optional
		Ridge toward the identity kernel (delta at the centre, free background), as a fraction of the median
		diagonal of the normal matrix: the kernel only departs from 'no change' where the pixels demand it, which
		limits the noise a per-frame 25-parameter fit injects. 0 = none.
	conserve : bool, optional
		Constrain the kernel sum to 1 (flux conservation, the Alard & Lupton convention with no photometric
		scaling): TESS has no transparency changes, so a kernel sum != 1 is the field-mean of per-star
		phase-dependent resampling errors (SN 2020ftl: 0.995), and scaling the static light at the target by it
		puts a slow residual into the difference (host-dominated SN 2020fqv). The default is False.

	Returns
	-------
	diff : array (n, ny, nx)
		image - reference*K - b.
	kernels : array (n, size, size)
	bkg : array (n,)
	"""
	if use_gpu:
		from .gpu_backend import gpu_available, gpu_match_kernels
		if gpu_available():
			return gpu_match_kernels(images, reference, fit_pix, size=size, clip=clip, weights=weights,
									 smooth=smooth, segments=segments, ridge=ridge, conserve=conserve)
	images = np.asarray(images, dtype=float)
	B = _shifted(reference, size)
	pix = fit_pix & np.all(np.isfinite(B), axis=0) & np.isfinite(reference)
	if weights is None:
		weights = np.ones_like(reference)
	sw = np.sqrt(weights[pix])
	A = np.column_stack([B[:, pix].T, np.ones(pix.sum())])
	Aw = A * sw[:, None]
	Y = images[:, pix].T
	n = len(images)
	if ridge and ridge > 0:
		# augmented rows: sqrt(lam) (K - delta) = 0 for the kernel columns, nothing on the background column
		lam = ridge * np.median(np.einsum('pi,pi->i', Aw, Aw)[:-1])
		R = np.zeros((size * size, A.shape[1]))
		R[np.arange(size * size), np.arange(size * size)] = np.sqrt(lam)
		delta = np.zeros(size * size)
		delta[(size * size) // 2] = np.sqrt(lam)
		Aw = np.vstack([Aw, R])
		Y = np.vstack([Y, np.repeat(delta[:, None], n, axis=1)])
		sw = np.r_[sw, np.ones(size * size)]
		pad = size * size
	else:
		pad = 0
	if conserve:
		# heavy equality row: sum of the kernel values = 1
		w_sum = 1e3 * np.sqrt(np.median(np.einsum('pi,pi->i', Aw[:Aw.shape[0] - pad], Aw[:Aw.shape[0] - pad])[:-1]))
		row = np.zeros(A.shape[1]); row[:-1] = w_sum
		Aw = np.vstack([Aw, row]); Y = np.vstack([Y, np.full((1, n), w_sum)]); sw = np.r_[sw, 1.0]; pad += 1
	coef = np.full((n, A.shape[1]), np.nan)
	good = np.all(np.isfinite(Y), axis=0)
	if good.any():
		coef[good] = np.linalg.lstsq(Aw, Y[:, good] * sw[:, None], rcond=None)[0].T
	for i in np.where(~good)[0]:
		ok = np.isfinite(Y[:, i])
		if ok.sum() - pad > 3 * A.shape[1]:
			coef[i] = np.linalg.lstsq(Aw[ok], Y[ok, i] * sw[ok], rcond=None)[0]
	# one clipping pass, frame by frame, only for frames with outlying fit pixels (augmented rows never clipped)
	npx = Y.shape[0] - pad
	res = (Y[:npx] - A @ np.nan_to_num(coef).T) * sw[:npx, None]
	sig = 1.4826 * np.nanmedian(np.abs(res), axis=0)
	bad = np.abs(res) > clip * sig
	bad = np.vstack([bad, np.zeros((pad, n), bool)])
	for i in np.where(bad.any(axis=0) & np.isfinite(coef).all(axis=1))[0]:
		ok = np.isfinite(Y[:, i]) & ~bad[:, i]
		if ok.sum() - pad > 3 * A.shape[1]:
			coef[i] = np.linalg.lstsq(Aw[ok], Y[ok, i] * sw[ok], rcond=None)[0]
	if smooth and smooth > 1:
		from scipy.ndimage import median_filter
		seg = np.zeros(n, int) if segments is None else np.asarray(segments)
		for lab in np.unique(seg):
			idx = np.flatnonzero(seg == lab)
			ok = np.isfinite(coef[idx]).all(axis=1)
			if ok.sum() > smooth:
				sub = coef[idx[ok]]
				coef[idx[ok]] = median_filter(sub, size=(min(smooth, ok.sum()) | 1, 1), mode='nearest')
	kernels = coef[:, :-1].reshape(n, size, size)
	bkg = coef[:, -1]
	# shifts that run off the edge reuse the unshifted reference there
	Bf = np.where(np.isfinite(B), B, np.nan_to_num(reference))
	template = np.einsum('nk,kyx->nyx', np.nan_to_num(coef[:, :-1]), Bf) + np.nan_to_num(bkg)[:, None, None]
	diff = images - template
	diff[~np.isfinite(coef).all(axis=1)] = np.nan
	return diff, kernels, bkg


def build_voronoi_star_weights(
	reference, mask=None, target_xy=None, size=5, target_radius=6.0,
	min_ref=0.0, radius=None, star_cap_px=4500.0, star_budget_mult=3.5,
):
	"""Select unsaturated off-target reference source pixels and compute per-pixel weights
	with a smooth bright-pixel cap and point-peak Voronoi footprint budgeting."""
	from scipy.ndimage import find_objects, gaussian_filter, label, maximum_filter, median_filter

	ref = np.asarray(reference, dtype=np.float64)
	ny, nx = ref.shape
	h = size // 2
	mask2d = np.zeros((ny, nx), dtype=int) if mask is None else np.asarray(mask, dtype=int)
	if mask2d.ndim == 3:
		mask2d = mask2d[0]

	med_r = float(np.nanmedian(ref))
	sig_r = max(float(1.4826 * np.nanmedian(np.abs(ref - med_r))), 0.5)
	yy, xx = np.mgrid[:ny, :nx]
	xf = float(target_xy[0]) if target_xy is not None else 0.5 * (nx - 1)
	yf = float(target_xy[1]) if target_xy is not None else 0.5 * (ny - 1)
	dist = np.hypot(xx - xf, yy - yf)

	sat_m = ((mask2d & 2) > 0) | (~np.isfinite(ref))
	strap_m = (mask2d & 4) > 0
	r_pos = np.maximum(np.nan_to_num(ref - med_r, nan=0.0), 0.0)

	fit_pix = (
		(~sat_m) & (~strap_m)
		& (ref > med_r + 3.0 * sig_r)
		& (ref < 8.5e4)
		& (dist > float(target_radius))
		& (yy >= h) & (yy < ny - h) & (xx >= h) & (xx < nx - h)
	)
	if min_ref and float(min_ref) > 0.0:
		fit_pix &= (ref > float(min_ref))
	if radius is not None:
		fit_pix &= (dist <= float(radius))
	if fit_pix.sum() < 60:
		fit_pix = (
			(~sat_m) & (~strap_m) & np.isfinite(ref) & (ref < 8.5e4)
			& (ref > med_r + 2.5 * sig_r)
			& (dist > max(4.0, float(target_radius) - 1.5))
			& (yy >= h) & (yy < ny - h) & (xx >= h) & (xx < nx - h)
		)
		if min_ref and float(min_ref) > 0.0:
			fit_pix &= (ref > float(min_ref))
		if radius is not None:
			fit_pix &= (dist <= float(radius))

	r_smooth = gaussian_filter(r_pos, sigma=2.5)
	w0 = 1.0 / (1.0 + (r_smooth / float(star_cap_px)) ** 2)

	star_seg = (r_pos > 3.0 * sig_r) & (~strap_m) & np.isfinite(ref)
	lbl, n_comp = label(star_seg)
	w_out = w0.copy()
	if n_comp > 0 and star_budget_mult is not None and float(star_budget_mult) > 0.0:
		med5 = median_filter(r_pos, size=5, mode='nearest')
		is_peak = (
			(r_pos == maximum_filter(r_pos, size=5, mode='nearest'))
			& star_seg
			& (~sat_m)
			& (r_pos > 10.0 * sig_r)
			& ((r_pos - med5) > 0.28 * r_pos)
		)
		cell_id = lbl.copy()
		next_id = n_comp + 1
		slices = find_objects(lbl)
		for cid, slc in enumerate(slices, start=1):
			if slc is None:
				continue
			lbl_sub = lbl[slc]
			cm = (lbl_sub == cid)
			pk_sub = cm & is_peak[slc]
			if not np.any(pk_sub):
				continue
			py, px = np.where(pk_sub)
			if len(py) >= 2:
				# Collapse flat-top plateau ties closer than 2.5 px (brightest first)
				r_sub = r_pos[slc]
				order = np.argsort(r_sub[py, px])[::-1]
				keep_y, keep_x = [], []
				for idx_p in order:
					yi, xi = int(py[idx_p]), int(px[idx_p])
					if all((yi - yk) ** 2 + (xi - xk) ** 2 >= 6.25 for yk, xk in zip(keep_y, keep_x)):
						keep_y.append(yi)
						keep_x.append(xi)
				py = np.asarray(keep_y, dtype=int)
				px = np.asarray(keep_x, dtype=int)
			if len(py) >= 2:
				cy, cx = np.where(cm)
				d2 = (cy[:, None] - py[None, :]) ** 2 + (cx[:, None] - px[None, :]) ** 2
				nearest = np.argmin(d2, axis=1)
				cell_sub = cell_id[slc]
				for k in range(len(py)):
					sel = (nearest == k)
					if np.any(sel):
						cell_sub[cy[sel], cx[sel]] = next_id
						next_id += 1

		l_cap = float(star_budget_mult) * (float(star_cap_px) ** 2)
		lev_pix = np.where(fit_pix, w0 * (r_pos ** 2), 0.0)
		comp_lev = np.bincount(cell_id.ravel(), weights=lev_pix.ravel(), minlength=next_id)
		comp_lev[0] = 0.0
		scale_comp = 1.0 / (1.0 + comp_lev / max(l_cap, 1e-6))
		scale_comp[0] = 1.0
		w_out = w0 * scale_comp[cell_id]

	return fit_pix, w_out, med_r, sig_r


def estimate_postkernel_ref_outburst(
	diff_prelim, reference, bkg=None, mjd=None, med_r=None, target_xy=None, prf_9x9=None, kernels_0=None,
):
	"""Estimate positive point-source transient flux present in `reference` at `target_xy`
	from quiet-sky time bins of the preliminary PSF-homogenized difference cube.

	Note: short periodic eclipses (<0.4 d duration) are rejected by the 2nd-lowest 0.75-day
	quiet-bin order statistic; occultations longer than ~0.4 d or targets within 4 px of the
	cutout border are outside this 9x9 estimator's domain.
	"""
	ref = np.asarray(reference, dtype=np.float64)
	T, ny, nx = diff_prelim.shape
	if target_xy is None:
		return np.zeros_like(ref)

	xf, yf = float(target_xy[0]), float(target_xy[1])
	ix, iy = int(np.round(xf)), int(np.round(yf))
	if ix < 4 or ix >= nx - 4 or iy < 4 or iy >= ny - 4:
		return np.zeros_like(ref)

	if med_r is None:
		med_r = float(np.nanmedian(ref))
	if bkg is not None and np.ndim(bkg) == 3:
		sky_1d = np.nanmedian(bkg, axis=(1, 2))
	elif bkg is not None and np.ndim(bkg) == 1 and len(bkg) == T:
		sky_1d = np.asarray(bkg, dtype=np.float64)
	else:
		sky_1d = np.zeros(T, dtype=np.float64)
	sky_fill = float(np.nanmedian(sky_1d)) if np.any(np.isfinite(sky_1d)) else 0.0
	sky_1d = np.where(np.isfinite(sky_1d), sky_1d, sky_fill)

	t_arr = (
		np.arange(T, dtype=np.float64) * (10.0 / 1440.0)
		if mjd is None else np.asarray(mjd, dtype=np.float64)
	)
	stamp_cube = np.asarray(diff_prelim[:, iy - 4:iy + 5, ix - 4:ix + 5], dtype=np.float64)
	n_fin_stamp = np.sum(np.isfinite(stamp_cube), axis=(1, 2))
	valid_f = (n_fin_stamp >= 45) & np.isfinite(t_arr)
	if valid_f.sum() < 24:
		return np.zeros_like(ref)

	sky_med = max(float(np.nanmedian(sky_1d[valid_f])), 10.0)
	sky_mad = max(float(1.4826 * np.nanmedian(np.abs(sky_1d[valid_f] - sky_med))), 2.5)
	quiet_f = valid_f & (sky_1d <= max(450.0, 3.8 * sky_med, sky_med + 7.0 * sky_mad))
	if quiet_f.sum() < 20:
		return np.zeros_like(ref)

	yy9, xx9 = np.mgrid[-4:5, -4:5].astype(np.float64)
	if prf_9x9 is None:
		dx0, dy0 = xf - ix, yf - iy
		p9 = np.exp(-0.5 * ((xx9 - dx0) ** 2 + (yy9 - dy0) ** 2) / (0.92 ** 2))
		P9 = p9 / np.sum(p9)
	else:
		P9 = np.asarray(prf_9x9, dtype=np.float64)
		p_sum = float(np.nansum(P9))
		if not np.isfinite(p_sum) or p_sum <= 1e-12:
			return np.zeros_like(ref)
		P9 = np.nan_to_num(P9, nan=0.0) / p_sum

	stamps_q = stamp_cube[quiet_f].reshape(-1, 81)
	n_q = stamps_q.shape[0]
	bg_design = np.column_stack([np.ones(81), xx9.ravel() / 4.0, yy9.ravel() / 4.0])

	# Convolve P9 with each quiet frame's fitted kernel K_0(t) when available so D_prelim's
	# true -(K_0(t) * P9) profile is matched without bias even across large PSF width changes.
	use_per_frame_k = (
		kernels_0 is not None
		and np.ndim(kernels_0) == 3
		and len(kernels_0) == T
		and kernels_0.shape[1] == kernels_0.shape[2]
	)
	if use_per_frame_k:
		ks = kernels_0.shape[1]
		kh = ks // 2
		p_pad = np.zeros((9 + 2 * kh, 9 + 2 * kh), dtype=np.float64)
		p_pad[kh:kh + 9, kh:kh + 9] = P9
		B_p = np.nan_to_num(_shifted(p_pad, ks)[:, kh:kh + 9, kh:kh + 9], nan=0.0).reshape(ks * ks, 81)
		k_q = np.asarray(kernels_0[quiet_f], dtype=np.float64).reshape(n_q, ks * ks)
		k_ok = np.all(np.isfinite(k_q), axis=1)
		P9_q = np.where(k_ok[:, None], np.nan_to_num(k_q, nan=0.0) @ B_p, P9.ravel()[None, :])
	else:
		P9_q = None

	all_pix_ok = np.all(np.isfinite(stamps_q), axis=0)
	if P9_q is None and np.all(all_pix_ok):
		A_p = np.column_stack([P9.ravel(), bg_design])
		lc_q = stamps_q @ np.linalg.pinv(A_p)[0]
	elif P9_q is None and int(all_pix_ok.sum()) >= 45 and np.all(np.isfinite(stamps_q[:, all_pix_ok])):
		A_p = np.column_stack([P9.ravel()[all_pix_ok], bg_design[all_pix_ok]])
		lc_q = stamps_q[:, all_pix_ok] @ np.linalg.pinv(A_p)[0]
	else:
		lc_q = np.full(n_q, np.nan, dtype=np.float64)
		for qi in range(n_q):
			p_vec = P9_q[qi] if P9_q is not None else P9.ravel()
			ok_p = np.isfinite(stamps_q[qi]) & np.isfinite(p_vec)
			if int(ok_p.sum()) >= 45:
				A_i = np.column_stack([p_vec[ok_p], bg_design[ok_p]])
				lc_q[qi] = float(np.linalg.lstsq(A_i, stamps_q[qi, ok_p], rcond=None)[0][0])

	fin_lc = np.isfinite(lc_q)
	if int(fin_lc.sum()) < 20:
		return np.zeros_like(ref)
	lc_q = lc_q[fin_lc]
	t_q = t_arr[quiet_f][fin_lc]

	dt_q = np.diff(t_q)
	adj = dt_q < 0.20
	if adj.sum() < 10:
		adj = np.ones(len(dt_q), dtype=bool)
	dlc = lc_q[1:][adj] - lc_q[:-1][adj]
	sig_lc_ptp = max(float((1.4826 / np.sqrt(2.0)) * np.median(np.abs(dlc - np.median(dlc)))), 0.25)

	t0 = float(np.min(t_q))
	span_d = float(np.max(t_q)) - t0
	bin_w = min(0.75, max(span_d / 5.0, 0.15)) if span_d < 3.75 else 0.75
	n_cand = max(int(np.ceil(span_d / bin_w)), 1)
	b_meds, b_cnts = [], []
	for bi in range(n_cand):
		sel = (t_q >= t0 + bi * bin_w) & (t_q < t0 + (bi + 1) * bin_w)
		if int(sel.sum()) >= 8:
			b_meds.append(float(np.median(lc_q[sel])))
			b_cnts.append(int(sel.sum()))
	if len(b_meds) < 2:
		return np.zeros_like(ref)

	b_sorted = np.sort(np.asarray(b_meds, dtype=np.float64))
	k_ord = 1 if len(b_sorted) >= 4 else 0
	low_val = float(b_sorted[k_ord])
	sig_bin = 1.2533 * sig_lc_ptp / np.sqrt(max(float(np.median(b_cnts)), 6.0))
	neg_amp = max(-low_val, 0.0)
	if neg_amp <= 5.0 * sig_bin:
		return np.zeros_like(ref)

	bias_corr = 1.45 * sig_bin if k_ord == 1 else 1.65 * sig_bin
	A_ref = max(neg_amp - bias_corr, 0.0)
	dR = np.zeros_like(ref, dtype=np.float64)
	r_pos_stamp = np.maximum(np.nan_to_num(ref[iy - 4:iy + 5, ix - 4:ix + 5] - med_r, nan=0.0), 0.0)
	dR[iy - 4:iy + 5, ix - 4:ix + 5] = np.minimum(A_ref * P9, r_pos_stamp)
	return dR


def _canonical_qr(Aw_mat):
	"""Reduced QR factorization canonicalized to non-negative diagonal entries on R."""
	Q_m, R_m = np.linalg.qr(Aw_mat, mode='reduced')
	signs = np.where(np.diag(R_m) < 0.0, -1.0, 1.0)
	return Q_m * signs[None, :], R_m * signs[:, None]


def _shrink_spatial_eb_state(
	coef, R_qr, sig_f, sky_1d, mjd, shifts, w_pix_sel, ref_sel, xh_sel, yh_sel,
	med_r, n_bg, n_k0, n_kg, wiener_spatial=3.0, extrap_guard=True, n_pcs=2,
):
	"""Empirical-Bayes temporal state regression and Wiener spatial-gradient shrinkage."""
	from scipy.ndimage import median_filter

	T = coef.shape[0]
	valid_c = np.all(np.isfinite(coef), axis=1)
	if valid_c.sum() < 25:
		return np.nan_to_num(coef, nan=0.0)

	Z_all = (R_qr @ np.nan_to_num(coef, nan=0.0).T).T
	Z_k = Z_all[:, n_bg:]

	sky_med = max(float(np.nanmedian(sky_1d[valid_c])), 10.0)
	sky_mad = max(float(1.4826 * np.nanmedian(np.abs(sky_1d[valid_c] - sky_med))), 3.0)
	sig_f_clean = np.where(valid_c & np.isfinite(sig_f) & (sig_f > 0), sig_f, np.nanmedian(sig_f[valid_c]))
	sig_f_q25 = max(float(np.nanpercentile(sig_f_clean[valid_c], 25)), 1e-4)
	rel_frame_var = np.maximum((sig_f_clean / sig_f_q25) ** 2, 1.0)

	clean_ok = valid_c & (sky_1d <= max(600.0, 6.0 * sky_med, sky_med + 10.0 * sky_mad)) & (rel_frame_var <= 6.0)
	if clean_ok.sum() < 30:
		clean_ok = valid_c

	breaks_orb = np.where(np.diff(mjd) > 0.45)[0] + 1
	orb_splits = np.split(np.arange(T), breaks_orb)

	state_cols = [np.ones(T, dtype=np.float64)]
	for seg_idx in orb_splits[1:]:
		if len(seg_idx) >= 15 and clean_ok[seg_idx].sum() >= 8:
			ind_col = np.zeros(T, dtype=np.float64)
			ind_col[seg_idx] = 1.0
			state_cols.append(ind_col)
	if shifts is not None and len(shifts) == T:
		sh = np.asarray(shifts, dtype=np.float64)
		ok_s = np.all(np.isfinite(sh), axis=1)
		if ok_s.any():
			dx = np.where(ok_s, sh[:, 1] - np.nanmedian(sh[ok_s, 1]), 0.0)
			dy = np.where(ok_s, sh[:, 0] - np.nanmedian(sh[ok_s, 0]), 0.0)
			if np.nanstd(dx) > 1e-3 or np.nanstd(dy) > 1e-3:
				state_cols.extend([dx, dy, dx ** 2, dy ** 2, dx * dy])

	quiet_ok = valid_c & (sky_1d <= max(450.0, 3.5 * sky_med, sky_med + 6.0 * sky_mad)) & (rel_frame_var <= 3.5)
	if quiet_ok.sum() < 25:
		quiet_ok = clean_ok
	X_sh = np.column_stack(state_cols)
	W_sh, *_ = np.linalg.lstsq(X_sh[quiet_ok], Z_k[quiet_ok], rcond=None)
	Z_res = Z_k - X_sh @ W_sh
	Zc_q = Z_res[quiet_ok] - np.mean(Z_res[quiet_ok], axis=0, keepdims=True)
	_, _, Vt = np.linalg.svd(Zc_q, full_matrices=False)
	dt = float(np.nanmedian(np.diff(mjd))) if T > 1 else (10.0 / 1440.0)
	if not np.isfinite(dt) or dt <= 0:
		dt = 10.0 / 1440.0
	win = max(int(np.round(0.15 / dt)) | 1, 3)
	for m_idx in range(min(int(n_pcs), Vt.shape[0])):
		vm = Vt[m_idx]
		if vm[int(np.argmax(np.abs(vm)))] < 0.0:
			vm = -vm
		pc = np.nan_to_num(Z_res @ vm, nan=0.0)
		pc_sm = np.zeros(T, dtype=np.float64)
		for seg in orb_splits:
			if len(seg) == 0:
				continue
			qs = quiet_ok[seg]
			p_seg = pc[seg].copy()
			if qs.sum() >= 3 and (~qs).any():
				p_seg[~qs] = np.interp(mjd[seg][~qs], mjd[seg][qs], p_seg[qs])
			pc_sm[seg] = median_filter(p_seg, size=min(win, len(seg)) | 1, mode='nearest')
		state_cols.append(pc_sm)

	X_state = np.column_stack(state_cols)
	fit_ok = clean_ok & np.all(np.isfinite(X_state), axis=1)
	if fit_ok.sum() < X_state.shape[1] + 8:
		return np.nan_to_num(coef, nan=0.0)

	Xs_fit = X_state[fit_ok].copy()
	Xs_all = X_state.copy()
	for j in range(1, X_state.shape[1]):
		mj = float(np.median(Xs_fit[:, j]))
		sj = max(float(np.std(Xs_fit[:, j])), 1e-12)
		Xs_fit[:, j] = (Xs_fit[:, j] - mj) / sj
		Xs_all[:, j] = np.clip((Xs_all[:, j] - mj) / sj, -8.0, 8.0)

	pen = np.r_[0.0, np.full(X_state.shape[1] - 1, 0.05 * len(Xs_fit) / 500.0)]
	W_reg = np.linalg.solve(Xs_fit.T @ Xs_fit + np.diag(pen), Xs_fit.T @ Z_k[fit_ok])
	Z_state = Xs_all @ W_reg

	dZ_cl = np.diff(Z_k[clean_ok], axis=0)
	nu_m = np.maximum(
		0.5 * (1.4826 * np.median(np.abs(dZ_cl - np.median(dZ_cl, axis=0)[None, :]), axis=0)) ** 2,
		1e-10,
	)

	w_sp = None
	if n_kg > 0 and wiener_spatial and float(wiener_spatial) > 0.0:
		eff_ws = float(wiener_spatial)
		if extrap_guard:
			lev_w = w_pix_sel * (np.maximum(ref_sel - med_r, 0.0) ** 2)
			lev_w = lev_w / max(float(np.sum(lev_w)), 1e-12)
			mx = float(np.sum(lev_w * xh_sel))
			my = float(np.sum(lev_w * yh_sel))
			vx = float(np.sum(lev_w * (xh_sel - mx) ** 2)) + 0.02
			vy = float(np.sum(lev_w * (yh_sel - my) ** 2)) + 0.02
			cxy = float(np.sum(lev_w * (xh_sel - mx) * (yh_sel - my)))
			det_c = max(vx * vy - cxy * cxy, 4e-4)
			l_extrap = max((vy * mx * mx - 2.0 * cxy * mx * my + vx * my * my) / det_c, 0.0)
			eff_ws *= (1.0 + 3.0 * l_extrap)
		# Use mean square (not mean-subtracted variance) so constant spatial gradients relative to
		# an end-of-sector reference frame are preserved, and apply w_sp once to Z_eb below.
		ms_st_sp = np.maximum(np.mean(Z_state[clean_ok, n_k0:] ** 2, axis=0) - 0.15 * nu_m[n_k0:], 0.0)
		w_sp = ms_st_sp / (ms_st_sp + eff_ws * nu_m[n_k0:])

	glare_onset = max(500.0, sky_med + 4.0 * sky_mad)
	glare_exc = np.maximum(sky_1d - glare_onset, 0.0) / max(0.4 * glare_onset, 100.0)

	Z_st_full = Z_all.copy()
	Z_st_full[:, n_bg:] = Z_state
	if w_sp is not None:
		Z_st_full[:, n_bg + n_k0:] *= w_sp[None, :]
	C_st = np.linalg.solve(R_qr, Z_st_full.T).T[:, n_bg:]
	C_raw = np.nan_to_num(coef, nan=0.0)[:, n_bg:]
	dC_cl = np.diff(C_raw[clean_ok, :n_k0], axis=0)
	tr_wn_c = max(0.5 * float(np.median(np.sum(dC_cl ** 2, axis=1))), 1e-8) if len(dC_cl) > 5 else 1e-4
	d_res_c = np.where(valid_c[:, None], C_raw[:, :n_k0] - C_st[:, :n_k0], 0.0)
	d_sm_c = np.zeros_like(d_res_c)
	for seg in orb_splits:
		if len(seg) > 0:
			d_sm_c[seg] = median_filter(d_res_c[seg], size=(min(3, len(seg)) | 1, 1), mode='nearest')
	sig2_c = np.sum(d_sm_c ** 2, axis=1)
	tr_t_c = tr_wn_c * (0.40 + 0.60 * rel_frame_var + 2.0 * (glare_exc ** 2))
	alpha_t = np.clip((sig2_c - 0.40 * tr_t_c) / np.maximum(sig2_c + 0.65 * tr_t_c, 1e-12), 0.0, 1.0)
	alpha_t[~valid_c] = 0.0

	Z_eb = alpha_t[:, None] * Z_k + (1.0 - alpha_t[:, None]) * Z_state
	if w_sp is not None:
		Z_eb[:, n_k0:] *= w_sp[None, :]

	Z_out = Z_all.copy()
	Z_out[:, n_bg:] = Z_eb
	return np.linalg.solve(R_qr, Z_out.T).T


def match_kernels_spatial_eb(
	flux_nokernel, reference, bkg=None, mask=None, mjd=None, target_xy=None, shifts=None,
	prf_9x9=None, size=5, target_radius=6.0, min_ref=0.0, radius=None, clip=5.0, smooth=1,
	spatial_order=1, spatial_grad_size=3, star_cap_px=4500.0, star_budget_mult=3.5,
	wiener_spatial=3.0, extrap_guard=True, use_eb_state=True, two_step_static=True,
	chunk=512, fit_flux_nokernel=None, use_gpu=False,
):
	"""Two-step spatially varying flux-conserving delta-function kernel homogenization.

	Fits `K(t; x, y) = K_0(t) + x_hat * dK_x(t) + y_hat * dK_y(t)` centered on `target_xy`
	with `sum(K_0) == 1`, `sum(dK_x) == 0`, `sum(dK_y) == 0`, Voronoi star-footprint weights,
	slow-residual source-pixel rejection, Empirical-Bayes temporal state shrinkage, and
	post-kernel 1-parameter PRF static-reference outburst decomposition.
	"""
	if use_gpu:
		from .gpu_backend import gpu_available, gpu_match_kernels_spatial_eb
		if gpu_available():
			return gpu_match_kernels_spatial_eb(
				flux_nokernel, reference, bkg=bkg, mask=mask, mjd=mjd, target_xy=target_xy,
				shifts=shifts, prf_9x9=prf_9x9, size=size, target_radius=target_radius,
				min_ref=min_ref, radius=radius, clip=clip, smooth=smooth,
				spatial_order=spatial_order, spatial_grad_size=spatial_grad_size,
				star_cap_px=star_cap_px, star_budget_mult=star_budget_mult,
				wiener_spatial=wiener_spatial, extrap_guard=extrap_guard,
				use_eb_state=use_eb_state, two_step_static=two_step_static, chunk=chunk,
				fit_flux_nokernel=fit_flux_nokernel,
			)

	from scipy.ndimage import gaussian_filter, median_filter

	flux_nok = np.asarray(flux_nokernel, dtype=np.float64)
	fit_nok = flux_nok if fit_flux_nokernel is None else np.asarray(fit_flux_nokernel, dtype=np.float64)
	if fit_nok.shape != flux_nok.shape:
		raise ValueError(f'fit_flux_nokernel shape {fit_nok.shape} does not match flux_nokernel shape {flux_nok.shape}')
	ref = np.asarray(reference, dtype=np.float64)
	T, ny, nx = flux_nok.shape
	mask2d = np.zeros((ny, nx), dtype=int) if mask is None else np.asarray(mask, dtype=int)
	if mask2d.ndim == 3:
		mask2d = mask2d[0]
	t_arr = (
		np.arange(T, dtype=np.float64) * (10.0 / 1440.0)
		if mjd is None else np.asarray(mjd, dtype=np.float64)
	)
	if bkg is not None and np.ndim(bkg) == 3:
		sky_1d = np.nanmedian(bkg, axis=(1, 2))
	elif bkg is not None and np.ndim(bkg) == 1 and len(bkg) == T:
		sky_1d = np.asarray(bkg, dtype=np.float64)
	else:
		sky_1d = np.zeros(T, dtype=np.float64)
	sky_fill = float(np.nanmedian(sky_1d)) if np.any(np.isfinite(sky_1d)) else 0.0
	sky_1d = np.where(np.isfinite(sky_1d), sky_1d, sky_fill)

	K_dim = size * size
	h = size // 2
	c_idx = K_dim // 2
	delta_1d = np.zeros(K_dim, dtype=np.float64)
	delta_1d[c_idx] = 1.0

	fit_pix, w_pix, med_r, sig_r = build_voronoi_star_weights(
		ref, mask2d, target_xy=target_xy, size=size, target_radius=target_radius,
		min_ref=min_ref, radius=radius, star_cap_px=star_cap_px, star_budget_mult=star_budget_mult,
	)
	B_ref = _shifted(ref, size)
	pix = fit_pix & np.all(np.isfinite(B_ref), axis=0) & np.isfinite(ref)
	if pix.sum() < 3 * K_dim:
		import warnings
		warnings.warn(
			f'match_kernels_spatial_eb: only {int(pix.sum())} fit pixels (< {3 * K_dim}); '
			'returning identity kernel with sky-pedestal subtraction.'
		)
		k_id = np.repeat(delta_1d.reshape(1, size, size), T, axis=0)
		sky_m0 = np.isfinite(ref) & (np.abs(ref - med_r) <= 2.0 * sig_r) & ((mask2d & 6) == 0)
		b0 = np.nanmedian(flux_nok[:, sky_m0], axis=1) if int(sky_m0.sum()) >= 50 else np.nanmedian(flux_nok, axis=(1, 2))
		valid_f0 = np.any(np.isfinite(flux_nok), axis=(1, 2))
		out0 = flux_nok - np.nan_to_num(b0, nan=0.0)[:, None, None]
		out0[~valid_f0] = np.nan
		k_id[~valid_f0] = np.nan
		b0 = np.where(valid_f0, b0, np.nan)
		return out0, k_id, b0, np.zeros_like(ref)

	yy, xx = np.mgrid[:ny, :nx]
	x0 = float(target_xy[0]) if target_xy is not None else 0.5 * (nx - 1)
	y0 = float(target_xy[1]) if target_xy is not None else 0.5 * (ny - 1)
	xh = (xx - x0) / (0.5 * nx)
	yh = (yy - y0) / (0.5 * ny)

	keep_0 = [k for k in range(K_dim) if k != c_idx]
	gh = spatial_grad_size // 2
	grad_k = []
	if spatial_order >= 1:
		for dy in range(-h, h + 1):
			for dx in range(-h, h + 1):
				k = (dy + h) * size + (dx + h)
				if k != c_idx and abs(dy) <= gh and abs(dx) <= gh:
					grad_k.append(k)
	n_k0 = len(keep_0)
	n_kg = len(grad_k)
	n_bg = 1 if (spatial_order == 0 or n_kg == 0) else 3
	p_tot = n_bg + n_k0 + 2 * n_kg
	if spatial_order >= 1 and pix.sum() < 4 * p_tot:
		grad_k = []
		n_kg = 0
		n_bg = 1
		p_tot = 1 + n_k0

	def _build_design(pix_mask, use_grad):
		R0_p = ref[pix_mask]
		dB0 = B_ref[keep_0][:, pix_mask].T - R0_p[:, None]
		if use_grad and n_kg > 0:
			dBg = B_ref[grad_k][:, pix_mask].T - R0_p[:, None]
			A_mat = np.column_stack([
				np.ones(int(pix_mask.sum()), dtype=np.float64),
				xh[pix_mask], yh[pix_mask], dB0,
				dBg * xh[pix_mask][:, None], dBg * yh[pix_mask][:, None],
			])
		else:
			A_mat = np.column_stack([np.ones(int(pix_mask.sum()), dtype=np.float64), dB0])
		sw_p = np.sqrt(w_pix[pix_mask])
		Aw_mat = A_mat * sw_p[:, None]
		Q_m, R_m = _canonical_qr(Aw_mat)
		return A_mat, Aw_mat, sw_p, Q_m, R_m

	def _solve_design(pix_mask):
		nonlocal grad_k, n_kg, n_bg, p_tot
		A_mat, Aw_mat, sw_p, Q_m, R_m = _build_design(pix_mask, n_kg > 0)
		diag_r = np.abs(np.diag(R_m))
		if n_kg > 0 and (diag_r.size == 0 or float(diag_r.min()) < 1e-8 * max(float(diag_r.max()), 1e-30)):
			grad_k = []
			n_kg = 0
			n_bg = 1
			p_tot = 1 + n_k0
			A_mat, Aw_mat, sw_p, Q_m, R_m = _build_design(pix_mask, False)
			diag_r = np.abs(np.diag(R_m))
		Y_mat = fit_nok[:, pix_mask].T
		c_out = np.full((T, A_mat.shape[1]), np.nan, dtype=np.float64)
		good_f = np.all(np.isfinite(Y_mat), axis=0)
		full_rank = diag_r.size > 0 and float(diag_r.min()) >= 1e-10 * max(float(diag_r.max()), 1e-30)
		if good_f.any():
			Yw_g = Y_mat[:, good_f] * sw_p[:, None]
			if full_rank:
				c_out[good_f] = np.linalg.solve(R_m, Q_m.T @ Yw_g).T
			else:
				c_out[good_f] = np.linalg.lstsq(Aw_mat, Yw_g, rcond=None)[0].T
		for fi in np.where(~good_f)[0]:
			ok_i = np.isfinite(Y_mat[:, fi])
			if ok_i.sum() > 3 * A_mat.shape[1]:
				c_out[fi] = np.linalg.lstsq(Aw_mat[ok_i], Y_mat[ok_i, fi] * sw_p[ok_i], rcond=None)[0]
		return A_mat, Aw_mat, sw_p, Y_mat, Q_m, R_m, c_out

	A, Aw, sw, Y, Q_qr, R_qr, coef = _solve_design(pix)

	valid_0 = np.all(np.isfinite(coef), axis=1)
	if valid_0.sum() >= 30:
		dt_d = float(np.nanmedian(np.diff(t_arr))) if T > 1 else (10.0 / 1440.0)
		if not np.isfinite(dt_d) or dt_d <= 0:
			dt_d = 10.0 / 1440.0
		w_var = max(int(np.round(0.35 / dt_d)) | 1, 5)
		res0 = (Y[:, valid_0] - A @ coef[valid_0].T) * sw[:, None]
		res_slow = median_filter(np.nan_to_num(res0, nan=0.0), size=(1, min(w_var, res0.shape[1]) | 1), mode='nearest')
		slow_rms = np.nanmedian(np.abs(res_slow), axis=1)
		fast_rms = np.maximum(np.nanmedian(np.abs(res0 - res_slow), axis=1), 1e-6)
		ratio_var = np.round(slow_rms / fast_rms, 9)
		med_rat = float(np.median(ratio_var))
		mad_rat = max(float(1.4826 * np.median(np.abs(ratio_var - med_rat))), 0.1)
		var_bad = ratio_var > np.round(med_rat + 5.0 * mad_rat, 9)
		if var_bad.any() and int((~var_bad).sum()) >= 4 * p_tot:
			pix_idx = np.flatnonzero(pix.ravel())
			pix_clean = pix.ravel().copy()
			pix_clean[pix_idx[var_bad]] = False
			pix = pix_clean.reshape(ny, nx)
			A, Aw, sw, Y, Q_qr, R_qr, coef = _solve_design(pix)

	res = (Y - A @ np.nan_to_num(coef, nan=0.0).T) * sw[:, None]
	sig_f = 1.4826 * np.nanmedian(np.abs(res), axis=0)
	bad = np.abs(res) > (float(clip) * sig_f[None, :])
	for fi in np.where(bad.any(axis=0) & np.all(np.isfinite(coef), axis=1))[0]:
		ok_i = np.isfinite(Y[:, fi]) & (~bad[:, fi])
		if ok_i.sum() > 3 * p_tot:
			coef[fi] = np.linalg.lstsq(Aw[ok_i], Y[ok_i, fi] * sw[ok_i], rcond=None)[0]

	valid_c = np.all(np.isfinite(coef), axis=1)
	if use_eb_state and valid_c.sum() >= 25:
		coef_use = _shrink_spatial_eb_state(
			coef, R_qr, sig_f, sky_1d, t_arr, shifts,
			w_pix[pix], ref[pix], xh[pix], yh[pix], med_r,
			n_bg, n_k0, n_kg, wiener_spatial=wiener_spatial, extrap_guard=extrap_guard,
		)
	else:
		coef_use = np.nan_to_num(coef, nan=0.0)

	if smooth and int(smooth) > 1:
		breaks_orb = np.where(np.diff(t_arr) > 0.45)[0] + 1
		for seg in np.split(np.arange(T), breaks_orb):
			ok_s = valid_c[seg]
			if int(ok_s.sum()) > int(smooth):
				win_s = min(int(smooth), int(ok_s.sum())) | 1
				coef_use[seg[ok_s]] = median_filter(coef_use[seg[ok_s]], size=(win_s, 1), mode='nearest')

	dK0 = np.zeros((T, K_dim), dtype=np.float64)
	for j, k in enumerate(keep_0):
		dK0[:, k] = coef_use[:, n_bg + j]
	dK0[:, c_idx] = -np.sum(coef_use[:, n_bg:n_bg + n_k0], axis=1)

	dKx = np.zeros((T, K_dim), dtype=np.float64)
	dKy = np.zeros((T, K_dim), dtype=np.float64)
	if n_kg > 0:
		cx_raw = coef_use[:, n_bg + n_k0:n_bg + n_k0 + n_kg]
		cy_raw = coef_use[:, n_bg + n_k0 + n_kg:n_bg + n_k0 + 2 * n_kg]
		for j, k in enumerate(grad_k):
			dKx[:, k] = cx_raw[:, j]
			dKy[:, k] = cy_raw[:, j]
		dKx[:, c_idx] = -np.sum(cx_raw, axis=1)
		dKy[:, c_idx] = -np.sum(cy_raw, axis=1)

	xh_flat = xh.ravel()
	yh_flat = yh.ravel()
	eff_chunk = max(int(chunk), 64)

	def _apply_to_template(R_base):
		r_p = np.maximum(np.nan_to_num(R_base - med_r, nan=0.0), 0.0)
		snr_p = gaussian_filter(r_p / sig_r, sigma=0.65)
		g_p = np.clip((snr_p - 2.0) / 1.2, 0.0, 1.0)
		Bt = _shifted(g_p * r_p, size)
		Bft_flat = np.where(np.isfinite(Bt), Bt, 0.0).reshape(K_dim, ny * nx)
		sky_m = np.isfinite(R_base) & (g_p == 0.0) & ((mask2d & 6) == 0)
		sky_idx = np.flatnonzero(sky_m.ravel()) if int(sky_m.sum()) >= 100 else None

		out = np.empty((T, ny, nx), dtype=np.float64)
		b_f = np.full(T, np.nan, dtype=np.float64)
		for s0 in range(0, T, eff_chunk):
			s1 = min(T, s0 + eff_chunk)
			mod_c = dK0[s0:s1] @ Bft_flat
			if n_kg > 0:
				mod_c = (
					mod_c
					+ (dKx[s0:s1] @ Bft_flat) * xh_flat[None, :]
					+ (dKy[s0:s1] @ Bft_flat) * yh_flat[None, :]
				)
			rem_c = flux_nok[s0:s1].reshape(s1 - s0, ny * nx) - mod_c
			if sky_idx is not None:
				bc = np.nanmedian(rem_c[:, sky_idx], axis=1)
			else:
				bc = np.nanmedian(rem_c, axis=1)
			b_f[s0:s1] = bc
			out[s0:s1] = (rem_c - np.nan_to_num(bc, nan=0.0)[:, None]).reshape(s1 - s0, ny, nx)
		out[~valid_c] = np.nan
		b_f[~valid_c] = np.nan
		return out, b_f

	kernels_at_target = (delta_1d[None, :] + dK0).reshape(T, size, size)
	kernels_at_target[~valid_c] = np.nan

	D_prelim, b_prelim = _apply_to_template(ref)
	if two_step_static and target_xy is not None:
		dR_var = estimate_postkernel_ref_outburst(
			D_prelim, ref, bkg=sky_1d, mjd=t_arr, med_r=med_r,
			target_xy=target_xy, prf_9x9=prf_9x9, kernels_0=kernels_at_target,
		)
		if np.any(dR_var > 0.0):
			D_final, b_final = _apply_to_template(ref - dR_var)
		else:
			D_final, b_final = D_prelim, b_prelim
	else:
		dR_var = np.zeros_like(ref, dtype=np.float64)
		D_final, b_final = D_prelim, b_prelim

	return D_final, kernels_at_target, b_final, dR_var

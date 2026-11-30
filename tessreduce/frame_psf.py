"""
Per-frame empirical PSF photometry on the unresampled frames.

Two things limit the day-scale stability of stellar light curves from the aligned cube: resampling the
undersampled PRF with a drifting sub-pixel phase biases the fitted flux by a few tenths of a percent (a
function of the shift), and the PSF itself changes with the pointing-jitter regime, which a fixed model PRF
cannot follow. Both are avoided here. The frames are never interpolated: every star is modelled at its
per-frame position p_ref - shift_t. The PSF of every frame is empirical: a 2x-oversampled 11x11 grid of node
values, ePSF_t = PRF_model + delta_t, fitted by weighted linear least squares to all catalogued stars of the
frame with their fluxes held at values fitted once on the reference. Because the shift is common to all
stars, the design matrix of the delta_t fit depends only on the sub-pixel phase of the frame's shift, so
frames are grouped in phase bins and one normal matrix serves each bin. Photometry then fits, per frame, the
target amplitude with that frame's ePSF (plus its first derivatives and a 2nd-order polynomial background),
neighbours in the stamp rendered with the same ePSF and subtracted, pixels weighted by the frame's error
image, all frames solved in one batched call.
"""
import numpy as np
import scipy.sparse as sps
from scipy.ndimage import shift as nd_shift

from . import scene_photom as sp


class EPSFGrid:
	"""
	Oversampled ePSF node grid and the bilinear rendering weights of a star at a sub-pixel offset.

	Parameters
	----------
	prf : TESS_PRF
		Model PRF of the cutout; its pixel-integrated values at the node offsets are the starting ePSF.
	half : float, optional
		Half-size of the grid in pixels. The default is 5.5 (an 11x11 pixel footprint).
	over : int, optional
		Oversampling factor. The default is 2 (23x23 = 529 nodes).
	"""
	def __init__(self, prf, half=5.5, over=2):
		self.step = 1.0 / over
		self.nodes = np.arange(-half, half + 1e-9, self.step)
		self.n = len(self.nodes)
		cent = 6.0
		g = np.zeros((self.n, self.n))
		for iy, v in enumerate(self.nodes):
			for ix, u in enumerate(self.nodes):
				fu, fv = u - np.round(u), v - np.round(v)
				st = prf.locate(cent - fu, cent - fv, (13, 13))
				st = st / np.nansum(st)
				g[iy, ix] = st[int(cent + np.round(v)), int(cent + np.round(u))]
		self.model = g.ravel()

	def weights(self, dx, dy, ny, nx, cy, cx):
		"""Sparse (ny*nx, n*n) bilinear weights of a star at (cx + dx, cy + dy) in an (ny, nx) image."""
		yy, xx = np.mgrid[0:ny, 0:nx]
		u = (xx - cx - dx).ravel()
		v = (yy - cy - dy).ravel()
		fu = (u - self.nodes[0]) / self.step
		fv = (v - self.nodes[0]) / self.step
		iu, iv = np.floor(fu).astype(int), np.floor(fv).astype(int)
		au, av = fu - iu, fv - iv
		ok = (iu >= 0) & (iu < self.n - 1) & (iv >= 0) & (iv < self.n - 1)
		pix = np.flatnonzero(ok)
		rows, cols, vals = [], [], []
		for ddu, ddv, w in ((0, 0, (1 - au) * (1 - av)), (1, 0, au * (1 - av)), (0, 1, (1 - au) * av), (1, 1, au * av)):
			rows.append(pix)
			cols.append((iv[ok] + ddv) * self.n + iu[ok] + ddu)
			vals.append(w[ok])
		return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
							  shape=(ny * nx, self.n * self.n))

	def stamp_weights(self, dx, dy, size):
		"""Weights of a star at offset (dx, dy) from the centre of a size x size stamp."""
		c = (size - 1) / 2
		return self.weights(dx, dy, size, size, c, c)


def _background_basis(ny, nx):
	yy, xx = np.mgrid[0:ny, 0:nx]
	return np.column_stack([np.ones(ny * nx), (xx.ravel() - nx / 2) / nx, (yy.ravel() - ny / 2) / ny])


class FramePSFModel:
	"""
	Per-frame empirical PSF of a reduced cutout and photometry with it on the unresampled frames.

	Parameters
	----------
	tess : tessreduce
		A reduced object (shifts, background, reference, calibration catalogue available).
	mag_fit : float, optional
		Catalogue magnitude limit of the stars that constrain the ePSF. The default is 15.
	ridge : float, optional
		Ridge strength of the per-frame perturbation toward the model PRF, relative to the diagonal of the
		normal matrix. The default is 1.
	phase_bin : float, optional
		Size (px) of the sub-pixel phase bins of the shift. The default is 1/16.
	"""
	def __init__(self, tess, mag_fit=15.0, ridge=1.0, phase_bin=1.0 / 16, verbose=0, fit=True):
		self.tess = tess
		self.ny, self.nx = tess.ref.shape
		self.t = np.asarray(tess.mjd, float)
		self.nfr = len(self.t)
		shift = np.asarray(tess.shift, float).copy()
		shift[~np.isfinite(shift)] = 0
		self.shift = shift
		cat = tess._scene_neighbour_cat()
		if cat is None or len(cat) == 0:
			raise RuntimeError('frame_psf: no catalogue available')
		self.cat_x, self.cat_y, self.cat_mag = cat['x'].values.astype(float), cat['y'].values.astype(float), cat['mag'].values.astype(float)
		col = int(np.clip(tess.column - int(tess.size // 2) + self.nx // 2 + 45, 45, 2090))
		row = int(np.clip(tess.row - int(tess.size // 2) + self.ny // 2 + 1, 10, 2040))
		self.grid = EPSFGrid(sp._prf_cache(tess.camera, tess.ccd, tess.sector, col, row, tess._prf_path))
		# unresampled star frames: raw / qe minus the pass-2 background shifted back to the raw frame
		raw = np.asarray(tess.flux_raw, float) / np.asarray(tess.qe, float)
		bkg = np.asarray(tess.bkg, float)
		self.frames = np.array([raw[i] - nd_shift(np.nan_to_num(bkg[i]), [-shift[i, 0], -shift[i, 1]], mode='nearest', order=3)
								for i in range(self.nfr)])
		bad = np.nansum(np.asarray(tess.flux_raw), axis=(1, 2)) == 0
		self.frames[bad] = np.nan
		err = np.asarray(tess.eflux, float) if getattr(tess, 'eflux', None) is not None else None
		self.err = err / np.asarray(tess.qe, float) if err is not None else None
		self._err_level = float(np.nanmedian(self.err)) if self.err is not None else 1.0
		self.ridge = ridge
		self.phase_bin = phase_bin
		self.verbose = verbose
		self.mag_fit = mag_fit
		bins = np.round(self.shift / self.phase_bin).astype(int)
		keys, inv = np.unique(bins, axis=0, return_inverse=True)
		self.bin_of_frame = np.asarray(inv).ravel()
		self.bin_shift = keys * self.phase_bin
		self.n_bins = len(keys)
		self.fitted = False
		if fit:
			self.fit()

	def fit(self):
		"""Base ePSF and reference amplitudes, then the per-frame perturbations."""
		self._fit_reference_fluxes()
		self._fit_frames()
		self.fitted = True

	def fit_amplitudes(self):
		"""
		Reference amplitudes of all catalogued stars with the model PRF only (one linear solve, ridge toward the
		calibrated catalogue flux): what the direct path renders its neighbours with. Sets F_model and idx.
		"""
		tess = self.tess
		inside = ((self.cat_x > -3) & (self.cat_x < self.nx + 2) & (self.cat_y > -3) & (self.cat_y < self.ny + 2)
				  & np.isfinite(self.cat_mag))
		self.idx = np.flatnonzero(inside)
		zp = float(tess.zp) if np.isfinite(getattr(tess, 'zp', np.nan)) else 20.44
		flux0 = 10 ** (-0.4 * (self.cat_mag[self.idx] - zp))
		ref = np.nan_to_num(np.asarray(tess.ref, float))
		cx, cy = (self.nx - 1) / 2, (self.ny - 1) / 2
		cols = [self.grid.weights(x - cx, y - cy, self.ny, self.nx, cy, cx) @ self.grid.model
				for x, y in zip(self.cat_x[self.idx], self.cat_y[self.idx])]
		A = np.column_stack(cols + [_background_basis(self.ny, self.nx)])
		d = ref.ravel()
		ok = np.isfinite(d)
		scale = np.median(np.maximum(flux0, 1)) ** 2
		lam = np.r_[0.1 * scale / np.maximum(flux0, 1) ** 2, np.zeros(3)]
		N = A[ok].T @ A[ok] + np.diag(lam)
		b = A[ok].T @ d[ok] + lam * np.r_[flux0, np.zeros(3)]
		F = np.linalg.solve(N, b)[:len(self.idx)]
		self.F_model = np.where(np.isfinite(F) & (F > 0), F, flux0)
		return self.F_model

	# ------------------------------------------------------------------ reference fluxes
	def _fit_reference_fluxes(self, n_iter=3):
		"""
		Base ePSF and star amplitudes from the reference image, by alternating linear fits: amplitudes of all
		catalogued stars given the ePSF nodes (ridge toward the calibrated catalogue flux), then the nodes given
		the amplitudes (ridge toward the model PRF samples). Bilinear rendering of an oversampled, undersampled
		PRF is not exact at intermediate sub-pixel phases, so the nodes must be fitted rather than copied from
		the model, otherwise the amplitudes are biased by ~10 %. The per-frame perturbations are relative to this
		base. Fluxes are reported on the scene-photometry scale (the flux inside a 9x9 stamp of the model PRF),
		so they share the field zeropoint: amplitude x rendered 9x9 sum of the base ePSF at phase 0.
		"""
		tess = self.tess
		inside = ((self.cat_x > -3) & (self.cat_x < self.nx + 2) & (self.cat_y > -3) & (self.cat_y < self.ny + 2)
				  & np.isfinite(self.cat_mag))
		self.idx = np.flatnonzero(inside)
		zp = float(tess.zp) if np.isfinite(getattr(tess, 'zp', np.nan)) else 20.44
		flux0 = 10 ** (-0.4 * (self.cat_mag[self.idx] - zp))
		ref = np.nan_to_num(np.asarray(tess.ref, float))
		cx, cy = (self.nx - 1) / 2, (self.ny - 1) / 2
		self.W_ref = [self.grid.weights(x - cx, y - cy, self.ny, self.nx, cy, cx) for x, y in zip(self.cat_x[self.idx], self.cat_y[self.idx])]
		B = _background_basis(self.ny, self.nx)
		d = ref.ravel()
		ok = np.isfinite(d)
		n2 = self.grid.n ** 2
		g = self.grid.model.copy()
		F = flux0.copy()
		scale = np.median(np.maximum(flux0, 1)) ** 2
		lam_f = np.r_[0.1 * scale / np.maximum(flux0, 1) ** 2, np.zeros(3)]
		for _ in range(n_iter):
			A = np.column_stack([w @ g for w in self.W_ref] + [B])
			N = A[ok].T @ A[ok] + np.diag(lam_f)
			b = A[ok].T @ d[ok] + lam_f * np.r_[flux0, np.zeros(3)]
			sol = np.linalg.solve(N, b)
			F = sol[:len(self.idx)]
			F = np.where(np.isfinite(F) & (F > 0), F, flux0)
			c_bkg = sol[len(self.idx):]
			# nodes given the amplitudes: constrained by the stars brighter than mag_fit, with every fainter
			# catalogued star subtracted first (otherwise the nodes absorb the unmodelled faint stars)
			use = self.cat_mag[self.idx] < self.mag_fit
			Ag = sum(F[k] * self.W_ref[k] for k in np.flatnonzero(use)).toarray()
			faint = sum(F[k] * self.W_ref[k] for k in np.flatnonzero(~use))
			d_g = d - (faint @ g if faint is not 0 else 0) - B @ c_bkg
			# pixels carrying bright-star signal above half the typical pixel error (a relative threshold on the
			# maximum keeps only a few hundred core pixels and the node fit collapses)
			signal = (Ag @ g) > 0.5 * self._err_level
			okg = ok & signal
			lam_g = np.full(n2, 0.1 * np.median(np.abs(Ag).sum(axis=0)))
			Ng = Ag[okg].T @ Ag[okg] + np.diag(lam_g)
			bg = Ag[okg].T @ d_g[okg] + lam_g * self.grid.model
			g = np.linalg.solve(Ng, bg)
		self.F = F
		self.base = g
		self.flux_scale = float((self.grid.stamp_weights(0.0, 0.0, 9) @ g).sum())

	# ------------------------------------------------------------------ per-frame ePSF
	def _fit_frames(self):
		"""delta_t for every frame, one normal matrix per sub-pixel phase bin of the shift."""
		n2 = self.grid.n ** 2
		fit = self.idx[self.cat_mag[self.idx] < self.mag_fit]
		fit_k = np.flatnonzero(self.cat_mag[self.idx] < self.mag_fit)
		cx, cy = (self.nx - 1) / 2, (self.ny - 1) / 2
		B = _background_basis(self.ny, self.nx)
		if self.err is not None:
			e = np.nanmedian(self.err, axis=0).ravel()
			e = np.where(np.isfinite(e) & (e > 0), e, np.nanmedian(e))
			w = 1.0 / e ** 2
		else:
			w = np.ones(self.ny * self.nx)
		mask = np.asarray(self.tess.mask)
		mask = mask[0] if mask.ndim == 3 else mask
		w[((mask & 2) > 0).ravel()] = 0
		self.delta = np.full((self.nfr, n2), np.nan)
		self.bkg_coef = np.full((self.nfr, 3), np.nan)
		keys = np.round(self.bin_shift / self.phase_bin).astype(int)
		inv = self.bin_of_frame
		for kb, key in enumerate(keys):
			frames = np.flatnonzero(inv == kb)
			s_bin = key * self.phase_bin
			A = np.zeros((self.ny * self.nx, n2))
			faint = None
			for k in range(len(self.idx)):
				wk = self.grid.weights(self.cat_x[self.idx[k]] - s_bin[1] - cx, self.cat_y[self.idx[k]] - s_bin[0] - cy,
									   self.ny, self.nx, cy, cx)
				if self.cat_mag[self.idx[k]] < self.mag_fit:
					A += self.F[k] * wk.toarray()
				else:
					faint = self.F[k] * wk if faint is None else faint + self.F[k] * wk
			bright = A @ self.base
			static = bright + (faint @ self.base if faint is not None else 0)
			# background of each frame from every usable pixel (static model removed), then the perturbation
			# from the pixels carrying bright-star signal with that background fixed
			sig = bright > 0.5 * self._err_level
			wb = w * sig
			BtW = B.T * w
			NB_inv = np.linalg.inv(BtW @ B)
			MtW = A.T * wb
			lam = np.full(n2, self.ridge * np.median(wb[wb > 0]) * np.median(np.abs(A).sum(axis=0)))
			N = MtW @ A + np.diag(lam)
			try:
				Ninv = np.linalg.inv(N)
			except np.linalg.LinAlgError:
				Ninv = np.linalg.pinv(N)
			X = self.frames[frames].reshape(len(frames), -1) - static[None]
			live = np.isfinite(X).all(axis=1)
			X = np.nan_to_num(X)
			cb = (NB_inv @ (BtW @ X.T)).T                       # (nframes, 3)
			X = X - cb @ B.T
			coef = (Ninv @ (MtW @ X.T)).T
			coef[~live] = np.nan
			cb[~live] = np.nan
			self.delta[frames] = coef
			self.bkg_coef[frames] = cb
			if self.verbose > 1:
				print(f'frame_psf: phase bin {kb + 1}/{len(keys)} ({len(frames)} frames)')

	# ------------------------------------------------------------------ photometry
	def photometry(self, x, y, size=9, poly_order=2, neighbours=True, derivatives=True):
		"""
		Light curve of a source at reference position (x, y): per-frame weighted fit of its amplitude with the
		frame's ePSF on the unresampled frames. Within a phase bin of the shift the rendering weights of the
		target, its derivatives and its neighbours are the same, so they are built once per bin; per frame
		only sparse products with that frame's ePSF and an (npix x m) weighted solve remain.

		Returns
		-------
		flux, e_flux : np.array
			Per-frame flux and error (from the weighted normal matrix).
		"""
		h = size // 2
		poly = np.column_stack(sp.polynomial_columns(size, poly_order))
		near = []
		if neighbours:
			d = np.hypot(self.cat_x[self.idx] - x, self.cat_y[self.idx] - y)
			near = np.flatnonzero((np.abs(self.cat_x[self.idx] - x) <= h + 3) & (np.abs(self.cat_y[self.idx] - y) <= h + 3) & (d >= 1.0))
		flux = np.full(self.nfr, np.nan)
		e_flux = np.full(self.nfr, np.nan)
		eps = 0.01
		for b in np.unique(self.bin_of_frame):
			frames = np.flatnonzero(self.bin_of_frame == b)
			sb = self.bin_shift[b]
			xt, yt = x - sb[1], y - sb[0]
			xi, yi = int(round(xt)), int(round(yt))
			if not (h <= xi < self.nx - h and h <= yi < self.ny - h):
				continue
			dx, dy = xt - xi, yt - yi
			Wt = self.grid.stamp_weights(dx, dy, size)
			Ws = [Wt]
			if derivatives:
				Ws.append((self.grid.stamp_weights(dx + eps, dy, size) - self.grid.stamp_weights(dx - eps, dy, size)) / (2 * eps))
				Ws.append((self.grid.stamp_weights(dx, dy + eps, size) - self.grid.stamp_weights(dx, dy - eps, size)) / (2 * eps))
			Wn = None
			for k in near:
				wk = self.F[k] * self.grid.stamp_weights(self.cat_x[self.idx[k]] - sb[1] - xi, self.cat_y[self.idx[k]] - sb[0] - yi, size)
				Wn = wk if Wn is None else Wn + wk
			for t in frames:
				if not np.isfinite(self.delta[t]).all():
					continue
				d = self.frames[t, yi - h:yi + h + 1, xi - h:xi + h + 1].ravel()
				if not np.isfinite(d).all():
					continue
				e = self.err[t, yi - h:yi + h + 1, xi - h:xi + h + 1].ravel() if self.err is not None else np.ones(size * size)
				if not (np.isfinite(e).all() and (e > 0).all()):
					continue
				epsf = self.base + self.delta[t]
				A = np.column_stack([w @ epsf for w in Ws] + [poly])
				if Wn is not None:
					d = d - Wn @ epsf
				wv = 1.0 / e
				Aw = A * wv[:, None]
				N = Aw.T @ Aw
				try:
					Ninv = np.linalg.inv(N)
				except np.linalg.LinAlgError:
					continue
				c = Ninv @ (Aw.T @ (d * wv))
				flux[t] = c[0] * self.flux_scale
				e_flux[t] = np.sqrt(max(Ninv[0, 0], 0)) * self.flux_scale
		return flux, e_flux

	def direct(self, x, y, size=9, poly_order=2, neighbours=True, derivatives=True, mag_neighbour=19.5, free_neighbours=True):
		"""
		Light curve of a source at reference position (x, y) with the MODEL PRF on the unresampled frames:
		per-frame weighted fit of the PRF placed at p_ref - shift_t (plus first derivatives and a polynomial
		background), catalogued neighbours in the stamp rendered with the model PRF at their per-frame
		positions with their reference-fitted amplitudes (or calibrated catalogue flux when the reference fit
		has not been done). No interpolation of the data, no empirical PSF: the robust path.

		Returns
		-------
		flux, e_flux : np.array
		"""
		h = size // 2
		cent = (size - 1) / 2
		col = int(np.clip(self.tess.column - int(self.tess.size // 2) + int(round(x)) + 45, 45, 2090))
		row = int(np.clip(self.tess.row - int(self.tess.size // 2) + int(round(y)) + 1, 10, 2040))
		prf = sp._prf_cache(self.tess.camera, self.tess.ccd, self.tess.sector, col, row, self.tess._prf_path)
		poly = np.column_stack(sp.polynomial_columns(size, poly_order))
		near = []
		if neighbours:
			if getattr(self, 'F_model', None) is None:
				self.fit_amplitudes()
			pos_in_idx = {k: j for j, k in enumerate(self.idx)}
			d = np.hypot(self.cat_x - x, self.cat_y - y)
			sel = np.flatnonzero((np.abs(self.cat_x - x) <= h + 3) & (np.abs(self.cat_y - y) <= h + 3) & (d >= 1.0)
								 & np.isfinite(self.cat_mag) & (self.cat_mag < mag_neighbour))
			for k in sel:
				if k in pos_in_idx:
					near.append((self.cat_x[k], self.cat_y[k], self.F_model[pos_in_idx[k]]))
		# neighbours inside the stamp get free per-frame amplitudes (as the scene fit does); those in the
		# 3-px margin outside it are subtracted with their reference amplitudes (only their wings enter)
		inside = [n for n in near if abs(n[0] - x) <= h and abs(n[1] - y) <= h] if free_neighbours else []
		fixed = [n for n in near if n not in inside]
		flux = np.full(self.nfr, np.nan)
		e_flux = np.full(self.nfr, np.nan)
		for b in np.unique(self.bin_of_frame):
			frames = np.flatnonzero(self.bin_of_frame == b)
			sb = self.bin_shift[b]
			xt, yt = x - sb[1], y - sb[0]
			xi, yi = int(round(xt)), int(round(yt))
			if not (h <= xi < self.nx - h and h <= yi < self.ny - h):
				continue
			A, _ = sp.build_design_matrix(prf, cent, (xt - xi, yt - yi),
										  [(nx_ - sb[1] - xi, ny_ - sb[0] - yi) for nx_, ny_, _ in inside], size,
										  poly_order=poly_order, include_psf_derivatives=derivatives)
			nb = np.zeros(size * size)
			for nx_, ny_, f in fixed:
				nb += f * sp.prf_column(prf, cent, nx_ - sb[1] - xi, ny_ - sb[0] - yi, size)
			for t in frames:
				d = self.frames[t, yi - h:yi + h + 1, xi - h:xi + h + 1].ravel() - nb
				if not np.isfinite(d).all():
					continue
				e = self.err[t, yi - h:yi + h + 1, xi - h:xi + h + 1].ravel() if self.err is not None else np.ones(size * size)
				if not (np.isfinite(e).all() and (e > 0).all()):
					continue
				wv = 1.0 / e
				Aw = A * wv[:, None]
				N = Aw.T @ Aw
				try:
					Ninv = np.linalg.inv(N)
				except np.linalg.LinAlgError:
					continue
				c = Ninv @ (Aw.T @ (d * wv))
				flux[t] = c[0]
				e_flux[t] = np.sqrt(max(Ninv[0, 0], 0))
		return flux, e_flux

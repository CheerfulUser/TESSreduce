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

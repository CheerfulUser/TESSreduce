"""
Shared scene-modelling PSF photometry engine.

Catalog-agnostic, pure numpy/scipy: builds a linear design matrix (target PSF
column, optional PSF-derivative columns, optional neighbour PSF columns, and a
2D polynomial background surface) at a FIXED sub-pixel position, then solves
for flux either per-frame (calibration star fitting) or for an entire time
series in a single vectorized linear solve (forced/scene photometry).

Because position is fixed, every basis column here is frame-independent, so
the one-shot vectorized solve in `fit_scene_lightcurve` only has to invert one
small (n_columns x n_columns) matrix regardless of how many frames there are.
"""
import os
import warnings
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import minimize, lsq_linear

_PRF_CACHE = {}


def _prf_cache(camera, ccd, sector, col, row, prf_path, bucket=100):
    """Bucketed cache for TESS_PRF objects, keyed on a coarse pixel grid.

    Mirrors the sector-dependent `localdatadir` convention already used
    elsewhere in tessreduce (Sectors1_2_3 vs Sectors4+), and TESSELLATE's
    bucketed-cache approach: one PRF object is built per ~100x100 pixel
    region per (camera, ccd, sector, prf_path), not per star.
    """
    from PRF import TESS_PRF

    col = int(np.clip(col, 45, 2090))
    row = int(np.clip(row, 1, 2040))
    cb = int(np.clip((col // bucket) * bucket + bucket // 2, 45, 2090))
    rb = int(np.clip((row // bucket) * bucket + bucket // 2, 1, 2040))
    subdir = 'Sectors4+' if sector >= 4 else 'Sectors1_2_3'
    if prf_path is not None:
        localdatadir = f'{prf_path}/{subdir}'
    else:
        # without a local PRF directory TESS_PRF lists and fetches the MAST directory for every call, so keep
        # the camera/CCD files in the package cache instead (downloaded once)
        localdatadir = local_prf_dir(sector, camera, ccd)
    key = (camera, ccd, sector, cb, rb, prf_path)
    prf = _PRF_CACHE.get(key)
    if prf is None:
        prf = TESS_PRF(camera, ccd, sector, cb, rb, localdatadir=localdatadir)
        _PRF_CACHE[key] = prf
    return prf


_MAST_PRF = 'https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/'


def local_prf_dir(sector, camera, ccd):
    """Directory usable as TESS_PRF(localdatadir=...) for this sector, holding the MAST PRF files of the
    camera/CCD in the package cache (catalog_tools.cache_dir); downloaded on first use. Returns None if the
    files cannot be fetched, in which case TESS_PRF falls back to reading MAST directly."""
    from .catalog_tools import cache_dir
    subdir = 'Sectors4+' if sector >= 4 else 'Sectors1_2_3'
    root = cache_dir(os.path.join('prf', subdir))
    d = os.path.join(root, f'cam{int(camera)}_ccd{int(ccd)}')
    os.makedirs(d, exist_ok=True)
    if len([f for f in os.listdir(d) if f.endswith('.fits')]) >= 25:
        return root
    try:
        import requests
        from bs4 import BeautifulSoup
        url = _MAST_PRF + ('start_s0004/' if sector >= 4 else 'start_s0001/') + f'cam{int(camera)}_ccd{int(ccd)}/'
        page = requests.get(url, timeout=60).text
        names = [a.get('href') for a in BeautifulSoup(page, 'html.parser').find_all('a')
                 if a.get('href', '').endswith('.fits') and 'phot' not in a.get('href')]
        for name in names:
            path = os.path.join(d, os.path.basename(name))
            if os.path.exists(path):
                continue
            r = requests.get(url + name, timeout=120)
            r.raise_for_status()
            with open(path + '.part', 'wb') as f:
                f.write(r.content)
            os.replace(path + '.part', path)
    except Exception as err:
        warnings.warn(f'could not cache the PRF files locally ({err}); reading them from MAST')
        return None
    return root


def polynomial_columns(stamp_size, order):
    """Linear 2D polynomial background basis, one flattened column per term.

    Uses the same triangular index scheme (i+j <= order) as the existing
    nonlinear `polynomial_surface` in psf_photom.py, so `poly_order` means the
    same thing in both APIs. Evaluated on a fixed, stamp-centered pixel grid
    so the columns never depend on frame. order=0 returns a single all-ones
    column (equivalent to a flat background).
    """
    cent = (stamp_size - 1) / 2.0
    yy, xx = np.mgrid[0:stamp_size, 0:stamp_size]
    xx = (xx - cent).astype(float)
    yy = (yy - cent).astype(float)

    cols = []
    for i in range(order + 1):
        for j in range(order + 1 - i):
            cols.append(((xx ** i) * (yy ** j)).ravel())
    return cols


def prf_column(prf, cent, dx, dy, stamp_size):
    """Evaluate + normalize + flatten the PRF at a fixed sub-pixel offset."""
    npix = stamp_size * stamp_size
    p = prf.locate(cent + dx, cent + dy, (stamp_size, stamp_size))
    s = np.nansum(p)
    return (p / s).ravel() if (np.isfinite(s) and s > 0) else np.zeros(npix)


def prf_derivative_columns(prf, cent, dx, dy, stamp_size, eps=0.01):
    """Finite-difference spatial derivatives of the PRF at a fixed position.

    These absorb the sharp, PSF-shaped residual left by a subpixel-misaligned
    or imperfectly kernel-matched difference-image subtraction near a source
    (often a dipole pattern) -- something a smooth polynomial background
    cannot reproduce. Still frame-independent (position is fixed), so this
    doesn't break the vectorized one-shot solve.
    """
    dpdx = (prf_column(prf, cent, dx + eps, dy, stamp_size)
            - prf_column(prf, cent, dx - eps, dy, stamp_size)) / (2 * eps)
    dpdy = (prf_column(prf, cent, dx, dy + eps, stamp_size)
            - prf_column(prf, cent, dx, dy - eps, stamp_size)) / (2 * eps)
    return dpdx, dpdy


def resampled_target_columns(prf, cent, dxdy, stamp_size, shifts, pad=6, step=0.01, order=5):
    """Target PRF column of every frame as the pipeline's resampling leaves it.

    Frame t was shifted by shifts[t] = [dy, dx] (order-`order` spline, mode 'nearest') before the fixed-position
    fit, so a static star that sits at phase (dx - sx, dy - sy) in the raw frame appears as S(+s)[PRF(phase - s)],
    not as PRF(phase): for the undersampled TESS PRF the fitted amplitude of a constant star changes by up to a few
    per cent with the shift, in a phase-dependent way that one kernel per frame cannot remove (SN 2020ftl S23:
    orbit 1 sits 0.31 px from the orbit-2 reference, static stars step by -2.4..+0.2 %). The column is the forward
    model of that operation with nothing fitted per frame; it equals prf_column at zero shift. Shifts are grouped
    to `step` px so the rendering runs once per distinct shift (~100 per sector).

    Returns (n_frames, stamp_size**2).
    """
    from scipy.ndimage import shift as nd_shift
    big = 2 * pad + stamp_size
    c = (big - 1) / 2
    sl = slice(pad, pad + stamp_size)
    r0 = prf.locate(c + dxdy[0], c + dxdy[1], (big, big))
    r0 = r0 / np.nansum(r0)
    norm = r0[sl, sl].sum()
    sh = np.nan_to_num(np.asarray(shifts, float))
    key = np.round(sh / step).astype(int)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    cols = np.empty((len(uniq), stamp_size * stamp_size))
    for k, u in enumerate(uniq):
        sy, sx = u * step
        r = prf.locate(c + dxdy[0] - sx, c + dxdy[1] - sy, (big, big))
        r = r / np.nansum(r)
        cols[k] = (nd_shift(r, [sy, sx], mode='nearest', order=order)[sl, sl] / norm).ravel()
    return cols[np.asarray(inv).ravel()]


def build_design_matrix(prf, cent, target_dxdy, neighbour_dxdys, stamp_size,
                         poly_order=2, include_psf_derivatives=True,
                         derivatives_for='target'):
    """Stack [target PSF, target PSF-derivatives, neighbour PSFs,
    neighbour PSF-derivatives, polynomial background] into a design matrix.

    Returns (A, column_info) where column_info is a dict describing which
    column index corresponds to what, so callers can locate the target flux
    column, neighbour columns, etc.
    """
    cols = []
    info = {'target': 0, 'neighbours': [], 'derivatives': {}, 'background': []}

    cols.append(prf_column(prf, cent, target_dxdy[0], target_dxdy[1], stamp_size))

    if include_psf_derivatives:
        dpdx, dpdy = prf_derivative_columns(prf, cent, target_dxdy[0], target_dxdy[1], stamp_size)
        info['derivatives']['target'] = (len(cols), len(cols) + 1)
        cols.append(dpdx)
        cols.append(dpdy)

    neighbour_dxdys = neighbour_dxdys or []
    for dx, dy in neighbour_dxdys:
        info['neighbours'].append(len(cols))
        cols.append(prf_column(prf, cent, dx, dy, stamp_size))
        if include_psf_derivatives and derivatives_for == 'all':
            dpdx, dpdy = prf_derivative_columns(prf, cent, dx, dy, stamp_size)
            info['derivatives'][len(info['neighbours']) - 1] = (len(cols), len(cols) + 1)
            cols.append(dpdx)
            cols.append(dpdy)

    bg_cols = polynomial_columns(stamp_size, poly_order)
    info['background'] = list(range(len(cols), len(cols) + len(bg_cols)))
    cols.extend(bg_cols)

    A = np.column_stack(cols)
    return A, info


def fit_scene_position(build_A, data_pix, tol_x, tol_y, x0=(0.0, 0.0)):
    """2-D nonlinear position refinement.

    `build_A(dx, dy)` must return a design matrix for that trial position.
    The objective is the unconstrained linear least-squares residual at each
    trial position -- i.e. we search over position, but flux/background are
    always solved for in closed form at each trial (ported from TESSELLATE's
    `_scene_fit_worker` position-search step, generalized to the polynomial
    background design matrix used here).
    """
    good = np.isfinite(data_pix)

    def _chi2(p):
        dx, dy = p
        A = build_A(dx, dy)
        Ag = A[good]
        if Ag.shape[0] < Ag.shape[1] + 1:
            return np.inf
        sol, *_ = np.linalg.lstsq(Ag, data_pix[good], rcond=None)
        resid = data_pix[good] - Ag @ sol
        return float(np.nansum(resid ** 2))

    if tol_x <= 0 and tol_y <= 0:
        return 0.0, 0.0

    opt = minimize(_chi2, list(x0), method='L-BFGS-B',
                    bounds=[(-tol_x, tol_x), (-tol_y, tol_y)])
    return float(opt.x[0]), float(opt.x[1])


def fit_scene_frame(A, data_pix, flux_bounds=None):
    """Single-frame scene solve.

    Bounded (`scipy.optimize.lsq_linear`) when `flux_bounds` is given
    (calibration use -- constrain each source's flux to a catalog-predicted
    range), otherwise a plain unconstrained `np.linalg.lstsq`. Also returns
    the formal parameter covariance `s2 * inv(A.T@A)` for per-star error
    propagation (ported from TESSELLATE's `_scene_fit_worker`).

    Returns (coeffs, cov, dof).
    """
    good = np.isfinite(data_pix) & np.all(np.isfinite(A), axis=1)
    Ag = A[good]
    dg = data_pix[good]

    if flux_bounds is not None:
        res = lsq_linear(Ag, dg, bounds=flux_bounds, method='trf', max_iter=200)
        coeffs = res.x
    else:
        coeffs, *_ = np.linalg.lstsq(Ag, dg, rcond=None)

    resid = dg - Ag @ coeffs
    dof = max(Ag.shape[0] - Ag.shape[1], 1)
    s2 = float(np.nansum(resid ** 2) / dof)
    cov = s2 * np.linalg.inv(Ag.T @ Ag)
    return coeffs, cov, dof


def render_catalogue_scene(prf, stamp_size, dxdys, weights, pad=3):
    """Catalogue sources rendered through the pixel-integrated PRF at their sub-pixel offsets
    (dx, dy) from the stamp's central pixel, summed with `weights`. Evaluated on a grid `pad` px
    larger on every side so sources just outside the stamp contribute their wings, then cut to the
    stamp. Equivalent to an oversampled scene convolved with the PSF and binned to TESS pixels.
    Returns the flattened stamp."""
    big = stamp_size + 2 * pad
    img = np.zeros(big * big)
    for (dx, dy), w in zip(dxdys, weights):
        img += w * prf_column(prf, (big - 1) / 2.0, dx, dy, big)
    return img.reshape(big, big)[pad:pad + stamp_size, pad:pad + stamp_size].ravel()


def select_neighbours_by_controls(prf, cent, target_dxdy, candidates, stamp_size, stamp_cube,
                                  poly_order=2, include_psf_derivatives=True,
                                  radii=(2.0, 2.75, 3.5), min_sep=1.0, return_score=False, smooth=None):
    """Choose which catalogue neighbours to model, from the data alone.

    Free neighbour columns can deblend a variable source next to the target, but in a
    crowded stamp they also pass the misfit of other sources into the target. The
    choice is scored by the false flux the model produces at empty control positions:
    each control position (on rings of `radii` px around the target, more than `min_sep`
    px from the target and every candidate) gets its own PRF column in the full model;
    nothing is there, so the variance of its fitted flux over time measures the spurious
    flux the model leaks into a point-source column. Neighbours are added greedily while
    the summed control variance decreases. With `smooth` (frames), each control light curve
    is running-median filtered first so only slow, systematic false flux is scored.

    Returns the list of selected (dx, dy) offsets.
    """
    candidates = list(candidates)
    nfr = stamp_cube.shape[0]
    D = np.asarray(stamp_cube, dtype=float).reshape(nfr, -1)
    live = np.any(np.isfinite(D), axis=1)
    good = np.all(np.isfinite(D[live]), axis=0)
    D = D[live][:, good]

    tx, ty = target_dxdy
    half = (stamp_size - 1) / 2.0
    src = np.array([(tx, ty)] + candidates)
    controls = []
    for rad in radii:
        for ang in np.arange(0, 2 * np.pi, np.pi / 6):
            c = (tx + rad * np.cos(ang), ty + rad * np.sin(ang))
            inside = max(abs(c[0]), abs(c[1])) <= half - 0.5
            if inside and np.min(np.hypot(src[:, 0] - c[0], src[:, 1] - c[1])) > min_sep:
                controls.append(c)
    if len(controls) == 0:
        return (candidates, np.inf) if return_score else candidates
    C = np.column_stack([prf_column(prf, cent, c[0], c[1], stamp_size)[good] for c in controls])

    def score(idx, per_control=False):
        A, _ = build_design_matrix(prf, cent, target_dxdy, [candidates[i] for i in idx], stamp_size,
                                   poly_order=poly_order, include_psf_derivatives=include_psf_derivatives)
        # the least-squares amplitude of a control column c appended to A is r.d / r.r with r the part of c
        # orthogonal to the columns of A, so one QR of A serves every control (no lstsq per control)
        Q, _ = np.linalg.qr(A[good])
        R = C - Q @ (Q.T @ C)
        co = (R.T @ D.T) / np.sum(R * R, axis=0)[:, None]
        v = [np.var(slow(c)) for c in co]
        return np.array(v) if per_control else float(np.sum(v))

    def slow(series):
        # score only the slow (systematic) false flux: white noise inflated by a more
        # flexible model would otherwise penalise it for removing a real systematic
        return median_filter(series, smooth, mode='nearest') if (smooth is not None and smooth > 1) else series

    chosen, best = [], score([])
    while True:
        trial = {i: score(chosen + [i]) for i in range(len(candidates)) if i not in chosen}
        if not trial:
            break
        i = min(trial, key=trial.get)
        if trial[i] >= best:
            break
        chosen.append(i)
        best = trial[i]

    # second pass: a genuinely variable neighbour close to the target (e.g. a host nucleus)
    # leaks almost only into the target, so the controls cannot see it. Add a remaining
    # candidate if (1) its own slow light curve varies more than any empty control position,
    # the empirical null for this stamp, and (2) including it does not raise the summed
    # control false flux by more than that sum's uncertainty (from the spread between controls).
    remaining = [i for i in range(len(candidates)) if i not in chosen]
    if remaining:
        base = score(chosen, per_control=True)
        null = base.max()
        base_err = np.std(base) * np.sqrt(len(base))
        A_all, info_all = build_design_matrix(prf, cent, target_dxdy, [candidates[i] for i in chosen + remaining],
                                              stamp_size, poly_order=poly_order,
                                              include_psf_derivatives=include_psf_derivatives)
        co_all = np.linalg.lstsq(A_all[good], D.T, rcond=None)[0]
        # a neighbour overlapping the target also swings as it trades flux with a varying
        # target; only variability independent of the target's slow light curve counts
        tgt = slow(co_all[0])
        tgt = tgt - tgt.mean()

        def independent_var(series):
            n = slow(series)
            n = n - n.mean()
            if np.dot(tgt, tgt) > 0:
                n = n - tgt * np.dot(n, tgt) / np.dot(tgt, tgt)
            return np.var(n)
        amp_var = {i: independent_var(co_all[info_all['neighbours'][len(chosen) + j]]) for j, i in enumerate(remaining)}
        for i in sorted(remaining, key=lambda k: -amp_var[k]):
            if amp_var[i] <= null:
                break
            trial = score(chosen + [i])
            if trial <= base.sum() + base_err:
                chosen.append(i)
                base = score(chosen, per_control=True)
                base_err = np.std(base) * np.sqrt(len(base))
        best = float(base.sum())
    if return_score:
        return [candidates[i] for i in chosen], best
    return [candidates[i] for i in chosen]


def select_scene_model(prf, cent, target_dxdy, candidates, stamp_size, stamp_cube, orders=(0, 1, 2),
                       include_psf_derivatives=True, smooth=None):
    """Choose the background polynomial order and the neighbour set together, by the same
    control-position false-flux score as select_neighbours_by_controls. A constant background
    suits a crowded stellar field; a structured host galaxy needs a higher order. Returns
    (neighbours, poly_order)."""
    best = None
    for order in orders:
        nb, sc = select_neighbours_by_controls(prf, cent, target_dxdy, candidates, stamp_size, stamp_cube,
                                               poly_order=order, include_psf_derivatives=include_psf_derivatives,
                                               return_score=True, smooth=smooth)
        if best is None or sc < best[2]:
            best = (nb, order, sc)
    return best[0], best[1]


def fit_scene_lightcurve(stamp_cube, A, prior_flux=None, prior_strength=None, clip_sigma=None, protect=None, pixel_err=None,
                         weighted=True, use_gpu=False):
    """Vectorized one-shot scene solve across an entire time series.

    Because `A` is frame-independent (position fixed), the whole time series
    is solved in a single matrix product rather than one nonlinear fit per
    frame. Optionally accepts a Tikhonov/ridge prior (`prior_flux`,
    `prior_strength`, both length-M arrays with zeros on unregularized
    columns) which pulls specific columns (e.g. crowded neighbours) toward a
    catalog-predicted value without breaking the closed-form vectorized
    solve -- unlike a hard per-frame bound, which would require iterating.

    Pixel-frame values whose residual departs from that pixel's own median by more
    than `clip_sigma` times its robust temporal scatter are rejected and the
    affected frames refit without them. This removes pixels that change state
    on their own (random-telegraph pixels, cosmic rays) instead of letting the
    fit absorb them. `protect` (boolean, stamp-shaped) marks pixels that are never
    rejected, e.g. the target core, whose residuals are dominated by the target's
    own PRF mismatch when it is bright. Off by default (clip_sigma=None): on SN 2020fqv
    it raised the scatter and on SN 2020yzo it did not catch the misbehaving pixels.

    With `pixel_err` (the per-pixel flux errors of the stamps, same shape as
    `stamp_cube`), the target error of each frame is propagated from them
    through the linear solve, e_t^2 = sum_p (H[0, p] err[t, p])^2 with
    H = (A^T A)^-1 A^T, so it follows the frame's own noise (scattered light,
    exposure). Without it, one error for all frames is taken from the robust
    temporal scatter of the pixel residuals, which also contains model misfit
    that does not reach the flux and overestimates the error 1.5-3x.

    With `weighted` (default) and `pixel_err`, every frame is solved by
    inverse-variance weighted least squares (weights 1/err^2), which is the
    optimal estimator for a correct model and, for the undersampled TESS PRF,
    also the robust one: it takes the amplitude from the many sky-limited
    pixels instead of the few Poisson-dominated core pixels where the model
    and the frame's jitter-smeared PSF disagree most. On SN 2020yzo's field it
    takes the 1-h precision of T 8-10 stars from 424 to 233 ppm (3x3 aperture
    262, TESS-SPOC SAP 345), with gains at every magnitude. The per-frame
    normal equations are batched, so the cost is small.

    `A` may also be a per-frame design matrix (n_frames, n_pix, M), e.g. with
    the target column of each frame from resampled_target_columns; the
    per-frame normal equations then cost the same and the other paths (clip,
    unweighted) are not available.

    Returns (flux, e_flux, coeffs) where `flux`/`e_flux` are the target
    (column 0) flux and its per-frame error.
    """
    stamp_cube = np.asarray(stamp_cube, dtype=float)
    nfr = stamp_cube.shape[0]
    npix = stamp_cube.shape[1] * stamp_cube.shape[2]
    D = stamp_cube.reshape(nfr, npix)
    A = np.asarray(A, dtype=float)
    per_frame = A.ndim == 3

    # frames blanked to NaN (flagged/bad frames) must not remove every pixel:
    # choose pixels from the frames that have data, return NaN for the rest
    live = np.any(np.isfinite(D), axis=1)
    good = np.all(np.isfinite(D[live]), axis=0) & np.all(np.isfinite(A), axis=(0, 2) if per_frame else 1)
    if good.sum() < A.shape[-1] + 1:
        raise RuntimeError('Too few finite pixels for scene photometry.')
    Ag = A[:, good] if per_frame else A[good]
    Dg = D[:, good]
    bad_frames = ~np.all(np.isfinite(Dg), axis=1)
    Dg = np.where(np.isfinite(Dg), Dg, 0.0)

    if per_frame and (clip_sigma is not None or not weighted):
        raise ValueError('fit_scene_lightcurve: a per-frame design matrix needs the weighted solve without clipping.')
    if per_frame or (weighted and pixel_err is not None and clip_sigma is None):
        if pixel_err is not None:
            E = np.asarray(pixel_err, dtype=float).reshape(nfr, npix)[:, good]
            W = np.where(np.isfinite(E) & (E > 0), 1.0 / E ** 2, 0.0)
        else:
            W = np.ones_like(Dg)
        W[bad_frames] = 0.0
        # batched normal equations: N_t = A^T W_t A, b_t = A^T W_t d_t
        if per_frame:
            N = np.einsum('tpi,tp,tpj->tij', Ag, W, Ag)
            b = np.einsum('tpi,tp,tp->ti', Ag, W, Dg)
        else:
            N = np.einsum('pi,tp,pj->tij', Ag, W, Ag)
            b = np.einsum('pi,tp,tp->ti', Ag, W, Dg)
        if prior_strength is not None:
            prior_strength = np.asarray(prior_strength, dtype=float)
            prior_flux = np.asarray(prior_flux, dtype=float)
            if not (np.all(np.isfinite(prior_strength)) and np.all(np.isfinite(prior_flux[prior_strength != 0]))):
                raise ValueError('fit_scene_lightcurve: prior_flux/prior_strength must be finite wherever prior_strength is nonzero.')
            N = N + np.diag(prior_strength)[None]
            b = b + np.where(prior_strength != 0, prior_strength * prior_flux, 0.0)[None]
        live_t = ~bad_frames & (W.sum(axis=1) > 0)
        coeffs = np.full((Ag.shape[-1], nfr), np.nan)
        e_flux = np.full(nfr, np.nan)
        if live_t.any():
            import threading
            if use_gpu and Ag.shape[-1] >= 24 and threading.current_thread() is threading.main_thread():
                from .gpu_backend import gpu_available, _CP
                if gpu_available():
                    cp = _CP
                    N_g = cp.asarray(N[live_t], dtype=cp.float64)
                    b_g = cp.asarray(b[live_t], dtype=cp.float64)
                    try:
                        Ninv_g = cp.linalg.inv(N_g)
                    except Exception:
                        Ninv_g = cp.linalg.pinv(N_g)
                    c_g = cp.einsum('tij,tj->ti', Ninv_g, b_g).T
                    e_g = cp.sqrt(cp.maximum(Ninv_g[:, 0, 0], 0.0))
                    coeffs[:, live_t] = cp.asnumpy(c_g)
                    e_flux[live_t] = cp.asnumpy(e_g)
                    flux = coeffs[0]
                    return flux, e_flux, coeffs
            try:
                Ninv = np.linalg.inv(N[live_t])
            except np.linalg.LinAlgError:
                Ninv = np.linalg.pinv(N[live_t])
            coeffs[:, live_t] = np.einsum('tij,tj->ti', Ninv, b[live_t]).T
            e_flux[live_t] = np.sqrt(np.maximum(Ninv[:, 0, 0], 0))
        flux = coeffs[0]
        return flux, e_flux, coeffs

    ATA = Ag.T @ Ag
    if prior_strength is not None:
        prior_strength = np.asarray(prior_strength, dtype=float)
        prior_flux = np.asarray(prior_flux, dtype=float)
        # a single non-finite entry here would silently NaN-poison every
        # column of the solve (one bad row spreads through the matrix
        # inverse) -- fail loudly instead. Callers should zero out
        # prior_strength for any column with an unknown/non-finite prior.
        if not (np.all(np.isfinite(prior_strength)) and
                np.all(np.isfinite(prior_flux[prior_strength != 0]))):
            raise ValueError('fit_scene_lightcurve: prior_flux/prior_strength must be finite '
                              'wherever prior_strength is nonzero.')
        ATA = ATA + np.diag(prior_strength)
        # prior_flux may be non-finite wherever prior_strength is exactly 0
        # (no prior for that column) -- np.where avoids 0*nan=nan poisoning
        # the RHS despite the zero weight.
        pull = np.where(prior_strength != 0, prior_strength * prior_flux, 0.0)
        rhs = Ag.T @ Dg.T + pull[:, None]
    else:
        rhs = Ag.T @ Dg.T

    ATA_inv = np.linalg.inv(ATA)
    coeffs = ATA_inv @ rhs          # (M, n_frames)

    if clip_sigma is not None:
        R = Dg - (Ag @ coeffs).T                     # (n_frames, n_good_pix)
        ok = ~bad_frames
        rmed = np.median(R[ok], axis=0)
        rsig = 1.4826 * np.median(np.abs(R[ok] - rmed), axis=0)
        rsig[rsig == 0] = np.inf
        out = np.abs(R - rmed) > clip_sigma * rsig
        out[bad_frames] = False
        if protect is not None:
            out[:, np.asarray(protect).ravel()[good]] = False
        for i in np.where(out.any(axis=1))[0]:
            keep = ~out[i]
            Ai = Ag[keep]
            ATAi = Ai.T @ Ai
            rhsi = Ai.T @ Dg[i, keep]
            if prior_strength is not None:
                ATAi = ATAi + np.diag(prior_strength)
                rhsi = rhsi + pull
            coeffs[:, i] = np.linalg.solve(ATAi, rhsi)

    flux = coeffs[0]
    if pixel_err is not None:
        E = np.asarray(pixel_err, dtype=float).reshape(nfr, npix)[:, good]
        h0 = (ATA_inv @ Ag.T)[0]                     # weights of the target amplitude on each pixel
        e_flux = np.sqrt(np.nansum((E * h0) ** 2, axis=1))
        e_flux[~np.isfinite(E).all(axis=1)] = np.nan
    else:
        resid = Dg.T - Ag @ coeffs
        med = np.median(resid, axis=0)
        sigma = 1.4826 * np.median(np.abs(resid - med), axis=0)
        e_flux = sigma * np.sqrt(ATA_inv[0, 0])
    flux[bad_frames] = np.nan
    e_flux[bad_frames] = np.nan
    coeffs[:, bad_frames] = np.nan

    return flux, e_flux, coeffs

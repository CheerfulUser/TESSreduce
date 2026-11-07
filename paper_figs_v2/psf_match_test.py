"""PSF homogenisation: match every frame and the reference to the broadest PSF of the sector before subtraction.

1. Per frame, the PSF-width change relative to the reference, a_t (in px^2, signed), from compact-star stamps:
   G_sigma * R ~ R + (sigma^2 / 2) lap(R), so diff = a_t * lap(R)/2 - ex dR/dx - ey dR/dy + c per stamp (linear).
2. a_t is smoothed with an edge-preserving filter (~6 h): the PSF drifts one way, then snaps back.
3. With a_max = max(a_t): reference convolved by a Gaussian of variance a_max, each frame by a_max - a_t, then
   re-subtracted. Extended hosts are blurred identically in frame and reference, so their response cancels."""
import sys
import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter, laplace, median_filter
from sne_bkg_test import setup
from pipeline_figs import BASELINE, pre_zero
from neighbour_rule_test import DEFECTS
from psf_width_test import bump


def width_change(r, min_ref=500, half=2, exclude_radius=6):
    ref = np.nan_to_num(r.ref)
    gy, gx = np.gradient(ref)
    dxx = (np.roll(ref, -1, 1) - 2 * ref + np.roll(ref, 1, 1)) / 2.0
    dyy = (np.roll(ref, -1, 0) - 2 * ref + np.roll(ref, 1, 0)) / 2.0
    ys, xs = np.where((ref == maximum_filter(ref, 7)) & (ref > min_ref))
    tx, ty = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
    ok = ((ys > half + 2) & (xs > half + 2) & (ys < ref.shape[0] - half - 3) & (xs < ref.shape[1] - half - 3)
          & (np.hypot(xs - tx, ys - ty) > exclude_radius))
    pix = np.zeros(ref.shape, bool)
    lab = np.zeros(ref.shape, int)
    for k, (y, x) in enumerate(zip(ys[ok], xs[ok])):
        pix[y - half:y + half + 1, x - half:x + half + 1] = True
        lab[y - half:y + half + 1, x - half:x + half + 1] = k
    A = np.column_stack([dxx[pix], dyy[pix], -gx[pix], -gy[pix], np.eye(ok.sum())[lab[pix]]])
    a = np.full((len(r.flux), 2), np.nan)
    for i in range(len(r.flux)):
        d = r.flux[i][pix]
        f = np.isfinite(d)
        if f.sum() > 10 * ok.sum():
            a[i] = np.linalg.lstsq(A[f], d[f], rcond=None)[0][:2]
    return a, ok.sum()


def smooth_series(t, v, days=0.25):
    """Edge-preserving smoothing (1-D Kuwahara): each point takes the median of the trailing or the leading
    window, whichever has the smaller scatter. The PSF drifts one way and then snaps back; a symmetric window
    would smear the snap over hours, the side that straddles it is the noisier one and is rejected."""
    win = max(int(round(days / np.nanmedian(np.diff(t)))), 3)
    out = np.full(len(v), np.nan)
    for seg in np.split(np.arange(len(t)), np.where(np.diff(t) > 0.5)[0] + 1):
        sg = seg[np.isfinite(v[seg])]
        x = v[sg]
        for j in range(len(sg)):
            lo_ = x[max(0, j - win + 1):j + 1]
            hi_ = x[j:j + win]
            out[sg[j]] = np.median(lo_) if (len(hi_) < 2 or (len(lo_) > 1 and np.std(lo_) <= np.std(hi_))) else np.median(hi_)
    return out


def dump_segments(r, t):
    """Segment boundaries: reaction-wheel momentum dumps (quality bit 32) and data gaps > 0.5 d. The PSF broadens
    slowly between momentum dumps and snaps back at each one."""
    import lightkurve as lk
    q = None
    try:
        tp = lk.read(r._tpf_path, quality_bitmask='none')
        qd = dict(zip(np.round(np.asarray(tp.time.value) + 56999.5, 4), np.asarray(tp.quality)))
        tq = np.array(sorted(qd))
        dumps = tq[(np.array([qd[k] for k in tq]) & 32) > 0]
    except Exception:
        dumps = np.array([])
    edges = np.r_[t[0] - 1, np.sort(np.r_[dumps, 0.5 * (t[1:] + t[:-1])[np.diff(t) > 0.5]]), t[-1] + 1]
    return np.digitize(t, edges), dumps


def segment_model(t, a, seg):
    """Linear drift of the measured width change within each segment (robust, iteratively clipped)."""
    out = np.full(len(a), np.nan)
    for k in np.unique(seg):
        m = (seg == k) & np.isfinite(a)
        if m.sum() < 5:
            continue
        use = m.copy()
        for _ in range(5):
            c = np.polyfit(t[use], a[use], 1)
            rr = a - np.polyval(c, t)
            sig = 1.4826 * np.nanmedian(np.abs(rr[m]))
            use = m & (np.abs(rr) < 4 * sig)
        out[seg == k] = np.polyval(c, t[seg == k])
    return out


def blur(img, var):
    """Exact (anisotropic) Gaussian convolution in Fourier space; var = (var_x, var_y) in px^2. The PSF changes are a
    small fraction of a pixel and differ between the axes."""
    vx, vy = (var, var) if np.isscalar(var) else var
    vx, vy = max(vx, 0.0) if np.isfinite(vx) else 0.0, max(vy, 0.0) if np.isfinite(vy) else 0.0
    if vx == 0 and vy == 0:
        return img
    bad = ~np.isfinite(img)
    fill = np.where(bad, np.nanmedian(img), img)
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.rfftfreq(img.shape[1])[None, :]
    out = np.fft.irfft2(np.fft.rfft2(fill) * np.exp(-2 * np.pi ** 2 * (vx * kx ** 2 + vy * ky ** 2)), s=img.shape)
    out[bad] = np.nan
    return out


if __name__ == '__main__':
    for name in sys.argv[1:] or ['sn2020ghq', 'sn2020fqv', 'sn2020cdj', 'sn2020adw', 'sn2020yzo']:
        r = setup(name)
        t = r.mjd
        xf, yf = [float(np.ravel(v)[0]) for v in r.wcs.all_world2pix(r.ra, r.dec, 0)]
        lo, hi = BASELINE[name]
        a, nstar = width_change(r)
        a_s = np.column_stack([smooth_series(t, a[:, 0]), smooth_series(t, a[:, 1])])
        a_max = np.nanmax(a_s, axis=0)
        frames = r.flux + r.ref[None]

        def match(widths):
            amax = np.nanmax(widths, axis=0)
            rm = blur(np.asarray(r.ref, float), tuple(amax))
            return np.array([blur(frames[i], tuple(amax - widths[i])) if np.isfinite(widths[i]).all() else np.full_like(frames[i], np.nan)
                             for i in range(len(t))]) - rm[None], rm

        seg, dumps = dump_segments(r, t)
        orig_flux0, orig_ref0 = r.flux, r.ref

        def iterate(model, n_iter=4):
            # finite differences misjudge the curvature of the undersampled PRF, so one linear step overshoots or
            # undershoots: re-measure the width difference left between matched frames and matched reference
            widths = model(a)
            for it in range(n_iter):
                fl, rf = match(widths)
                r.flux, r.ref = fl, rf
                resid, _ = width_change(r)
                r.flux, r.ref = orig_flux0, orig_ref0
                step = model(resid)
                if np.nanmax(np.abs(step)) < 0.001:
                    break
                widths = widths + step
            return fl, rf, widths, it + 1

        smooth_model = lambda v: np.column_stack([smooth_series(t, v[:, 0]), smooth_series(t, v[:, 1])])
        seg_model = lambda v: np.column_stack([segment_model(t, v[:, 0], seg), segment_model(t, v[:, 1], seg)])
        matched, ref_m, w1, n1 = iterate(smooth_model)
        matched_seg, ref_seg, w2, n2 = iterate(seg_model)
        print('%-10s iterations: smoothed %d, dump-segment %d; final y range smoothed %.4f..%.4f, segment %.4f..%.4f' % (
            name, n1, n2, np.nanmin(w1[:, 1]), np.nanmax(w1[:, 1]), np.nanmin(w2[:, 1]), np.nanmax(w2[:, 1])), flush=True)
        print('%-10s momentum dumps at %s; %d segments' % (name, np.round(dumps, 2), len(np.unique(seg))), flush=True)
        orig_flux, orig_ref = r.flux, r.ref
        res = {}
        matched_id, ref_id = match(np.zeros_like(w2))
        from tessreduce import scene_photom as sp_mod
        auto_select = sp_mod.select_scene_model
        frozen = {}
        for lab, fl, rf in (('as reduced', orig_flux, orig_ref), ('identity (widths 0)', matched_id, ref_id),
                            ('PSF matched', matched, ref_m), ('dump-segment model', matched_seg, ref_seg)):
            r.flux, r.ref = fl, rf
            if frozen:
                # same neighbours and background order as the as-reduced fit, so only the matching differs
                sp_mod.select_scene_model = lambda *args, **kw: (frozen['nb'], frozen['order'])
            f, _ = r.scene_photometry(xf, yf, diff=True, snap='fixed')
            sp_mod.select_scene_model = auto_select
            if not frozen:
                frozen = {'nb': list(r._scene_neighbours), 'order': r._scene_bkg_order}
            f = pre_zero(t, f, lo, hi)
            q = (t > lo) & (t < hi) & np.isfinite(f)
            p = np.polyfit(t[q], f[q], 1)
            extra = DEFECTS[name](t, f) if name in ('sn2020yzo', 'sn2020fqv') else {}
            if name == 'sn2020ghq':
                extra = {'bump': bump(t, f)}
            print('%-10s %-20s (%2d stars) order %d, %d nb | pre rms %.2f slope %+.2f peak %.0f  %s' % (
                name, lab, nstar, r._scene_bkg_order, len(r._scene_neighbours), np.std(f[q] - np.polyval(p, t[q])), p[0],
                np.nanpercentile(f, 99), '  '.join('%s %+6.2f' % kv for kv in extra.items())), flush=True)
            res[lab.replace(' ', '_')] = f
        r.flux, r.ref = orig_flux, orig_ref
        print('%-10s width change (px^2): x range %.4f to %.4f, y range %.4f to %.4f; frame-to-frame rms x %.4f y %.4f' % (
            name, np.nanmin(a_s[:, 0]), a_max[0], np.nanmin(a_s[:, 1]), a_max[1], np.nanstd(np.diff(a[:, 0])), np.nanstd(np.diff(a[:, 1]))), flush=True)
        np.savez('data/compare_v2/%s_psfmatch.npz' % name, t=t, a=a, a_s=a_s, **res)

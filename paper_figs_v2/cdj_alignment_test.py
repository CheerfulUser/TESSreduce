"""Test whether the SepAligner composite shift biases the SN 2020cdj alignment.

Measures per-frame shifts two ways on the pass-1 background-subtracted cube, using the same
selected stars, PSF cores and SNR weights: (1) the shipped composite loss, (2) the same loss
evaluated after shifting the full frame. Both shift sets are then fed back through the full
reduction (shifts=...) and the orbit-1 baseline drift compared.
"""
import os
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize
import tessreduce as tr
from tessreduce import sep_aligner as sa

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'cdj_variants')


def full_frame_shift(img, cores, positions, weights, core_half):
    import sep
    img = np.ascontiguousarray(img, dtype=np.float64)
    sub = img - sep.Background(img)
    fn = lambda p: sa._loss_ndshift(sub, cores, positions, weights, p[0], p[1], core_half)
    res = minimize(fn, x0=[0.0, 0.0], method='Powell', bounds=[(-3, 3), (-3, 3)],
                   options={'xtol': 1e-6, 'ftol': 1e-10})
    return res.x  # dx, dy


def pass1_cube(obs):
    t = tr.tessreduce(obs_list=obs, plot=False, verbose=0, reduce=False)
    t.get_ref()
    t.make_mask(catalogue_path=t._catalogue_path, maglim=18, strapsize=7, scale=1)
    t.background(rerun_negative=True)
    t.flux -= t.bkg
    return t


def drift(lc):
    tt, f, _ = lc
    o1 = (tt < 58883) & np.isfinite(f)
    o2 = (tt > 58883) & (tt < 58887) & np.isfinite(f)
    c = np.polyfit(tt[o1], f[o1], 1)
    return c[0], np.nanmedian(f[o2]) - np.nanmedian(f[o1 & (tt > 58880)])


if __name__ == '__main__':
    obs = tr.sn_lookup('sn2020cdj', time='max', print_table=False)
    t = pass1_cube(obs)
    al = sa.SepAligner.from_tessreduce(t)
    p = al._params
    ri, _ = sa._select_stars(al._src_ref, al._src_ref, al._sub_ref, al._sub_ref, sat_frac=al.sat_frac,
                             ell_max=al.ell_max, var_thresh=al.var_thresh, match_radius=p['match_radius'],
                             edge_margin=al.edge_margin, pixel_mask=al._pixel_mask)
    rms = max(float(np.std(al._sub_ref[al._sub_ref < np.percentile(al._sub_ref, 30)])), 1e-6)
    cores, positions, weights = sa._build_ref_cores(al._sub_ref, al._src_ref, ri, p['stamp_half'], p['core_half'], rms)
    al.run()
    comp = al.shift.copy()
    res = Parallel(n_jobs=-1)(delayed(full_frame_shift)(f, cores, positions, weights, p['core_half']) for f in t.flux)
    full = np.array([[-dy, -dx] for dx, dy in res], dtype=np.float32)
    bad = np.nansum(t.flux_raw, axis=(1, 2)) == 0
    full[bad] = 0
    print(f'{len(cores)} stars; composite vs full-frame shift: median diff row {np.median(comp[~bad, 0] - full[~bad, 0]):+.3f} '
          f'col {np.median(comp[~bad, 1] - full[~bad, 1]):+.3f}; ptp row {np.ptp(comp[~bad, 0]):.3f}/{np.ptp(full[~bad, 0]):.3f}')
    np.savez(os.path.join(OUT, 'shift_test.npz'), comp=comp, full=full, mjd=t.mjd)

    for name, sh in [('composite', comp), ('full_frame', full)]:
        r = tr.tessreduce(obs_list=obs, plot=False, verbose=0, shifts=sh)
        np.savez_compressed(os.path.join(OUT, f'shifts_{name}.npz'), lc=r.lc, shift=sh)
        s, step = drift(r.lc)
        print(f'{name:12s} orbit-1 slope {s:+.3f} cts/d, orbit-2 minus late orbit-1 {step:+.2f} cts', flush=True)

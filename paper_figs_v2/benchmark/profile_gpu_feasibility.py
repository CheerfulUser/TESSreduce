"""Profile per-stage CPU execution time and scaling from 90x90 TESScut cutouts to 266x266 TESSELLATE cuts.

Inputs (pinned local paths):
  - 90x90 cutout: ~/.lightkurve/cache/tesscut/tess-s0031-4-3_100.883958_-72.590369_90x90_astrocut.fits (SN 2020yzo, S31)
  - 266x266 cut:  ~/Documents/work/code/tess/tessellate_test/flashing/test3/sector27_cam1_ccd2_cut50_of64.fits (S27 C1 D2 Cut50)
  - Existing full-sector 90x90 summaries: paper_figs_v2/data/benchmark/eval/*/conserve/summary.json
  - Cached PRFs: ~/Documents/work/code/tess/_local_TESS_PRFs (fallback ~/.tessreduce/prf)
  - Cached TESSVectors: ~/Documents/work/data/tess/TESSVectors (plus test3/TessVectors_S027_C1_FFI.csv)

Runs a 64-frame representative two-segment slice (32 quiet + 32 scattered-light frames) on 1 core and 8 cores
for both 90x90 and 266x266 so laptop walltime stays <15 s while exercising every production reduction and
difference-imaging kernel (including TESSELLATE's corr_correction=True and orbit_ref=True).
Writes derived timings and scaling ratios to:
  ~/Documents/work/code/tess/tessellate_test/gpu_feasibility/stage_scaling_90_vs_266.json
"""
import glob
import json
import os
import sys
import time

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(HERE))

import tessreduce as tr  # noqa: E402
from tessreduce.adaptive_background import savgol_smooth_3d  # noqa: E402
from tessreduce.delta_function_fitting import match_kernels  # noqa: E402
from tessreduce.helpers import (  # noqa: E402
    LinearBackgroundInterpolator,
    blend_dynamic_background,
    fix_background_anomalies,
    orbit_ref_subtract,
    par_psf_source_mask,
    parallel_background2d,
    smooth_bkg_cube,
)
from tessreduce.lastpercent import multi_correlation_cor  # noqa: E402
from tessreduce.sep_aligner import SepAligner  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

HOME = os.path.expanduser('~')
MAIN_BENCH_EVAL = os.path.join(HOME, 'Documents/work/code/tess/tessreduce/paper_figs_v2/data/benchmark/eval')
TPF_90 = os.path.join(HOME, '.lightkurve/cache/tesscut/tess-s0031-4-3_100.883958_-72.590369_90x90_astrocut.fits')
SUB_90 = os.path.join(MAIN_BENCH_EVAL, 'yzo/review_fixes/sub.npz')
TPF_266 = os.path.join(HOME, 'Documents/work/code/tess/tessellate_test/flashing/test3/sector27_cam1_ccd2_cut50_of64.fits')
MASK_266 = os.path.join(HOME, 'Documents/work/code/tess/tessellate_test/flashing/test3/mask_v2.npy')
VEC_DIR_MAIN = os.path.join(HOME, 'Documents/work/data/tess/TESSVectors')
VEC_DIR_S27 = os.path.join(HOME, 'Documents/work/code/tess/tessellate_test/flashing/test3')
PRF_DIR = os.path.join(HOME, 'Documents/work/code/tess/_local_TESS_PRFs')
OUT_DIR = os.path.join(HOME, 'Documents/work/code/tess/tessellate_test/gpu_feasibility')


def load_slice_tpf(fits_path, n_half=32):
    """Read only metadata and a 2*n_half-frame two-segment slice (quiet + active) from a TPF FITS file."""
    with fits.open(fits_path, memmap=True) as hdul:
        hdr0 = hdul[0].header
        hdr1 = hdul[1].header
        wcs = WCS(hdr1)
        data_col = hdul[1].data
        qual = np.asarray(data_col['QUALITY'])
        btjd = np.asarray(data_col['TIME'], dtype=float)
        good = np.flatnonzero((qual == 0) & np.isfinite(btjd))
        # Pick n_half frames from first orbit (quiet) and n_half frames near end of second orbit (scattered light)
        idx1 = good[:n_half]
        idx2 = good[-n_half:]
        sel = np.concatenate([idx1, idx2])
        flux = np.asarray(data_col['FLUX'][sel], dtype=np.float64)
        eflux = np.asarray(data_col['FLUX_ERR'][sel], dtype=np.float32)
        mjd = btjd[sel] + 56999.5
        q_sel = qual[sel]
        sector = int(hdr0.get('SECTOR') or hdr1.get('SECTOR') or 27)
        camera = int(hdr0.get('CAMERA') or hdr1.get('CAMERA') or 1)
        ccd = int(hdr0.get('CCD') or hdr1.get('CCD') or 2)
        col = int(hdr1.get('1CRV4P') or 45)
        row = int(hdr1.get('2CRV4P') or 1)
    flux[~np.isfinite(flux)] = 0.0
    return dict(
        flux=flux, eflux=eflux, mjd=mjd, quality=q_sel, wcs=wcs,
        sector=sector, camera=camera, ccd=ccd, column=col, row=row,
        n_total_good=int(len(good)), full_shape=[int(len(data_col)), int(flux.shape[1]), int(flux.shape[2])],
    )


def build_tr_instance(meta, mask_2d, col_offset=0, vec_dir=None, n_jobs=8):
    """Initialise an offline tessreduce object on the pre-loaded 48-frame slice."""
    ny, nx = meta['flux'].shape[1:]
    ra, dec = meta['wcs'].all_pix2world(nx / 2.0, ny / 2.0, 0)
    inst = tr.tessreduce(
        flux=meta['flux'].copy(),
        mjd=meta['mjd'].copy(),
        wcs=meta['wcs'],
        ra=float(ra),
        dec=float(dec),
        sector=meta['sector'],
        camera=meta['camera'],
        ccd=meta['ccd'],
        ref_ind=0,
        reduce=False,
        parallel=(n_jobs > 1),
        num_cores=n_jobs,
        backend='loky',
        prf_path=PRF_DIR if os.path.isdir(PRF_DIR) else None,
        vector_path=vec_dir,
        col_offset=col_offset,
        verbose=0,
    )
    inst.eflux = meta['eflux'].copy()
    inst.column = meta['column']
    inst.row = meta['row']
    inst.quality = meta['quality']
    inst.get_ref()
    inst.mask = mask_2d.copy()
    return inst


def benchmark_kernels(inst, n_jobs):
    """Time each individual stage of reduction and difference imaging on the 64-frame slice."""
    T, NY, NX = inst.flux.shape
    timings = {}

    # 1. Pass 1 LinearBackgroundInterpolator (interpolate=True, 2D static mask)
    m_p1 = (inst.mask == 0) * 1.0
    m_p1[m_p1 == 0] = np.nan
    static_valid = np.isfinite(m_p1)

    t0 = time.perf_counter()
    interp = LinearBackgroundInterpolator(static_valid)
    timings['pass1_delaunay_setup_s'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    bkg_p1 = interp(inst.flux, gauss_smooth=inst._bkg_gauss_sigma)
    timings['pass1_linear_interp_gauss_s'] = time.perf_counter() - t0

    # 2. Strap QE calculation
    inst.bkg = bkg_p1.copy()
    t0 = time.perf_counter()
    inst._calc_qe()
    inst.bkg *= inst.qe
    timings['pass1_strap_qe_s'] = time.perf_counter() - t0

    # 3. Pass 1 fix_background_anomalies
    bkg_med = np.nanmedian(inst.bkg, axis=(1, 2))
    high_bkg = bkg_med > 300.0
    high_bkg[-8:] = True  # ensure both low and high bkg paths are timed
    t0 = time.perf_counter()
    bkg_anom, _, _ = fix_background_anomalies(
        inst.bkg, inst.mask, flux=inst.flux.copy(), bkg_prev=None, bkgmask=m_p1,
        gauss_smooth=inst._bkg_gauss_sigma, high_bkg_frames=high_bkg,
        high_bkg_smooth=inst._high_bkg_smooth, n_jobs=n_jobs, backend='loky', verbose=0,
    )
    timings['pass1_fix_anomalies_s'] = time.perf_counter() - t0

    # 4. SavGol 3D temporal smoothing
    t0 = time.perf_counter()
    bkg_sav = savgol_smooth_3d(bkg_anom, time=inst.mjd, sigma_clip=5.0)
    timings['savgol_smooth_3d_s'] = time.perf_counter() - t0

    inst.bkg = bkg_sav
    inst.flux = inst.flux_raw - inst.bkg

    # 5. SepAligner sub-pixel alignment
    t0 = time.perf_counter()
    aligner = SepAligner.from_tessreduce(inst, n_jobs=n_jobs, backend='loky')
    aligner.run(verbose=0)
    inst.shift = aligner.shift
    timings['sep_aligner_s'] = time.perf_counter() - t0

    # 6. Order-5 spline image shifting + stack_ref
    inst.flux = inst.flux_raw / inst.qe
    t0 = time.perf_counter()
    inst.shift_images()
    timings['shift_images_order5_s'] = time.perf_counter() - t0

    inst._flux_aligned = inst.flux.copy()
    t0 = time.perf_counter()
    inst._diff_reference()
    inst.flux -= inst.ref
    timings['stack_ref_subtract_s'] = time.perf_counter() - t0

    # 7. Pass 2 matched-filter PSF source hunt
    t0 = time.perf_counter()
    sm = inst.psf_source_mask(sigma=inst._sourcehunt_sigma)
    timings['pass2_psf_source_mask_s'] = time.perf_counter() - t0

    # 8. Pass 2 biharmonic inpainting (Smooth_bkg with interpolate=False)
    m_p2_2d = ((inst.mask & 1 == 0) & (inst.mask & 2 == 0)) * 1.0
    m_p2_2d[m_p2_2d == 0] = np.nan
    sm_nan = sm.copy()
    sm_nan[sm_nan == 0] = np.nan
    m_p2 = sm_nan * m_p2_2d
    n_masked_per_frame = float(np.mean(np.isnan(m_p2).sum(axis=(1, 2))))
    timings['pass2_mean_masked_pixels'] = n_masked_per_frame

    t0 = time.perf_counter()
    bkg_biharm = smooth_bkg_cube(
        inst.flux, m_p2, gauss_smooth=0, interpolate=False,
        n_jobs=n_jobs, backend='loky', verbose=0,
    )
    timings['pass2_biharmonic_single_pass_s'] = time.perf_counter() - t0

    # 8b. Pass 2 rerun_diff temporal gaussian + 3D sigma_clipped_stats along axis=0
    from astropy.stats import sigma_clipped_stats
    from scipy.ndimage import gaussian_filter
    t0 = time.perf_counter()
    fixed_bkg = gaussian_filter(bkg_biharm, sigma=6, axes=0)
    _, _, _ = sigma_clipped_stats(inst.flux - fixed_bkg, axis=0)
    timings['pass2_rerun_diff_3d_sigmaclip_s'] = time.perf_counter() - t0

    # 9. Pass 2 blend_dynamic_background
    t0 = time.perf_counter()
    _ = blend_dynamic_background(
        bkg_biharm, bkg_biharm * 0.99, inst.flux,
        n_jobs=n_jobs, backend='loky', verbose=0,
    )
    timings['pass2_blend_dynamic_s'] = time.perf_counter() - t0

    # 10. Pass 2 final residual Background2D correction
    excl = np.any(np.isnan(m_p2), axis=0)
    t0 = time.perf_counter()
    _ = parallel_background2d(
        inst.flux - bkg_biharm, box_size=9, filter_size=3, sigma=3, maxiters=5,
        n_jobs=n_jobs, mask=excl, backend='loky', verbose=0,
    )
    timings['pass2_final_background2d_s'] = time.perf_counter() - t0

    # 11. TESSELLATE correlation_corrector (corr_correction=True)
    inst.bkg = bkg_biharm
    t0 = time.perf_counter()
    _ = multi_correlation_cor(inst, limit=0.8, cores=n_jobs)
    timings['tessellate_correlation_cor_s'] = time.perf_counter() - t0

    # 12. Bramich (2008) delta-function kernel matching (size=5, conserve=True)
    yy, xx = np.mgrid[:NY, :NX]
    fit_pix = ((inst.mask & 1) > 0) & ((inst.mask & 4) == 0)
    fit_pix &= (yy >= 2) & (yy < NY - 2) & (xx >= 2) & (xx < NX - 2)
    if fit_pix.sum() < 100:
        fit_pix = (yy >= 2) & (yy < NY - 2) & (xx >= 2) & (xx < NX - 2)
    images_for_k = inst.flux + inst.ref
    t0 = time.perf_counter()
    _, _, _ = match_kernels(images_for_k, inst.ref, fit_pix, size=5, conserve=True)
    timings['kernel_matching_bramich_s'] = time.perf_counter() - t0

    # 13. Per-orbit reference subtraction (orbit_ref=True)
    t0 = time.perf_counter()
    _, _, _ = orbit_ref_subtract(inst.flux, inst.mjd, gap_threshold=0.5)
    timings['orbit_ref_subtract_s'] = time.perf_counter() - t0

    timings['n_frames_timed'] = int(T)
    timings['shape'] = [int(NY), int(NX)]
    timings['n_jobs'] = int(n_jobs)
    return timings


def summarize_existing_90x90():
    """Collect already-measured full-sector 90x90 stage timings from paper_figs_v2/data/benchmark/eval."""
    prefer = {'yzo': 'review_fixes', 'cdj': 'review_fixes', 'toi519': 'conserve',
              's32_ecl': 'conserve', 's43_ecl': 'conserve', 's57_200s': 'conserve', 's67_south': 'conserve'}
    out = {}
    for label, variant in prefer.items():
        p = os.path.join(MAIN_BENCH_EVAL, label, variant, 'summary.json')
        if os.path.isfile(p):
            with open(p) as f:
                d = json.load(f)
            out[label] = dict(
                variant=variant,
                n_frames=d['n_frames'],
                shape=d['shape'],
                reduce_s=d['reduce_s'],
                stages=d['stages'],
                q1_time_s=d.get('q1', {}).get('time_s'),
                q1_n_stars=d.get('q1', {}).get('n'),
            )
    return out


def _warm_worker(_):
    import tessreduce  # noqa: F401
    import sep  # noqa: F401
    import photutils  # noqa: F401
    return 0


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    n_half = 24  # 48 frames total per cutout (24 quiet + 24 active)

    print('Loading 90x90 slice (yzo, S31)...', flush=True)
    meta90 = load_slice_tpf(TPF_90, n_half=n_half)
    mask90 = np.load(SUB_90)['mask']

    print('Loading 266x266 slice (S27 C1 D2 Cut50)...', flush=True)
    meta266 = load_slice_tpf(TPF_266, n_half=n_half)
    mask266 = np.load(MASK_266)

    # Warm up loky worker pool (including package imports) once before timing
    _ = Parallel(n_jobs=8, backend='loky')(delayed(_warm_worker)(i) for i in range(8))

    results = {'existing_full_sector_90x90': summarize_existing_90x90(), 'slice_benchmarks': {}}

    for n_jobs in (8,):
        print(f'Benchmarking 90x90 (48 frames, n_jobs={n_jobs})...', flush=True)
        inst90 = build_tr_instance(meta90, mask_2d=mask90, col_offset=0, vec_dir=VEC_DIR_MAIN, n_jobs=n_jobs)
        r90 = benchmark_kernels(inst90, n_jobs=n_jobs)

        print(f'Benchmarking 266x266 (48 frames, n_jobs={n_jobs})...', flush=True)
        inst266 = build_tr_instance(meta266, mask_2d=mask266, col_offset=552, vec_dir=VEC_DIR_S27, n_jobs=n_jobs)
        r266 = benchmark_kernels(inst266, n_jobs=n_jobs)

        ratios = {}
        for k, v90 in r90.items():
            if k.endswith('_s') and v90 > 0:
                ratios[k[:-2] + '_ratio_266_over_90'] = round(r266[k] / v90, 3)

        results['slice_benchmarks'][f'n_jobs_{n_jobs}'] = {
            'cut_90x90': r90,
            'cut_266x266': r266,
            'scaling_266_over_90': ratios,
            'pixel_area_ratio': round((266 * 266) / (90 * 90), 3),
        }

    out_path = os.path.join(OUT_DIR, 'stage_scaling_90_vs_266.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Wrote {out_path}', flush=True)

    # Print concise table
    b8 = results['slice_benchmarks']['n_jobs_8']
    print('\n48-frame slice timings (n_jobs=8) and projected 3400-frame / 10800-frame CPU walltime:')
    print(f"{'Stage':<36s} {'90x90 (s)':>10s} {'266x266 (s)':>12s} {'266/90x':>8s} {'266@3.4k(s)':>12s} {'266@10.8k(s)':>13s}")
    for k in b8['cut_90x90']:
        if not k.endswith('_s'):
            continue
        t90 = b8['cut_90x90'][k]
        t266 = b8['cut_266x266'][k]
        rat = t266 / t90 if t90 > 0 else np.nan
        # Biharmonic runs TWICE in pass 2; fix_anomalies and savgol run TWICE (pass 1 + pass 2)
        mult = 2.0 if ('biharmonic' in k or 'fix_anomalies' in k or 'savgol' in k) else 1.0
        scale3400 = 0.0 if 'setup' in k else (t266 / 48.0) * 3400.0 * mult
        scale10800 = 0.0 if 'setup' in k else (t266 / 48.0) * 10800.0 * mult
        label = k + (' (x2)' if mult == 2.0 else '')
        print(f'{label:<36s} {t90:10.3f} {t266:12.3f} {rat:8.2f} {scale3400:12.1f} {scale10800:13.1f}')


if __name__ == '__main__':
    main()

- **3D background reduction v2 (`bkg-3d-precision`, 2026-12-25):**
  - Baseline `05bff1b`: `tess_straps.csv:55` `874->974`, convolutional shifting strap model (`bkg_conv_strap=True`), opt-in `T1` cross-fit glare flat (`bkg_glare_flat=False`, `min_t1_blocks=3`, `minmod`/`median`).
  - v2 additions in `tessreduce/spline_background.py` (audited by Claude Fable Round 4 + Final Audit v2 `F1–F5`; `tessreduce.py`, `adaptive_background.py`, `fit_crossfit_glare_flat`, and `bkg_method='default'` untouched):
    - `_classify_imaging_components` (col/row median `beta > 0.3`, drop failing runs `<4`, `<=64` `float32` frames) + coefficients-only `multi_comp` CPU/GPU component-isolated spline path (`s22_shadow` fixed: `m/s 1.51->1.02`, `z5d 122.74->2.81`, `psd 800.2->5.6`, `M1 0.88->0.16`, `Q5=0.9962–1.0007`).
    - Opt-in `_apply_strap_column_shrinkage` (`strap_col_shrink_tau=0.0` default, direct-call only; even `tau=1.0e-4` drops on-strap `Q5` by `-1.3..-1.8%` on 90-row cutouts).
    - Streaming peak-30 empirical noise diagnostics (`sigma_diff_counts`, `bkg_excess_rms_counts`, `bkg_mad_over_sigma_diff`, `imaging_mask_2d`, `n_imaging_components`).
    - Verified `266x266` marginal RAM = `0.875 GB / 1000 frames` (`0.348 GB` net of outputs); `pytest`: `167 passed, 26 skipped, 0 failed`.
    - Rejected: `poly_deg=1` flat, anisotropic ridge-splines, `T1-chk`, linear `T1-rn`, `Q2a` cross-chunk arc template, `T1_3term` `[B0, Gx, Gy]`.
    - Documented `F6` limits: small imaging components (`<15 px`/`<400 px^2`) -> `NaN`, `strap_col_shrink_tau` direct-call only, `hi_cut` step when `tau > 0`, boundary-adjacent strap wings unmodeled.
    - Single-sector limit confirmed: 1-block PRNU (`s20_cliff`, `s20_c12`, `s67_south`), evolving curved caustics (`s94_326`/`s94_331`), and 3-block `minmod` `s94_326` `ghost = -0.70 sigma` (`psd 179.8->291.2`). Next proposed step: **`T0` multi-sector same-CCD Earthshine flat** from MAST.
    - Artifacts: `../data/benchmark/bkg_review/checkpoints/ckpt_final_v2.png`, `claude_3d_bkg_fable_round4.json`, `claude_3d_bkg_final_audit_v2.json`, `iter7_checks.json`.

# TESSreduce speed/quality re-evaluation (branch eval-speed-quality, from dev 1ee426d)

Started 2026-11-07. Goal: find reduction/photometry changes that improve final quality and/or speed, each judged by
objective metrics against the unmodified code.

## Harness (this directory)
- `profile_reduce.py`, `profile_serial.py`: cProfile of a full (parallel) and a single-core 200-frame reduction.
  Results in `../data/benchmark/profile_*`.
- `eval_reduction.py <tpf> <label> <variant> [kw=val]`: reduce a cached cutout, save stage timings, sha1 hashes
  of bkg/flux/ref/shift/lc/mask (bit-identity of refactors), target lc, Q1 and Q2. Output
  `../data/benchmark/eval/<label>/<variant>/`.
- `inject_uncatalogued.py`: Q5, background absorption of injected uncatalogued static transients and moving
  sources (clean vs injected reduction, per-frame absorbed and recovered fractions).
- `e1_no_resampling.py`: E1 experiment, same scene model fitted on the aligned cube vs per-frame on the raw
  frames (no interpolation of science pixels) vs reference-shifted difference frames.
- Prototypes with identity tests: `test_smooth_bkg_weights.py` (S1), `test_control_projection.py` (S2),
  `test_clipped_std.py` (S3, dropped: astropy's fast path is already faster), `prf_cache_proto.py` (S5).

## Metrics
Q1 1-h precision vs mag (ppm) of catalogue stars via diff_lc(diff=False); TOI-519 S61 cut uses the TIC list of
`data/precision_toi519_s61.json` so TESS-SPOC/QLP compare directly. Q2 false flux at empty positions of the diff
cube (fast and 6-h-slow robust scatter). Q3 TR vs ZTF/ATLAS on the Fausnaugh SNe (`fausnaugh_retest.py`,
`fausnaugh_bitmask_figure.py`). Q4 injection recovery at the target (`kernel_tests/axk_injection.py`). Q5 as above
(user: astrophysical flux of uncatalogued sources must not go into the background).

## Findings so far
- yzo (S31, 3445 frames, 90x90, 18 cores): 59.6 s; background passes 51%, Gaia network query 8 s, PRF listing
  from MAST 3.7 s, select_scene_model 6 s (13k lstsq), alignment 4.4 s. TOI-519 S61 (~12k frames): 261 s, griddata
  background 49 s of pass 1.
- Q1 baseline TOI-519: TR/SPOC 1.31 (Tmag<11.5), TR/QLP 0.97. Formal scene errors are 1.4-2.6x too large relative
  to the measured 1-h scatter (E2).
- Cutouts: yzo `~/.lightkurve/cache/tesscut/tess-s0031-4-3_100.883958_-72.590369_90x90_astrocut.fits`,
  TOI-519 `tess-s0061-2-3_124.606950_-19.662917_90x90_astrocut.fits`.

## Current defaults changed on this branch (evidence; commits af27aa1, 9d40d09, b3fff6a; summary 2026-11-08)
Read with ../../../../writting/tessreduce_v2__ApJ_/CONTEXT.md (paper context; its 29 Oct "kernel matching parked"
entry is SUPERSEDED by the default below, pending the retest of its failure cases fqv/ghq/adw/cdj recorded there).
1. Weighted scene fit (inverse-variance per frame from the TPF error image): yzo T 8-10 434 -> 253 ppm, TOI-519
   TR/PDCSAP 1.36 -> 1.06; Q2 unchanged on yzo, toi519 slow 0.55 -> 0.87 counts (watch). E13.
2. Per-pixel error propagation (scene_pixel_err=True): formal/measured 2.46 (expect 2.45). E2.
3. Matched-filter source hunt restricted to uncatalogued peaks (sourcehunt_method='matched'): injections >= 80
   counts hunted in 100 % of frames, paired Q2 1.000/1.003 vs legacy. Q5.
4. Kernel matching per frame (kernel_match=True, 5 px, no smoothing, FLUX-CONSERVING sum = 1 since 9 Nov) for the DIFFERENCE path; stars on the
   pre-kernel frames (star_frames='nokernel'): yzo day-21 static-star step +2979 -> -171 ppm; Fausnaugh set 9/12
   better early rms (bqr/jjf worse, attributed); ftl over-corrected (+2200..+4500 ppm static residual in orbit 1:
   the kernel removes the field mean of a per-star, phase-dependent resampling term). NOT yet retested on the
   29 Oct failure cases (fqv step, ghq bump, adw, cdj) -> retest_parked_targets.py.
5. Scattered-light frame flags lc_flags (mission Straylight bits, sky > 10x median); default bitmask kept.
6. Single pass-2 background smoothing scale (high_bkg_smooth=None = bkg_gauss_sigma): ftl step -9.7 -> -0.6
   counts, early rms 12.1 -> 8.2 ISIS units; neutral on 7 fields (Q2 within 0.07 counts).
7. Speed (bit-identical): griddata weights once per mask, QR control scoring, Gaia/PRF caches; yzo 66 -> 39 s.
Opt-in only (tested, not default): cotrend (field vector), resample_template (pooled day-scale 0.986, neutral),
phot_method 'epsf'/'direct' (worse everywhere), event_time reference (Ryan: a workaround), star_frames='kernel'
(day-scale 1001 -> 620 at a 1-h cost 251 -> 293), kernel_smooth > 1 (worse at 1 h).
Known, unresolved: per-star resampling bias with inter-orbit pointing offsets (ftl: up to 2.4 %), the real PSF
regime changes (yzo day 21: kernel handles the field mean), faint-star background leakage in high scattered light.

## Package changes on the branch (committed af27aa1; this section is the 7 Nov speed record)
- S1 `helpers.LinearBackgroundInterpolator` + `smooth_bkg_cube` (griddata weights once per mask); used by
  `background()`; identical to Smooth_bkg to 4e-14.
- S2 `scene_photom.select_neighbours_by_controls.score`: QR projection instead of lstsq per control (1e-9 rel).
- S5 `catalog_tools.cache_dir`, on-disk Gaia query cache (~/.tessreduce/gaia); `scene_photom.local_prf_dir` PRF
  files cached in ~/.tessreduce/prf (identical PRF, 0.02 s vs 0.7 s per bucket).
- diff_lc: removed two unused full-cube nanmedians.
- Noted, not fixed: `helpers._shift_ref_one` swaps the shift axes ([-s[1], -s[0]]) relative to `_shift_one`
  ([s[0], s[1]]); unused by reduce() (shift_images(median=True) is never called).

## Results 2026-11-07
- speed1 (S1+S2+S5+diff_lc dead code) vs baseline on yzo: bkg/ref/shift/mask/lc hashes identical, Q1/Q2 identical,
  reduce 66.3 -> 47.8 s, Q1 photometry of 194 stars 150 -> 13.5 s; TOI-519 reduce 261 -> 207 s, Q1 identical to
  1.6e-10 ppm. Full-cube flux check: max |diff| 3.6e-12 in 81 frames, strap columns only (QE from the pass-1 background, summation order), no NaN differences; final bkg and lc bit-identical.
- E1 (no resampling of science pixels) on yzo: direct/aligned precision 0.97-1.04, empty-position false flux identical
  -> resampling is not the bright-star limit. Dropped.
- Q5 injection on yzo (first pass): well-separated uncatalogued sources recovered 93-99 % (static, 20-1200 counts,
  relative to the expectation after the reference's share) and 96-98 % (moving, 0.3 and 0.05 px/frame); sources
  >=300 counts get bit 8 (source hunt). Two bad cases were my layout (injections 3-7 px apart). Rerun with >=10 px
  separation and a frozen-clean-background recovery queued.
- S34 cam2 ccd3 cuts 38/45/46/47 (job 20191660, 32 cores, 8-10.5 min each): 56,741 stars; TR/SPOC 2.1 (T 7-9),
  1.47 (9-11), 1.14 (11-13); TR/QLP 1.79, 1.11, 0.71, 0.56 (13-14). Bright floor 260-300 ppm at T 7-9. Figure
  `precision_s34_figure.py` -> figures/precision_s34_v2.pdf, paper text + caption written, compiles (19 pages).
  Tables in ../data/precision_s34/, numbers in summary.json.
- ozstar note: cpus-per-task must be a factor of 32 now (64 rejected).

- E4/E6 common mode (33 yzo, 30 toi519 isolated stars): one robust vector (per-frame median of the other stars'
  12-h-detrended residuals, leave-one-out) removes 50-65 % of the bright-star variance on yzo (472->293, 413->283
  ppm at T 8-11), 5-10 % on toi519. Multiplicative (fitted fractional scale ~0.9-1.0 at all T<12), fast (90 % of
  variance <3 h), uncorrelated with shifts (|r|<0.02), background level (0.04-0.12), PSF width column (E7, no
  change), residual alignment offset (E8: 0.001-0.006 px rms, <8 % variance). Cause unknown; cotrending works.
- Package: `tessreduce.common_mode()` + `cotrend()` and `diff_lc(cotrend=True)` (opt-in, stellar LCs only) added.
- Source hunt bug: par_psf_source_mask gave StarFinder an absolute threshold (frame median + sigma*std, sky
  included) while StarFinder normalises the kernel to peak 1 (sum ~4) and thresholds the convolved image -> only
  the strongest few local maxima were masked (sigma 3 vs 5 identical; 20-300 count injections never hunted).
  Replaced by a matched filter in S/N on the sky-subtracted frame (source_hunt_patch.py); Q5/Q1/Q2 runs queued.
- Q5 (separated injections, old hunt): recovered 0.93-0.98 static, 0.96-0.98 moving; with the clean background
  0.95-0.985 -> background absorbs 0.5-4.5 % (most for 20-80 counts); 9x9 stamp holds 98.5 % of the PRF.

- Cotrending in the package (diff_lc(cotrend=True), leave-out radius 3 px): yzo Q1 434->299 ppm (T 8-10),
  417->294 (10-11), 543->441 (11-12), 779->722 (12-13), unchanged fainter; toi519 -7 % at T<12, TR/SPOC 1.29->1.16,
  TR/QLP 0.93->0.88. Never worse. E7b (dxx, dyy, dxy columns): no change -> PSF shape ruled out.
- Matched-filter hunt (yzo): >=80-count and moving injections hunted in 100 % of frames (300+), recovery equals
  the clean-background recovery for >=300 counts, 80-count 0.934-0.940 -> 0.948-0.961, moving 0.961/0.975 ->
  0.971/0.980; Q1 unchanged (<0.5 %), runtime unchanged; Q2 paired test vs legacy queued (sourcehunt_method).

- Paired Q2 on yzo (46 identical positions): matched/legacy false flux 1.000 (fast) and 1.001 (slow), 23-24 of 46
  worse -> no harm. The legacy path reproduces the speed1 background hash exactly.
- TOI-519 with the matched hunt: static recovery 0.965-0.998 (>=80 counts) but Q2 slow 0.55->1.11 counts and
  moving-source summaries on 2-15 frames (near-star cut) -> added `exclude` (catalogue mask) to the hunt so it only
  masks uncatalogued peaks; coverage diagnostic + hunt_mf2 inject/eval queued.

- Paired Q2 on toi519 (74 positions): matched/legacy 1.003 fast, 1.012 slow (46/44 of 74 worse; mean diff
  +0.007 +- 0.041 counts) -> no harm. Coverage: both hunts mask ~33 % of the frame; the hunt restricted to
  uncatalogued peaks (exclude = catalogue mask bits 1|2) is the default. TOI-519 moving recovery over all frames
  0.946/0.971 vs 0.981/0.983 with the clean background (1-3.5 % still absorbed there).
- E2: per-pixel error propagation (scene_pixel_err=True) matches the empty-position scatter on yzo (1.76 vs 1.73
  counts), 25 % high on toi519 (4.27 vs 3.42); star-level ratio unchanged (5.6 / 8.8) -> e2_check queued.

- E2 done: propagated per-pixel errors (scene_pixel_err=True default; eflux kept always as float32, divided by the
  per-frame QE) match the point-to-point scatter of faint stars (0.9-1.1x); formal/measured 1-h ratio 2.46 (yzo,
  expect 2.45) and 4.17 (toi519, expect 4.24) at T 13-15.5; bright stars below the ratio because of the systematic
  floor. Fallback without pixel errors: p2p scatter about a 12-h running median. Old formal errors were up to 170x
  too large on blended stars.

- Jitter: the fast common mode correlates -0.76 with Quat1_StdDev (intra-exposure jitter RMS) on yzo (-0.55, -0.38
  other axes; -0.15..-0.22 on toi519); regressing on quaternion sigma^2 recovers part (472->391 vs 293 field vector).
  E11 joint per-frame PSF moments (shared across stars, leave-one-out): moments ~1e-4 px^2, no gain on either
  cutout -> the model-PRF second derivatives are not the right basis (model != true PSF). Field vector stays.
- Ryan accepts more compute for better precision (2026-11-07).

- Pipeline comparison (E12, yzo, 13 stars T<11.5): frames kept are the same (SPOC SAP 3445, QLP 3445, ours 3445;
  our precision on their frames unchanged). Per-frame fractional residuals: corr with jitter RMS ours -0.23/-0.25,
  SPOC -0.12, QLP -0.03, our own 5x5 aperture -0.07 -> the fixed-PRF scene fit is jitter-sensitive, apertures are
  not. Precision: scene 436, our 3x3 aperture 366, 5x5 466, SPOC SAP 345, PDCSAP 339, QLP SAP 366, KSPSAP 373 ppm;
  cotrended scene (E6) 299. S34: SPOC SAP vs PDCSAP differ 3-10 %, QLP SAP vs KSPSAP 1-3 % at the 1-h metric.
- QLP (Huang+2020): difference imaging vs a 40-frame reference, 5 circular apertures (1.75-8 px), annulus
  background, flux = dF + F_TIC (catalogue flux!), quaternion-based frame rejection, ensemble bad-frame bit 13
  (=4096, 13.5 % of S31 frames; lightkurve default bitmask does NOT drop it). TGLC (Han & Brandt 2023, public,
  tglc 0.8.1 in ~/venvs/tglc): per-frame 2x-oversampled 11x11 ePSF (529 values + 6 bkg) by linear LSQ to all Gaia
  stars, target = Gaia flux + fitted perturbation (catalogue denominator again), 3x3 aperture on the residual image.
  SPOC/QLP code not public. E12b (QLP denominator) and a TGLC run on yzo queued.

- E12b (QLP denominator, 6 stars T<11): F_TIC/F_scene = 0.94 -> QLP's catalogue normalisation slightly worsens
  its fractional scatter (268 -> 238 ppm if renormalised); QLP dF scatter in counts (8.0) between our 3x3 (7.4) and
  5x5 (9.5) apertures; scene dF 13.5. QLP bit 13 (4096) ensemble flag, 466/3459 S31 frames, lightkurve default
  keeps them; applying it takes QLP 366 -> 268 ppm. Like-for-like frames test rerun queued.
- E14 beaming (Horizons -95, B=4): yzo 14 ppm/sector (ecl. lat -85), TOI-519 159 ppm drift/sector + 30 ppm p-p
  orbital; deterministic and correctable. E14b check on TOI-519 queued. E13 per-frame ePSF scene prototype
  (benchmark/e13_epsf_scene.py) queued: ePSF_t = model + delta_t on a 23x23 node grid, one normal matrix for all
  frames, leave-one-out test vs fixed PRF, 3x3 aperture, cotrended variants. Ryan wants the scene LC more precise
  than apertures (2026-11-07).

- E13 per-frame ePSF (yzo, 168 stars, 23x23 nodes, 1 s for 3445 frames): unweighted fits T 8-10 424 -> 281 ppm
  (3x3 aperture 262); better than the aperture from T~11 down. KEY: inverse-variance WEIGHTED per-star fits make the
  fixed-PRF scene fit 233 ppm at T 8-10 (aperture 262, SPOC SAP 345, QLP 366), 272 at 10-11, 456/754/1502 vs
  aperture 507/966/2357; the ePSF then adds nothing (bright) to 3 % (T 13-14); cotrending no longer helps.
  -> package: scene_photom.fit_scene_lightcurve(weighted=True) batched per-frame weighted solve (verified vs lstsq
  4e-15), on by default when pixel errors exist. Eval (Q1/Q2/injection) with it queued as variant 'weighted'.
- E14b/c: TOI-519 slow field flux scale rms 2500 ppm over the sector (range -5500..+2600 ppm; corr -0.5 with the
  background level; -5500 ppm at days 18-20 with no background excursion) >> beaming (41 ppm). Pipeline comparison
  of the slow scale (SPOC SAP/PDCSAP, QLP SAP, ours scene, ours 3x3) running (e14c).
- MAST was hanging (E9 downloads, TGLC TIC query); those runs were killed; retry later: e9 (sequential downloads),
  run_tglc.py, e12b rerun (like-for-like QLP frames).

- Weighted scene fit, full package path (variant 'weighted'): yzo T<11 434 -> 253 ppm (8-10: 251, 10-11: 259,
  11-12: 429, 12-13: 738), faint unchanged, Q2 unchanged, reduce 48 -> 39 s, formal/measured 2.5 (expect 2.45).
  TOI-519 T 8-10 315 -> 259; TR/PDCSAP 1.36 -> 1.06, 1.25 -> 1.14, 1.22 -> 1.06; Q2 fast 3.09 -> 3.30, slow 0.55 -> 0.87
  counts (watch). Injection recovery unchanged (0.94-0.98 static, 0.97-0.98 moving).
- E14c (TOI-519, 24 stars): slow field scale rms ours scene 2127 (corr +0.74 with bkg; +3800 ppm on the
  high-background days), ours 3x3 1695, SPOC SAP 1703, PDCSAP 191, QLP SAP 561 ppm. The drift is in the raw data
  for everyone; QLP's reference subtraction + annulus suppresses it; QLP's TIC denominator cannot explain a 3x
  (F_TIC/F_meas = 0.94, E12b) -> E14d counts test queued. Weighted E14c rerun queued.

- E14d (TOI-519, 24 stars, counts): QLP slow dF 8.3 counts rms vs ours scene 14.6, ours 3x3 30.9 (QLP/3x3 0.30,
  QLP/scene 0.60); F_TIC/F_scene 0.93 -> QLP's TIC denominator inflates its amplitudes ~7 %, does not explain its
  stability (real: difference imaging vs per-orbit reference + annulus). E14c weighted: per-star slow rms ours scene
  3924, 3x3 5993, SPOC SAP 1922, PDCSAP 516, QLP 1307 ppm; field division helps little -> star-specific.
- yzo day-21 discontinuity: no gap; jitter rms halves at day 21.0 (7.0e-6 -> 3.4e-6) -> pointing regime change.
  E15 (injected constant catalogued sources: pipeline vs frozen bkg, fitted offsets, real stars, jitter panel)
  running on yzo then toi519.

- E15 (trend origin, injected constant catalogued sources, yzo/toi519): slow trends 2300-13000 ppm (yzo),
  5400-35000 (toi519), identical with the frozen clean background (-> not the background), fitted offsets
  0.001-0.02 px (-> not the alignment measurement). Clean sources correlate |r| 0.85-0.99 with the shifts; the
  per-frame fit on the UNRESAMPLED frames (PRF at p_ref - shift_t) cuts their slow rms 2-12x (2553->579, 2266->193
  ppm) -> order-5 resampling of the undersampled PRF biases the flux by ~0.2 % as a function of sub-pixel phase.
  Real stars: slow 830-2550 ppm unchanged by the direct fit -> their day-scale term is the PSF/jitter regime
  (day-21 step) -> per-frame ePSF needed; slow-rms test added to e13 (queued).
  Plan for the package: stellar photometry on raw frames, per-frame weighted, per-frame ePSF (phase-binned normal
  matrices since the shift is common to all stars).

- E13 day-scale rms (yzo, weighted, aligned cube): fixed 1473-3987, ePSF 1405-3144 (5-35 % better), 3x3 on raw
  frames 1734-3282 ppm -> day-scale wander 0.15-0.4 % in every method; needs ePSF on the raw frames (no
  resampling) + crowding handling. E15 toi519 direct fit: clean 20000-count source 5414 -> 154 ppm; crowded
  positions (bkg_excess 1-1.7 %) unchanged.

- Package: `tessreduce/frame_psf.py` (EPSFGrid, FramePSFModel) + `tessreduce.frame_psf_model()` +
  `diff_lc(phot_method='epsf')` (stellar LCs only, raises for diff=True). Unresampled frames (raw/qe minus the
  shifted-back pass-2 background), base ePSF nodes + star amplitudes alternated on the reference (bilinear
  rendering of PRF samples biased amplitudes ~10 %), per-frame delta_t per phase bin of the shift (1/16 px; yzo 2
  bins, 5 s), photometry per frame with per-bin cached renderings (0.3 s/star). Flux reported as amplitude x
  rendered 9x9 sum of the base; ePSF/scene = 1.05-1.08 constant (base keeps ~3 % more light outside 9x9 than the
  model PRF) -> the 'epsf' path needs its own zeropoint later. Eval chain (Q1 + slow_ppm both cutouts, weighted2,
  E15 yzo/toi519 with the ePSF line) running (task byq3zxyrw).

- Field set (fields.py: cdj S21 30-min, s32_ecl S32 10-min ecl -18, s43_ecl S43 10-min on the ecliptic,
  s57_200s S57, s67_south S67 200 s) + run_field_set.py. Baselines (weighted scene): 1-h T 8-12 130-670 ppm,
  formal/measured 2.1-2.5 (10/30 min) and 3.5-4.3 (200 s); day-scale 1000-15000 ppm bright, 6000-28500 ppm
  T 13-15.5 (worst s67_south) -> main target. eval_reduction now saves all Q1 light curves (lcs.npz).
- ePSF path: broken for faint/crowded stars (toi519 recovered 2-12x injected, day-scale 2e4-7e4 ppm); yzo bright
  stars still better at 1 h (207 vs 251). epsf_debug.py queued after the field set (frame_psf_model verbose fix).

- dayscale_analysis.py (weighted2, 7 fields): field-common slow scale 900-5400 ppm rms, strongly tied to the
  background level in the worst fields (s67 -0.86, s43 -0.62, toi519 +0.78); dividing it out helps bright stars
  20-60 % in some fields, faint stars not at all: T 13-15.5 slow rms 4000-43000 ppm, star-specific, correlated
  with the sky (|r|>0.5 for 84-87 % of s67 faint stars) -> additive background leakage into faint stars at high
  scattered light is the dominant day-scale term. faint_dayscale_diag.py (s67) queued after the ePSF checks.
- frame_psf fix: full catalogue model subtracted before the node fits (base and per frame), perturbation fitted
  on bright-star pixels only; checks running.

- S67 faint-star diagnostic: sky 93 -> 54,699 counts/px (500x) in 10.7 % of frames; faint stars' slow flux
  correlates -0.6..-0.98 with the local background model and sky; local model slow rms 6700 counts/px. The
  day-scale 'instability' in s67/s43/s32 is the extreme scattered-light episodes, which the mission marks with
  Straylight bits (2048/4096) that the 'default' bitmask keeps (87-100 % of the >10x-sky frames carry a bit;
  none is 4096). Decision pending: hard bitmask / own sky flag + lc quality.

- With scattered-light frames excluded (Straylight bits 2048|4096 or sky > 10x median): faint-star day-scale
  rms s67 41000 -> 8200, s43 12300 -> 9900, toi519 11700 -> 10000 ppm; all fields 0.5-1 % for T 14-15.5 (includes
  real variability) -> injected constant sources remain the clean day-scale metric.
- Package: `flag_frames()` -> `lc_flags` (bit 1 mission straylight, bit 2 sky > 10x median), called in reduce();
  `phot_method='direct'` (frame_psf.FramePSFModel(fit=False).direct: model PRF at p_ref - shift_t per frame,
  weighted, neighbours rendered with the model PRF, per-bin cached); ePSF fits made lazy (fit=False).
  Direct-path eval on all 7 fields queued after the ePSF checks (background-degeneracy fix).

- Direct path (package) evaluated on 7 fields: WORSE than the weighted scene fit everywhere (1-h +15-25 %,
  day-scale up to 10x worse, toi519 faint catastrophic) although E15's direct_fit cured injected drift ->
  implementation difference (neighbour subtraction with catalogue fluxes / phase binning); direct_debug.py queued.
  ePSF signal-pixel restriction fixed (absolute threshold 0.5 x median pixel error); checks running.

- ePSF after the threshold fix: yzo epsf/scene 1.02-1.04, delta integral ~0, 1-h 178-263 ppm on the smoke stars;
  toi519 injected source recovers 1.01-1.06 but slow rms 8000-15000 ppm (scene ~5000) -> per-frame delta_t still
  carries slow structure in the crowded/high-sky field. E15 (ePSF line) + Q1 'epsf' on both cutouts queued after
  direct_debug.

- direct_debug (yzo): package direct == E15 direct_fit without neighbours (367/372 ppm; the phase binning is
  harmless); catalogue-flux neighbour subtraction harms blended faint stars (T 14: 1963 -> 3537 ppm) and no
  subtraction collapses a blended T 15 star (flux 0.5) -> direct now uses reference-fitted amplitudes with the
  model PRF (`fit_amplitudes`, F_model). Field-set rerun 'direct2' running.
- ePSF Q1: yzo 1-h 199/228 ppm at T 8-11 (vs 251/259) but day-scale 2886 vs 1001; toi519 worse everywhere
  (355 vs 259; day 4x); E15 ePSF line inconsistent with eval (recovered -0.3..5) -> epsf_e15_consistency.py queued.

- direct2 (fitted neighbour amplitudes, subtracted): still worse than the weighted scene fit on all 7 fields;
  T 14 star 3606/16107 with neighbours vs 1963/2757 without -> subtracting rendered neighbours (model PRF,
  per-frame positions) injects phase-dependent wing residuals. Now: in-stamp neighbours as free per-frame
  columns (as the scene fit), margin neighbours subtracted. direct_debug queued after epsf_e15_consistency.

- Direct path with free in-stamp neighbour columns: worse again (yzo T 8.9: 469 vs scene 355 ppm) -> the scene
  fit's neighbour selection by control positions + shared solve is what works; 'direct' stays experimental, not
  recommended. ePSF consistency: eval == injection setup exactly; E15's bright uncatalogued injections distort the
  per-frame PSF fit (limitation, not a bug).
- yzo day-21 break: SN diff flux steps +0.06 mJy at day 21.0 and ALL field stars step +2400 (T 8-10) to +6600 ppm
  (T 14-15.5) where the jitter rms halves (first low-jitter frame day 20.89) -> PSF-regime change; reference
  stacked in the sharp regime (day 22.3) -> negative residual before day 21. Fix candidates: kernel matching,
  kernel per jitter regime. yzo_reference_fix.py (pre-explosion ref, +kernel_match, +orbit_ref) running.

- yzo day-21 break: reference choice irrelevant (+0.061 with post-peak or pre-explosion ref), per-orbit ref
  kills the real rise (not for transients); kernel matching per frame -> -0.030 mJy (half, overshoot). Pre-explosion
  ref gives peak 1.77 mJy (post-peak ref made it 0.16). Added kernel_size / kernel_smooth (running median of the
  per-frame kernels within orbits); variants 5/13, 7/13, 5/37 running (yzo_kernel.log).

- Kernel matching decides the day-21 break: static-star residual step +2979 ppm (none) -> -171 ppm (5-px kernel
  per frame; IQR -746..+104), slow rms 733 -> 648, empty false flux unchanged; smoothed kernels no better.
  kernel_size/kernel_smooth options added (defaults 5/1). Injection + eval with kernel_match=True on yzo running;
  if clean -> candidate default for the difference path (then Fausnaugh SN set + field set).

- kernel_match=True on yzo: injection recovery unchanged, Q2 unchanged, reduce time unchanged; stars on the
  kernel-matched frames: 1-h worse for bright (251 -> 293) but day-scale better (1001 -> 620) -> package now keeps
  `_flux_nokernel` (float32) for diff_lc(diff=False) and uses the kernel-matched cube for the difference path;
  kernel_match default True. Verified: kernel2 Q1 == weighted2 (max 0.005 ppm, float32), Q2 unchanged, kernel 1.05 s. Fausnaugh SN retest with the
  new defaults (previous results backed up in data/fausnaugh_retest_prev) queued.

- E16 resampling correction (model-PRF bias per frame): halves the drift of injected model-PRF sources but makes
  REAL stars worse (model predicts 6600-29000 ppm bias ranges vs 1000-3000 observed); field-wide scale alpha =
  0.03-0.22 with wide IQR -> the real PSF is smoother than the model, resampling is NOT the dominant real-star
  day-scale term. Dropped. Real-star day scale: PSF regime (kernel-matched frames: bright 1001 -> 620 but 1-h
  251 -> 293) -> testing stars on kernel-matched frames with smoothed kernels (star_frames='kernel',
  kernel_smooth 5/13/37) for both.

- Stars on kernel-matched frames (yzo): per-frame kernel best (1-h 293 / day 620 at T 8-10 vs nokernel 251 /
  1001); smoothed kernels worse at 1 h (397/388/321) with the same day-scale -> `star_frames` option kept, default
  'nokernel' (1-h precision first, Ryan's stated priority); 'kernel' documented for day-scale stability.

- Fausnaugh set with the new defaults (weighted + kernel): early rms better for 9/12 (dgc 0.90->0.33, lek
  0.51->0.30, zr 0.29->0.19), shape residual better for ibs/kyx/lek/adah; worse for bqr (15.5->18.1 %, rms
  0.39->0.45) and jjf (9.9->13.7 %, 1.24->1.35); aazx undetected (scale 0.08). fausnaugh_two.py: bqr/jjf with
  kernel on/off to attribute.

- Attribution: bqr kernel on/off 18.1/27.7 % shape, rms 0.451/0.489 (kernel better; bqr is a non-detection,
  scale <0); jjf 13.7/9.8 % shape (kernel slightly worse), rms equal. Kernel default kept.

- SN 2020ftl ('ISIS better' in Fausnaugh+23): per-frame noise identical to ISIS (3.81 vs 3.79 counts); the 8-h
  gap (11.9 vs 6.5 ISIS units) is a -7.7-count drift over the first 2 days from the automatic reference at day
  25.8 (after peak). Pre-explosion reference (first 3 d): early 8-h rms 1.09 counts = 3.65 ISIS units (ISIS 6.54,
  TR 1.8x better), drift +1.4, shape unchanged; kernel still helps (1.37 without). -> automatic pre-explosion
  reference when the event time is known.

- Package: sn_lookup now returns [ra, dec, sector, covers, event_mjd] (DataFrame column EventMJD);
  tessreduce(event_time=) or an obs_list from sn_lookup restricts the reference to frames before the event (1-d
  margin, >=30 frames) or >60 d after. Fausnaugh set rerunning with it (backups: _prev = old pipeline, _kernel =
  new defaults with the old reference).

- Ryan: the event-time reference is a workaround; the reduction must be stable to the reference choice. The
  ftl early drift (-7.7 counts / 2 d with the post-peak reference) = regime-mismatch residual of the static
  SN+host light at the sector start that the per-frame kernel does not fully remove. ftl_kernel_diag.py (kernel
  sums/moments through the sector, static-star residual drift at days 0-3, kernel 5/7/smoothed/none) running.

- ftl kernel diagnostic (post-peak ref): static-star residual +2200..+4500 ppm of flux through orbit 1 (days
  0.5-12), ~0 at days 24-26; without kernel -3300..-5000 -> the orbit-1 vs orbit-2 mismatch is ~0.4 % and the
  per-frame kernel flips its sign instead of removing it (kernel sum 0.995-0.998 = a -0.3..-0.5 % scale from the
  brightest stars that dominate the uniform-weight fit). Kernel sum 0 in day 0-1 (sky 1298: kernel fits failed?).
  ftl_kernel_variants.py: fit pixels unsaturated / moderate stars, weights 1/ref and 1/ref^2.

- ftl orbit-1 instability resolved into two mechanisms (ftl_additive_test, ftl_orbit_step[_analysis],
  resampling_schemes, ftl_resampled_fit, ftl_early_drift, ftl_step_day2, ftl_pass2_variants):
  (1) Resampling: orbit 1 sits 0.31 px (dy) from the orbit-2 reference; order-5 spline shifting of the
  undersampled PRF changes the fixed-template amplitude by -2.4..+0.2 % depending on each star's sub-pixel phase.
  Injected constant model-PRF stars reproduce it (-9000 ppm measured vs -10700 predicted by the proper forward
  model S(+s)[PRF(phi-s)]; E16's version rendered at the reference phase and was 5x too large). No interpolant
  fixes it (Fourier shift zeroes the median, spread stays), the round-trip reference does not cancel it, and a
  single kernel per frame can only remove the field mean (why the kernel over-corrects ftl by +2000..+4000 ppm
  and leaves per-star day-scale wander). Per-frame model-PRF template halves the real-star step (model PRF !=
  real PSF); an ePSF template (frame_psf.EPSFGrid base) is the next lever. Background hole bias < 0.1 e/s/px.
  (2) The SN's own early drift (-10 counts step at day 2.3, 8-h gap) is NOT resampling or the raw pixels (core
  pixel minus surroundings flat): the pass-2 background has a -10 count PRF-shaped bump under the masked SN/host
  hole in days 1-2.3 that vanishes within a few frames at day 2.3 = the fix_background_anomalies high-background
  regime switch (Earth/Moon angle < 30 deg or bkg > 300: sigma-2 smoothing, no anomaly pass). Adding the pass-2
  background back and fitting the local poly removes the step (-9.7 -> -0.2) and halves the day 1-6 drift.

- Fix adopted: `high_bkg_smooth` constructor option (helpers.fix_background_anomalies parameter); default None =
  bkg_gauss_sigma, i.e. no smoothing-scale switch between high- and low-background frames (the anomaly-pass skip for
  high-background frames stays; it was irrelevant). ftl_pass2_variants: smoothing scale alone makes the step
  (-9.7 -> -0.6 counts), SN early 8-h rms 3.07 -> 1.40 counts (~4.7 ISIS units vs ISIS 6.54, with the default
  post-peak reference); cost is +25 % slow false flux at empty positions only in the high-sky days of ftl.
  Field set (compare_variants defaults vs hbs4, 7 fields): Q2 fast/slow within 0.07 counts, 1-h and day-scale
  within noise -> neutral. Static-light term F_ref (P_t - P_0) over-corrects on the SN (host light is extended,
  no PRF resampling bias): 1.40 -> 1.96, shelved. Fausnaugh rerun with the new default -> data/fausnaugh_retest_hbs4
  (fausnaugh_retest.py now takes TR_KW / TR_OUT / TR_EVENT_REF; plain defaults otherwise).
  Remaining: per-star resampling bias (-8000 ppm orbit-1 star residual on ftl, phase-dependent) -> per-frame
  template with an ePSF; the model-PRF template halves it.

- Fausnaugh set with the single smoothing scale (compare_fausnaugh fausnaugh_retest fausnaugh_retest_hbs4): ftl early
  rms 12.07 -> 8.21 ISIS units (ISIS 6.54), jjf 4.36 -> 3.81, ten unchanged, shapes unchanged; 8/12 better. ftl
  without kernel matching reaches ~4.7 (ftl_hbs4_test): the kernel's field-mean correction over-corrects ftl, the
  per-star resampling term is what remains.

- ftl_epsf_template.py (per-frame resampled template S(+s)[PSF(phi-s)], nothing fitted per frame): model PRF halves
  the real-star orbit-1 step (total flux T 13.5-14.5 -16659 -> -7119 ppm, brightest -31523 -> -14263; diff-path
  static residual -13643 -> -4405). The reference ePSF (frame_psf base nodes, 2x grid) as the shape FAILS for the
  forward model: bilinear rendering at shifted phases is inexact, per-frame templates vary by tens of percent
  (-627464 ppm) - a rendering limitation, not physics; a smooth (spline, >=4x) empirical PSF would be needed.
  yzo run (windows around the day-21 jitter step) separates resampling from a real PSF change.

- yzo (ftl_epsf_template.py yzo): the day-21 step (-1500..-3000 ppm, d17-20.5 vs d21.5-25) is unchanged by the
  per-frame template -> a real PSF change (jitter regime), the kernel's job; the template only addresses the
  pointing-offset resampling (ftl, 0.31 px between orbits). Package: scene_photom.resampled_target_columns +
  per-frame design matrices in fit_scene_lightcurve (verified identical to the shared solve); constructor /
  scene_photometry option resample_template (default False). Decision test running: run_field_set rtemp +
  Fausnaugh set with resample_template=True (rtemp_chain.log).

- DECISION: resample_template stays opt-in. Field set (compare_variants defaults rtemp; pooled 876 stars): day-scale
  ratio median 0.986 (53 % better), 1-h 1.003, Q2 unchanged to +0.06 counts; only s57 (200 s) gains clearly
  (faint day-scale 0.70, but bright 1.14). Fausnaugh set neutral (8/12 marginally better, ftl 8.21 -> 8.61). The
  pointing-offset term is real but small in most sectors and the model-PRF forward model is only half right, so the
  day-scale budget is set elsewhere (PSF regime changes, background).

- Retest of the 29 Oct kernel failure cases (benchmark/retest_parked_targets.py, 2026-11-09; pre-explosion rms in
  e/s, 29 Oct / branch kernel on / branch kernel off): fqv 4.79 / 7.06 / 4.80 (gap step -4.92 / -3.47 / +0.59),
  ghq 2.32 / 2.72 / 2.53 (bump +6.09 / +1.90 / +7.70), adw 1.15 / 1.01 / 1.08, cdj 1.21 / 1.02 / 1.07. The kernel
  removes the ghq bump and the yzo step and helps adw/cdj, but costs fqv 47 % and ghq 8 % in pre-explosion scatter
  -> the default is a trade, not a clean win; the October lessons (fit on bright-source pixels only, local kernel,
  sharper reference) are the untested route to both. Kernel default kept pending Ryan's call.

- Kernel pixel selection (kernel_variants_six.py, 2026-11-09; options kernel_min_ref / kernel_radius added to
  kernel_matching, defaults 0 / None): on 90x90 cutouts the bright-pixel and local fits are under-constrained
  (41-240 pixels for 26 kernel parameters) and inject scatter: fqv min_ref 100 pre rms 18.0, radius 25 20.3
  (default 7.06, none 7.25/4.80 detrended); min_ref 300 gives fqv 7.36/4.89 but step -5.06; ghq min_ref 100 bump
  +9.3 (default +1.9); cdj radius 25 1.77 (default 1.02); yzo all variants remove the day-21 step; ftl radius 25
  best early rms (1.37 vs 1.88 none / 2.02 default) but static residual still +2062 ppm. No variant beats the
  all-catalogue-pixel fit across the six cases -> defaults unchanged; the October local-kernel result (27 sources
  on ghq) does not transfer to a per-frame unsmoothed linear kernel. The fqv scatter cost of the kernel default
  (4.80 -> 6.75 detrended) stands unresolved.

- Kernel regularisation (kernel_variants_six.py, 2026-11-09; logs kernel_ridge_six.log, kernel_conserve_six.log):
  ridge toward the identity (fraction of the median normal-matrix diagonal) switches the kernel off at any strength
  >= 0.3 (yzo step and ghq bump return) -> not a middle ground at that scaling. Temporal smoothing 37 keeps the step
  corrections, ghq 2.72 -> 2.57, fqv unchanged (its cost is a slow systematic, not noise). FLUX-CONSERVING kernel
  (sum = 1, match_kernels(conserve=True), constructor kernel_conserve): ftl static orbit-1 residual +4678 -> +1162
  ppm and early 8-h rms 2.02 -> 0.56 (no kernel 1.88); yzo static-star day-21 step -547 -> -162 ppm (SN diff step
  0.24 -> 0.85 lc units, no kernel 3.89); adw 1.01 -> 0.99; cdj/ghq unchanged; fqv unchanged (6.81). Smoothing on
  top of sum=1 hurts (fqv 8.4, ftl 2.8). Candidate default: field set + Fausnaugh set with kernel_conserve=True
  running (conserve_chain.log).

- ADOPTED kernel_conserve=True (default, 2026-11-09). Field set vs defaults: Q2 false flux better or equal in every
  field (cdj fast 1.93 -> 1.20, slow 1.63 -> 0.93; toi519 slow 1.12 -> 0.94; s32 0.51 -> 0.47; s57 0.61 -> 0.58;
  yzo/s43/s67 within 0.02), star precision unaffected (stars on the pre-kernel frames). Fausnaugh set (ISIS units):
  ftl 8.21 -> 6.80 (ISIS 6.54), jjf 3.81 -> 3.65, dgc 0.95 -> 0.69; worse axk 1.13 -> 1.27, kyx 2.33 -> 2.57, zr
  0.52 -> 0.56, bqr (non-detection) shape 15 -> 26 %; 5/12 better. Six cases: ftl/yzo static residuals 4x smaller,
  adw better, ghq/cdj/fqv unchanged. Physically justified (no transparency changes); the SN mix is noted as a
  watch item for the kyx/axk fields.

- RELEASE 2.1.0 (2026-11-30): dev (primary feature line) merged into main via PR #52 (aa0103c), tag v2.1.0. dev now
  also holds main's #48/#49, Hugh's #50 (stack_ref one-sided cut + nearest-frames fallback, tests/test_stack_ref.py)
  and the alignment caps (SepAligner brightest 200 = align_max_sources; residual_shifts brightest 200 + one batched
  solve; yzo shifts/Q1/Q2 identical). James's #51 (random-200 cap + joblib chunks on residual_shifts, targeted at
  main from old dev) is superseded by this; still open pending Ryan's word on closing it. No crediting in code.

- residual_shifts robustness (residual_shifts_robustness.py, TOI-519 10,654 frames): 67 peaks qualify on a 90x90
  cut, so the 200 cap never acts there; brightest-200, random-200 and uncapped shifts identical (99th pct 0.0000 px,
  rms 0.0011); batched solve 0.1 s vs 1.1 s for one lstsq per frame in joblib chunks on 18 cores. Saturated peaks
  (> 0.7 x reference max, the aligner's convention) excluded from the brightest-first selection (sat_frac). Kept.

- PR #53 (Hugh, ref_image: supply a reference image, e.g. orbit 1's saved Ref.npy for orbit-by-orbit TESSELLATE
  reductions) merged into dev 2026-12-02 (926a20b), Claude co-author line in his commit allowed by Ryan.
  TODO (not now, Ryan): real-data test - reduce yzo orbit 2 against its orbit-1 reference vs the full-sector
  reduction; continuity across the orbit join, static-star residuals (inter-orbit pointing offset -> per-star
  resampling term, up to 2.4 % on ftl), false flux. Also open: orbit_ref=True silently overrides ref_image.

- Package review & bug fixes (2026-12-11, variant `review_fixes` vs `v210_baseline` at 46ba37e):
  Fixed `_ccd_col_row` PRF indexing (removed `-size//2 + 45` / `-size//2 + 1` offset that shifted row by -44 px on
  90x90 and (-88, -132) px on 266x266 cuts; added `_fix_cutout_position` on direct cubes honoring `col_offset`),
  switched `psf_source_mask` to `_prf_cache` + top-level picklable callables for `backend='multiprocessing'`
  (`bench_multiprocessing_hunt.py`: 400 frames / 4 cores 10.02 s serial fallback -> 5.83 s multiprocessing, 5.81 s
  loky, bit-identical), fixed `obs_list` `_event_time`, re-raised exceptions in `reduce()` with `finally:` cache
  cleanup, warned when `orbit_ref=True` overrides `ref_image`, added `ln(10)/2.5` zero-point error propagation in
  `to_flux()`, fixed `R_val` color dereddening, `savgol_smooth_3d(sigma_clip=None)`, `_get_gaia` empty-VizieR
  fallback, `frame_psf` `_zp_fallback`, `psf_flux(ext_shift=None)` `&`->`and` and `error**2`, `_shift_ref_one` axis
  swap, `diff_lc` aperture double-ref, `Cat_mask` short-cube index, `gaia_tess_mag` scale in `catalog_tools`,
  `beautifulsoup4` in `setup.py` + `pyproject.toml`, and `tests/test_review_fixes.py` (149 passed).
  Eval: yzo reduce 38.95 -> 37.38 s, Q2 1.720/0.396 -> 1.716/0.396 counts, ZP 20.846 -> 20.828; cdj reduce 19.13 s
  (no MAST drop), target lc_robust_std 2.915 -> 2.689 counts (-7.8 %), Q2 slow 1.072 -> 1.004 counts, ZP 20.752 ->
  20.715. Pushed to origin/dev as 69cfd77.

- Static-reference + difference-cube weighted scene split (2026-12-11, `bench_ref_diff_split.py`, `plot_ref_diff_split.py`):
  Identified why `fit_scene_lightcurve(weighted=True)` on `diff + ref` inflated day-scale scatter in lockstep with sky
  background: `(A^T W_t A)^-1 A^T W_t ref_sub` drifts with `W_t = 1 / err_t^2` whenever `ref_sub != A theta` (2,076-5,948
  ppm p-p on yzo; 4,876-19,779 ppm p-p on toi519 across its three scattered-light peaks). Fitting scalar `F_ref` once on
  `ref_sub` with fixed quiet-sky weights `err_ref = median_t(err_t)` and solving `dF_t` with per-frame `W_t` on the
  difference cube alone (`F_t = F_ref + dF_t`):
  * `split_nokernel`: yzo slow RMS 2070 -> 928 ppm (-55 %, T<11), 2003 -> 1626 (11-13), 4618 -> 3775 (13-15.5) with 1-h
    268.7 -> 263.7 / 611.4 -> 614.2 / 3060 -> 3020 ppm; toi519 slow RMS 3768 -> 2279 ppm (-40 %, T<11), 5604 -> 3771
    (-33 %, 11-13), 15543 -> 11979 (-23 %, 13-15.5) with 1-h 321.7 -> 324.7 (clean 314.7 -> 311.6) / 546.3 -> 542.7 ppm.
  * `split_kernel` (`F_ref + fit(self.flux)`): avoids the earlier `(I_t - K_t*R) + R = I_t + (I - K_t)*R` 1-h kernel-noise
    imprint! On yzo, 1-h stays 263.7 / 611.3 / 2876 ppm (-6 % fainter) while 23-star bright HLSP field slow RMS drops
    1067 -> 415 ppm (corr_bkg -0.445 -> -0.002) and per-star slow RMS drops 1889 -> 942 ppm (beating SPOC SAP 1665 ppm).
    On toi519 (29 bright HLSP stars), per-star slow RMS drops 3996 -> 3190 (`split_nokernel`) / 2589 ppm (`split_kernel`;
    field-divided 4186 -> 2399 / 2322 ppm, vs SPOC SAP 1922 / 1389 ppm).

- Camera temperature vs pointing jitter in PSF breathing (2026-12-11, `fetch_tess_eng_temps.py`,
  `investigate_thermal_psf.py`, `ablate_fqv_temp_vs_jitter.py`, `plot_thermal_psf.py`):
  Cached all 76 `degree C` thermistor series (`S_CAM{1-4}_pt1000_sensor_{1..10}` lens/mount RTDs and `ALCU_sensor_CCD*`)
  from MAST S3 `-eng.fits` for S23 (fqv, Cam 1), S31 (yzo, Cam 4), and S61 (toi519, Cam 2).
  * Variance partition of 3-h PSF peak sharpness K(0,0) on clean frames (`raw_bpff` on unresampled stars correlates
    0.94-0.95 with K(0,0) on S23/S31, 0.64 on S61): S23 Cam 1 (front lens 1.63 C, mount 4.76 C) R^2 Temp 0.06, Jitter
    0.87, Both 0.89; S31 Cam 4 (front lens 0.85 C) R^2 Temp 0.08, Jitter 0.81 (0.91 unsmoothed), Both 0.83 (0.93); S61
    Cam 2 (front lens 0.82 C with 0.5 C attitude dips) R^2 Temp 0.19, Jitter 0.37, Both 0.57 (+0.20 from temperature).
  * SN 2020fqv resolution: orbit-start days 1.5-3.0 combine Cam 1's +1.63 C post-perigee lens thermal spike with high
    scattered light that corrupts per-frame image kernel fits (`full_25px` pre_rms 6.30, day 1.5-3 excess +45.0; `none`
    5.20, excess +39.2). Clean-frame telemetry kernel ablation: `jitter_only` gives pre_rms 5.37 (excess +34.9, misses
    thermal ramp); `temp_only` cuts day 1.5-3 excess to +14.0 (detrended 3.92) but leaves gap_step +6.58 (misses day-8.8
    reaction-wheel jitter reset); `temp_plus_jitter` gives **pre_rms 4.06 (detrended 4.06), slope +0.07, step -2.37**,
    Q2 1.485/0.745.
  * Offline low-rank physical kernel (`focus_6mode`: 2 radial focus rings + 2 elliptical jitter + 2 dipole zero-sum
    modes = 6 params vs 25): best bright-star HLSP slow RMS on both yzo (1573 none / 1340 25-px -> 1165 ppm, T<11 1-h
    237 ppm) and toi519 (3190 none -> 2513 ppm, T 11-13 1-h 540.5 ppm).
  * Side-by-side before/after light curves (`save_before_after_lcs.py`, `plot_before_after_lcs.py` ->
    `before_after_transients_fqv_yzo.pdf`, `before_after_stars_yzo_toi519.pdf`): on `SN 2020fqv`, `temp_plus_jitter`
    removes both the Orbit-1 day 1.5-3.0 (+39.2 -> +12.1 counts/s) and Orbit-2 day 15.5-16.5 post-perigee thermal+glare
    spikes while preserving the SN peak (`190.7 -> 189.9` counts/s); note dipole modes in `focus_6mode` should exclude
    extended galaxies (NGC 4568). On individual stars, `split_focus_6mode` / `split_hybrid_telem` cuts day-scale RMS
    `1.99 -> 0.37 / 0.36` ppt (`-81 %`) on yzo Star 267 ($T=10.57$), `3.46 -> 0.97 / 0.98` ppt (`-72 %`) on yzo Star 360
    ($T=13.36$), `4.11 -> 2.13 / 1.97` ppt (vs SPOC `1.92` ppt) on `TIC 218995736` ($T=9.60$), `8.95 -> 4.48 / 4.24` ppt
    (vs SPOC `5.42` ppt) on `TIC 218894161` ($T=11.01$), and `6.75 -> 5.47 / 5.53` ppt on `TOI-519` ($T=14.43$) with
    transits untouched.

- Joint Gemini + Claude background pipeline audit and raw-frame penalized B-spline + additive strap prototype
  (2026-12-12, `diagnose_background_stages.py`, `benchmark_robust_background.py`, `test_rawframe_strap_order.py`,
  `test_joint_v2_background.py`, `plot_background_review.py` -> `background_evaluation_and_proposal.pdf`; Claude Opus
  `claude_collab.py --mode verify` session `eff53314-8f8a-43d6-badc-161a7b3e1ffc`, `claude_audit_round{1,2}.json`):
  * Five verified failure modes in the current two-pass background:
    (1) Pass 2 drops the catalogue, saturation, and `center_mask` (`tessreduce.py:1073-1075`: `psf_source_mask` skips
        `(static & 3) > 0` and returns `1.0` on catalogued stars, then `rerun_diff` sets `new_mask = deepcopy(sm)`
        instead of `sm * m`), unmasking 70.9 % (yzo) and 67.0 % (toi519) of Pass-1 star pixels and 22.2 % / 30.9 % of
        even bright `maglim=13` star pixels (`stage_audit_{yzo,toi519}.json`). Only `resid_mask` (3-sigma temporal std
        on `mean_bkg < 300` frames) partially re-masks variable cores, leaving faint/short transients (Q5 hazard) and
        glare-only wing breathing unprotected.
    (2) Pass-1 crowding cliff (`frac < 0.05` triggers on both yzo 4.73 % and toi519 0.16 % = 13 px, shrinking boxes to
        `maglim=15, scale=0.2`) and Pass-2 `maglim=13, scale=0.5` + exact `inpaint_biharmonic` (`gauss_smooth=0`),
        which leaves all $T > 13$ stars and $r > 3.5$ px wings of $T = 9.6$ stars at 100 % weight so PSF breathing
        prints directly into `bkg`.
    (3) `blend_dynamic_background(..., sharp_masks=None)` blends pixelwise toward `min |flux - bkg|` (selecting whichever
        pass absorbed more source/wing flux), while `fix_background_anomalies` skips `if not is_high_bkg` on the exact
        glare frames where wing residuals peak, and 6-h quadratic `savgol_smooth_3d` (109 frames at 200 s) undershoots
        1-3 h glare peaks by ~5 % and overshoots orbit-edge ramps.
    (4) Multiplicative strap `self.flux = self.flux_raw / self.qe(t)` (`_calc_qe` unsmoothed on `av_bkg >= med + 5*std`,
        floored at `1.001 -> 1.0`): CCID-80 subsurface straps add red/NIR sensitivity that is time-constant for any star's
        fixed spectrum (canceling in `I_t - R` without `qe` division), whereas dividing starlight by time-varying sky
        `qe(t)` imprints `-54.0` ppt (yzo) and `-62.7` ppt (toi519) glare dips onto strap stars (`corr_bkg` on toi519
        drops `+0.462 -> +0.017` from removing `flux_raw / qe` alone).
    (5) Cutout-size scaling (`90x90` vs `266x266`): `gaussian_filter(..., mode='reflect')` biases outer `2*sigma = 8` px
        borders (32 % of `90x90`), while per-frame `inpaint_biharmonic` + `Background2D` costs `~25 %` of `266x266` CPU.
    Note: `TIC 218894161` ($T=11.01$) still has `2,601` ppm slow RMS in cotrended `SPOC PDCSAP` (`5,415` ppm `SPOC SAP`)
    from intrinsic ~12-d stellar rotation, whereas quiet stars (`TIC 218989430`, `TIC 218995542`) sit at `147-158` ppm
    in `SPOC PDCSAP`.
  * Converged `v2` replacement (`test_joint_v2_background.py` -> `joint_v2_benchmark.json`): operate in raw detector
    coordinates (no `flux_raw / qe` division, no `order=5` spline ringing across 2-px strap edges before subtraction),
    fitting `[1 + gamma_t * eps_sky(x_raw)] * sum_k a_{t,k} phi_k(y, x_raw)` with clamped cubic tensor B-splines
    (`knot_step = 10` px, 2nd-difference thin-plate penalty `lambda = 25`), physical `tess_straps.csv` columns (`+-1` px
    calibrated in 3 alternating passes: `50.7 / 60.6 / 44.1` ppt peak on yzo / toi519 / fqv), continuous inverse-variance
    static weights `M_core / [1 + (eta R_* / sigma_q)^2]` (`sigma_q` from `eflux`, `Big_sat` bleed mask, extended-galaxy
    dilation), pre-hunt 6-mode zero-sum wing clean, orbit-segment-bounded 6-h + 24-h matched-filter transient hunter
    (`0.000` false-alarm frame fraction on toi519), and 2-iteration exact per-frame Huber IRLS giving hunted & NaN pixels
    true zero weight (`w_{t,p} = 0`).
  * `v2` benchmark metrics (`joint_v2_benchmark.json`):
    - Runtime (incl. raw back/fwd `order=5` shifts): yzo `9.38` s (`3.94` s bkg-only), toi519 `24.35` s (`13.55` s
      without dense rebuild), fqv `3.41` s (4-8x faster than current Pass 2; sparse `Phi` + Woodbury scales to `266x266`
      in `<300` MB).
    - Blind `Q5` uncatalogued recovery on yzo (`scene_photometry` `poly_order=1`; theoretical unhunted scene hat
      absorption `alpha_scene = a_f^T H p = 0.0065-0.0084 %`): `hunt_on` recovers `99.93 +- 0.003 %` (`20` counts/s),
      `100.01 +- 0.001 %` (`200`), `99.99 +- 0.0002 %` (`800`), `99.92 +- 0.001 %` (`150` on a physical strap),
      `98.79 +- 0.009 %` (`100` during top-10 % glare peaks), and `99.99 +- 0.007 %` (`80` counts/s `0.15 px/frame`
      mover); `98.78-100.55 %` even with `hunt_off`.
    - `SN 2020fqv`: `pre_rms` `5.20` (no kernel) / `6.30` (25-px) / `4.06` (old bkg + T/jit) -> **`3.97` counts/s**
      (`detrended 3.87`, `gap_step -0.92`, `sn_peak 192.9`).
    - Stellar stability (`F_ref + diff_cube` + `focus_6mode`): yzo $T<11$ slow RMS `700 -> 635` ppm (`-9.4 %`), $T$
      11-13 `1,265 -> 1,175` ppm (`-7.2 %`), 23-star HLSP `1,165 -> 1,069` ppm (`div_slow` `896 -> 788` ppm; `Q2`
      `1.685 / 0.406`); toi519 $T<11$ `2,458 -> 2,413` ppm, $T$ 11-13 `3,880 -> 3,451` ppm (`-11.1 %`, 1-h `540.5 ->
      536.4` ppm), `hlsp_div_slow` `2,368 -> 1,994` ppm (`-15.8 %`, `corr_bkg` `0.462 -> 0.240`), `TIC 218995736`
      `4.11 -> 2.13 -> 1.99` ppt (`1.87` ppt relaxed, SPOC `1.92`), `TIC 218894161` `8.95 -> 4.48 -> 3.94` ppt (SPOC
      `5.42`, PDCSAP `2.60`), `TOI-519` `6.75 -> 5.47 -> 5.17` ppt (1-h `3,841 -> 3,802` ppm), `Q2` `3.262 / 0.850`
      (`nokernel`), `3.330 / 1.023` (`6mode`). Crowded-field trade-off: at `31 %` positive-weight sky (`10 * sigma_eflux`)
      toi519 $T$ 13-15.5 sits at `21.4` vs `19.9` ppt, whereas relaxing the crowded floor to `>=50 %` positive-weight sky
      (`robust_bkg_benchmark.json`) cut $T$ 13-15.5 slow RMS `19.9 -> 16.0` ppt (`-20 %`).
  * Visual 2D/1D/LC diagnostics (`save_background_visual_snapshots.py`, `plot_background_visuals.py` ->
    `background_2d_anatomy_toi519_fqv.pdf`, `background_strap_and_temporal_mechanics.pdf`,
    `background_lightcurves_comparison.pdf` with `min_sky_frac = 0.52`):
    - Strap-centered HLSP stars drop 4-8x in day-scale slow RMS once `1/QE(t)` is replaced by the physical additive sky
      strap model: `TIC 218791357` ($T=10.43$, `x=66.65` on `TOI-519` strap cols 66-67) **`14.23` (curr) / `15.01`
      (old bkg+6mode) -> `1.78` ppt** (`SPOC SAP 1.30`, `PDCSAP 0.52`, 1-h `407` ppm); `TIC 218797525` ($T=10.69$,
      `x=73.70` on strap col 74) **`9.69 -> 2.64` ppt** (`SPOC SAP 2.07`); `TIC 177253136` ($T=10.15$, `x=76.53` on
      `SN 2020yzo` strap col 76) **`5.77` (curr) / `4.49` (old bkg+6mode) -> `0.74` ppt** (matching `SPOC SAP 0.75`,
      `PDCSAP 0.10`); and a blind synthetic rising/fading supernova (`180` counts/s peak) injected directly ON strap
      col 76 recovers **`100.07 %`** with `max |\Delta B| = 0.43` counts/s across the `90x90` cutout.

- Unified `v3` reduction + bright-star photometry across 12 raw-frame cutouts (`v3_engine.py`,
  `benchmark_v3_extended_suite.py`, `diagnose_ghq_and_bright_stars.py`, `plot_v3_extended_results.py` ->
  `v3_transients_six_targets.pdf`, `v3_bright_stars_lightcurves.pdf`, `v3_multifield_precision_and_q5.pdf`;
  Claude Opus Rounds 3-5 in session `eff53314-8f8a-43d6-badc-161a7b3e1ffc`, `claude_audit_round{3,4,5}.json`):
  * Architecture (`v3_engine.py`):
    (1) Raw-detector-coordinate sparse CSR penalized cubic B-spline (`knot_step = 10` px, thin-plate `lambda = 25`) +
        physical `tess_straps.csv` additive sky excess (`3`-pass calibration + post-hunt `~zero_3d` refinement), solved
        via Cholesky-preconditioned Batched Sparse Conjugate Gradient (PCG) in 2 Huber IRLS passes (`266x266` x `1,200`
        frames = `900` spline modes solved in `3.65` s, `10.65` s extrapolated for `3,500` frames, `7.83e-10` rel. L2
        error vs exact dense solve; process `266x266` cubes in `1,000`-frame `float32` chunks in production to cap RAM
        below `2` GB). Orbit-bounded `quiet_ref_indices` (`+-0.85` d, up to `300` frames) + local-peak `5x5` matched
        hunter (`1-h`, `6-h`, `24-h` blocks) actively hunting the `3-10 sigma_q` star-wing band outside compact Gaia
        `G < 17` cores (`r <= 2.1-2.8` px).
    (2) Star-capped Empirical-Bayes `5x5` flux-conserving PSF homogenization (`fit_v3_eb_kernel`): `1 / (1 +
        (R_smooth / 4500)^2)` prevents a single bright corner star from dominating `K_25` by `F^2` (fixing `AT 2020ghq`'s
        `G=10.3` edge star + missing `TESSVectors` quality-flagged `nan` spikes), per-frame 25-px James-Stein shrinkage
        blends `K_25(t)` with clean-frame orbit+shift+telemetry/SVD `K_state(t)` (`sum = 1` exact), and `dK` convolves
        only denoised above-sky reference sources (`ref > med + 2.5 sigma_r`).
    (3) Bright-star time-invariant breathing-nulling photometry (`extract_v3_star_lcs`): replaces per-frame `1 / eflux_t^2`
        weights (which shrink the effective PSF footprint during glare and drive `2-20` ppt orbital drift on bright stars)
        with fixed quiet-frame `1 / ef_med^2` weights, restricts local background polynomials to `order in (0, 1)` (avoiding
        radial `x^2 + y^2` wing collinearity), and augments `F_ref > 450 sigma_q` (`T < 11`) stars with a sky-orthogonalized
        radial focus column `M_focus` (`VIF <= 1.15`).
  * 12-cutout raw-frame benchmark (`v3_extended_benchmark.json`):
    - Speed (`90x90` raw frames, `v3` bkg + order-5 back/fwd shifts vs current `reduce()`): `3.2-4.4x` faster across all 6
      sectors (`yzo` `52.2 -> 12.0` s, `toi519` `144.3 -> 37.3` s, `cdj` `15.2 -> 3.9` s, `s32_ecl` `41.7 -> 12.9` s,
      `s57_200s` `153.4 -> 42.5` s, `s67_south` `161.8 -> 44.0` s).
    - Bright-star ($T < 11$) 1-h precision improves on **6 / 6 sectors**: `yzo` `261.7 -> 227.6` ppm (`-13.0 %`; $T<10$
      slow `1,027 -> 535` ppm, $T=10-11$ slow `3,047 -> 1,335` ppm), `toi519` `320.5 -> 319.1` ppm ($T=10-11$ `375.3 ->
      350.3` ppm, slow `2,836 -> 1,516` ppm; $T=11-13$ `544.1 -> 522.2` ppm, slow `4,089 -> 2,337` ppm; $T=13-15.5$ slow
      `11,437 -> 9,716` ppm), held-out `cdj` **`378.9 -> 231.1` ppm (`-39.0 %`, slow `3,702 -> 1,462` ppm = `-60.5 %`)**,
      held-out `s32_ecl` `293.0 -> 275.2` ppm (`-6.1 %`), held-out `s57_200s` `283.7 -> 267.4` ppm (`-5.8 %`; saturated
      $T=6.45$ `Star 174` `165 -> 258` ppm needs dedicated bleed-column aperture handling), and held-out `s67_south`
      (`500x` glare) **`309.0 -> 277.5` ppm (`-10.2 %`, slow `7,107 -> 2,474` ppm = `-65.2 %`, clean slow `4,213 ->
      2,188` ppm)**.
    - Pooled paired `TESSreduce / SPOC SAP` (`S31 + S61`, `n = 29`, 68 % bootstrap CI): 1-h `1.096 -> 1.068` (`T < 10.8`:
      `1.150 -> 1.083`), day-scale slow **`1.314 -> 1.063`** (`T < 10.8`: `1.411 -> 1.063`; `TOI-519` alone `1.442 ->
      0.974`), and quiet non-rotators (`PDCSAP < 450` ppm, `n = 18`) **`1.144 -> 1.014`**.
    - Empty-sky `Q2` 6-h slow (`v3_nokernel` vs `Current`): improves on 5 / 6 sectors (`toi519` `1.001 -> 0.853`, `cdj`
      `1.004 -> 0.714`, `s32_ecl` `0.475 -> 0.435`, `s57_200s` `0.587 -> 0.491`, `s67_south` `0.791 -> 0.782`; `yzo`
      `0.396 vs 0.402`, fast `1.716 -> 1.694`). `eb_kernel` `Q2` stays clean on 5 / 6 sectors (`0.403-0.905`) and rises to
      `1.577` on crowded `toi519` where `9x9` empty stamps overlap faint star wings.
    - Hard-case raw-frame blind `Q5` recovery (`star_wing_3to10sig`, `target_edge`, `on_strap`, `glare_peak`, `0.15
      px/frame` mover): `99.69-99.87 %` on `yzo` and `98.26-99.35 %` on `toi519`.
    - Six transients: `AT 2020ghq` (`v3_eb_imgonly` cuts `+7.94` bump -> `+2.08`, Orbit-2 offset `-1.60 -> -0.60`, pre-SN
      `2.71 -> 2.64`), `SN 2020fqv` (pre-SN `6.86` default / `5.20` nokernel -> **`4.58` `v3_raw_k25` / `4.87`
      `v3_eb_telem`**, glare excess `48.9 -> 30.1`), `SN 2020ftl` (`v3_raw_k25` `2.78` ISIS units vs `6.54` ISIS; `4.67`
      `v3_eb_imgonly` with post-peak SN in ref), `SN 2020yzo` (`v3_raw_k25` pre-SN `2.70`, day-21 step `3.20 -> 0.92`),
      `SN 2020cdj` (`1.01 -> 1.00`), `SN 2020adw` (`0.99 -> 0.99`).

- Sharp scattered-light cliff & extreme-glare evaluation of uniform vs edge-adaptive B-splines (2026-12-18,
  `scan_sharp_scattered_light.py`, `diagnose_sharp_glare_anatomy.py`, `adaptive_glare_spline.py`,
  `benchmark_sharp_scattered_light.py`, `refresh_true_peak_glare_slices.py`, `plot_sharp_scattered_light.py` ->
  `sharp_glare_2d_cliff_anatomy.pdf`, `sharp_glare_1d_profiles_and_holdout.pdf`, `sharp_glare_stellar_lightcurves.pdf`;
  Claude Opus Rounds 1-2 in session `eff53314-8f8a-43d6-badc-161a7b3e1ffc`, `claude_sharp_glare_round{1,2}.json`):
  * Scanned all 107 cached TESS cutouts (`sharp_glare_scan.json`) and decomposed four distinct mechanisms causing uniform
    `bkg_method='spline'` (`knot_step = 10`, `lam = 25`, `expand = 1`) to fail or ring on sharp/extreme scattered light:
    (1) Off-CCD `0.0`-padded collateral/border columns (`s22_shadow`, `1,518` off-CCD pixels) left at `w_static = 1.0`,
        dragging the `10`-px spline toward zero out to `25` px onto the illuminated CCD (`62.99` counts/s held-out `5x5`
        RMS -> `2.38` counts/s with static `always_zero_2d` + pre-zero-fill `raw_nan_mask` alone).
    (2) Dynamic glare-induced full-well saturation (`s94_331`, `48,832` counts/s peak, `59` frames; `s67_south`, `53,516`
        counts/s peak, `25` frames) creating temporary bleed columns on stars unsaturated on `ref_0` (`1,120 -> 20.6`
        counts/s once `grow_dynamic_bleed_mask` masks raw columns crossing `7.2e4` counts/s).
    (3) True `< 10`-px optical shadow cliffs & Earth-limb caustics (`s22_shadow` lens-hood edge; `s20_cliff` `10,980`-count
        caustic span; synthetic `2.6 / 5.3 / 11.0`-px `400`-count steps where uniform `10`-px spline gives `41.0 / 29.9 /
        12.9` RMS vs `default` `32.6 / 22.7 / 10.1`, confirming Ryan's intuition).
    (4) Global-median Huber IRLS downweighting steep sky cliffs + `+-2` px lateral NIR strap wings (`+47` to `+207`
        counts/s at `16,000-50,000` counts/s sky).
  * Prototype (`adaptive_glare_spline.py`): adds static off-CCD & dynamic column-bleed guards, local `5x5` Poisson Huber
    IRLS, and an in-system Wiener-penalized `4.0`-px fine separable B-spline tier (`By_f (x) Bx_f` Kronecker PCG, zero fine
    weight on straps, `>=3`-frame persistence gate using 2nd-difference spatial noise, Pass-2 cliff-cleaned PSF hunt).
  * 7-cutout + synthetic benchmark (`sharp_glare_benchmark.json`, `3.1-21.7x` faster than `default`):
    - M1 out-of-sample held-out `5x5` sky-hole RMS (`default` / `spline_10px` / `guards_only` / `spline_adaptive`, counts/s):
      `s22_shadow` `67.95 / 62.99 / 2.38 / 0.62` (`110x` cleaner vs `default`), `s20_cliff` `21.53 / 16.95 / 16.95 / 12.69`
      (`p95`: `49.5 -> 18.5`), `s43_ecl` `7.61 / 4.33 / 3.86 / 3.86`, `s67_south` `41.70 / 19.97 / 25.42 / 25.42` (`expand=2`
      strap zero-weighting costs `5.4` counts/s vs `expand=1`), held-out `s20_c12` `7.27 / 3.22 / 3.22 / 2.58`, held-out
      `s94_331` `22.50 / 18.84 / 20.58 / 20.58`.
    - M2 synthetic `400`-count cliffs (`2.6 / 5.3 / 11.0` px) & nulls: `spline_adaptive` (`32.38 / 22.69 / 7.27` RMS) removes
      the `10`-px penalty (`41.00 / 29.90 / 12.94`) and beats `default` (`32.61 / 22.66 / 10.06`) by `-28 %` at `11` px; `0`
      fine-tier frames fire on quiet `yzo` (`0 / 3,445`) or the 1-frame `180`-count `30`-px streak (coarse spline leaks `16.8`
      counts `p90` = `9 %`). Beating `default` on `< 5`-px razor cliffs (`23.8 / 12.1` ungated `4`-px) fundamentally trades
      away `13-20 %` of blind `Q5` transient flux (`80.5-87.1 %` recovery).
    - M3 blind on-cliff `Q5` (`50 / 200` static, `80` mover): `s20_cliff` `98.58 % / 99.79 % / 98.51 %` (equal to `10`-px);
      `s22_shadow` `94.37 % / 90.34 % / 92.97 %` (vs `99.6-100.0 %` `10`-px and `82.7 %` ungated no-hunt — honest `6-10 %`
      partial absorption when a `4`-px tier is active on a static lens-hood cliff).
    - M4 stars & honest limits (Claude Round-2 sign-off): `corr_correction=False` by default (`tessreduce.py:147`), so
      `default`'s lower all-frame `slow_all` on $T = 13-15.5$ stars during `30,000-53,000`-count glare (`30.4` vs `41.3` ppt
      on `s67_south`, `14.5` vs `17.8` ppt on `s20_cliff`) comes from Pass-2 `rerun_diff` unmasking $T > 13$ stars
      (`maglim=13`) + `savgol_smooth_3d` + time-varying `1 / eflux_t^2` stock `scene_photometry` weights rather than better
      sky accuracy (`M1` is `1.6-2.0x` worse). Recommendation: fold the zero-cost detector/glare guards (`always_zero_2d` +
      `raw_nan_mask`, `grow_dynamic_bleed_mask`, local `5x5` Poisson Huber IRLS, gated `expand=2` straps) directly into
      `spline_background.py`, and keep the `4`-px Wiener fine tier opt-in (`bkg_adaptive_glare=False`) or replace static
      shadow edges with a low-rank spatial template.
  * Claude Fable first-principles redesign consultation (2026-12-18, `claude_fable_clean_bkg_brief.md` ->
    `claude_fable_clean_bkg_round1.json`, session `8e55a8c6-4d1b-4bdc-b16f-9334031d13d1`):
    - Critique: both `Background2D+biharmonic` and `L2` P-splines are isotropic smoothers where kernel area (`Q5` protection
      `~ 1/A`) is locked to width squared (`A ~ W^2`), so `10`-px (`2.38`, `0.2 %` `Q5` loss), `adaptive` (`0.62`, `6-10 %`),
      and `4`-px (`0.39`, `8-14 %`) all lie on one `L2` trade-off curve; per-frame persistence gating used the wrong axis
      (SNe persist while translating caustics do not) and spawned ~60 thresholds across tiers, hunters, and local baselines.
    - Proposed unified replacement (`Eigen-Huber P-Spline`): one `h = 3` px separable cubic B-spline per frame minimizing a
      single strictly convex objective `sum_p V_tp rho_k(r_tp / sigma_tp) + lambda sum_q [rho_c(|mu_1q|/s_t) +
      rho_c(|mu_2q|/s_t)]` with frozen Poisson+star-wing noise `sigma_tp^2 = max(B0_tp,0)/t_exp + sigma_q^2 + (eta R*_p)^2`
      and closed-form `2x2` discrete-Hessian eigenvalues `(mu_1, mu_2)` on the coefficient grid (`2` parameters: quiet
      smoothing scale `ell ~ 20` px and kink price `tau = lambda * c ~ 3.6`; removes 2nd spline tier, persistence gate,
      Pass-1/Pass-2 source hunts, local `5x5` baseline, `expand` switch, and `bkg_adaptive_glare` flag).
    - Decisive falsification test (pending Ryan's go-ahead): scan `tau in [0.7, 14]` on `s22_shadow` with **hunt OFF** to
      verify a point strictly inside the `L2` curve (`M1 <= 1.0` counts/s AND all three on-cliff `Q5 >= 98 %`), then lock
      `tau` with zero retuning across `M2` (`2.6/5.3/11`-px steps + 1-frame streak), `s20_cliff`, `yzo`, `s67_south`, and
      `s94_331` (using banded `1D` B-spline stencils + Kronecker fast-diagonalization preconditioning for `266x266` CPU).
  * Eigen-Huber P-Spline falsification & 7-cutout benchmark (2026-12-24, `eigen_huber_spline.py`,
    `benchmark_eigen_huber_falsification.py`, `plot_eigen_huber_falsification.py` -> `eigen_huber_falsification.json`,
    `eigen_huber_visuals.npz`, `claude_eigen_huber_verify.json`, `claude_eigen_huber_verify_round2.json`,
    `eigen_huber_falsification_tradeoff.pdf`, `eigen_huber_2d_cliff_comparison.pdf`, `eigen_huber_steps_faint_and_runtime.pdf`;
    **source hunt completely OFF** throughout, Claude Opus Rounds 1-2 verified):
    - Solver verification: exact linear plane reproduction (`1.14e-13`), zero plane penalty (`2.63e-13`), analytical vs
      central-difference gradient agreement `1.64e-7`, strictly monotone IRLS descent (`rel_dE < 1e-5` up to `n_irls = 36`),
      sky-median-centered PCG + `node_support_3d` (`kappa >= 0.15`) preventing zero-weight `5x5` hole lag, and exact clamped
      FITS `EXPOSURE` frame integration time (`1425.6 / 475.2 / 158.4` s = `0.792 * dt`, calibrated `ell_px = 19.0` on `yzo`).
    - Test 1 (`s22_shadow` `tau in {inf, 110, 72, 48, 32, 22, 14, 9.4, 6.5, 4.5, 3.0, 1.8}`, hunt OFF):
      * **Fable's nominal `tau in [1.4, 9.4]` gate FAILS:** inside `[1.8, 9.4]`, `M1` reaches `0.19-0.39` counts/s (`p95 =
        0.40-0.79`), `Q5_200 = 92.0-98.4 %`, `Q5_mov = 97.8-99.0 %`, but faint `Q5_50` drops to `93.5-95.7 %` (`< 98 %`) as
        interior kink activation grows from `5.6 %` (`tau = 9.4`) to `74.1 %` (`tau = 1.8`, hitting the `36`-iter cap).
      * **Fragile high-`tau` pass around `tau = 48`:** `tau = 48` achieves `M1 = 0.24` counts/s (`p95 = 0.51`) and `Q5 =
        98.80 % / 99.74 % / 98.98 %` (`min_p05 = 98.38 %`, hunt OFF), strictly beating `2-tier adaptive` (`0.62`, `90.3-94.4 %`
        with hunt), whereas `tau = 32` (`Q5_50 = 97.8 %`) and `tau = 72` (`M1 = 1.20`) miss and `tau = 110 -> inf` collapses
        `M1` to `7.52 -> 12.90` (uniform open Eilers-Marx knots across `1,518` off-CCD pixels rely on `11.2 %` static border
        kink nodes vs `1.0 %` interior cliff nodes, whereas clamped `guards_only 10-px` holds `M1 = 2.38` at `tau = inf`).
    - Test 2 (Locked `tau* = 14.0` across 7 cutouts, `M2` steps/streak, and `266x266` CPU budget):
      * `M2` synthetic `400`-count steps (`2.6 / 5.3 / 11.0` px) & 1-frame `180`-count streak: at matched `32 deg` orientation,
        `Eigen-Huber` (`37.53 / 25.68 / 9.22`) eliminates `10`-px Gibbs ringing (`41.00 / 29.90 / 12.94`) and beats `default`
        (`32.61 / 22.66 / 10.06`) at `11` px, **but trails `default` on `2.6 / 5.3`-px oblique steps** (`0 deg` axis-aligned
        `Eigen-Huber` gives `31.10 / 20.33 / 7.51`, a `1.21-1.26x` grid/stencil orientation anisotropy). On the 1-frame streak,
        `p90` leak drops **`6.1x` (`16.81 -> 2.76` counts/s)** with `kink_frames = 1` — driven by the **per-pixel `sigma_tp`
        Huber data term** rather than the Hessian penalty!
      * 6 glare cutouts (`M1` `5x5` RMS, `default` / `spline_10px` / `eigen_huber`, counts/s): `s22_shadow` `67.95 / 62.99
        (2.38 guards) / 0.52` (`Q5 = 97.1 / 98.6 / 99.0 %`), `s20_cliff` `21.53 / 16.95 / 17.57` (`p95`: `32.4 -> 24.0`,
        `Q5 = 97.9 / 98.5 / 98.5 %` hunt OFF), `s43_ecl` `7.61 / 4.33 / 3.60`, `s67_south` `41.70 / 19.97 / 24.38`, held-out
        `s20_c12` `7.27 / 3.22 / 3.07`, held-out `s94_331` `22.50 / 18.84 / 21.96`; quiet `yzo` matches `spline_10px` within
        `0.86` counts/s (`1.49 sigma_q`, `Q2` fast/slow `1.68 / 0.40` vs `1.72 / 0.40`).
      * Runtime fails the `< 120` s `266x266` CPU target: `256.8` s extrapolated on quiet `266x266x3,500` frames (`6` IRLS
        iters; `3-5x` higher on glare frames needing `19-36` iters), and `3.6-8.5x` slower than `spline_10px` across full
        sectors (`119.4` vs `29.6` s on `s67_south`, `90.1` vs `22.1` s on `s94_331`, `28.1` vs `3.3` s on `s22_shadow`).
    - Test 3 (`A1` inter-orbit static PRNU ripple & `A2` ground-truth injected constant $T = 14$ stars at `50k` glare):
      * **`A1`:** Across perigee glare episodes **`14.3` d apart** (`s67_south`, `46.4k` vs `53.3k`) and **`25.6` d apart**
        (`s94_331`, `27.6k` vs `37.6k`), high-pass (`< 3` px, `sigma = 1.2` px subtracted) fractional sky residuals
        `(D_t - B_t) / B_t` correlate at **`r = 0.976` (`0.054 %` RMS on `s67_south`)** and **`r = 0.752` (`0.057 %` RMS on
        `s94_331`, where low-pass `> 3` px correlation drops to `r = 0.081`)**! At `50,000` counts/s sky, `0.055 %` static
        sub-3-px detector response / PRNU ripple produces **`~27.5` counts/s** pixel scatter — exceeding Poisson shot noise
        (`17.8` counts/s) and setting a hard floor on every spatial smoother until `sigma_tp^2 += (5.5e-4 * B0)^2` or a static
        glare flat-field map is applied.
      * **`A2`:** On 10 injected constant $T = 14.0$ (`430` counts/s) catalogued stars in `s67_south` (`53.5k` glare),
        `spline_10px` (`174.7` ppt RMS, `141.8` ppt glare MAD) and `Eigen-Huber` (`175.5` ppt RMS, `140.7` ppt MAD) slightly
        beat `default` (`181.2` ppt RMS, `143.8` ppt MAD; all `~108` ppt glare bias), proving `default`'s apparent `30.4` vs
        `37.6-41.3` ppt advantage on uninjected faint stars is Pass-2 self-subtraction (`maglim = 13`).
    - Joint Gemini + Claude Opus conclusion: **Do not adopt `Eigen-Huber` as the production default.** Keep clamped
      `spline_10px` (`tessreduce/spline_background.py`, `3.6-8.5x` faster) and port the two simple, high-leverage wins directly
      into `spline_background.py`: (1) detector validity guards (`always_zero_2d` + `raw_nan_mask` + `grow_dynamic_bleed_mask`,
      cutting `s22` `63.0 -> 2.38` and `s94` `1,120 -> 20.6` counts/s) and (2) the per-pixel Poisson+PRNU+star-wing Huber data
      weight `sigma_tp^2 = max(B0, 0)/t_exp + sigma_q^2 + (5.5e-4 * B0)^2 + (eta R*_p)^2` (`6.1x` cleaner streak rejection at
      zero extra architecture).
  * Production integration into `tessreduce/spline_background.py` & `tessreduce/tessreduce.py` (2026-12-24,
    `verify_spline_background_guards_huber.py` -> `spline_production_guards_huber_verify.json`,
    `claude_spline_production_guards_audit.json`, `tests/test_gpu_parity.py`, 159 passed / 0 failed):
    - Folded into `fit_spline_strap_background` & `run_spline_background_reduce` across both CPU and CUDA (`use_gpu`) paths:
      (1) streaming off-CCD zero / negative-collateral border detection (`_detect_off_ccd_and_raw_nans`, setting `B_final =
      flux_raw` on off-CCD collateral columns so `flux_raw - B_final == 0.0` without shifting border steps) + pre-zero-fill
      transient NaN restoration (`_MaskedRawCubeView`, gated strictly to `bkg_method='spline'` and freed post-`reduce()`),
      (2) raw-coordinate star-subtracted full-well column-bleed masking (`grow_dynamic_bleed_mask` on `D_work`, chunked PCG
      refresh on `bad_f_dyn`), (3) clamped FITS `EXPOSURE` / differential `d(eflux^2)/d(flux)` frame integration time
      (`estimate_effective_texp`, rejecting sector-sum SPOC `EXPOSURE`), and (4) active-subset (`max |dB| > 0.15 sigma_q`, up
      to 8 steps) per-pixel `sigma_tp = sqrt(max(B,0)/t_exp + sigma_q^2 + (5.5e-4 B)^2 + (0.035 R*)^2)` Huber IRLS keeping
      `w_static` star-wing weights intact.
    - Verified 7-cutout + streak results (`spline_production_guards_huber_verify.json`): `s22_shadow` out-of-sample `5x5` RMS
      `62.99 -> 3.23` counts/s (`4.56` s vs `16.05` s `default`), `s20_cliff` `17.59` (`p95`: `32.44 -> 28.29`, `3.55` s vs
      `12.77` s), `s43_ecl` `5.13` vs `7.61` `default` (`9.94` s vs `33.99` s), `s67_south` `24.68` vs `41.70` `default` (`25`
      bleed frames masked, `30.31` s vs `166.99` s), held-out `s20_c12` `3.22 -> 3.04` vs `7.27` `default` (`4.77` s vs
      `82.58` s), held-out `s94_331` `20.49` vs `22.50` `default` (`59` bleed frames masked, `23.71` s vs `128.68` s), and
      quiet `yzo` `Q2` fast/slow `1.687 / 0.407` (`13.13` s vs `33.56` s) with 1-frame `180`-count `30`-px streak `p90` leak
      cut **`4.0x` (`16.81 -> 4.24` counts/s, median `2.33` counts/s)** even with `enable_hunt=False`.

## Pending
Decisions for Ryan: commit/push the branch (nothing committed since 1ee426d); paper text for the week's changes;
ozstar S34 rerun with the weighted fit (needs the push); TGLC / timescale curves when MAST cooperates.
Decisions for Ryan: commit/push the branch so ozstar can run S34 with cotrending; whether cotrend becomes the
default for stellar light curves; paper text on cotrending, the source hunt and the error bars. Speed items not
done: S4 (aligner: prefiltered reference, Gauss-Newton), S6 (anomaly fixer: Background2D replacement).
E4 common-mode diagnostic (yzo, toi519) running; Q5 injection rerun queued after it. Package edits uncommitted on
eval-speed-quality. ozstar: use ozstar.swin.edu.au (shared ssh master); nt.swin.edu.au refuses connections.

- **3D background: shifting convolutional strap model, `tess_straps.csv` fix, and opt-in cross-fit glare flat (`bkg-3d-precision`, 2026-12-25):**
  * **Upstream bug fixed:** `tessreduce/tess_straps.csv:55` corrected `874 -> 974` (missing half of physical pair `973/974`). Note: `cat_mask.py:284-285` reads the same CSV, so `bkg_method='default'` strap masks also change on cutouts covering FFI columns 874 or 974 (`bkg_method='default'` code itself is untouched).
  * **Production changes (`tessreduce/spline_background.py`, `tessreduce/tessreduce.py`, `tests/test_gpu_parity.py`):**
    - Default `bkg_conv_strap=True`: shared 7-tap convolutional shifting strap model `eps(t,c)=sum_{d=-3..+3} K_t(d)*rho(c-d)` (rank-2/3 SVD, `lam_k = 0.01*tr(G_k)/7`, gap-segmented median-5 smoothing, nearest-in-block low-sky fade, dark-sector static fallback for `<8` high frames capped at 256 frames, post-Pass-4 `g_r` polish excluding `hunted_3d`), Pass 4 joint active-subset Huber IRLS re-admitting straps (`strap_resid_frac=2.5e-4` on `expand=1` only, chunk-independent `n_cg=12` when `any_hunt`).
    - Opt-in `bkg_glare_flat=False`: leave-one-block-out cross-fitted static glare flat `e_tilde_k(p)` requiring `>=3` informative blocks (`median(S_j) >= prec_pi`), unshrunk `(S_j, num_j)` sums, `low_q <= 64`, conservative `minmod` (2 others) / `median` (`>=3` others), strap column row-median removal (`strap_demean_col=True`), applied about the reference `b_ref0_tot`. Narrow-band Fourier plane waves rejected and not ported.
    - Fixed `ext_mask` blind spot in `build_spline_static_weights` relaxation branch (`ext_mask` cleared when `core_ok` drops it), fixing `yzo static_200` (`0.9936 -> 0.9995`) and `streak_1f_180_hunt_on p90` (`3.13 -> 1.24`).
    - Streaming memory fixes: CPU `c_step = 32` (`ny*nx > 32768`), in-place threaded `out[i]` shifts (no `np.stack`), deferred `B_final` allocation after freeing `D_work` and `hunted_3d`.
  * **Verified metrics (`production_3d_verify.json`, `ckpt_final_summary.png`):**
    - `pytest tests/`: `163 passed, 0 failed, 26 skipped` (GPU class unexecuted on macOS without CUDA).
    - `yzo`: `streak_1f_180_hunt_on p90` `3.13 -> 1.24` (`hunt_off 4.35`), `static_200 = 0.9995`, `mover_0p05 = 1.0004`, `mover_0p15 = 0.9971`, `flare_3f_100 = 0.9969`.
    - `s20_cliff`: `sw 97.7 -> 33.8 (-65%)`, `sppt 1.17 -> 0.31`, `tc 9.63 -> 2.42 (-75%)`, `M1 17.32 -> 16.93`, `cliff_static_50 = 0.9648` (vs legacy `0.9683`, round-3 gate `0.9705` not met).
    - `s43_ecl`: `sw 22.9 -> 15.5 (-32%, T1 13.3)`, `sppt 0.86 -> 0.27 (T1 0.29)`, `tc 5.36 -> 0.56 (-90%)`, `M1 4.80 -> 3.95 (T1 mad/s 1.62 -> 1.14)`.
    - `s67_south`: `sw 81.8 -> 74.5`, `sppt 0.47 -> 0.25`, `tc 3.41 -> 0.83 (-76%)`, `ramp_20pd = 0.9853 (p05 0.9839)`, `ghost = 0.0000 sigma`.
    - `s20_c12`: `sw 53.8 -> 22.2 (-59%)`, `sppt 1.65 -> 0.35`, `tc 3.15 -> 0.31 (-90%)`, `M1 3.92 -> 3.67`.
    - `s94_326`: `sw 79.9 -> 64.3 (-20%, T1 58.7)`, `sppt 0.32 -> 0.24 (T1 0.21)`, `tc 1.44 -> 0.26 (-82%)`, `T1 mad/s 1.56 -> 1.29`.
    - `s94_331` (`T1`): `mad/s 1.88 -> 1.38`, `M1 25.69 -> 25.14`, single-block flare `ghost = 0.0001 sigma (p95 0.0067 sigma)`; cross-block `20%/d` `ramp_bj_med = 1.50` (reason `bkg_glare_flat` stays opt-in `False`).
    - `266x266` RAM: `T=1000` `peak_traced = 1.386 GB` (`net = 0.859 GB`), `T=2000` `2.261 GB` (`net = 1.207 GB`); marginal `0.875 GB / 1000 frames` total (`0.348 GB / 1000 frames` net of outputs; extrapolated `~10.6 GB` at `T=11,490`).
  * **Open follow-ups:** (1) Run `tests/test_gpu_parity.py` on CUDA host (`cabbages` or `ozstar`) to verify GPU branches (`P2`); (2) `adaptive_background.py:50,71,73` interpolates `TESSVectors` `MidTime` at barycentric `TIME` instead of `TIME - TIMECORR` (~2.5-frame offset at 200 s for `Quat*_StdDev`; left untouched).

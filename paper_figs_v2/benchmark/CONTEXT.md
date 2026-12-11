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
  20.715.

## Pending
Decisions for Ryan: commit/push the branch (nothing committed since 1ee426d); paper text for the week's changes;
ozstar S34 rerun with the weighted fit (needs the push); TGLC / timescale curves when MAST cooperates.
Decisions for Ryan: commit/push the branch so ozstar can run S34 with cotrending; whether cotrend becomes the
default for stellar light curves; paper text on cotrending, the source hunt and the error bars. Speed items not
done: S4 (aligner: prefiltered reference, Gauss-Newton), S6 (anomaly fixer: Background2D replacement).
E4 common-mode diagnostic (yzo, toi519) running; Q5 injection rerun queued after it. Package edits uncommitted on
eval-speed-quality. ozstar: use ozstar.swin.edu.au (shared ssh master); nt.swin.edu.au refuses connections.

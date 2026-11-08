"""Retest of the 29 Oct kernel-matching failure cases with the current branch defaults (paper CONTEXT.md: Gaussian
width matching and field-wide kernels "wreck fqv (step -4.9 -> -12..-14) and flip yzo's jump"; ghq bump +6.54).
For SN 2020fqv, ghq, adw, cdj: current defaults (kernel_match=True) vs kernel_match=False vs the 29 Oct as-reduced
light curve (data/compare_v2/<name>.npz). Metrics: fqv step/pre-slope/rms/peak (fqv_psfmatch_test.metrics), ghq bump
(psf_width_test.bump), and for all the pre-explosion rms / detrended rms / slope over pipeline_figs.BASELINE.
Saves data/compare_v2/<name>_branch.npz."""
import os, sys, io, contextlib, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
import tessreduce as tr
from pipeline_figs import BASELINE
from neighbour_regression import gaia_csv
from ref_gradient_test import TPF, CAT
from fqv_psfmatch_test import metrics as fqv_metrics
from psf_width_test import bump
from compare_targets_v2 import stats, VEC
def reduce(name, **kw):
    base = dict(calibrate=False, plot=False, verbose=0, vector_path=VEC, quality_bitmask='default', **kw)
    with contextlib.redirect_stdout(io.StringIO()):
        if name == 'sn2020fqv':
            r = tr.tessreduce(tpf=TPF, catalogue_path=CAT, **base)
        else:
            # the October setup (sne_bkg_test.setup): v1 TPF files, Gaia CSV cache
            COORD = {'sn2020ghq': (221.335125, 38.738419)}
            if name in COORD: ra, dec = COORD[name]
            else: d = np.load(f'data/{name}.npz', allow_pickle=True); ra, dec = float(d['ra']), float(d['dec'])
            r = tr.tessreduce(tpf=f'data/v1_tpf/{name}.fits', catalogue_path=gaia_csv(name, ra, dec), **base)
        lc, _ = r.diff_lc(plot=False)
    return np.asarray(lc[0], float), np.asarray(lc[1], float)
for name in (sys.argv[1:] or ['sn2020fqv', 'sn2020ghq', 'sn2020adw', 'sn2020cdj']):
    lo, hi = BASELINE[name]; out = {}
    old = np.load(f'data/compare_v2/{name}.npz', allow_pickle=True)['lc']; rows = [('29 Oct as reduced', np.asarray(old[0], float), np.asarray(old[1], float))]
    for lab, kw in (('branch defaults (kernel on)', {}), ('branch, kernel off', dict(kernel_match=False))):
        t, f = reduce(name, **kw); rows.append((lab, t, f)); out[lab.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '')] = np.vstack([t, f])
    print(f'== {name} (baseline {lo}-{hi})')
    for lab, t, f in rows:
        rms, drms, slope = stats(t, f, lo, hi)
        extra = ''
        if name == 'sn2020fqv': st, sl, r2, pk = fqv_metrics(t, f); extra = f' | fqv step {st:+6.2f}, pre slope {sl:+5.2f}, rms {r2:5.2f}, peak {pk:.0f}'
        if name == 'sn2020ghq': extra = f' | ghq bump {bump(t, f):+6.2f}'
        print(f'   {lab:28s}: pre rms {rms:6.2f} (detrended {drms:6.2f}), slope {slope:+6.2f} e/s/d{extra}', flush=True)
    np.savez(f'data/compare_v2/{name}_branch.npz', **out)

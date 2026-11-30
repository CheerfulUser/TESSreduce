"""How much of each frame does the source hunt mask, legacy vs matched filter, and how much beyond the catalogue mask?

usage: python3 -u hunt_coverage.py <tpf.fits> <label>
"""
import io
import sys
import contextlib
import numpy as np

sys.path.insert(0, '.')
from inject_uncatalogued import make_tess  # noqa: E402

tpf, label = sys.argv[1:3]
for method in ('legacy', 'matched'):
    tess = make_tess(tpf, label, dict(sourcehunt_method=method))
    with contextlib.redirect_stdout(io.StringIO()):
        tess.reduce()
    hunt = np.isnan(np.asarray(tess._bkgmask))
    static = np.asarray(tess.mask)
    static = static[0] if static.ndim == 3 else static
    cat = (static & 3) > 0
    frac = hunt.mean(axis=(1, 2))
    extra = (hunt & ~cat[None]).mean(axis=(1, 2)) / max((~cat).mean(), 1e-9)
    print(f'{method}: background mask covers {np.median(frac):.3f} of the frame (p90 {np.percentile(frac, 90):.3f}); '
          f'catalogue mask alone {cat.mean():.3f}; hunt adds {np.median(extra):.4f} (p90 {np.percentile(extra, 90):.4f}) '
          f'of the unmasked pixels; usable pixels per frame median {int(np.median((~hunt).sum(axis=(1, 2))))}', flush=True)

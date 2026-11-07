"""S3 prototype: astropy sigma_clipped_stats(cube, axis=0) (sigma=3, maxiters=5, median centre, std) vectorised over
pixels with nan-aware numpy reductions instead of apply_along_axis. Checked against astropy on a cube with NaNs."""
import time
import numpy as np
from astropy.stats import sigma_clipped_stats


def clipped_stats_axis0(x, sigma=3.0, maxiters=5):
    x = np.array(x, float)
    x[~np.isfinite(x)] = np.nan
    with np.errstate(invalid='ignore'):
        for _ in range(maxiters):
            med = np.nanmedian(x, axis=0)
            std = np.nanstd(x, axis=0)
            bad = np.abs(x - med) > sigma * std
            if not bad.any():
                break
            x[bad] = np.nan
        return np.nanmean(x, axis=0), np.nanmedian(x, axis=0), np.nanstd(x, axis=0)


if __name__ == '__main__':
    rng = np.random.default_rng(3)
    x = rng.normal(size=(600, 90, 90))
    x[rng.random(x.shape) < 0.01] += 20
    x[rng.random(x.shape) < 0.002] = np.nan
    x[5] = np.nan
    t0 = time.perf_counter(); a = sigma_clipped_stats(x, axis=0); t1 = time.perf_counter() - t0
    t0 = time.perf_counter(); b = clipped_stats_axis0(x); t2 = time.perf_counter() - t0
    for name, u, v in zip(('mean', 'median', 'std'), a, b):
        print(f'{name}: max |diff| {np.nanmax(np.abs(u - v)):.3e}')
    print(f'astropy {t1:.2f}s  vectorised {t2:.2f}s')

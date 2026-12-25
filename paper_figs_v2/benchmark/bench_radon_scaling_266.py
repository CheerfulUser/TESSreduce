"""Benchmark G3: cached soft-min leave-t-out neighbor-selected Radon at 266x266."""
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
if REPO not in sys.path:
	sys.path.insert(0, REPO)

from tessreduce.spline_background import _radon_bin_geometry, fit_stage2_radon_curv_jackknife

OUT_JSON = os.path.abspath(os.path.join(HERE, '..', 'data', 'benchmark', 'bkg_review', 'radon_scaling_266.json'))


def _rss_mb():
	# macOS ru_maxrss is in bytes
	val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
	return round(float(val) / (1024.0 * 1024.0 if sys.platform == 'darwin' else 1024.0), 1)


def _run_case(label, nt, ny=266, nx=266, add_wave=True, seed=26601):
	rng = np.random.default_rng(seed)
	yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
	sig = 2.0
	R = rng.normal(0.0, sig, (nt, ny, nx))
	if add_wave:
		th = np.radians(28.0)
		u = (xx - 0.5 * nx) * np.cos(th) + (yy - 0.5 * ny) * np.sin(th)
		wave = 10.0 * np.cos(2.0 * np.pi * u / 12.0)
		amp = np.linspace(0.7, 1.3, nt)[:, None, None]
		R += amp * wave[None, :, :]
	sig2 = np.full((nt, ny, nx), sig * sig, dtype=np.float64)
	bad = np.zeros((nt, ny, nx), dtype=bool)
	ok = np.ones((ny, nx), dtype=bool)
	ok[:2, :] = False
	ok[-2:, :] = False
	ok[:, :2] = False
	ok[:, -2:] = False
	frames = np.arange(nt, dtype=np.int64)
	mjd = 60000.0 + 0.0055 * np.arange(nt, dtype=np.float64)

	_radon_bin_geometry.cache_clear()
	t0 = time.perf_counter()
	B, meta = fit_stage2_radon_curv_jackknife(R, sig2, bad, ok, ok, frames, mjd=mjd, r_h=5.0)
	dt = time.perf_counter() - t0
	ci = _radon_bin_geometry.cache_info()
	out = dict(
		shape=[int(nt), int(ny), int(nx)],
		add_wave=bool(add_wave),
		elapsed_s=round(float(dt), 3),
		sec_per_frame=round(float(dt / max(nt, 1)), 4),
		peak_rss_mb=_rss_mb(),
		n_active_frames=int(meta['n_active_frames']),
		n_modes_total=int(meta['n_modes_total']),
		n_skipped_coarse=int(meta['n_skipped_coarse']),
		min_d2=float(meta['min_d2']),
		nonzero_rms=round(float(np.sqrt(np.mean(B * B))), 5),
		cache=dict(hits=ci.hits, misses=ci.misses, currsize=ci.currsize, maxsize=ci.maxsize),
	)
	print(f"{label}: {dt:.2f}s ({dt/nt:.3f}s/f) rss={out['peak_rss_mb']}MB active={out['n_active_frames']}/{nt} modes={out['n_modes_total']} rms={out['nonzero_rms']} cache={ci}", flush=True)
	return out


def main():
	res = dict(
		active_60x266=_run_case('active_60x266', 60, add_wave=True, seed=26601),
		null_60x266=_run_case('null_60x266', 60, add_wave=False, seed=26602),
		active_143x266=_run_case('active_143x266', 143, add_wave=True, seed=26603),
	)
	with open(OUT_JSON, 'w') as f:
		json.dump(res, f, indent=2)
	print(f"saved={OUT_JSON}", flush=True)


if __name__ == '__main__':
	main()

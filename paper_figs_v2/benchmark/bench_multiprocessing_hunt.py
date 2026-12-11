"""Measure psf_source_mask runtime under backend='multiprocessing' vs serial fallback on the cached yzo cutout.

Prior to fixing the local lambda in tessreduce.psf_source_mask, joblib's multiprocessing backend (used on SLURM/OzStar)
failed to pickle the closure, caught the PicklingError in a bare except, and ran all frames serially on 1 core.
Writes timing results to ../data/benchmark/mp_sourcehunt_timing.json.
"""
import json
import os
import time
import numpy as np
import lightkurve as lk

import tessreduce as tr
from fields import FIELDS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'data', 'benchmark', 'mp_sourcehunt_timing.json')


def main():
	tpf_path = FIELDS['yzo']['tpf']
	tpf = lk.TessTargetPixelFile(tpf_path, quality_bitmask='default')
	flux = np.asarray(tpf.flux.value[:400], dtype=float)
	flux[np.isnan(flux)] = 0.0
	n_frames = len(flux)
	tpf.hdu.close()

	obj = object.__new__(tr.tessreduce)
	obj.flux = flux
	obj._flux_aligned = flux
	obj.ref = np.nanmedian(flux[:50], axis=0)
	obj.mask = np.zeros(flux.shape[1:], dtype=int)
	obj.camera = 4
	obj.ccd = 3
	obj.sector = 31
	obj.column = 1680
	obj.row = 927
	obj._col_offset = 0
	obj._prf_path = None
	obj._sourcehunt_method = 'matched'
	obj.verbose = 0
	obj.num_cores = 4

	# Warm PRF cache once on 2 frames
	obj.flux = flux[:2]
	obj._flux_aligned = flux[:2]
	obj.parallel = False
	_ = obj.psf_source_mask(sigma=5)
	obj.flux = flux
	obj._flux_aligned = flux

	# 1. Serial fallback (what multiprocessing previously executed via bare except)
	obj.parallel = False
	t0 = time.perf_counter()
	m_serial = obj.psf_source_mask(sigma=5)
	t_serial = time.perf_counter() - t0

	# 2. Fixed parallel multiprocessing backend
	obj.parallel = True
	obj.backend = 'multiprocessing'
	t0 = time.perf_counter()
	m_mp = obj.psf_source_mask(sigma=5)
	t_mp = time.perf_counter() - t0

	# 3. Parallel loky backend
	obj.backend = 'loky'
	t0 = time.perf_counter()
	m_loky = obj.psf_source_mask(sigma=5)
	t_loky = time.perf_counter() - t0

	identical_mp = bool(np.array_equal(m_serial, m_mp))
	identical_loky = bool(np.array_equal(m_serial, m_loky))
	res = dict(
		n_frames=n_frames,
		shape=list(flux.shape[1:]),
		num_cores=int(obj.num_cores),
		serial_fallback_s=round(t_serial, 3),
		multiprocessing_s=round(t_mp, 3),
		loky_s=round(t_loky, 3),
		speedup_mp_vs_serial=round(t_serial / t_mp, 2),
		bit_identical_mp=identical_mp,
		bit_identical_loky=identical_loky,
	)
	os.makedirs(os.path.dirname(OUT), exist_ok=True)
	with open(OUT, 'w') as f:
		json.dump(res, f, indent=2)
	print(json.dumps(res, indent=2))


if __name__ == '__main__':
	main()

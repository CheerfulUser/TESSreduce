"""Calibration with and without isolated stars on the same field (TOI-519, Sector 7) at three cutout sizes:
default path (isolated-star stage 1 when >= 10 isolated stars, else deblended scene fits of every calibration star)
and deblended-only (isolation disabled). The 90x90 default result is the reference."""
import warnings
import numpy as np
warnings.simplefilter("always")
import tessreduce as tr
from tessreduce import field_calibration as fc

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
iso = fc._select_isolated
_fb = fc._zp_fallback


def _fallback_print(reason):
    print('    fallback:', reason, flush=True)
    return _fb(reason)


fc._zp_fallback = _fallback_print
for size in (30, 50, 90):
    r = tr.tessreduce(tpf=f'data/benchmark/tpf/toi519_s7_{size}.fits', plot=False, verbose=0, calibrate=False,
                      vector_path=VEC, quality_bitmask='default')
    for lab in ('default', 'deblended only'):
        fc._select_isolated = iso if lab == 'default' else (lambda *a, **k: np.zeros(len(a[0]), bool))
        r.field_calibrate_scene()
        print('%3dx%-3d %-15s zp %.3f +- %.3f' % (size, size, lab, r.zp, r.zp_e), flush=True)
    fc._select_isolated = iso

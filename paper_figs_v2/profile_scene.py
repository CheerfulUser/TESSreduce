"""Profile diff_lc (difference and reference-added scene photometry) on one reduced TESScut cutout.
Run: python profile_scene.py TESSCUT_FITS GAIA_CSV"""
import cProfile
import pstats
import sys
import time
import tessreduce as tr

VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
PRF = None
tpf, gaia = sys.argv[1], sys.argv[2]
t0 = time.perf_counter()
r = tr.tessreduce(tpf=tpf, plot=False, verbose=0, calibrate=False, catalogue_path=gaia, vector_path=VEC, prf_path=PRF,
                  quality_bitmask='default')
print(f'reduction {time.perf_counter() - t0:.1f} s, {r.flux.shape}', flush=True)
for diff in (True, False):
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    r.diff_lc(diff=diff, plot=False)
    pr.disable()
    print(f'\n===== diff_lc(diff={diff}): {time.perf_counter() - t0:.1f} s =====', flush=True)
    pstats.Stats(pr).sort_stats('cumulative').print_stats(30)
    pstats.Stats(pr).sort_stats('tottime').print_stats(15)

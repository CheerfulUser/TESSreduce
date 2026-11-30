"""TOI-519 sector 61: package diff_lc(diff=False) with the catalogue scene model, against the test-script result."""
import json
import numpy as np
import tessreduce as tr
from exoplanet_toi519 import stats
from neighbour_regression import gaia_csv
from toi519_scene_test import VEC

if __name__ == '__main__':
    d = json.load(open('data/toi519_s61_stats.json'))
    P, t0, dur, ra, dec = d['period'], d['t0'], d['duration'], d['ra'], d['dec']
    r = tr.tessreduce(ra=ra, dec=dec, sector=61, plot=False, verbose=0, calibrate=False,
                      catalogue_path=gaia_csv('toi519', ra, dec), vector_path=VEC, quality_bitmask='default')
    lc, _ = r.diff_lc(diff=False, plot=False)
    t, f = lc[0], lc[1]
    ok = np.isfinite(f)
    st = stats(t[ok], f[ok] / np.nanmedian(f[ok]), P, t0, dur)
    print('package scene (ref added): order %d, %d catalogue sources in scene, scale %.1f | median %.1f e/s | depth %.4f rms %.4f rms_1h %.4f' % (
        r._scene_bkg_order, len(r._scene_neighbours), r._scene_static_scale, np.nanmedian(f), st['depth'], st['rms'], st['rms_1h']))
    np.save('data/toi519_s61_package_lc.npy', lc)

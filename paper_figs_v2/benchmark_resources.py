"""Resource benchmark for the TESSreduce v2 paper: wall time per stage and peak memory of a full reduction, plus the
time to extract one scene-photometry light curve, for one field (TOI-519) at three FFI cadences and four cutout
sizes. Each case runs in a fresh process so memory peaks do not carry over; peak memory is the maximum of the summed
RSS of the process and all its children (joblib workers), sampled every 0.2 s. The TESScut download is timed
separately from the reduction.

Run: python3 -u benchmark_resources.py            (all cases, sequentially)
     python3 -u benchmark_resources.py SECTOR SIZE (one case; used internally)"""
import json
import re
import os
import platform
import subprocess
import sys
import threading
import time
import numpy as np
import psutil

RA, DEC = 124.606950225503, -19.6629170655499
SECTORS = (7, 34, 61)  # 30 min, 10 min, 200 s FFIs
SIZES = (30, 50, 90, 150)
STAGES = ('reference frame', 'source mask', 'background (pass 1)', 'alignment', 'difference imaging setup',
          'background (pass 2)', 'field calibration', 'light curve')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'benchmark')
TPF_DIR = os.path.join(OUT, 'tpf')
VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'


class PeakRSS:
    def __init__(self):
        self.peak = 0
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        me = psutil.Process()
        while not self._stop:
            try:
                rss = me.memory_info().rss + sum(c.memory_info().rss for c in me.children(recursive=True))
                self.peak = max(self.peak, rss)
            except psutil.Error:
                pass
            time.sleep(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self._t.join()


def one_case(sector, size):
    import lightkurve as lk
    import tessreduce as tr
    os.makedirs(TPF_DIR, exist_ok=True)
    path = os.path.join(TPF_DIR, f'toi519_s{sector}_{size}.fits')
    res = dict(sector=sector, size=size)
    t0 = time.perf_counter()
    if not os.path.exists(path):
        s = lk.search_tesscut(f'{RA} {DEC}', sector=sector)
        tpf = s[0].download(cutout_size=size, download_dir=TPF_DIR)
        os.replace(tpf.path, path)
    res['download_s'] = time.perf_counter() - t0
    res['download_cached'] = res['download_s'] < 1
    with PeakRSS() as mem:
        t0 = time.perf_counter()
        r = tr.tessreduce(tpf=path, plot=False, verbose=1, timing=True, calibrate=True, vector_path=VEC,
                          quality_bitmask='default')
        res['reduce_s'] = time.perf_counter() - t0
        res['n_frames'] = int(r.flux.shape[0])
        t0 = time.perf_counter()
        r.diff_lc(plot=False)
        res['lc_diff_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        r.diff_lc(diff=False, plot=False)
        res['lc_ref_added_s'] = time.perf_counter() - t0
    res['peak_rss_gb'] = mem.peak / 1e9
    res['cube_gb'] = r.flux.nbytes / 1e9
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        one_case(int(sys.argv[1]), int(sys.argv[2]))
        sys.exit()
    os.makedirs(OUT, exist_ok=True)
    meta = dict(cpu=subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip(),
                n_cpu=os.cpu_count(), ram_gb=psutil.virtual_memory().total / 1e9, os=platform.platform(),
                python=platform.python_version())
    results = []
    for sector in SECTORS:
        for size in SIZES:
            p = subprocess.run([sys.executable, '-u', __file__, str(sector), str(size)], capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith('{')]
            if not line:
                print(f'sector {sector} size {size} failed:\n{p.stderr[-2000:]}', flush=True)
                continue
            r = json.loads(line[-1])
            # top-level stage times from the reduction's printed timing table (timing=True)
            r['stages'] = {m.group(1).strip(): float(m.group(2)) for m in
                           re.finditer(r'(?m)^\s+(' + '|'.join(map(re.escape, STAGES)) + r')\s+([\d.]+)s\s+\(', p.stdout)}
            results.append(r)
            print('sector %2d %3dx%-3d %5d frames: download %6.1fs, reduce %6.1fs, LC %.1f/%.1fs, peak %.2f GB (cube %.2f GB)' % (
                sector, size, size, r['n_frames'], r['download_s'], r['reduce_s'], r['lc_diff_s'], r['lc_ref_added_s'],
                r['peak_rss_gb'], r['cube_gb']), flush=True)
            with open(os.path.join(OUT, 'benchmark.json'), 'w') as fh:
                json.dump(dict(machine=meta, results=results), fh, indent=1)

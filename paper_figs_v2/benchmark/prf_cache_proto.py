"""S5 prototype: keep the MAST PRF model files for a camera/CCD in the package cache directory, so TESS_PRF reads
them locally instead of listing and fetching from MAST for every 100-px bucket of every run."""
import os
import time
import requests
import numpy as np

from tessreduce.catalog_tools import cache_dir

MAST = 'https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/'


def local_prf_dir(sector, camera, ccd):
    """Directory usable as TESS_PRF(localdatadir=...) for this sector, with the camera/CCD files downloaded once."""
    subdir = 'Sectors4+' if sector >= 4 else 'Sectors1_2_3'
    root = cache_dir(os.path.join('prf', subdir))
    d = os.path.join(root, f'cam{int(camera)}_ccd{int(ccd)}')
    os.makedirs(d, exist_ok=True)
    if len([f for f in os.listdir(d) if f.endswith('.fits')]) >= 25:
        return root
    url = MAST + ('start_s0004/' if sector >= 4 else 'start_s0001/') + f'cam{int(camera)}_ccd{int(ccd)}/'
    from bs4 import BeautifulSoup
    page = requests.get(url, timeout=60).text
    names = [a.get('href') for a in BeautifulSoup(page, 'html.parser').find_all('a')
             if a.get('href', '').endswith('.fits') and 'phot' not in a.get('href')]
    for name in names:
        path = os.path.join(d, os.path.basename(name))
        if os.path.exists(path):
            continue
        r = requests.get(url + name, timeout=120)
        r.raise_for_status()
        with open(path + '.part', 'wb') as f:
            f.write(r.content)
        os.replace(path + '.part', path)
    return root


if __name__ == '__main__':
    from PRF import TESS_PRF
    t0 = time.perf_counter()
    root = local_prf_dir(31, 4, 3)
    print(f'cache ready in {time.perf_counter() - t0:.1f}s: {root}')
    t0 = time.perf_counter()
    a = TESS_PRF(4, 3, 31, 1050, 950, localdatadir=root)
    t1 = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = TESS_PRF(4, 3, 31, 1050, 950)
    t2 = time.perf_counter() - t0
    print(f'local {t1:.2f}s  MAST {t2:.2f}s  max |diff| {np.abs(a.prf - b.prf).max():.3e}')

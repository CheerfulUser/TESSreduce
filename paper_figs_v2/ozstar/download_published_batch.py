"""Download the published TESS-SPOC and QLP light curves of every star in a TIC list for one sector, with one
batched MAST observation query per chunk of TIC IDs (instead of one search per star), then only the light-curve
files that exist. Existing files are skipped, so it can be rerun. Run on the ozstar login/data-mover node.

Run: python download_published_batch.py SECTOR TIC_CSV OUT_DIR"""
import os
import sys
import shutil
import numpy as np
import pandas as pd
from astroquery.mast import Observations

sector, tic_csv, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
tics = pd.read_csv(tic_csv).ID.astype(int).tolist()
found = {}
for chunk in np.array_split(tics, max(1, len(tics) // 300)):
    for prov in ('TESS-SPOC', 'QLP'):
        obs = Observations.query_criteria(provenance_name=prov, sequence_number=sector,
                                          target_name=[str(t) for t in chunk])
        for o in obs:
            found[(prov, int(o['target_name']))] = o
    print(f'queried {len(chunk)} TICs, {len(found)} light curves so far', flush=True)
todo = [(p, t, o) for (p, t), o in found.items() if not os.path.exists(os.path.join(out, f'{p}_{t}.fits'))]
print(f'{len(found)} published light curves, {len(todo)} to download', flush=True)
for i, (p, t, o) in enumerate(todo):
    try:
        prods = Observations.get_product_list(o)
        prods = prods[[str(f).endswith(('.fits', '.fits.gz')) and ('llc' in str(f) or 'lc.fits' in str(f))
                       for f in prods['productFilename']]]
        if len(prods) == 0:
            print(f'{p} TIC {t}: no light-curve product', flush=True)
            continue
        man = Observations.download_products(prods[:1], download_dir=os.path.join(out, 'cache'), cache=True)
        shutil.move(man['Local Path'][0], os.path.join(out, f'{p}_{t}.fits'))
    except Exception as err:
        print(f'{p} TIC {t}: {str(err).splitlines()[0][:150]}', flush=True)
    if i % 50 == 0:
        print(f'{i + 1}/{len(todo)} downloaded', flush=True)
for p in ('TESS-SPOC', 'QLP'):
    print(f'{p}: {sum(k[0] == p for k in found)} of {len(tics)} stars', flush=True)

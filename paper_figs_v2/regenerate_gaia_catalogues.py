"""Regenerate the local Gaia catalogues used for offline reductions with G_BP included (needed by the G_RP -> TESS
colour correction): same centres, radius and G < 19.5 cut, from the ESA archive. Existing files are moved aside
as *_noBP.csv."""
import os
import glob
import numpy as np
import pandas as pd
from neighbour_regression import gaia_csv, OUT

files = sorted(glob.glob(os.path.join(OUT, 'gaia_*.csv'))) + ['data/fqv_variants/gaia_fqv.csv']
for f in files:
    if f.endswith('_noBP.csv'):
        continue
    old = pd.read_csv(f)
    if 'BPmag' in old.columns:
        print(f'{f}: already has BPmag'); continue
    # the cone centre is the catalogue centre to within a fraction of the 31 arcmin radius; use the mean position
    ra, dec = float(np.mean(old.ra)), float(np.mean(old.dec))
    name = os.path.basename(f)[5:-4]
    os.replace(f, f[:-4] + '_noBP.csv')
    new_path = gaia_csv(name, ra, dec)
    if os.path.dirname(os.path.abspath(f)) != os.path.dirname(os.path.abspath(new_path)):
        os.replace(new_path, f)
        new_path = f
    new = pd.read_csv(new_path)
    print(f'{f}: {len(old)} -> {len(new)} sources, BPmag finite for {np.isfinite(new.BPmag).sum()}', flush=True)

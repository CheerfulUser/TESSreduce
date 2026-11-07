"""Checks for the stellar-locus E(B-V) of Fig. 7 (SN 2020cdj, PS1; SN 2020yzo, SkyMapper):
1. uncertainty: bootstrap of the catalogue stars through tessreduce's Tonry_reduce;
2. 3D dust (SN 2020cdj, inside the Bayestar 2019 footprint): median Bayestar reddening at the Gaia distances of the
   stars on the locus, against the full line of sight. Bayestar 2019 reddening is on the SFD scale (Green et al. 2019,
   Sec. 2.1: E(g-r) = 0.901 per unit), so it and the SFD map are both multiplied by 0.86 (Schlafly & Finkbeiner 2011)
   for comparison with the Schlafly & Finkbeiner (2011) values quoted in the paper;
3. sensitivity of the zeropoint: median change of the composite TESS magnitude of the calibration stars between the
   locus E(B-V) and the dust-map E(B-V), i.e. the zeropoint shift that choice causes."""
import os
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from tessreduce.calibration_tools import Tonry_reduce
from tessreduce.catalog_tools import Get_Catalogue, PS1_to_TESS_mag, SM_to_TESS_mag

HERE = os.path.dirname(os.path.abspath(__file__))
SF11 = 0.86
N_BOOT = 200
TARGETS = {'sn2020cdj': dict(system='ps1', paper_slr=-0.004, paper_map=0.034),
           'sn2020yzo': dict(system='skymapper', paper_slr=0.071, paper_map=0.090)}


def catalogue(name, ra, dec, system):
    path = os.path.join(HERE, 'data', 'neighbour_regression', f'{system}_{name}.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    t = Get_Catalogue(ra, dec, (1, 90, 90), Catalog=system)
    t.to_csv(path, index=False)
    return t


rng = np.random.default_rng(1)
rows = []
for name, cfg in TARGETS.items():
    d = np.load(os.path.join(HERE, 'data', f'{name}.npz'), allow_pickle=True)
    ra, dec = float(d['ra']), float(d['dec'])
    tab = catalogue(name, ra, dec, cfg['system'])
    tab = tab[np.isfinite(tab.gmag) & np.isfinite(tab.rmag) & np.isfinite(tab.imag)].reset_index(drop=True)
    ebv, dat = Tonry_reduce(tab.copy(), system=cfg['system'])
    ebv = float(np.atleast_1d(ebv)[0])
    boot = []
    for _ in range(N_BOOT):
        try:
            b, _ = Tonry_reduce(tab.iloc[rng.integers(0, len(tab), len(tab))].reset_index(drop=True), system=cfg['system'])
            boot.append(float(np.atleast_1d(b)[0]))
        except ValueError:
            pass
    sig = float(np.std(boot))
    c = SkyCoord(ra, dec, unit='deg')
    from dustmaps.sfd import SFDQuery
    sfd = SF11 * float(SFDQuery()(c))
    out = dict(target=name, system=cfg['system'], n_stars=len(tab), n_locus=int((dat['locus'] > 0).sum()),
               ebv_slr=ebv, ebv_slr_err=sig, ebv_sf11=sfd, paper_slr=cfg['paper_slr'], paper_map=cfg['paper_map'])
    # 3D: Bayestar at the distances of the locus stars (dec > -30 only)
    if dec > -30:
        from astroquery.gaia import Gaia
        from dustmaps.bayestar import BayestarQuery
        Gaia.ROW_LIMIT = -1
        g = Gaia.cone_search_async(c, radius=(90 * 21 / 2 + 60) * u.arcsec,
                                   columns=['ra', 'dec', 'parallax', 'parallax_over_error']).get_results().to_pandas()
        g = g[g.parallax_over_error > 5]
        loc = dat[dat['locus'] > 0]
        cs = SkyCoord(loc.RAJ2000.values, loc.DEJ2000.values, unit='deg')
        gc = SkyCoord(g.ra.values, g.dec.values, unit='deg')
        idx, sep, _ = cs.match_to_catalog_sky(gc)
        m = sep < 1 * u.arcsec
        dist = 1.0 / (g.parallax.values[idx[m]] * 1e-3)
        bq = BayestarQuery(version='bayestar2019')
        stars = SkyCoord(loc.RAJ2000.values[m], loc.DEJ2000.values[m], unit='deg', distance=dist * u.pc)
        e_star = SF11 * bq(stars, mode='median')
        e_far = SF11 * float(bq(SkyCoord(ra, dec, unit='deg', distance=50 * u.kpc), mode='median'))
        out.update(n_3d=int(m.sum()), dist_median_pc=float(np.median(dist)), ebv_3d_stars=float(np.nanmedian(e_star)),
                   ebv_3d_far=e_far)
    # zeropoint sensitivity: composite TESS magnitudes of calibration-range stars with each E(B-V)
    conv = PS1_to_TESS_mag if cfg['system'] == 'ps1' else SM_to_TESS_mag
    t_slr = conv(tab.copy(), ebv=ebv)
    t_map = conv(tab.copy(), ebv=sfd)
    cal = np.isfinite(t_slr.tmag) & np.isfinite(t_map.tmag) & (t_slr.tmag > 8.5) & (t_slr.tmag < 16)
    dz = float(np.median(t_map.tmag[cal] - t_slr.tmag[cal]))
    out.update(dzp_map_minus_slr=dz, dzp_per_0p01=dz / (sfd - ebv) * 0.01 if sfd != ebv else np.nan)
    rows.append(out)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(HERE, 'data', 'fig7_dust_checks.csv'), index=False)

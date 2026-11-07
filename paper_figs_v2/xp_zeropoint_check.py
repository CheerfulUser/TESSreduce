"""Independent check of the TESS zeropoints with Gaia DR3 XP spectrophotometry.

For calibration stars whose PRF flux F was fitted by TESSELLATE (data/xp_check/s34_calibration_stars.csv, collected
on ozstar), the Gaia XP sampled spectrum (336-1020 nm, flux-calibrated) is integrated through the TESS response
(calibrimbore examples/tess.dat) to a synthetic AB magnitude m_XP, giving an independent per-star zeropoint
zp_XP = m_XP + 2.5 log10 F. This is compared with the Gaia Rp-based zeropoint zp_RP = (RPmag + 0.379) + 2.5 log10 F
used by TESSreduce and the map.

The XP sampling stops at 1020 nm while the TESS response extends a little further; the missing flux is measured with
the Calspec library (synthetic TESS magnitude of each spectrum cut at 1020 nm minus the full one), fitted as a linear
function of Gaia BP-RP, and applied to m_XP."""
import os
import sys
import numpy as np
# pysynphot predates numpy 2; restore the removed aliases it calls (as calibration_figs.py does)
np.alltrue = np.all
np.sometrue = np.any
np.product = np.prod
np.trapz = getattr(np, 'trapz', np.trapezoid)
import pandas as pd

sys.path.insert(0, '/Users/rridden/Documents/work/code/calibrimbore')
import pysynphot as S
from calibrimbore.bill import get_pb_zpt

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data', 'xp_check')
TESS_BAND = '/Users/rridden/Documents/work/code/calibrimbore/examples/tess.dat'
CAL = '/Users/rridden/Documents/work/code/calibrimbore/calibrimbore/data/calspec'
GAIA_DIR = '/Users/rridden/Documents/work/code/calibrimbore/calibrimbore/data/gaia_bands'
RP_AB = 0.379
XP_MAX_NM = 1020.0

tess = S.ArrayBandpass(*np.loadtxt(TESS_BAND)[:, :2].T)  # wavelength in Angstrom


def ab_mag(wave_A, flam):
    """AB magnitude through the TESS band of a spectrum in erg/s/cm2/A."""
    sp = S.ArraySpectrum(wave_A, flam, fluxunits='flam')
    obs = S.Observation(sp, tess, binset=tess.wave, force='extrap')
    return obs.effstim('abmag')


BP = S.ArrayBandpass(*np.loadtxt(f'{GAIA_DIR}/gaia3_b.dat')[:, :2].T)
RP = S.ArrayBandpass(*np.loadtxt(f'{GAIA_DIR}/gaia3_r.dat')[:, :2].T)


def syn_colour(wave_A, flam):
    """Synthetic AB BP-RP of a spectrum, computed identically for Calspec and XP spectra."""
    sp = S.ArraySpectrum(wave_A, flam, fluxunits='flam')
    return (S.Observation(sp, BP, binset=BP.wave, force='extrap').effstim('abmag')
            - S.Observation(sp, RP, binset=RP.wave, force='extrap').effstim('abmag'))


def truncation_correction():
    """Linear fit, against synthetic AB BP-RP, of m(full) - m(cut at 1020 nm) over the Calspec spectra that
    extend past the red end of the TESS band."""
    rows = []
    for f in sorted(os.listdir(CAL)):
        if not f.endswith('.dat'):
            continue
        w, fl = np.loadtxt(os.path.join(CAL, f), skiprows=1, usecols=(0, 1)).T
        if w.max() < tess.wave.max() or w.min() > 3300:
            continue
        cut = w <= XP_MAX_NM * 10
        rows.append((syn_colour(w[cut], fl[cut]), ab_mag(w, fl) - ab_mag(w[cut], fl[cut])))
    a = np.array(rows)
    ok = np.isfinite(a).all(1)
    c = np.polyfit(a[ok, 0], a[ok, 1], 1)
    resid = a[ok, 1] - np.polyval(c, a[ok, 0])
    print('Calspec truncation correction (%d spectra): m_full - m_1020 = %.4f (BP-RP)_AB + %.4f; '
          'raw range %.4f to %.4f, residual rms %.4f' % (ok.sum(), c[0], c[1], a[ok, 1].min(), a[ok, 1].max(),
                                                         np.std(resid)), flush=True)
    return c


def fetch_xp(source_ids, path):
    """Gaia DR3 XP sampled spectra (W m^-2 nm^-1 on 336-1020 nm, 2 nm) from the ESA archive, cached to disk.
    The archive returns one long-format table per star (a row per wavelength); its float source_id column loses
    precision, so the exact ID is taken from the table's file name."""
    if os.path.exists(path):
        return pd.read_parquet(path)
    from astroquery.gaia import Gaia
    out = []
    ids = list(map(int, source_ids))
    for i in range(0, len(ids), 50):  # the archive allows at most 50 source IDs per XP request
        res = Gaia.load_data(ids=ids[i:i + 50], data_release='Gaia DR3', retrieval_type='XP_SAMPLED',
                             data_structure='DATAMODEL_STANDARD', format='csv')
        for key, tabs in res.items():
            sid = int(key.rsplit('_', 1)[-1].split('.')[0])
            for t in tabs:
                t = t.to_pandas()[['wavelength', 'flux']].sort_values('wavelength')
                t['source_id'] = sid
                out.append(t)
        print(f'  XP spectra fetched for {min(i + 50, len(ids))}/{len(ids)} stars', flush=True)
    xp = pd.concat(out, ignore_index=True)
    xp.to_parquet(path)
    return xp


if __name__ == '__main__':
    stars = pd.read_csv(os.path.join(D, 's34_calibration_stars.csv'))
    corr = truncation_correction()
    xp = fetch_xp(stars.source_id.unique(), os.path.join(D, 'xp_sampled_s34.parquet'))
    mags = {}
    for sid, row in xp.groupby('source_id'):
        wave_nm = row.wavelength.values.astype(float)
        flux = row.flux.values.astype(float)
        if len(flux) < 300 or not np.isfinite(flux).all():
            continue
        flam = flux * 100.0  # W m^-2 nm^-1 -> erg s^-1 cm^-2 A^-1
        mags[int(sid)] = (ab_mag(wave_nm * 10, flam), syn_colour(wave_nm * 10, flam))
    stars['m_xp'] = stars.source_id.map(lambda k: mags.get(k, (np.nan, np.nan))[0])
    stars['bp_rp_syn'] = stars.source_id.map(lambda k: mags.get(k, (np.nan, np.nan))[1])
    stars['bp_rp'] = stars.BPmag - stars.RPmag
    stars['m_xp'] += np.polyval(corr, stars.bp_rp_syn)
    ok = np.isfinite(stars.m_xp) & (stars.flux > 0)
    s = stars[ok].copy()
    s['zp_xp'] = s.m_xp + 2.5 * np.log10(s.flux)
    s['zp_rp'] = s.RPmag + RP_AB + 2.5 * np.log10(s.flux)
    s['dzp'] = s.zp_xp - s.zp_rp
    s.to_csv(os.path.join(D, 's34_xp_zeropoints.csv'), index=False)
    mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    print(f'{len(s)} stars with XP spectra in {s.groupby(["cam", "ccd", "cut"]).ngroups} cuts')
    print('zp_XP - zp_RP: median %+.3f, robust scatter %.3f per star' % (np.median(s.dzp), mad(s.dzp)))
    per_cut = s.groupby(['cam', 'ccd', 'cut']).agg(zp_xp=('zp_xp', 'median'), zp_rp=('zp_rp', 'median'), n=('dzp', 'size'))
    per_cut['d'] = per_cut.zp_xp - per_cut.zp_rp
    print('per cut zp_XP - zp_RP: median %+.3f, scatter %.3f, range %+.3f to %+.3f' % (
        per_cut.d.median(), mad(per_cut.d), per_cut.d.min(), per_cut.d.max()))
    for lo, hi in ((0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.5), (2.5, 5)):
        q = (s.bp_rp >= lo) & (s.bp_rp < hi)
        if q.sum() > 10:
            print('  BP-RP %.1f-%.1f: %4d stars, zp_XP - zp_RP median %+.3f' % (lo, hi, q.sum(), np.median(s.dzp[q])))
    per_cut.to_csv(os.path.join(D, 's34_xp_zeropoints_per_cut.csv'))

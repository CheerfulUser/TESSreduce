"""Re-test the current TESSreduce on supernovae where Fausnaugh et al. (2023, Appendix A.2) found TESSreduce v1 worse
than or inconsistent with their ISIS light curves: SN 2020ftl (their Fig. 15, "ISIS better"), the seven with
TESSreduce bitmask 101 (comparable quality, different shapes), and four drawn at random from the bitmask-100 group
(consistent, ISIS better, or failed; not separable in their table).

For each SN: the sector covering the ISIS light curve (their Table 2), reduced with the current package defaults
(sn_lookup -> tessreduce). Both light curves are compared as Fausnaugh et al. did: rms of the 8-hour binned flux over
the first two days -> 3-sigma limiting magnitude Tlim = -2.5 log10(3 rms) + 20.44; and the TESSreduce light curve
is fitted to ISIS (scale + offset) on common 8-hour bins, reporting the residual rms relative to the ISIS peak."""
import os
import io
import sys
import contextlib
import numpy as np
import pandas as pd
import tessreduce as tr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark'))
from eval_reduction import parse_kw

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'literature', 'fausnaugh2023_src')
OUT = os.path.join(HERE, 'data', os.environ.get('TR_OUT', 'fausnaugh_retest'))
VEC = '/Users/rridden/Documents/work/data/tess/TESSVectors'
NAMES = ['SN2020ftl', 'SN2020axk', 'SN2020bqr', 'SN2020dgc', 'SN2020ibs', 'SN2020jjf', 'SN2020kyx', 'SN2020zr']


def isis_table():
    cols = [(0, 10), (11, 21), (22, 30), (31, 38)]
    return pd.read_fwf(os.path.join(SRC, 'table2_mrt.txt'), colspecs=cols, names=['ID', 'BTJD', 'rate', 'err'],
                       skiprows=31)


def bin8(t, f):
    edges = np.arange(t.min(), t.max() + 1 / 3, 1 / 3)
    i = np.digitize(t, edges)
    keep = [k for k in np.unique(i) if np.isfinite(f[i == k]).sum() > 3]
    return np.array([np.nanmean(t[i == k]) for k in keep]), np.array([np.nanmean(f[i == k]) for k in keep])


def tlim(t, f):
    tb, fb = bin8(t, f)
    early = tb < tb.min() + 2
    rms = np.std(fb[early] - np.mean(fb[early]))
    return -2.5 * np.log10(3 * rms) + 20.44, rms


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rows = [l for l in open(os.path.join(SRC, 'table1_mrt.txt')) if l[:2] == 'SN']
    group100 = [l[0:10].strip() for l in rows if l[96:99].strip() == '100' and l[0:10].strip() != 'SN2020ftl']
    rng = np.random.default_rng(23)
    names = NAMES + sorted(rng.choice(group100, 4, replace=False).tolist())
    # optional command-line subset: rerun only those SNe and keep the other summary rows
    old = pd.DataFrame()
    if len(sys.argv) > 1:
        names = sys.argv[1:]
        old = pd.read_csv(os.path.join(OUT, 'summary.csv'))
        old = old[~old.name.isin(names)]
    isis = isis_table()
    results = []
    for name in names:
        try:
            li = isis[isis.ID == name].sort_values('BTJD')
            ti, fi = li.BTJD.values + 56999.5, li.rate.values
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                obs = tr.sn_lookup(name.replace('SN', ''), time='disc')
            # sn_lookup entries are [ra, dec, sector, covers discovery]; reduce the sector covering discovery
            o = next((o for o in obs if o[3]), obs[0])
            # plain defaults; extra constructor options from TR_KW (e.g. 'high_bkg_smooth=4'), the pre-event reference only
            # on request (TR_EVENT_REF=1): the reduction must be stable without it
            kw = parse_kw(os.environ.get('TR_KW', '').split())
            if os.environ.get('TR_EVENT_REF') and len(o) > 4:
                kw['event_time'] = float(o[4])
            tess = tr.tessreduce(ra=float(o[0]), dec=float(o[1]), sector=int(o[2]), plot=False, verbose=0, vector_path=VEC, **kw)
            if not np.any((ti > np.nanmin(tess.mjd)) & (ti < np.nanmax(tess.mjd))):
                raise ValueError(f'sector {int(o[2])} does not overlap the ISIS light curve')
            lc = tess.lc
            t2, f2 = np.asarray(lc[0], float), np.asarray(lc[1], float)
            ok = np.isfinite(f2)
            np.savez(os.path.join(OUT, f'{name}.npz'), t_tr=t2, f_tr=f2, t_isis=ti, f_isis=fi, zp=tess.zp, sector=tess.sector)
            sel = (ti > t2[ok].min()) & (ti < t2[ok].max())
            lim_i, rms_i = tlim(ti[sel], fi[sel])
            lim_t, rms_t = tlim(t2[ok], f2[ok])
            tbi, fbi = bin8(ti[sel], fi[sel])
            fbt = np.interp(tbi, *bin8(t2[ok], f2[ok]))
            A = np.column_stack([fbt, np.ones_like(fbt)])
            c = np.linalg.lstsq(A, fbi, rcond=None)[0]
            res = fbi - A @ c
            peak = np.nanmax(fbi)
            row = dict(name=name, sector=int(tess.sector), tlim_isis=lim_i, tlim_tr=lim_t, rms_isis=rms_i,
                       rms_tr_scaled=rms_t * c[0], scale=c[0], resid_frac=float(np.std(res) / peak))
            print('%-10s S%-3d  Tlim ISIS %.2f  TESSreduce %.2f  | shape residual %.1f%% of peak (scale %.3f)' % (
                name, row['sector'], lim_i, lim_t, 100 * row['resid_frac'], c[0]), flush=True)
        except Exception as err:
            row = dict(name=name, error=str(err).splitlines()[0][:200])
            print('%-10s FAILED: %s' % (name, row['error']), flush=True)
        results.append(row)
        pd.concat([old, pd.DataFrame(results)]).to_csv(os.path.join(OUT, 'summary.csv'), index=False)

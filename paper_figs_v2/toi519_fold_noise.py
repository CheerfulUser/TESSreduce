"""TOI-519 sector 61: how tight is each phase-folded transit? Within +-3 h of mid-transit, scatter of points about
the median folded profile (on a 200 s cadence scale), scatter of the 15-min folded bins about a smooth profile, and
the depth with its bootstrap error over transits. Each light curve normalised to its own out-of-transit median."""
import json
import numpy as np
import lightkurve as lk

d = json.load(open('data/toi519_s61_stats.json'))
P, t0, dur = d['period'], d['t0'], d['duration']
lc = lk.search_lightcurve('TIC 218795833', author='SPOC', sector=61, exptime=120)[0].download(quality_bitmask='default')
ts = np.asarray(lc.time.value, float) + 56999.5
v = np.load('data/toi519_s61_variants.npz')
series = [('SPOC SAP', ts, np.asarray(lc.sap_flux.value, float), 120.), ('SPOC PDCSAP', ts, np.asarray(lc.pdcsap_flux.value, float), 120.),
          ('TESSreduce poly 2', v['t'], v['poly2_nosf'], 200.), ('TESSreduce const + sky flat', v['t'], v['poly0_sf'], 200.)]
rng = np.random.default_rng(0)
print('%-28s %10s %12s %10s %16s' % ('', 'pt scatter', '15-min bins', 'depth', 'depth err (boot)'))
for lab, t, f, cad in series:
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    epoch = np.round((t - t0) / P)
    oot = np.abs(ph) > 1.5 * dur
    f = f / np.nanmedian(f[oot])
    w = np.abs(ph) < 3 / 24
    hw = ph[w] * 24
    edges = np.arange(-3, 3.001, 0.25)
    idx = np.digitize(hw, edges)
    prof = np.array([np.nanmedian(f[w][idx == i]) for i in range(1, len(edges))])
    model = prof[np.clip(idx - 1, 0, len(prof) - 1)]
    pt = 1.4826 * np.nanmedian(np.abs(f[w] - model)) * np.sqrt(cad / 200.)
    sm = np.convolve(prof, np.ones(3) / 3, mode='same')
    binsc = np.std((prof - sm)[1:-1])
    intr = np.abs(ph) < 0.3 * dur
    ep = np.unique(epoch[intr])
    depth = lambda sel: 1 - np.nanmedian(f[intr & np.isin(epoch, sel)]) / np.nanmedian(f[oot & np.isin(epoch, sel)])
    boots = [depth(rng.choice(ep, len(ep), replace=True)) for _ in range(500)]
    print('%-28s %10.4f %12.4f %10.4f %16.4f   (%d transits)' % (lab, pt, binsc, depth(ep), np.std(boots), len(ep)))

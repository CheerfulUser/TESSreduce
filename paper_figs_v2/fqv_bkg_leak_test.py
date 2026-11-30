"""SN 2020fqv: remove a background leak f -> f - beta * B, with beta fitted on high-pass filtered light curve and
local background (1-day running median removed per orbit), so the slow SN signal does not enter the fit."""
import numpy as np
from scipy.ndimage import median_filter

d = np.load('data/fqv_variants/orbit2.npz')
t, f, b = d['t'], d['f'], d['blev']


def highpass(v, width=49):
    out = np.full_like(v, np.nan)
    ok = np.isfinite(v) & np.isfinite(f) & np.isfinite(b)
    gap = np.where(np.diff(t) > 0.5)[0]
    for seg in np.split(np.arange(len(t)), gap + 1):
        s = seg[ok[seg]]
        if len(s) > width:
            out[s] = v[s] - median_filter(v[s], width, mode='nearest')
    return out


def smooth_rms(w, v):
    w = w & np.isfinite(v)
    tt = t[w] - t[w].mean()
    return np.std(v[w] - np.polyval(np.polyfit(tt, v[w], 2), tt))


hf, hb = highpass(f), highpass(b)
ok = np.isfinite(hf) & np.isfinite(hb)
# robust: iteratively clip outliers (cosmic rays, residual spikes)
use = ok.copy()
for _ in range(5):
    beta = np.sum(hf[use] * hb[use]) / np.sum(hb[use] ** 2)
    r = hf - beta * hb
    s = 1.4826 * np.nanmedian(np.abs(r[ok]))
    use = ok & (np.abs(r) < 5 * s)
print('beta = %+.4f e/s per e/s/px from %d cadences' % (beta, use.sum()))
fc = f - beta * (b - np.nanmedian(b))
for lab, w in [('orbit-1 pre-SN', (t > 58929) & (t < 58935.5)), ('flagged orbit-2 start', (t > 58942.7) & (t < 58946.25)),
               ('58946.25-58950', (t > 58946.25) & (t < 58950))]:
    print('%-24s rms about quadratic %.2f -> %.2f' % (lab, smooth_rms(w, f), smooth_rms(w, fc)))
w = (t > 58944.5) & (t < 58947)
print('dip check 58945.4-58946.1 minus neighbours: before %+.1f, after %+.1f' % tuple(
    np.nanmedian(v[(t > 58945.4) & (t < 58946.1)]) - 0.5 * (np.nanmedian(v[(t > 58944.6) & (t < 58945.2)]) + np.nanmedian(v[(t > 58946.3) & (t < 58946.9)])) for v in (f, fc)))
np.save('data/fqv_variants/bkgleak_corrected.npy', np.array([t, fc]))

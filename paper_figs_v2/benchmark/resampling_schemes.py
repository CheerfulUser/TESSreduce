"""Model-PRF test of the resampling bias of the fixed-position scene fit for different interpolation schemes and for
the round-trip reference R = S(+s)[S(-s)[ref]] that would give a difference image free of the static residual.
Bias (ppm) = fitted amplitude of the shifted raw-phase PRF / amplitude of the reference-phase PRF - 1, median over a
grid of sub-pixel phases, for shifts of 0.1-0.5 px along y (the ftl orbit-1 offset is dy -0.31)."""
import sys, numpy as np
from scipy.ndimage import shift as nd_shift, fourier_shift
sys.path.insert(0, '.'); sys.path.insert(0, 'benchmark')
from inject_uncatalogued import make_tess, prf_at
from tessreduce import scene_photom as sp
TPF = '/Users/rridden/.lightkurve/cache/tesscut/tess-s0023-1-3_185.015708_5.343289_90x90_astrocut.fits'
SIZE, PAD = 9, 6; big = 2 * PAD + SIZE; c = (big - 1) / 2; cent = (SIZE - 1) / 2; sl = slice(PAD, PAD + SIZE)
tess = make_tess(TPF, 'ftl', {}); prf = prf_at(tess, 45, 45)
def S(img, s, how):
    if how == 'fourier': return np.real(np.fft.ifft2(fourier_shift(np.fft.fft2(img), s)))
    return nd_shift(img, s, mode='nearest', order=int(how))
def render(fx, fy): img = prf.locate(c + fx, c + fy, (big, big)); return img / np.nansum(img)
phases = [(fx, fy) for fx in np.linspace(-0.45, 0.45, 7) for fy in np.linspace(-0.45, 0.45, 7)]
print('shift dy | scheme | one-way bias of the frame star (ppm, median & 16-84 over phases) | round-trip reference bias | one-way minus round-trip (residual static light in the diff)')
for dy in (0.1, 0.2, 0.31, 0.5):
    for how in ('5', '3', '1', 'fourier'):
        one, rt = [], []
        for fx, fy in phases:
            A, _ = sp.build_design_matrix(prf, cent, (fx, fy), [], SIZE, poly_order=2, include_psf_derivatives=True)
            a0 = np.linalg.lstsq(A, render(fx, fy)[sl, sl].ravel(), rcond=None)[0][0]
            a1 = np.linalg.lstsq(A, S(render(fx, fy - dy), [dy, 0], how)[sl, sl].ravel(), rcond=None)[0][0]
            a2 = np.linalg.lstsq(A, S(S(render(fx, fy), [-dy, 0], how), [dy, 0], how)[sl, sl].ravel(), rcond=None)[0][0]
            one.append(1e6 * (a1 / a0 - 1)); rt.append(1e6 * (a2 / a0 - 1))
        one, rt = np.array(one), np.array(rt); d = one - rt
        print(f'{dy:4.2f} | {how:7s} | {np.median(one):+7.0f} ({np.percentile(one, 16):+7.0f},{np.percentile(one, 84):+7.0f}) | {np.median(rt):+7.0f} ({np.percentile(rt, 16):+7.0f},{np.percentile(rt, 84):+7.0f}) | {np.median(d):+7.0f} ({np.percentile(d, 16):+7.0f},{np.percentile(d, 84):+7.0f})')

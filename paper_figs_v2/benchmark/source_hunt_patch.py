"""Replace helpers.par_psf_source_mask with a matched-filter detection in S/N units.

The old version handed photutils StarFinder an absolute threshold (frame median + sigma * clipped std, sky
included) and the PRF as kernel; StarFinder normalises the kernel to peak 1 (sum ~4 for the TESS PRF) and compares
the threshold with the convolved image, whose sky level alone is ~4x the threshold, so only the strongest few local
maxima were ever masked. Run once (idempotent) to patch the package source."""
import os
import re

P = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'tessreduce', 'helpers.py')
NEW = '''def par_psf_source_mask(data,prf,sigma=5,max_half=7):
	"""
	Mask PRF-like sources in one difference frame that are not in the catalogue mask (transients, asteroids),
	so the background does not absorb their flux. A matched filter: the sky-subtracted frame is convolved with
	the PRF (unit sum), divided by the clipped noise of the frame scaled by the filter norm, and every local
	maximum above `sigma` in that S/N map is masked over a box that grows with its S/N (half-width 3 to
	max_half pixels). Returns 1 where usable, 0 where masked.
	"""
	from scipy.ndimage import maximum_filter, median_filter
	d = np.array(data, dtype=float)
	bad = ~np.isfinite(d)
	d[bad] = np.nanmedian(d)
	# scattered light varies across the cutout: remove a coarse median surface, not one level
	d = d - median_filter(d, size=21, mode='nearest')
	_, _, std = sigma_clipped_stats(d, sigma=3.0)
	if not (np.isfinite(std) and std > 0):
		return np.ones_like(d)
	k = np.asarray(prf, dtype=float)
	k = k / k.sum()
	snr = fftconvolve(d, k[::-1, ::-1], mode='same') / (std * np.sqrt((k ** 2).sum()))
	peaks = (snr == maximum_filter(snr, size=5)) & (snr > sigma) & ~bad
	m = np.ones_like(d)
	ys, xs = np.where(peaks)
	for y, x in zip(ys, xs):
		half = int(np.clip(3 + np.log10(snr[y, x] / sigma) * 2, 3, max_half))
		m[max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1] = 0
	return m
'''

src = open(P).read()
pat = re.compile(r'def par_psf_source_mask\(data,prf,sigma=5\):\n.*?\n\treturn m\n', re.S)
if 'matched filter' in src:
    print('already patched')
else:
    new, n = pat.subn(NEW, src, count=1)
    assert n == 1, 'par_psf_source_mask not found'
    open(P, 'w').write(new)
    print('patched', P)

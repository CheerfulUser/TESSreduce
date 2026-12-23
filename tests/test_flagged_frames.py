"""Flagged frames (flag_bitmask) must not change the good frames of a reduction. Synthetic cubes, no network."""
import unittest
import numpy as np
import matplotlib
matplotlib.use('Agg')
from tessreduce.tessreduce import tessreduce
from tessreduce.helpers import orbit_ref_subtract
from tessreduce.lastpercent import multi_correlation_cor, _correct_pixel_correlation


def _cube(n=160, size=12, seed=1):
    """Cube with a varying background and every third frame of its middle flagged and very bright."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 144. + (np.arange(n) >= n // 2) * 1.0
    flagged = np.zeros(n, bool)
    flagged[40:120:3] = True
    bkg = np.ones((n, size, size)) * (50 + 40 * np.sin(t * 9))[:, None, None]
    bkg[flagged] += 4000 + 500 * rng.normal(size=flagged.sum())[:, None, None]
    flux = rng.normal(0, 0.1, bkg.shape) + 0.05 * (bkg - 15)     # a leak of 5 % of the background above its quiet level
    return t, flagged, flux, bkg


def _tess(keep=None, bitmask=7407):
    t, flagged, flux, bkg = _cube()
    keep = np.ones(len(t), bool) if keep is None else keep
    o = object.__new__(tessreduce)
    o.mjd, o.flux, o.bkg = t[keep], flux[keep].copy(), bkg[keep].copy()
    o.quality, o._flag_bitmask = np.where(flagged, 4096, 0)[keep], bitmask
    o.ref, o.mask = np.ones(flux.shape[1:]), np.ones(flux.shape[1:], int)
    o.ref_ind, o._ref_time_window, o.verbose, o.backend, o.num_cores = 0, 10, 0, 'threading', 1
    o.sector = o.camera = o._vector_path = None
    return o, flagged


class TestFlaggedFrames(unittest.TestCase):
    def setUp(self):
        self.all, self.flagged = _tess()
        self.good = ~self.flagged
        self.only, _ = _tess(self.good)

    def test_good_frames_property(self):
        np.testing.assert_array_equal(self.all._good_frames, self.good)
        self.assertTrue(_tess(bitmask=0)[0]._good_frames.all())
        self.assertEqual(_tess(bitmask=0)[0]._good_index, slice(None))
        nothing, _ = _tess(self.flagged)
        self.assertTrue(nothing._good_frames.all())

    def test_stack_ref(self):
        self.all.stack_ref(); self.only.stack_ref()
        np.testing.assert_array_equal(self.all.ref, self.only.ref)

    def test_strap_qe(self):
        for o in (self.all, self.only):
            o.mask = np.zeros(o.flux.shape[1:], int); o.mask[:, 4:6] = 4
            o.flux = o.bkg * 1.05 + o.flux * 0.01
            o._calc_qe()
        np.testing.assert_array_equal(self.all.qe[self.good], self.only.qe)
        self.assertTrue(np.isfinite(self.all.qe).all())

    def test_correlation_correction(self):
        fa, _ = multi_correlation_cor(self.all, limit=0.0, cores=1)
        fo, _ = multi_correlation_cor(self.only, limit=0.0, cores=1)
        self.assertGreater(np.abs(fo - self.only.flux).max(), 0)     # the correction does act
        np.testing.assert_allclose(fa[self.good], fo, rtol=0, atol=1e-10)

    def test_correlation_coefficient_reaches_flagged_frames(self):
        f, b = self.all.flux[:, 0, 0], self.all.bkg[:, 0, 0]
        c = _correct_pixel_correlation(f, b, good=self.good)
        self.assertLess(np.abs(np.median(c[self.flagged])), 0.5 * np.median(f[self.flagged]))

    def test_orbit_references(self):
        fa, sa, ra = orbit_ref_subtract(self.all.flux, self.all.mjd, good=self.good)
        fo, so, ro = orbit_ref_subtract(self.only.flux, self.only.mjd)
        np.testing.assert_array_equal(fa[self.good], fo)
        np.testing.assert_array_equal(sa[self.good], so)
        self.assertEqual(set(ra), set(ro))
        np.testing.assert_array_equal(sa, np.where(self.all.mjd < 1, 1, 2))

    def test_smoothing(self):
        f = lambda x, t: np.cumsum(x, axis=0)
        a = self.all._smooth_good_first(f, self.all.flux, self.all.mjd)
        np.testing.assert_array_equal(a[self.good], f(self.only.flux, None))


if __name__ == '__main__':
    unittest.main()

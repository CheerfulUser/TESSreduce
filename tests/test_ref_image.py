"""
ref_image: a given reference replaces the reference frame / stack, for alignment (get_ref) and for the
difference images (_diff_reference), without needing ref_ind. No data download needed.
"""
import unittest
from copy import deepcopy

import numpy as np

import tessreduce as tr


def _bare(ref_image=None, ref_ind=None, ref_type='stack', n=20, size=30, seed=0):
    """A tessreduce object with just the attributes the reference code uses (skips __init__'s data loading)."""
    rng = np.random.default_rng(seed)
    t = object.__new__(tr.tessreduce)
    t.flux = rng.normal(100, 1, (n, size, size))
    t.mjd = np.linspace(0, 10, n)
    t.quality = np.zeros(n, dtype=int)
    t._force_ref_ind = ref_ind
    t._ref_type = ref_type
    t._ref_time_window = 2
    t._ref_image = None if ref_image is None else np.array(ref_image, dtype=float)
    t.ref, t.ref_ind = None, None
    return t


class TestRefImage(unittest.TestCase):

    def test_get_ref_uses_ref_image(self):
        ref = np.full((30, 30), 7.0)
        t = _bare(ref_image=ref)
        t.get_ref()
        np.testing.assert_array_equal(t.ref, ref)
        self.assertIsNotNone(t.ref_ind)            # still chosen, for the photometry helpers
        self.assertIsNot(t.ref, t._ref_image)       # a copy: later in-place edits don't touch the input

    def test_get_ref_shape_mismatch(self):
        t = _bare(ref_image=np.zeros((29, 30)))
        with self.assertRaises(ValueError):
            t.get_ref()

    def test_diff_reference_uses_ref_image(self):
        ref = np.arange(900, dtype=float).reshape(30, 30)
        t = _bare(ref_image=ref)
        t.get_ref()
        t._diff_reference()
        np.testing.assert_allclose(t.ref, ref - np.nanpercentile(ref, 1))
        # a saved reference has already had the offset taken off: applying it again changes nothing
        saved = deepcopy(t.ref)
        t2 = _bare(ref_image=saved)
        t2.get_ref()
        t2._diff_reference()
        np.testing.assert_allclose(t2.ref, saved, atol=1e-9)

    def test_diff_reference_default_unchanged(self):
        t = _bare(ref_ind=3, ref_type='single')
        t.get_ref()
        t._diff_reference()
        np.testing.assert_allclose(t.ref, t.flux[3] - np.nanpercentile(t.flux[3], 1))
        t = _bare(ref_ind=3, ref_type='stack')
        t.get_ref()
        t._diff_reference()
        self.assertEqual(t.ref.shape, (30, 30))
        self.assertAlmostEqual(np.nanpercentile(t.ref, 1), 0, places=9)


if __name__ == '__main__':
    unittest.main()

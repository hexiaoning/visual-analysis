import unittest
import numpy as np
import portrait_spatial_code_fidelity as m


class DirectionsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(706)
        self.p = np.zeros((1, 256, 1024), 'f')
        self.p[:, :, :4] = [.38, .32, .29, .01]
        self.book = rng.normal(size=(1024, 256))

    def test_modes_respect_observation(self):
        plans = list(m.plans(self.p, self.book))
        self.assertEqual(len(plans), 5)
        self.assertTrue((plans[0][0] == 0).all())
        self.assertTrue(any(c.any() for c, r in plans))
        outside = m._spatial().ravel() == 0
        for codes, mask in plans:
            self.assertTrue((codes < 3).all())
            self.assertFalse(codes[outside].any())
            self.assertFalse(mask.ravel()[outside].any())
            for side, v in zip(m.SCALES, m.coupling(mask)):
                self.assertEqual(v.shape, (1, 1, side, side))
                self.assertEqual(v.dtype, np.float32)
                self.assertGreater(v.min(), .079)
                self.assertLess(v.max(), .85001)

    def test_no_uncertainty(self):
        self.p.fill(0.)
        self.p[0, :, 7] = 1.
        for c, r in m.plans(self.p, self.book):
            self.assertTrue((c == 7).all())
            self.assertFalse(r.any())
            for f in m.coupling(r):
                self.assertTrue(np.allclose(f, .85))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            list(m.plans(self.p*.5, self.book))
        with self.assertRaises(ValueError):
            list(m.plans(self.p, self.book*np.nan))
        with self.assertRaises(ValueError):
            m.coupling(np.ones((16, 16))*1.5)

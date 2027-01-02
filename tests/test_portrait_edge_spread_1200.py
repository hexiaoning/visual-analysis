import unittest
import numpy as np

from portrait_edge_spread_1200 import decide, proposals, smooth, width, suppress_peaks


class EdgeSpread(unittest.TestCase):
    def test_step_width(self):
        sigma = np.array([1., 2., 3., 5.])
        np.testing.assert_allclose(width(1/np.sqrt(1+sigma**2), 1/np.sqrt(9+sigma**2)), sigma)

    def test_step_contraction(self):
        sharp = np.full((512,512,3), 30, np.uint8)
        sharp[:,256:] = 220
        raw = smooth(sharp, 3)
        bank = proposals(raw, sharp)
        for x in bank[:4]:
            self.assertLess(np.abs(x.astype(float)-sharp).sum(),
                            np.abs(raw.astype(float)-sharp).sum())
        np.testing.assert_array_equal(bank[-1], sharp)
        self.assertTrue(np.all(bank[0,256,:256,0] < 125))
        self.assertTrue(np.all(bank[0,256,256:,0] > 125))

    def test_no_unsupported_transfer(self):
        x = np.full((512,512,3), 72, np.uint8)
        prior = x.copy()
        prior[180:280] = 180
        bank = proposals(x, prior)
        self.assertTrue((bank[:4] == 72).all())
        with self.assertRaises(ValueError):
            proposals(x[:40], prior)

    def test_rejection(self):
        row = dict(clear=True, feature=.9, detector=.8, eye=.9, train=.9, raw_eye=.9,
                   raw_other=.9, match=.95, clarity=2., inner=[.8]*4, periodicity=.02)
        report = dict(rows=[row]*3, links=[(0,1),(0,2)])
        self.assertEqual(decide(report, [1]*4, .7), [0,1])
        self.assertEqual(decide(report, [1]*4, .32), [])
        self.assertEqual(decide(report, [1]*4, np.nan), [])
        self.assertEqual(decide(report, [1,.2,1,1], .9), [])

    def test_peak_bounds(self):
        u = np.arange(512)
        x = np.broadcast_to((120+20*np.cos(np.pi*u/2)).astype(np.uint8)[None,:,None],
                            (512,512,3)).copy()
        output = suppress_peaks(x)
        self.assertLessEqual(np.abs(output.astype(float)-x).max(), 4)
        self.assertLess(output.std(), x.std())
        x[:] = 52
        np.testing.assert_array_equal(suppress_peaks(x), x)
import unittest
import numpy as np

from portrait_framing import assimilate, proposals, support, views


class FramingTest(unittest.TestCase):
    def test_center_and_observed(self):
        for m in views():
            np.testing.assert_allclose(m@[255.5, 260, 1], [255.5, 260])
        raw = np.full((512, 512, 3), 10, 'uint8')
        variants = proposals(raw, [[1, 0, 0], [0, 1, 48]], lambda p: p+20)
        self.assertEqual(len(variants), 5)
        for p in variants:
            np.testing.assert_array_equal(p[20], 10)
            np.testing.assert_array_equal(p[256, 256], 30)

    def test_unsupported_eye(self):
        raw = np.zeros((512, 512, 3), 'uint8')
        self.assertFalse(proposals(raw, [[1, 0, 0], [0, 1, 240]], self.fail))
        with self.assertRaises(ValueError):
            support(raw)

    def test_shared_texture_and_order(self):
        raw = np.full((512, 512, 3), 124, 'uint8')
        bank = [raw-50]*5
        np.testing.assert_array_equal(assimilate(raw, bank, [10., 2.]), bank)
        bank = [raw-20, raw-10, raw, raw+10, raw+20]
        x = assimilate(raw, bank, [4., 5.])
        self.assertLess(np.abs(x.astype('f')-raw).mean(), 4.)
        np.testing.assert_array_equal(assimilate(raw, bank[::-1], [-4., -5.]), x[::-1])
        with self.assertRaises(ValueError):
            assimilate(raw, bank, [np.nan, 0.])

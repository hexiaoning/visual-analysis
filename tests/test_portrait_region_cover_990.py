import unittest

import numpy as np

from portrait_region_cover_990 import candidates, coherence, transfer


class TestRegionCover(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(5).integers(0, 256, (512, 512, 3), np.uint8)

    def test_contrast_sign(self):
        y = self.x[..., 0].astype('f')
        self.assertGreater(coherence(y, y).mean(), .9)
        self.assertLess(coherence(y, 255.-y).max(), .001)

    def test_no_structure_from_flat_input(self):
        flat = np.full_like(self.x, 128)
        for broad in (False, True):
            np.testing.assert_array_equal(
                transfer(flat, flat, self.x, self.x, generous=broad), flat)

    def test_identity_and_invalid(self):
        np.testing.assert_array_equal(transfer(*[self.x]*4), self.x)
        with self.assertRaises(ValueError):
            transfer(self.x[:10], self.x, self.x, self.x)

    def test_detector_veto(self):
        pics = np.stack([self.x]*6)
        result, meta = candidates(pics, lambda _: 0.)
        self.assertEqual(meta['ids'], [1])
        np.testing.assert_array_equal(result[1], self.x)


class TestFocus(unittest.TestCase):
    def test_contrast_measure(self):
        from portrait_region_cover_990 import edge_retention
        pic = np.random.default_rng(990).integers(0, 128, (512, 512, 3), dtype=np.uint8)
        np.testing.assert_allclose(edge_retention(pic, pic), 1., atol=1.e-5)
        self.assertLess(max(edge_retention(255-pic, pic)), -.95)
        self.assertLess(max(edge_retention(pic, 2*pic)), .55)

    def test_reject_washed_out_transfer(self):
        from portrait_region_cover_990 import focus
        x = np.random.default_rng(990).integers(0, 128, (512, 512, 3), dtype=np.uint8)
        bank = np.stack([x]*6)
        priors = np.stack([x*2]*5)
        meta = dict(detections=[.8]*4, fit=[1.]*6, edge=[1.]*6)
        ids, _ = focus(bank, priors, dict(**meta, baseline=meta))
        self.assertEqual(len(ids), 1)
        self.assertGreaterEqual(ids[0], 6)
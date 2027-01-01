import unittest

import numpy as np

from portrait_anchored_bands import anchored, inner_face, choose


class AnchoredBandsTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((512, 512, 3), np.uint8)
        self.x[:, 256:] = 120
        self.mask = np.ones((512, 512), bool)

    def test_flat_source_cannot_create_eyes(self):
        blank = np.full_like(self.x, 82)
        result = anchored(blank, self.x, self.x, self.mask)
        self.assertEqual(result.shape, (6, 512, 512, 3))
        np.testing.assert_array_equal(result, np.broadcast_to(blank, result.shape))

    def test_support(self):
        self.mask[220:310, 230:290] = False
        proposals = anchored(self.x, self.x*2, self.x*2, self.mask)
        self.assertTrue((proposals[:, ~self.mask] == self.x[~self.mask]).all())
        p = inner_face(self.x, self.x*2, proposals[0], self.mask, 1.)
        np.testing.assert_array_equal(p[~self.mask], self.x[~self.mask])
        np.testing.assert_array_equal(p[:, :70], self.x[:, :70])

    def test_distinct(self):
        pics = [self.x, self.x, self.x]
        for distinct, want in [(False, [0]), (True, [0, 2])]:
            ids, _, _ = choose(pics, [1., 1., .8], [.9, .7, .85], lambda a, b: distinct)
            self.assertEqual(ids, want)
        with self.assertRaises(ValueError):
            choose(pics, [.8], [.8], None)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            inner_face(self.x, self.x, self.x, self.mask, 1.5)
        with self.assertRaises(ValueError):
            anchored(self.x, self.x, self.x, self.mask.astype('f'))


    def test_missing_eye(self):
        from portrait_anchored_bands import partial_contours, preferred_group
        self.mask[:280] = False
        y = self.x.copy()
        y[:280] = 255
        counts, values = partial_contours([y, self.x], self.mask)
        self.assertEqual(counts[:2], [0, 0])
        np.testing.assert_allclose(values, 1., atol=1.e-5)
        self.assertEqual(preferred_group([1], []), ('bank', [1]))
        self.assertEqual(preferred_group([1], [2]), ('inner', [2]))

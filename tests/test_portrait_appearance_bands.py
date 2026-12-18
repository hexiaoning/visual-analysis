import unittest
from unittest.mock import patch

import numpy as np

import portrait_appearance_bands as bands
from portrait_preimage import BlockMeanCamera


def example():
    p = np.tile([256., 300.], (98, 1)).astype('f')
    for start, x in ((60, 192), (68, 320)):
        p[start:start+8, 0] = np.array([-23, -16, 0, 16, 23, 16, 0, -16])+x
        p[start:start+8, 1] = [240, 232, 232, 232, 240, 248, 248, 248]
    p[76], p[82] = [201, 365], [311, 365]
    p[96:] = [[192, 240], [320, 240]]
    return p


class AppearanceBandsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(8)
        bank = rng.integers(64, 192, (32, 512, 512), dtype='u1')
        points = np.stack([example() for _ in bank])
        points[:, 96:, 0] += np.linspace(-5, 5, len(points))[:, None]
        cls.model = bands.build(bank, points, range(8))
        cls.pic = rng.integers(90, 130, (512, 512, 3), dtype='u1')
        cls.raw = BlockMeanCamera(16).forward(cls.pic)

    def test_rejects_missing_data(self):
        with self.assertRaises(ValueError):
            list(bands.variants(self.raw, [self.pic]*4, self.model, None))
        with self.assertRaises(ValueError):
            list(bands.variants(255-self.raw, [self.pic]*5, self.model, None))
        with self.assertRaises(ValueError):
            bands.select([], None)
        with self.assertRaises(ValueError):
            bands.build(np.zeros((32, 512, 512), 'u1'), np.zeros((32, 98, 2)), [0]*8)

    def test_no_identity_patch_in_model(self):
        self.assertEqual(self.model['bands'].shape, (8, 272, 256))
        self.assertLessEqual(np.max(abs(self.model['bands'])), 22.)
        self.assertFalse(self.model['bands'][:, 112, 64].any())
        np.testing.assert_allclose(bands._frame(example()), [[1., 0., 128.], [0., 1., 128.]])

    def test_binocular_and_closed(self):
        p = example()
        a = bands._eyes(self.pic, p, 4.)
        for x in [192, 320]:
            np.testing.assert_array_equal(a[240, x+4], self.pic[240, x])
        np.testing.assert_equal(a[300:], self.pic[300:])
        p[60:76, 1] = 240
        np.testing.assert_equal(bands._eyes(self.pic, p, 4.), self.pic)

    def test_evidence_needs_two_eyes_or_multiple_texture_regions(self):
        zeros = np.zeros((272, 256), 'f')
        ref = (np.zeros(5), zeros)
        self.assertIsNone(bands.evidence(ref, (np.ones(5)*3, zeros)))
        left = zeros.copy()
        left[:, :128] = 12.
        self.assertIsNone(bands.evidence(ref, (np.array([0., 0., 0., 3., 3.]), left)))
        self.assertIsNone(bands.evidence(ref, (np.array([3., 0., 0., 0., 0.]), zeros+8)))
        self.assertEqual(bands.evidence(ref, (np.array([0., 0., 0., -3., -3.]), zeros+9)), 'gaze')
        self.assertEqual(bands.evidence(ref, (np.array([3., 2., 0., 0., 0.]), zeros+8)), 'lines')

    def test_exact_rgb8_and_border(self):
        with patch.object(bands.shape, 'locate', return_value=example()):
            views = list(bands.variants(self.raw, [self.pic]*5, self.model, None))
        self.assertEqual(len(views), 8)
        for pic, plan in views:
            np.testing.assert_equal(BlockMeanCamera(16).forward(pic), self.raw)
            np.testing.assert_equal(pic[:128], self.pic[:128])
            np.testing.assert_equal(pic[416:], self.pic[416:])
            self.assertLess(plan['shifts'][0], 0)
            self.assertGreater(plan['shifts'][1], 0)

import unittest
from unittest.mock import patch

import numpy as np

import portrait_oriented_bands as bands
from portrait_preimage import BlockMeanCamera
from test_portrait_appearance_bands import example


class OrientedBandsTest(unittest.TestCase):
    def test_visibility_requires_both_irises(self):
        gray = np.full((272, 256), 150., 'f')
        points = example()
        self.assertFalse(bands._clear(gray, points))
        gray[108:117, 60:69] = 50.
        self.assertFalse(bands._clear(gray, points))
        gray[108:117, 188:197] = 50.
        self.assertTrue(bands._clear(gray, points))
        points[96, 0] += 10
        self.assertFalse(bands._clear(gray, points))
        with self.assertRaises(ValueError):
            bands._clear(gray[:160], points)
        gray[0, 0] = np.nan
        with self.assertRaises(ValueError):
            bands._clear(gray, points)

    def test_horizontal_ridges(self):
        y, _ = np.indices((128, 128), dtype='f')
        ridge = 12*np.cos(.4*y)
        detail, c = bands._tangent(ridge, 4.)
        noise, n = bands._tangent(np.random.default_rng(2).normal(0, 9, y.shape).astype('f'), 4.)
        self.assertGreater(c.mean(), n.mean())
        self.assertGreater(detail.std(), noise.std())
        self.assertGreater(np.corrcoef(detail.ravel(), ridge.ravel())[0, 1], .99)

    def test_blocked_motion_and_replay(self):
        rng = np.random.default_rng(11)
        bank = rng.integers(64, 192, (32, 512, 512), dtype='u1')
        points = np.stack([example() for _ in bank])
        points[:, 96:, 0] += np.linspace(-5, 5, len(points))[:, None]
        model = bands.prepare(bands.base.build(bank, points, range(8)))
        pic = np.full((512, 512, 3), 128, 'u1')
        raw = BlockMeanCamera(16).forward(pic)
        with self.assertRaises(ValueError):
            list(bands.variants(raw, [pic]*4, model, None))
        with patch.object(bands.base.shape, 'locate', return_value=example()):
            rows = list(bands.variants(raw, [pic]*5, model, None))
        self.assertEqual(len(rows), 8)
        for output, spec in rows:
            self.assertFalse(spec['clear'])
            self.assertTrue(BlockMeanCamera(16).contains(raw, output))
        for i in (2, 3):
            np.testing.assert_array_equal(rows[i][0], pic)

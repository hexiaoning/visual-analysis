import unittest

import cv2
import numpy as np

from portrait_phase_volume_1107 import beliefs, costs, fields, generate, render, refine, distinct_sources


class PhaseVolume(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(2).integers(0, 256, (512, 512, 3), 'uint8')
        self.x = cv2.GaussianBlur(x, (0, 0), 3.)
        self.mask = np.ones(x.shape[:2], 'f')

    def test_translation(self):
        y = np.roll(self.x, (8, -12), (0, 1))
        p = beliefs(costs(self.x, y, self.mask))
        f = next(fields(p))
        np.testing.assert_allclose(np.median(f[6:-6, 6:-6], axis=(0, 1)), [-12, 8], atol=1.5)
        roi = np.s_[180:365, 165:350]
        result = render(y, self.mask, f)
        self.assertLess(np.mean(abs(result[roi].astype('f')-self.x[roi])),
                        .35*np.mean(abs(y[roi].astype('f')-self.x[roi])))

    def test_uniform(self):
        p = beliefs(np.zeros((32, 32, 13, 13), 'f'))
        np.testing.assert_allclose(p.sum((2, 3)), 1., atol=1.e-5)
        np.testing.assert_allclose(next(fields(p)), 0., atol=1.e-4)

    def test_zero_support(self):
        views = generate(self.x, self.x, self.mask*0)
        self.assertEqual(views.shape, (8, *self.x.shape))
        self.assertTrue(np.all(views == self.x))

    def test_identity(self):
        z = render(self.x, self.mask, np.zeros((32, 32, 2)))
        np.testing.assert_array_equal(z, self.x)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            costs(self.x, self.x, self.mask*np.nan)
        with self.assertRaises(ValueError):
            beliefs(np.full((32, 32, 13, 13), np.inf))
        with self.assertRaises(ValueError):
            render(self.x, self.mask, np.zeros((64, 64, 2)))

    def test_refine(self):
        z = refine(self.x, self.x, self.mask*0.)
        self.assertEqual(z.shape, (6, *self.x.shape))
        self.assertTrue(np.all(z == self.x))
        with self.assertRaises(ValueError):
            refine(self.x, self.x, self.mask*np.nan)

    def test_mass(self):
        p = beliefs(np.random.default_rng(73).uniform(-1, 1, (32, 32, 13, 13)).astype('f'))
        self.assertTrue(np.all(p >= 0))
        np.testing.assert_allclose(p.sum((2, 3)), 1., atol=1.e-5)

    def test_sources(self):
        row = dict(clear=True, eye=.94, train=.93, detector=.85)
        b = dict(rows=[row]*4, links=[[0, 1], [0, 3], [1, 3]])
        ids = distinct_sources(b, [.8]*4, group_size=2)
        self.assertEqual(len(ids), 2)
        self.assertEqual(len(set(i//2 for i in ids)), 2)
        self.assertEqual(len(b['links']), 3)
        with self.assertRaises(ValueError):
            distinct_sources(b, [.8]*4, group_size=0)
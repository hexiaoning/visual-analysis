import unittest
from unittest.mock import patch

import numpy as np

import portrait_contour_evidence as method


class ContourTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.raw = self.rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        self.base = np.repeat(np.repeat(self.raw, 16, axis=0), 16, axis=1)

    def test_reflection_and_flat(self):
        flat = np.zeros_like(self.raw)
        for a, b, c in zip(*[method._patches(p) for p in (self.raw, self.raw[:, ::-1], flat)]):
            np.testing.assert_allclose(a, b[::-1], atol=1.e-12)
            self.assertTrue(np.all(c == 0))
            x = np.array([a, c])
            np.testing.assert_allclose(method._similar(x, x),
                                       method._similar(np.array([b, c]), x), atol=1.e-9)

    def test_flat_target_does_not_drift(self):
        t = np.array([10., 23., 65., 90., 2., 8.])
        bank = method.fit([self.raw]*32, np.tile(t, (32, 1)), [self.raw]*24,
                          np.tile(t, (24, 5, 1)), np.tile(t, (24, 1)))
        got = method.center(self.raw, np.tile(t, (5, 1))/method.S, bank)
        np.testing.assert_allclose(got, t/method.S)
        self.assertTrue(np.isfinite(bank['weight']).all())

    def test_recombination_keeps_related_measurements(self):
        residual = self.rng.normal(size=(60, 6))
        low, high = np.split(method.support(np.zeros(6), residual)[:120], 2)
        for cols in [slice(2), slice(2, 3), slice(3, 6)]:
            self.assertEqual(sorted(map(tuple, low[:, cols])), sorted(map(tuple, high[:, cols])))
        self.assertFalse(np.allclose(low, high))

    def test_stable_movement(self):
        states = np.tile([11., 22., 58., 88., 0., 7.], (5, 1))/method.S
        target = states[0]+1.
        goals = method.support(target, self.rng.normal(size=(30, 6)))
        idx, u, point = method.propose(states, target, goals, np.eye(6), [])
        self.assertEqual(u[4], 0.)
        self.assertTrue(np.all(abs(u) <= method.pose._limits(states[idx])))
        np.testing.assert_allclose(point, states[idx]+u)
        np.testing.assert_allclose(u, method.constrain(u, states[idx]*method.S))

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            method._patches(self.raw[:, :-1])
        with self.assertRaises(ValueError):
            list(method.variants(self.raw, [self.base]*4+[self.base ^ 1], {}, np.eye(6), None))
        with self.assertRaises(ValueError):
            list(method.sample(self.raw, [self.base]*5, {}, np.eye(5), None, None))

    def test_single_image_routes(self):
        pictures = list(range(13))
        with patch.object(method.pose.aperture, 'predict', return_value=pictures[:5]), \
             patch.object(method, 'variants', return_value=[(j, {}) for j in pictures[5:]]), \
             patch.object(method, 'select', return_value=dict(ids=[0], expanded=[0, 12])):
            opts = (self.raw, None, None, None, {}, np.eye(6), None)
            self.assertEqual(len(method.predict(*opts)), 1)
            self.assertEqual(method.predict(*opts, high_recall=True)[1], ('contour-8', 12))

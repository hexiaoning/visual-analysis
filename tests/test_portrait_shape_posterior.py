import unittest
from unittest.mock import patch

import numpy as np

import portrait_shape_posterior as joint
from portrait_preimage import BlockMeanCamera
from portrait_eye_strain import strain
from test_portrait_appearance_bands import example


class ShapePosteriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(14)
        center = joint.stats.measurements(example())
        p = center+rng.normal(size=(42, 5, 6))*joint.S
        observed = p.mean(1)+rng.normal(size=(42, 6))*joint.S
        target = p.mean(1)
        target[:, 3] += 7.
        moves = rng.normal(size=(72, 6))
        cls.data = (p, observed, target, moves, .55*moves)
        cls.model = joint.fit(*cls.data)

    def test_support_and_shrinkage(self):
        p, obs, t, _, _ = self.data
        mean, support = joint.posterior(p[0]/joint.S, obs[0]/joint.S, self.model)
        np.testing.assert_allclose(mean[:3]*joint.S[:3], t[0, :3], atol=1e-6)
        self.assertLess(abs(mean[3]*joint.S[3]-t[0, 3]), .2)
        self.assertGreater(self.model['weight'][3], .95)
        self.assertEqual(support.shape, (54, 6))
        self.assertTrue(np.all(support.max(0) > mean))
        self.assertTrue(np.all(support.min(0) < mean))

    def test_incomplete_or_nonfinite_pairs(self):
        p, obs, t, m, r = self.data
        with self.assertRaises(ValueError):
            joint.fit(p, obs[:-1], t, m, r)
        with self.assertRaises(ValueError):
            joint.fit(p, obs, t, m, r*np.nan)
        with self.assertRaises(ValueError):
            joint.fit(p, obs, t, m[:8], r[:8])

    def test_parent_specific_stretch(self):
        for height in (.2, 2., 8., 20., 30.):
            v = joint._limits(np.array([height, 30, 60, 80, 0., 3])/joint.S)
            self.assertLessEqual(abs(strain(height, v)), np.log(1.25)+1e-9)
            self.assertEqual(v[4], 0.)

    def test_parent_choice(self):
        states = np.zeros((5, 6))
        states[4, 2] = 2.
        center = states[4].copy()
        i, move, y = joint._request(center, np.vstack([center]*4), states, np.eye(6), [])
        self.assertEqual(i, 4)
        np.testing.assert_array_equal(y, center)
        np.testing.assert_array_equal(move, np.zeros(6))

    def test_strict_replay(self):
        pic = np.random.default_rng(14).integers(75, 156, (512, 512, 3), dtype='u1')
        camera = BlockMeanCamera(16)
        raw = camera.forward(pic)
        with self.assertRaises(ValueError):
            list(joint.variants(255-raw, [pic]*5, self.model, None))
        with patch.object(joint.stats, 'locate', return_value=example()):
            rows = list(joint.variants(raw, [pic]*5, self.model, None))
        self.assertEqual(len(rows), 8)
        for p, meta in rows:
            self.assertTrue(camera.contains(raw, p))
            self.assertTrue(0 <= meta['parent'] < 5)
            np.testing.assert_array_equal(p[:128], pic[:128])

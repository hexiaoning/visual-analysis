import unittest

import numpy as np

from portrait_part_prior_1010 import normalized, render, targets, train, joint_modes, joint_targets


class PartPriorTests(unittest.TestCase):
    @staticmethod
    def point_sets():
        x = np.random.default_rng(1010).normal(256., 30., size=(4, 5, 98, 2))
        x[:, :, 60:68, 0] = 190.
        x[:, :, 68:76, 0] = 322.
        return x

    def test_similarity_invariance(self):
        p = self.point_sets()
        transformed = p@np.array([[0., -1.], [1., 0.]])*1.5+100.
        np.testing.assert_allclose(normalized(p)[0], normalized(transformed)[0], atol=.00015)

    def test_equal_video_weights(self):
        p = self.point_sets()
        a = train(p, [0, 0, 1, 1])
        b = train(np.concatenate([p, p[:2]]), [0, 0, 1, 1, 0, 0])
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, atol=.0001)
        q = targets(p[0, 0], p[0, 1], a)
        self.assertEqual(q.shape, (4, 98, 2))
        self.assertEqual(len(np.unique(q, axis=0)), 4)
        np.testing.assert_allclose(q[:, :33], np.repeat(p[:1, 0, :33], 4, axis=0))

    def test_flat_prior(self):
        p = self.point_sets()
        x = np.repeat(p[:, :1], 5, axis=1)
        a = train(x, [0, 1, 2, 3])
        r = targets(x[0, 0], x[0, 0], a)
        np.testing.assert_allclose(r[0], x[0, 0])
        image = np.random.default_rng(0).integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        np.testing.assert_array_equal(render(image, r[0], r[0]), image)

    def test_bad_inputs(self):
        p = self.point_sets()
        with self.assertRaises(ValueError):
            train(p, [0]*4)
        with self.assertRaises(ValueError):
            train(p[:, :4], [0, 0, 1, 1])
        with self.assertRaises(ValueError):
            normalized(np.zeros((98, 2)))

    def test_joint_modes_keep_center_and_separate_correlations(self):
        p = self.point_sets()
        p[:, 1:] = p[:, :1]
        p[0, 1:, 33:51, 0] += 6.
        p[1, 1:, 76:96, 1] -= 8.
        p[2, 1:, 51:60, 1] += 7.
        modes = joint_modes(p, [0, 0, 1, 1])
        before = p[0, 0].copy()
        out = joint_targets(p[0, 0], modes)
        np.testing.assert_array_equal(p[0, 0], before)
        np.testing.assert_allclose(out[0], before)
        self.assertEqual(len(np.unique(out, axis=0)), 4)
        self.assertLessEqual(np.linalg.norm(modes, axis=2).max(), 10.501)
        with self.assertRaises(ValueError):
            joint_targets(p[0, 0], modes[:3])
        with self.assertRaises(ValueError):
            joint_modes(p, [0]*4)
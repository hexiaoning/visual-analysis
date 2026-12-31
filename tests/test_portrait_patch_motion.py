import unittest

import numpy as np

from portrait_patch_motion import correct, edge_loss, forward, orient_target, patches


class TestPatchMotion(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(43)
        self.obs = rng.integers(15, 182, (192, 192)).astype('f')
        self.z = self.obs + rng.normal(0, 5, (4, 192, 192)).astype('f')
        self.y = np.array([0, 191, 153, 0])
        self.x = np.array([0, 191, 65, 0])

    def test_sampling_and_offset(self):
        x, scale = patches(self.obs, self.z, self.y, self.x)
        self.assertEqual(x.shape, (4, 174))
        np.testing.assert_array_equal(x[0], x[3])
        self.assertTrue((scale >= 3).all())
        other, _ = patches(self.obs+20, self.z+20, self.y, self.x)
        np.testing.assert_allclose(x, other, atol=1.e-4)

    def test_orientation(self):
        x = self.z.copy()
        x[:, :20] = self.z[::-1, :20]
        np.testing.assert_array_equal(orient_target(self.z, x[::-1]), x)

    def test_zero_weights(self):
        weights = [np.zeros(shape, 'f') for shape in
                   [(174, 4), (4,), (4, 3), (3,), (3, 4), (4,)]]
        np.testing.assert_array_equal(correct(self.obs, self.z, weights), self.z)
        weights[-1][:] = 1
        x, scale = patches(self.obs, self.z, self.y, self.x)
        self.assertEqual(forward(x, weights)[2].shape, (4, 4))
        result = correct(self.obs, self.z, weights)
        np.testing.assert_allclose((result-self.z)[0, self.y, self.x], scale, atol=2.e-5)

    def test_invalid(self):
        for coords in (self.y-1, self.y+1, self.y.astype(float)):
            with self.assertRaises(ValueError):
                patches(self.obs, self.z, coords, self.x)
        with self.assertRaises(ValueError):
            orient_target(self.z[:3], self.z)

    def test_adjacent_gradient(self):
        rng = np.random.default_rng(4)
        prediction = rng.normal(size=(8, 4))
        target = rng.normal(size=(8, 9))
        target[:, 8] = np.linspace(.5, 1.5, len(target))
        _, grad, _ = edge_loss(prediction, target)
        for index in np.ndindex(prediction.shape):
            change = np.zeros_like(prediction)
            change[index] = 1.e-5
            plus = edge_loss(prediction+change, target)[0]
            minus = edge_loss(prediction-change, target)[0]
            self.assertAlmostEqual(grad[index], (plus-minus)/2.e-5, places=7)
        with self.assertRaises(ValueError):
            edge_loss(prediction[1:], target[1:])

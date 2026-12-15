import unittest
import cv2
import numpy as np

from portrait_refitted_prior import local_features, predict_pair, simulated_pair


class MatchedPriorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(371)
        self.photo = self.rng.integers(0, 256, size=(25, 19, 3), dtype=np.uint8)
        self.kernel = np.array([[0, 1, 0], [1, 3, 1], [0, 1, 0]], float)

    def test_synthetic_projection_and_repeatability(self):
        for kernel in (self.kernel, np.ones((3, 5)), np.ones((1, 1))):
            first = simulated_pair(self.photo, kernel, np.random.default_rng(45))
            second = simulated_pair(self.photo, kernel*2, np.random.default_rng(45))
            for a, b in zip(first, second):
                np.testing.assert_array_equal(a, b)
            obs, alt, amount = first
            self.assertGreaterEqual(amount, 0)
            self.assertEqual(obs.dtype, np.uint8)
            self.assertEqual(alt.dtype, np.uint8)
            rendered = []
            for scene in (self.photo, alt):
                projected = cv2.filter2D(scene.astype(np.float32), -1, kernel/kernel.sum())
                rendered.append(projected)
                delta = (projected-obs)/255.
                self.assertLessEqual(np.max(np.abs(delta)), .018)
                self.assertLessEqual(np.sqrt(np.mean(delta**2)), .0055)
            np.testing.assert_array_equal(obs, np.rint(.5*(rendered[0]+rendered[1])))

    def test_sampling_matches_whole_frame(self):
        y, x = np.indices(self.photo.shape[:2])
        full = local_features(self.photo, self.kernel, y.ravel(), x.ravel())
        take = [0, 19, 367, 44, 44, self.photo.shape[0]*self.photo.shape[1]-1]
        part = local_features(self.photo, self.kernel, y.ravel()[take], x.ravel()[take])
        for a, b in zip(full, part):
            np.testing.assert_array_equal(a[take], b)

    def test_two_head_layout_and_activation(self):
        raw = np.full_like(self.photo, (124, 30, 254))
        _, _, sample = local_features(raw, self.kernel, [0], [0])
        layers = [(np.zeros((sample.shape[1], 2)), np.array([-1., 2.])),
                  (np.array([[1., 0., 0., 0., 0., 0.], [0., 0., 0., 0., -1., 1.]]), np.zeros(6))]
        result = predict_pair(raw, self.kernel, layers)
        self.assertEqual(result.shape, (2, *raw.shape))
        np.testing.assert_allclose(result[0], raw+np.array([-.45, 0., 0.]), atol=1.e-5)
        np.testing.assert_allclose(result[1], raw+np.array([0., -6., 1.]), atol=1.e-5)

    def test_invalid_inputs(self):
        for k in (-self.kernel, np.zeros((3, 3)), np.ones((2, 3))):
            with self.assertRaises(ValueError):
                simulated_pair(self.photo, k, self.rng)
        for y, x in [([-1], [0]), ([0], [19]), ([0, 1], [0]), ([1.2], [1]), ([], [])]:
            with self.assertRaises(ValueError):
                local_features(self.photo, self.kernel, y, x)
        with self.assertRaises(ValueError):
            predict_pair(self.photo, self.kernel, [])
        with self.assertRaises(ValueError):
            predict_pair(self.photo, self.kernel, [(np.zeros((7, 2)), np.zeros(2))])

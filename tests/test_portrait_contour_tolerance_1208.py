import unittest
import numpy as np
from portrait_feature_fidelity_1051 import camera_for
from portrait_contour_tolerance_1208 import contours, cutoff, distance, propose


class ContourTolerance(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(208).integers(30, 210, (512, 512, 3), dtype=np.uint8)

    def test_single_eye(self):
        altered = self.z.copy()
        altered[202:260, 150:240] = 130
        a, b = contours(self.z), contours(altered)
        d = distance(a, b)
        np.testing.assert_allclose(d, distance(b, a))
        self.assertGreater(d[0], .25)
        self.assertLess(max(d[1:]), 1.e-5)

    def test_calibrate(self):
        self.assertEqual(cutoff([.05, .1], [.2, .3]), .1)
        for wrong in ([], [np.nan], [-1]):
            with self.assertRaises(ValueError):
                cutoff(wrong, [.3])

    def test_selection(self):
        cam = camera_for(np.zeros((64, 64, 3), 'u1'))
        obs = cam.forward(self.z)
        vectors = np.tile([1., 0.], (2, 1))
        def choose(other, quality):
            return propose(obs, [self.z, other], quality, vectors, .24, shape_threshold=.046)
        self.assertEqual(choose(self.z, [1., 2.]), [1])
        self.assertEqual(choose(self.z, [-2., -3.]), [])
        with self.assertRaises(ValueError):
            choose(255-self.z, [1., 2.])
        different = cam.project_smooth(obs, 255-self.z)
        self.assertEqual(set(choose(different, [1., 2.])), {0, 1})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            contours(self.z[:300])
        with self.assertRaises(ValueError):
            distance(self.z, self.z)
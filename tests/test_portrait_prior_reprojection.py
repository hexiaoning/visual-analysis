import unittest
import numpy as np
from portrait_prior_reprojection import response, project, lifted, shadow_input


class ReprojectionTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(905).integers(0, 256, (512, 512, 3), dtype='uint8')
        self.h = np.ones((576, 576), 'f')

    def test_identity(self):
        h = response(self.x, np.stack([self.x]*3))
        self.assertEqual(h[0, 0], 1.)
        self.assertTrue((h >= 0).all() and (h <= 1.).all())
        np.testing.assert_array_equal(project(self.x, self.x, h, .06), self.x)

    def test_cutoff(self):
        stripe = np.full_like(self.x, 80)
        stripe[:, ::2] = 180
        gray = np.full_like(self.x, 130)
        np.testing.assert_array_equal(project(stripe, gray, self.h, .06, cutoff=.075), gray)
        self.assertGreater(project(stripe, gray, self.h, .06).std(), 40.)

    def test_zero_response(self):
        a = np.full_like(self.x, 31)
        b = np.full_like(self.x, 96)
        np.testing.assert_array_equal(project(a, b, self.h*0., .03), b)
        self.assertEqual(lifted(a).std(), 0.)

    def test_shadow_branch(self):
        y = shadow_input(self.x)
        np.testing.assert_array_equal(y[:, :, 0], y[:, :, 2])
        self.assertEqual(y.dtype, np.uint8)
        self.assertTrue(38 <= y.min() <= y.max() <= 225)
        with self.assertRaises(ValueError):
            shadow_input(self.x, 0.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            response(self.x, self.x)
        with self.assertRaises(ValueError):
            project(self.x, self.x, self.h, 0.)
        with self.assertRaises(ValueError):
            project(self.x, self.x, self.h, .06, cutoff=1.)

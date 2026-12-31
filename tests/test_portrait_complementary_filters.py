import unittest

import numpy as np

from portrait_complementary_filters import statistics, objective, propose


class ComplementaryTests(unittest.TestCase):
    def test_derivative_and_frame_symmetry(self):
        rng = np.random.default_rng(875)
        a = rng.normal(size=(3, 4, 25, 25))
        gram = a.swapaxes(-1, -2) @ a
        cross = rng.normal(size=(3, 4, 4, 9, 25))
        w = rng.normal(size=(4, 25, 5))
        v, grad, robust = objective(w, gram, cross)
        self.assertLessEqual(v, robust + .025*np.log(9))
        flipped = objective(w, gram, cross[:, :, ::-1])
        self.assertAlmostEqual(flipped[0], v)
        np.testing.assert_allclose(flipped[1], grad)
        for _ in range(4):
            step = rng.normal(size=w.shape)
            hi, lo = [objective(w+s*step, gram, cross)[0] for s in (1.e-6, -1.e-6)]
            self.assertAlmostEqual((hi-lo)/2.e-6, (grad*step).sum(), places=7)

    def test_reference_center_and_constant_image(self):
        gray = np.random.default_rng(11).normal(size=(192, 192)).astype('f')
        gram, cross = statistics(gray, np.stack([gray]*4))
        np.testing.assert_allclose(gram[:, 12, 12], 1.)
        np.testing.assert_allclose(cross[:, :, 4, 12], 1.)
        p = np.full((512, 512, 3), 100, np.uint8)
        for output in propose(p, p, np.full((4, 25, 2), .04)):
            np.testing.assert_array_equal(output, p)
        with self.assertRaises(ValueError):
            list(propose(p, p, np.ones((4, 25, 2))))

    def test_screened_spectrum(self):
        from portrait_complementary_filters import screened
        a = np.full((512, 512, 3), 100, np.uint8)
        b = np.full_like(a, 155)
        np.testing.assert_array_equal(screened(a, b, 10.), np.full_like(a, 105))
        b[::2] = 45
        np.testing.assert_array_equal(screened(a, b, 0.), b)
        self.assertGreater(screened(a, b, 10.).std(), 50)
        with self.assertRaises(ValueError):
            screened(a, b, -1.)

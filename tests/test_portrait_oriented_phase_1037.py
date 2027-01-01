import unittest
import numpy as np
from portrait_oriented_phase_1037 import condition, infer


class TestOrientedPhase(unittest.TestCase):
    def test_uniform(self):
        x = np.full((512, 512), 84., 'f')
        np.testing.assert_allclose(condition(x, x+22), x, atol=.00005)
        np.testing.assert_array_equal(condition(x, x), x)

    def test_directional(self):
        x = np.arange(512, dtype='f')
        a = np.broadcast_to(100.+10*np.sin(x*np.pi/2), (512, 512))
        b = 100.+1.5*(a-100.)
        y = condition(a, b)
        self.assertGreater(y.std(), a.std())
        self.assertLess(y.std(), b.std()+.01)
        # Mirror padding breaks the sine wave's periodicity at the two edges.
        self.assertAlmostEqual(y[64:-64, 64:-64].mean(), 100., places=4)
        self.assertLess(abs(y.mean()-a.mean()), .01)
        np.testing.assert_allclose(condition(a.T, b.T), y.T, atol=.0001)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            condition(np.ones((2, 3)), np.ones((2, 3)))
        with self.assertRaises(ValueError):
            infer(None, None, [], None, None)
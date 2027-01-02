import unittest
import cv2
import numpy as np
from portrait_native_phase_1100 import coherent, generate, trajectories, geometry, directional


class NativePhaseTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((96, 96), 'uint8')
        self.x[:, 48:] = 200
        self.x = cv2.GaussianBlur(self.x, (0, 0), 4.)

    def test_steepening(self):
        y = self.x + trajectories(self.x, 2., (5,))[0]
        self.assertGreater(float(y[30, 49]-y[30, 46]),
                           float(self.x[30, 49]-self.x[30, 46]))
        self.assertLessEqual(float(np.max(abs(y-self.x))), 42.)
        self.assertFalse(np.diff(y, axis=0).any())

    def test_direction(self):
        y = self.x.astype('f')
        tensor, strength = geometry(y, 1.)
        normal, tangent = directional(y, tensor)
        self.assertLess(float(abs(tangent[:, 44:52]).max()), .001)
        self.assertGreater(float(strength[30, 48]), .9)

    def test_flat(self):
        self.x[:] = 128
        self.assertFalse(trajectories(self.x, 1.).any())

    def test_transpose(self):
        a = trajectories(self.x, 1., (2,))
        b = trajectories(self.x.T, 1., (2,))
        np.testing.assert_allclose(a.transpose(0, 2, 1), b, atol=.001)

    def test_support(self):
        image = np.repeat(self.x[..., None], 3, 2)
        pics = generate(image, [[1., 0., 150.], [0., 1., 150.]])
        self.assertEqual(pics.shape, (9, 512, 512, 3))
        self.assertFalse((pics[1:, :150] != pics[0, :150]).any())
        self.assertTrue((pics[1:] != pics[0]).any())

    def test_bad_input(self):
        for steps in ((), (2, 1), (1, 1), (0,), (33,)):
            with self.assertRaises(ValueError):
                trajectories(self.x, 1., steps)
        with self.assertRaises(ValueError):
            generate(np.repeat(self.x[..., None], 3, 2), np.zeros((2, 3)))

    def test_coherent_bound(self):
        image = np.repeat(self.x[..., None], 3, 2)
        pics = coherent(image, [[1., 0., 150.], [0., 1., 150.]])
        self.assertEqual(pics.shape, (9, 512, 512, 3))
        self.assertLessEqual(abs(pics.astype(int)-pics[0]).max(), 30)
        self.assertFalse((pics[1:, :150] != pics[0, :150]).any())
        self.assertTrue((pics[1:] != pics[0]).any())

    def test_coherent_constant(self):
        image = np.full((512, 512, 3), (100, 130, 180), 'uint8')
        pics = coherent(image, np.eye(2, 3))
        self.assertFalse((pics != image).any())
import unittest
import numpy as np
from portrait_local_shutter_1195 import axis, generate, appearance, equalize, trace


class LocalShutter(unittest.TestCase):
    def setUp(self):
        self.pic = np.full((512,512,3), 110, np.uint8)

    def test_constant(self):
        self.assertEqual(axis(self.pic)[1], 1.)
        np.testing.assert_array_equal(equalize(self.pic), self.pic)
        np.testing.assert_array_equal(trace(self.pic, 1.), self.pic)
        self.assertTrue(np.isfinite(appearance(self.pic)).all())

    def test_weak_axis(self):
        self.pic[::12] = 0
        v, ratio = axis(self.pic)
        self.assertLess(ratio, .01)
        self.assertGreater(abs(v[0]), .99)
        self.assertEqual(appearance(self.pic).shape, (2, 4, 560))
        group = generate(self.pic, self.pic)
        self.assertEqual(group.shape, (15,512,512,3))
        np.testing.assert_array_equal(group[0], self.pic)

    def test_invalid(self):
        for wrong in (self.pic[:20], self.pic.astype(float)):
            with self.assertRaises(ValueError):
                axis(wrong)
        with self.assertRaises(ValueError):
            trace(self.pic, np.nan)
        with self.assertRaises(ValueError):
            equalize(self.pic, 4.)
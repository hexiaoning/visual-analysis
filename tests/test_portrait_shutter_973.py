import unittest

import numpy as np

from portrait_shutter_973 import motion_input, variants


class ShutterTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((512, 512, 3), 100, np.uint8)
        self.motion = np.zeros((5, 256, 256), 'f')

    def test_flat(self):
        x = motion_input(self.image)
        self.assertEqual(x.shape, (1, 1, 256, 256))
        np.testing.assert_allclose(x, 0., atol=.00001)
        self.motion.fill(.7)
        np.testing.assert_array_equal(variants(self.image, self.image, self.motion), 100)

    def test_time_order(self):
        self.motion[1, 120:130] = .8
        self.motion[2, 120:130] = -.8
        views = variants(self.image, self.image, self.motion)
        self.assertFalse(np.array_equal(views[0], views[1]))
        reversed_views = variants(self.image, self.image, self.motion[[0, 2, 1, 4, 3]])
        np.testing.assert_array_equal(views, reversed_views[[1, 0, 3, 2]])

    def test_common_detail(self):
        anchor = self.image.copy()
        anchor[::2] += 2
        anchor[1::2] -= 2
        np.testing.assert_array_equal(variants(self.image, anchor, self.motion)[0, 20:-20], anchor[20:-20])

    def test_invalid(self):
        self.motion[0] = np.inf
        with self.assertRaises(ValueError):
            variants(self.image, self.image, self.motion)
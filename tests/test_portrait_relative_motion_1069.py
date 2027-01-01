import unittest

import numpy as np

from portrait_relative_motion_1069 import field, sequence


class RelativeMotion(unittest.TestCase):
    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            field(np.zeros((512, 512), 'f'))
        with self.assertRaises(ValueError):
            sequence(None, None, np.full((512, 512, 2), np.nan))

    def test_translation_does_not_create_alternatives(self):
        x = np.random.default_rng(5).integers(256, size=(512, 512, 3), dtype='uint8')
        flow = np.full((512, 512, 2), 8., 'f')
        pics, error = sequence(x, x, flow)
        self.assertTrue(np.isfinite(error))
        np.testing.assert_array_equal(pics[0], pics[1])
        np.testing.assert_array_equal(pics[0], pics[2])

    def test_reverse(self):
        x = np.zeros((512, 512, 3), 'uint8')
        x[225:240, 180:200] = 200
        flow = np.zeros((512, 512, 2), 'f')
        flow[200:260, :, 0] = 10
        a, _ = sequence(x, x, flow)
        b, _ = sequence(x, x, -flow)
        self.assertFalse(np.array_equal(a[1], a[2]))
        np.testing.assert_allclose(a[1], b[2], atol=1)
        np.testing.assert_allclose(a[2], b[1], atol=1)

    def test_flat(self):
        x = np.full((512, 512, 3), 100, 'uint8')
        a, error = sequence(x, x, field(x))
        self.assertEqual(error, 0)
        self.assertTrue((a == 100).all())
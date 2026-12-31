import unittest
import numpy as np
import cv2

from portrait_detail_transport import candidates, local_motion, transport


class DetailTransportTest(unittest.TestCase):
    def setUp(self):
        self.pic = np.zeros((512, 512, 3), np.uint8)
        cv2.circle(self.pic, (180, 210), 10, (255, 255, 255), -1)

    def test_translation_limit(self):
        v = np.zeros((512, 512, 2), dtype='f')
        v[..., 0] = 2.
        np.testing.assert_array_equal(transport(self.pic, v, 1.), np.roll(self.pic, 2, 1))
        np.testing.assert_array_equal(transport(self.pic, v, -5.), np.roll(self.pic, -6, 1))

    def test_reverse(self):
        b = np.roll(self.pic, 4, 1)
        v = local_motion(self.pic, b)
        np.testing.assert_allclose(v, -local_motion(b, self.pic), atol=1e-5)
        self.assertGreater(v[210, 180, 0], 1.)

    def test_no_texture(self):
        x = np.full_like(self.pic, 127)
        p = candidates(x, np.stack([x]*4))
        self.assertEqual(p.shape, (16, 512, 512, 3))
        self.assertTrue((p == 127).all())

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            candidates(self.pic, self.pic)
        with self.assertRaises(ValueError):
            transport(self.pic, np.full((512, 512, 2), np.nan), 1.)

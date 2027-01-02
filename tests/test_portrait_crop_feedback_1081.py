import unittest

import numpy as np

from portrait_crop_feedback_1081 import correction, realign, views


class CropFeedback(unittest.TestCase):
    def test_bounded(self):
        ident = np.eye(2, 3)
        m = ident.copy()
        m[:, 2] = [12, 16]
        np.testing.assert_allclose(correction(m)[:, 2], [6, 8])
        m[:, 2] *= 4
        np.testing.assert_array_equal(correction(m), ident)
        np.testing.assert_array_equal(correction(None), ident)
        with self.assertRaises(ValueError):
            correction(-np.ones((2, 3)))

    def test_native_reflection(self):
        x = np.zeros((512, 512, 3), 'uint8')
        x[235:255, 136:156] = 255
        seen = []
        def decoder(pic):
            seen.append(pic)
            return pic
        base, shifted, reflected = views(x, np.eye(2, 3), x, None, decoder)
        np.testing.assert_array_equal(base, shifted)
        self.assertGreater(np.where(seen[0][..., 0] > 127)[1].mean(), 350)
        self.assertAlmostEqual(np.where(reflected[..., 0] > 127)[1].mean(), 145.5, delta=.5)

    def test_out_of_frame(self):
        x = np.full((512, 512, 3), 210, 'uint8')
        m = np.eye(2, 3)
        m[0, 2] = 12
        p = realign(x, m, np.zeros_like(x))
        self.assertTrue((p[:, :12] == 0).all())
        self.assertTrue((p[:, 40:] == 210).all())
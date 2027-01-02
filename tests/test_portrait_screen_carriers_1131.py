import unittest

import numpy as np

from portrait_screen_carriers_1131 import carriers, condition, demodulate, display, remove_lines


class CarrierTests(unittest.TestCase):
    def test_grid(self):
        y, x = np.indices((512, 512))
        g = 128.+42.*np.cos((70*x+4*y)*2.*np.pi/320.)
        pic = np.repeat(np.rint(g).astype('uint8')[..., None], 3, axis=-1)
        result, peaks = demodulate(pic)
        self.assertIn((70, 4), [(abs(a), abs(b)) for a, b in peaks])
        self.assertLess(result[50:-50, 50:-50].std(), .15*pic.std())

    def test_constant(self):
        for value in (0, 125, 255):
            image = np.full((512, 512, 3), value, 'uint8')
            clean, corrected, reduced, peaks = condition(image)
            self.assertEqual(peaks, [])
            np.testing.assert_array_equal(clean, image)
            for q in (corrected, reduced):
                self.assertEqual(q.shape, image.shape)
                self.assertEqual(q.dtype, image.dtype)

    def test_shadow(self):
        image = np.full((512, 512, 3), 32, 'uint8')
        self.assertGreater(display(image).mean(), image.mean())
        self.assertTrue((image == 32).all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            carriers(np.ones((512, 512)))

    def test_narrow_lines(self):
        from portrait_display_probes_1115 import periodicity
        _, x = np.indices((512, 512))
        y = np.rint(128.+12.*np.cos(2.*np.pi*x/4.)).astype('uint8')
        pic = np.repeat(y[..., None], 3, axis=2)
        clean = remove_lines(pic)
        self.assertLess(periodicity(clean), periodicity(pic))
        self.assertLess(float(clean.std()), 2.)
        np.testing.assert_array_equal(pic[..., 0], y)
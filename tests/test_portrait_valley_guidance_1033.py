import unittest
import numpy as np

from portrait_valley_guidance_1033 import guide, tone, propose


class TestValley(unittest.TestCase):
    def test_constant(self):
        p = np.full((512, 512, 3), 99, 'uint8')
        np.testing.assert_array_equal(guide(p), p)
        np.testing.assert_array_equal(tone(p, p+40), p)

    def test_signed_lines(self):
        p = np.full((512, 512, 3), 128, 'uint8')
        p[235:238, 172:212] = 105
        p[235:238, 300:340] = 151
        q = guide(p)
        self.assertLess(q[236, 192, 0], 105)
        self.assertGreater(q[236, 320, 0], 151)
        np.testing.assert_array_equal(q[:64], p[:64])

    def test_monotonic(self):
        p = np.full((512, 512, 3), 72, 'uint8')
        p[:, 192:] = 168
        np.testing.assert_array_equal(guide(p), p)

    def test_valid_inputs(self):
        p = np.full((512, 512, 3), 161, 'uint8')
        pics = propose(p, p, lambda a: a)
        self.assertEqual(len(pics), 3)
        with self.assertRaises(ValueError):
            guide(p[0])
        with self.assertRaises(ValueError):
            tone(p, p.astype(float))

    def test_shadows(self):
        from portrait_valley_guidance_1033 import bounded_tone
        x = np.arange(512, dtype='uint8')[None, :, None]
        x = np.broadcast_to(x, (512, 512, 3)).copy()
        low = bounded_tone(np.zeros_like(x), x)
        high = bounded_tone(np.full_like(x, 255), x)
        self.assertTrue((low >= .7*x-.5).all())
        self.assertTrue((high <= x+.3*(255.-x)+.5).all())
        self.assertLessEqual(int(np.max(x.astype(float)-low)), 24)
        np.testing.assert_array_equal(bounded_tone(x, x), x)

    def test_pre_lift(self):
        from portrait_valley_guidance_1033 import prepare
        dark = np.full((512, 512, 3), 35, 'uint8')
        self.assertGreater(prepare(dark).mean(), dark.mean())
        white = np.full_like(dark, 250)
        np.testing.assert_array_equal(prepare(white), guide(white))
        black = np.zeros_like(dark)
        np.testing.assert_array_equal(prepare(black), black)
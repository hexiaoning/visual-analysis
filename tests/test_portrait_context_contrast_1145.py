import unittest
import numpy as np

from portrait_context_contrast_1145 import hypotheses, inputs, steer, windows, restore_color
from portrait_feature_fidelity_1051 import camera_for


class ContextContrastTests(unittest.TestCase):
    def test_masks_are_local(self):
        obs = np.random.default_rng(1145).integers(0, 255, (32, 32, 3), dtype=np.uint8)
        base, eye, lip = inputs(obs)
        self.assertTrue(np.array_equal(eye[370], base[370]))
        self.assertTrue(np.array_equal(lip[232], base[232]))
        self.assertFalse(np.array_equal(eye[232], base[232]))
        self.assertFalse(np.array_equal(lip[370], base[370]))

    def test_local_response_preserves_style_and_late_maps(self):
        anchor = tuple([np.ones((1, 16, 512), 'f')] + [
            np.ones((1, 1, 8 << k, 8 << k), 'f') for k in range(7) for _ in range(2)])
        blank = tuple(np.zeros_like(a) for a in anchor[:11])
        result = steer(anchor, blank, blank, -1., 1.)
        for j in (0, 1, 2, 11, 12, 13, 14):
            self.assertIs(result[j], anchor[j])
        eyes, lips = windows(128)
        self.assertTrue(np.allclose(result[9], 1.-eyes+lips, atol=1.e-6))
        self.assertTrue(np.all(anchor[9] == 1))
        with self.assertRaises(ValueError):
            steer(anchor, blank, blank, np.nan, 0.)

    def test_all_outputs_replay(self):
        obs = np.full((32, 32, 3), 119, 'uint8')
        def encode(_):
            return tuple([np.ones((1, 16, 512), 'f')] + [
                np.ones((1, 1, 8 << k, 8 << k), 'f') for k in range(7) for _ in range(2)])

        def decode(_):
            return np.full((512, 512, 3), 120, 'uint8')

        bank = list(hypotheses(obs, encode, decode))
        self.assertEqual(len(bank), 5)
        for pic, error in bank:
            self.assertTrue(camera_for(obs).contains(obs, pic))
            self.assertEqual(error, 1.)

    def test_return_broad_color_without_changing_luminance(self):
        raw = np.full((512, 512, 3), [65, 110, 155], 'uint8')
        x = np.full_like(raw, 120)
        out = restore_color(raw, x)
        self.assertGreater(int(out[0, 0, 2])-int(out[0, 0, 0]), 50)
        self.assertLess(abs(float(out[0, 0] @ np.array([.114, .587, .299]))-120.), 1.)
        with self.assertRaises(ValueError):
            restore_color(raw, x[:320])
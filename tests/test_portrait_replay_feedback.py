import unittest

import numpy as np

from portrait_replay_feedback import compensation_field, remap_compensation


class PortraitReplayFeedbackTests(unittest.TestCase):
    def test_direction_of_integer_part_translation(self):
        rng = np.random.default_rng(874)
        before = rng.uniform(8, 20, (98, 2))
        after = before.copy()
        after[60:68] += [2, -1]
        masks = np.zeros((4, 32, 32), np.float32)
        masks[0] = 1.
        field = compensation_field((32, 32), before, after, masks, strength=1.)
        np.testing.assert_allclose(field[..., 0], -2., atol=1.e-5)
        np.testing.assert_allclose(field[..., 1], 1., atol=1.e-5)
        image = np.zeros((32, 32), np.uint8)
        image[18, 14] = 255
        result = remap_compensation(image, field)
        self.assertEqual(result[17, 16], 255)
        self.assertEqual(int(result.sum()), 255)

    def test_steep_mask_edges_are_bounded_and_background_is_unchanged(self):
        rng = np.random.default_rng(891)
        before = rng.uniform(4, 11, (98, 2))
        after = before.copy()
        after[60:68] += [12, 3]
        masks = np.zeros((4, 16, 16), np.float32)
        masks[0, 3:12, 4:11] = 1.
        field = compensation_field((16, 16), before, after, masks, strength=1.)
        v, h = np.gradient(field, axis=(0, 1))
        frobenius = np.sqrt((v**2+h**2).sum(axis=2)).max()
        self.assertLessEqual(frobenius, .54001)
        np.testing.assert_array_equal(field[masks[0]==0], 0.)

    def test_cubic_opencl_request_cannot_silently_fall_back_to_cpu(self):
        image = np.zeros((3, 3), np.uint8)
        field = np.zeros((3, 3, 2), np.float32)
        with self.assertRaisesRegex(ValueError, "linear interpolation"):
            remap_compensation(image, field, opencl=True)

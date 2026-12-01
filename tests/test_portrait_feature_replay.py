import unittest

import numpy as np

from portrait_feature_replay import replay_skip_directions


class PortraitFeatureReplayTests(unittest.TestCase):
    def test_satisfied_saturated_and_interior_codes_produce_no_edit(self):
        raw = np.array([[[0, 90, 255], [111, 0, 255]]], np.uint8)
        image = np.array([[[0., 72., 252.], [88.8, 0., 252.]]], np.float32)
        out = replay_skip_directions(raw, image, 1.25, np.eye(2, 3), image_size=16, feature_size=8)
        np.testing.assert_array_equal(out, 0.)

    def test_edit_separates_neutral_and_isoluminant_directions(self):
        raw = np.zeros((2, 2, 3), np.uint8)
        raw[:, :, 2] = 240
        image = np.full(raw.shape, 60., np.float32)
        neutral, chroma = replay_skip_directions(raw, image, 1., np.eye(2, 3),
                                               image_size=16, feature_size=4, amplitude=.2)
        np.testing.assert_array_equal(neutral[0], neutral[1])
        np.testing.assert_array_equal(neutral[0], neutral[2])
        np.testing.assert_allclose(np.array([.299, .587, .114]) @ chroma.reshape(3, -1), 0., atol=1.e-7)
        self.assertLessEqual(float(np.max(np.abs(chroma))), .20000002)
        self.assertGreater(float(chroma[0].mean()), 0.)

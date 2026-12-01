import unittest

import numpy as np

from scripts.portrait_whole_band import add_brightness_band, brightness_band, observation_features, replace_brightness_band


class WholeBandTest(unittest.TestCase):
    def test_features_explicitly_record_clipped_and_zero_bin_bounds(self):
        raw = np.empty((16, 16, 3), dtype=np.uint8)
        raw[...] = (255, 155, 0)
        features = observation_features(raw)
        self.assertEqual(features.shape, (9, 32, 32))
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_array_equal(features[3], 1.)
        np.testing.assert_array_equal(features[2], 0.)
        self.assertTrue(np.all(features[:3] <= features[3:6]))
        self.assertTrue(np.all(features[4] < 1.))
        np.testing.assert_array_equal(features[8], .5)

    def test_render_preserves_mask_boundary_and_zero_edits(self):
        y, x = np.mgrid[:512, :512]
        image = np.repeat(((x + 2 * y) % 255).astype(np.uint8)[:, :, None], 3, axis=2)
        band = brightness_band(image)
        mask = np.zeros((512, 512), np.float32)
        mask[96:416, 100:412] = 1.
        np.testing.assert_array_equal(replace_brightness_band(image, band, mask), image)
        np.testing.assert_array_equal(replace_brightness_band(image, band + .05, mask, strength=0), image)
        changed = replace_brightness_band(image, band + .05, mask)
        np.testing.assert_array_equal(changed[mask == 0], image[mask == 0])
        self.assertGreater(np.count_nonzero(changed[mask == 1] != image[mask == 1]), 0)

    def test_addition_does_not_recompute_or_replace_existing_texture(self):
        x = np.arange(512, dtype=np.uint16)
        stripe = np.broadcast_to((48 + x % 97).astype(np.uint8), (512, 512))
        image = np.repeat(stripe[:, :, None], 3, axis=2)
        mask = np.zeros((512, 512), np.float32)
        mask[88:420, 60:430] = 1.
        result = add_brightness_band(image, np.full((128, 128), 8/255., np.float32), mask)
        np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
        np.testing.assert_array_equal(result[mask == 1], image[mask == 1] + 8)

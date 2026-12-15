import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_joint_heads as joint


class ReflectedViewTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(626)
        self.raw = self.rng.integers(28, 228, (32, 32, 3), dtype=np.uint8)
        self.zero = np.zeros((1, 4, 16, 32, 32), np.float32)

    def test_single_image_reflection_and_exact_export(self):
        for raw in (self.raw, self.raw[::2, ::2]):
            inputs = []

            def predict(image):
                inputs.append(image)
                return self.zero

            def restore(image):
                self.assertEqual(image.shape, (512, 512, 3))
                return image

            rows = joint.high_resolution(raw, predict, restore, reflected=True)
            self.assertEqual(len(inputs), 2)
            np.testing.assert_array_equal(inputs[1], inputs[0][:, :, :, ::-1])
            self.assertEqual(rows[0][0], 0)
            for _, pic in rows:
                k = 512//len(raw)
                total = pic.reshape(len(raw), k, len(raw), k, 3).sum((1, 3))
                np.testing.assert_array_equal((total+k*k//2)//(k*k), raw)

    def test_default_does_not_request_the_peer(self):
        with patch.object(joint, 'peer_view', side_effect=AssertionError):
            rows = joint.high_resolution(self.raw, lambda _: self.zero, lambda y: y)
            self.assertEqual(len(rows), 1)

    def test_reject_invalid_peer(self):
        for bad in (None, np.zeros((512, 512, 3), np.float32), self.raw):
            with self.assertRaises(ValueError):
                joint.peer_view(self.raw, lambda _: self.zero, lambda _: bad)

    def test_preserve_separate_hypothesis_if_refinement_duplicates_it(self):
        raw = np.full((32, 32, 3), 128, np.uint8)
        y, x = np.indices((512, 512))
        layers = [np.repeat(np.where(a % 16 < 8, 76, 180).astype(np.uint8)[..., None],
                            3, axis=2) for a in (x, y)]
        with patch.object(joint, 'reinforce', return_value=layers[1]):
            kept = joint.independent_views(raw, [(0, layers[0]), (4, layers[1])], layers[1])
        self.assertEqual([k for k, _ in kept], [0, 4])
        for (_, pic), initial in zip(kept, layers):
            np.testing.assert_array_equal(pic, initial)

    def test_only_shared_contours_receive_positive_boost(self):
        x = np.arange(512)[None, :]
        wave = np.broadcast_to((127+18*np.sin(2*np.pi*x/20)).astype(np.uint8),
                               (512, 512))
        image = cv2.cvtColor(wave, cv2.COLOR_GRAY2BGR)
        saved = image.copy()
        agreed = joint.reinforce(image, image)
        opposite = joint.reinforce(image, 255-image)
        region = np.s_[240:360, 204:300]
        self.assertGreater(agreed[region].std(), image[region].std())
        self.assertLessEqual(opposite[region].std(), image[region].std())
        np.testing.assert_array_equal(agreed[:100], image[:100])
        np.testing.assert_array_equal(saved, image)
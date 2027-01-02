import unittest
import cv2
import numpy as np
from portrait_component_atlas_1097 import protect, lower_guard, build, choices, generate, match


class ComponentTest(unittest.TestCase):
    def setUp(self):
        self.valid = np.ones((512, 512), 'f')
        self.rng = np.random.default_rng(97)
        self.frames = self.rng.integers(0, 256, (4, 512, 512), 'uint8')
        self.atlas = build([(self.frames, self.valid)]*4)

    def test_mirror(self):
        np.testing.assert_array_equal(self.atlas[0, 0, :, ::-1], self.atlas[4, 1])
        np.testing.assert_array_equal(self.atlas[0, 2, :, ::-1], self.atlas[4, 2])

    def test_invalid_training(self):
        with self.assertRaises(ValueError):
            build([(self.frames, self.valid*0.)]*4)

    def test_shift(self):
        patch = self.atlas[0, 0]
        z = cv2.resize(patch.astype('f'), (92, 56), interpolation=cv2.INTER_AREA)
        z -= cv2.GaussianBlur(z, (0, 0), 5.)
        observed = cv2.GaussianBlur(z, (0, 0), 1.)[14:46, 18:66]
        score, dx, dy, _ = match(patch, observed, 48)
        self.assertGreater(score, .99)
        self.assertEqual((dx, dy), (-8, 4))

    def test_joint(self):
        scores = np.zeros((32, 3, 4))
        scores[:8, 0, 0] = .95
        scores[8:16, :2, 0] = .8
        self.assertEqual(choices(scores, [0, 1]), [8, 0, 16, 24])

    def test_protected_region(self):
        raw = np.repeat(self.frames[0, ..., None], 3, 2)
        self.valid[:, :256] = 0.
        z, records = generate(raw, raw, self.valid, self.atlas)
        self.assertEqual(z.shape, (9, 512, 512, 3))
        self.assertTrue(all(a[0] == b[0] for a, b, c in records))
        self.assertFalse((z[:, :, :256] != raw[:, :256]).any())
        self.assertFalse((z[:, 280:330] != raw[280:330]).any())

    def test_flat(self):
        raw = np.full((512, 512, 3), 140, 'uint8')
        z, _ = generate(raw, raw, self.valid, self.atlas)
        self.assertFalse((z != raw).any())

    def test_bad_bank(self):
        raw = np.zeros((512, 512, 3), 'uint8')
        with self.assertRaises(ValueError):
            generate(raw, raw, self.valid, self.atlas[:-1])

    def test_occluded(self):
        raw = np.full((512, 512, 3), 120, 'uint8')
        raw[280:, :, 1] = 170
        frames = np.zeros((9, 512, 512, 3), 'uint8')
        result = protect(raw, raw, frames)
        self.assertTrue(lower_guard(raw))
        self.assertFalse(result[:, :342].any())
        self.assertTrue((result[1:, 342:406, 188:324] == raw[342:406, 188:324]).all())
        self.assertFalse(frames.any())

    def test_illumination(self):
        raw = np.full((512, 512, 3), 120, 'uint8')
        raw[280:] += 40
        self.assertFalse(lower_guard(raw))
        raw[342:, :, 0] += 50
        self.assertFalse(lower_guard(raw))
from fractions import Fraction
import unittest

import numpy as np

from portrait_joint_replay import eye_translation_hypotheses, joint_part_replay
from portrait_replay_feedback import PARTS, compensation_field
from portrait_spatial_camera import SpatialResponseCamera


class PortraitJointReplayTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(152)
        self.face = rng.integers(18, 235, (144, 144, 3), dtype=np.uint8)
        self.points = np.full((98, 2), 72., np.float32)
        centers = ((57, 58), (87, 58), (72, 73), (72, 93))
        for part, (x, y) in zip(PARTS, centers, strict=True):
            angle = np.linspace(0., 2 * np.pi, part.stop - part.start, endpoint=False)
            self.points[part] = np.column_stack((x + 5. * np.cos(angle), y + 3. * np.sin(angle)))
        field = rng.integers(-100, 101, (18, 18, 3), dtype=np.int16)
        self.camera = SpatialResponseCamera(8, (Fraction(6, 5), Fraction(1), Fraction(4, 5)), (-8, 0, 5), field)
        self.raw = self.camera.forward(self.face)

    def test_joint_edits_keep_the_full_observation_and_exterior(self):
        target = self.points.copy()
        for part, offset in zip(PARTS, ((3, 1), (-3, 1), (2, -1), (1, 4)), strict=True):
            target[part] += offset

        image = joint_part_replay(self.camera, self.raw, self.face, self.points, target)

        np.testing.assert_array_equal(self.camera.forward(image), self.raw)
        outside = np.ones(image.shape[:2], bool)
        outside[32:120, 24:120] = False
        np.testing.assert_array_equal(image[outside], self.face[outside])
        for part in PARTS:
            x, y = self.points[part].mean(axis=0).astype(int)
            self.assertTrue(np.any(image[y-2:y+3, x-2:x+3] != self.face[y-2:y+3, x-2:x+3]))

    def test_zero_displacement_and_mismatched_anchor(self):
        unchanged = joint_part_replay(self.camera, self.raw, self.face, self.points, self.points)
        np.testing.assert_array_equal(unchanged, self.face)
        raw = self.raw.copy()
        raw[0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            joint_part_replay(self.camera, raw, self.face, self.points, self.points)

    def test_eye_translations_preserve_replay_and_lower_face(self):
        candidates = dict(eye_translation_hypotheses(self.camera, self.raw, self.face, self.points))
        self.assertEqual(list(candidates), ["left", "right", "up", "down"])
        self.assertEqual(len({img.tobytes() for img in candidates.values()}), 4)
        for img in candidates.values():
            np.testing.assert_array_equal(self.camera.forward(img), self.raw)
            np.testing.assert_array_equal(img[90:], self.face[90:])
        with self.assertRaises(ValueError):
            list(eye_translation_hypotheses(self.camera, self.raw, self.face, self.points, distance=10))

    def test_aperture_can_change_without_scaling_the_eye_horizontally(self):
        target = self.points.copy()
        eye = PARTS[0]
        center = self.points[eye].mean(axis=0)
        target[eye, 1] = center[1] + 1.3 * (self.points[eye, 1] - center[1])
        support = np.zeros((4, *self.face.shape[:2]), np.float32)
        support[0] = 1.
        classic = compensation_field(self.face.shape[:2], self.points, target, support, strength=1.)
        aperture = compensation_field(self.face.shape[:2], self.points, target, support,
                                      strength=1., anisotropic=True)

        self.assertLess(aperture[62, 57, 1], classic[62, 57, 1] - .4)
        self.assertAlmostEqual(aperture[58, 63, 0], 0., delta=.04)
        image = joint_part_replay(self.camera, self.raw, self.face, self.points, target, anisotropic=True)
        unedited = joint_part_replay(self.camera, self.raw, self.face, self.points, self.points, anisotropic=True)
        self.assertFalse(np.array_equal(image, self.face))
        np.testing.assert_array_equal(unedited, self.face)
        np.testing.assert_array_equal(self.camera.forward(image), self.raw)
        np.testing.assert_array_equal(image[104:], self.face[104:])

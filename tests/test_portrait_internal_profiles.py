import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_brow_profiles as brow
import portrait_internal_profiles as profiles
import portrait_texture_alignment as alignment


class InternalProfilesTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.random.default_rng(3).integers(0, 256, (16, 16), dtype=np.uint8)
        self.raw = np.repeat(self.gray[..., None], 3, 2)

    def test_each_training_patch_has_zero_block_means(self):
        keys, ac, balance = profiles.examples(self.raw)
        self.assertEqual(keys.shape, (9*9*8, 16))
        self.assertEqual(len(keys), len(balance))
        self.assertLess(np.max(np.abs(ac.reshape(-1, 2, 2, 2, 2).mean((2, 4)))), 1.e-5)
        np.testing.assert_array_equal(self.gray[None, :8, :8], profiles._windows(self.gray, 8)[:1])

    def test_lift_conserves_visible_samples_before_rounding(self):
        gray = self.gray.astype(np.float32)
        bank = profiles.examples(self.raw)
        for mode in (-1, 0, 1):
            high = profiles.lift(gray, bank, mode)
            np.testing.assert_allclose(high.reshape(16, 2, 16, 2).mean((1, 3)), gray, atol=5.e-5)

    def test_no_structure_on_a_constant_input(self):
        raw = np.full_like(self.raw, (30, 48, 221))
        for guide in profiles.previews(raw):
            self.assertTrue((guide == raw[0, 0]).all())

    def test_every_branch_matches_actual_observation(self):
        seen = []
        for guide, pic, cost in profiles.render(self.raw, lambda x: x):
            for image in (guide, pic):
                k = len(image)//len(self.raw)
                total = image.astype(np.int32).reshape(16, k, 16, k, 3).sum((1, 3))
                self.assertTrue(np.array_equal((total+k*k//2)//(k*k), self.raw))
            self.assertGreaterEqual(cost, 0.)
            seen.append(guide.tobytes())
        self.assertEqual(len(set(seen)), 3)

    def test_input_and_restore_guards(self):
        with self.assertRaises(ValueError):
            profiles.examples(self.raw[:-1])
        with self.assertRaises(ValueError):
            next(profiles.render(self.raw, lambda x: x[:, :, 0]))


class ReferenceAlignmentTests(unittest.TestCase):
    def setUp(self):
        template = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.pic = cv2.GaussianBlur(template, (5, 5), 1.)
        self.x = alignment.descriptors(self.pic)

    def test_single_offset_across_all_four_regions(self):
        moved = np.roll(self.pic, 1, axis=1)
        y = alignment.descriptors(moved)
        self.assertLess(alignment.aligned_error(self.x, y), 1.e-6)
        moved[310:] = np.roll(self.pic[310:], -1, axis=1)
        z = alignment.descriptors(moved)
        self.assertGreater(alignment.aligned_error(self.x, z), 1.e-4)
        self.assertEqual(alignment.aligned_error(self.x, z), alignment.aligned_error(z, self.x))

    def test_recompute_radii_for_registered_references(self):
        second = np.roll(self.pic, 4, axis=0)
        d, r = alignment.compare([self.pic, second], [self.pic])
        self.assertEqual(d.shape, (2, 1))
        self.assertEqual(d[0, 0], 0.)
        self.assertAlmostEqual(d[1, 0], 2*r[0])
        self.assertEqual(r[0], r[1])
        with self.assertRaises(ValueError):
            alignment.compare([self.pic, self.pic], [second])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            alignment.descriptors(self.pic[:12])
        with self.assertRaises(ValueError):
            alignment.aligned_error(self.x, self.x[:2])


class BrowTests(unittest.TestCase):
    def test_reject_inconsistent_base_before_landmark_inference(self):
        with self.assertRaises(ValueError):
            next(brow.variants(np.zeros((32, 32, 3), np.uint8),
                               np.ones((512, 512, 3), np.uint8), None))

    def test_folds_reduce_step_and_measure_unprojected_cost(self):
        raw = np.full((32, 32, 3), 108, np.uint8)
        base = np.full((512, 512, 3), 108, np.uint8)
        with (patch.object(brow.stats, 'locate'), patch.object(brow.stats, 'measurements'),
              patch.object(brow.atlas, '_basis'),
              patch.object(brow.atlas, '_warp', side_effect=[None, base-2, base+3])):
            rows = list(brow.variants(raw, base, None, protect_eyes=False))
        self.assertEqual([(cost, shift) for _, cost, shift in rows], [(2., -8.), (3., 10.)])
        for image, _, _ in rows:
            self.assertTrue(np.array_equal(image, base))

    def test_protect_eye_region_preserves_brow_support_and_original_basis(self):
        points = np.zeros((98, 2), np.float32)
        points[60:68] = [192., 240.]
        points[68:76] = [320., 240.]
        points[82] = [100., 0.]
        fields = np.ones((6, 256, 256), np.float32)
        safe, _, _ = brow._protect(points, (fields, None, None))
        for x in (96, 160):
            self.assertEqual(safe[1, 120, x], 0.)
            self.assertEqual(safe[1, 100, x], 1.)
        self.assertTrue(np.all(fields == 1.))
        self.assertTrue(np.array_equal(fields[2:], safe[2:]))

from fractions import Fraction
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from portrait_preimage import BlockMeanCamera, minimum_gain_cover
from portrait_guarded_preimage import limit_feather_correction


class BlockMeanCameraTest(unittest.TestCase):
    def test_weighted_sum_projection_honors_block_channel_limits(self):
        camera = BlockMeanCamera(2)
        proposal = np.full((4, 6, 3), 100, dtype=np.uint8)
        anchor = proposal.copy()
        anchor[2, 4] = [106, 95, 100]
        preserve = np.ones(proposal.shape[:2], dtype=bool)
        preserve[2:4, 4:6] = [[False, False], [True, False]]
        weights = np.ones(proposal.shape[:2], dtype=np.uint8)
        weights[2:4, 4:6] = [[1, 3], [2, 7]]
        cap = np.zeros((2, 3, 3), dtype=np.uint8)
        cap[1, 2] = [2, 3, 0]
        result = camera.project_matching_sums(proposal, anchor, preserve=preserve, weights=weights, max_change=cap)
        delta = result.astype(np.int16) - proposal
        np.testing.assert_array_equal(result[preserve], proposal[preserve])
        np.testing.assert_array_equal(camera.blocks(result).sum(axis=1), camera.blocks(anchor).sum(axis=1))
        np.testing.assert_array_equal(delta[2:4, 4:6, 0], [[2, 2], [0, 2]])
        np.testing.assert_array_equal(delta[2:4, 4:6, 1], [[-3, -1], [0, -1]])
        cap[1, 2, 0] = 1
        with self.assertRaisesRegex(ValueError, "unreachable within the channel limits"):
            camera.project_matching_sums(proposal, anchor, preserve=preserve, weights=weights, max_change=cap)

    def test_weighted_sum_projection_matches_exhaustive_integer_cost(self):
        camera = BlockMeanCamera(2)
        weights = np.array([[1, 3], [2, 7]], dtype=np.uint8)
        mask = np.array([[False, False], [True, False]])
        for direction, levels in ((1, [254, 100, 52, 90]), (-1, [1, 100, 52, 90])):
            proposal = np.repeat(np.array(levels, np.uint8).reshape(2, 2, 1), 3, axis=2)
            anchor = proposal.copy()
            anchor[1, 1] = anchor[1, 1].astype(np.int16) + direction*5
            output = camera.project_matching_sums(proposal, anchor, preserve=mask, weights=weights)
            np.testing.assert_array_equal(output[mask], proposal[mask])
            np.testing.assert_array_equal(camera.blocks(output).sum(axis=1), camera.blocks(anchor).sum(axis=1))
            score = int((weights * (output[...,0].astype(np.int16)-proposal[...,0])**2).sum())
            limits = 255-np.array(levels) if direction>0 else np.array(levels)
            optimum = min(sum(int(w)*k*k for w,k in zip(weights.ravel(), change))
                          for change in itertools.product(range(6), repeat=4)
                          if sum(change)==5 and change[2]==0 and np.all(change<=limits))
            self.assertEqual(score, optimum)
            np.testing.assert_array_equal(camera.project_matching_sums(proposal, anchor, preserve=mask,
                                                                       weights=np.ones((2,2), np.uint8)),
                                          camera.project_matching_sums(proposal, anchor, preserve=mask))

    def test_luminance_transfer_preserves_color_differences_and_never_crosses_blocks(self):
        camera = BlockMeanCamera(2, Fraction(3, 4))
        image = np.full((2, 4, 3), 90, np.uint8)
        image[0, 0] = (7, 20, 90)
        image[0, 1] = (240, 247, 251)
        decrease = np.array([[20, 0, 18, 0], [0, 0, 0, 0]], dtype=np.uint8)
        compensate = np.zeros((2, 4), bool)
        compensate[0, 1] = True
        actual = camera.redistribute_luminance(image, decrease, compensate)
        np.testing.assert_array_equal(actual[0, 0], [3, 16, 86])
        np.testing.assert_array_equal(actual[0, 1], [244, 251, 255])
        np.testing.assert_array_equal(actual[:, 2:], image[:, 2:])
        np.testing.assert_array_equal(np.diff(actual.astype(np.int16), axis=-1),
                                      np.diff(image.astype(np.int16), axis=-1))
        np.testing.assert_array_equal(camera.blocks(actual).sum(axis=1), camera.blocks(image).sum(axis=1))
        with self.assertRaisesRegex(ValueError, "disjoint"):
            camera.redistribute_luminance(image, decrease, decrease > 0)

    def test_matching_sums_crops_only_unchanged_whole_blocks(self):
        camera = BlockMeanCamera(4, Fraction(-3, 4), 218)
        random = np.random.default_rng(164)
        anchor = random.integers(15, 241, (20, 28, 3), dtype=np.uint8)
        proposal = anchor.copy()
        proposal[5:11, 9:15] = 105
        preserve = np.ones(anchor.shape[:2], dtype=bool)
        preserve[4:12, 8:16] = False
        preserve[5, 12] = True
        shape = (5, 7, 3)
        sums = camera.blocks(anchor).sum(axis=1, dtype=np.int64).reshape(shape)
        expected = camera._project_bounds(shape, proposal, sums, sums, preserve)
        actual = camera.project_matching_sums(proposal, anchor, preserve=preserve)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[preserve], proposal[preserve])

        identical = camera.project_matching_sums(anchor, anchor, preserve=preserve)
        np.testing.assert_array_equal(identical, anchor)
        self.assertFalse(np.shares_memory(identical, anchor))
        with self.assertRaisesRegex(ValueError, "Preserve mask"):
            camera.project_matching_sums(anchor, anchor, preserve=np.zeros((20, 28)))
        with self.assertRaisesRegex(ValueError, "multiples of scale"):
            camera.project_matching_sums(anchor[:19], anchor[:19], preserve=preserve[:19])

    def test_mix_preimages_preserves_replay_and_rounds_each_pixel_at_most_once(self):
        random = np.random.default_rng(401)
        first = random.integers(0, 256, (6, 9, 3), dtype=np.uint8)
        weight = np.uint8([[0, 128, 255], [2, 247, 63]])
        alpha = weight.repeat(3, axis=0).repeat(3, axis=1)[..., None].astype(np.int32)
        for gain in (Fraction(3, 2), Fraction(-5, 8), Fraction(0)):
            with self.subTest(gain=gain):
                camera = BlockMeanCamera(3, gain, 16)
                observed = camera.forward(first)
                second = camera.project(observed, random.integers(0, 256, first.shape, dtype=np.uint8))
                result = camera.mix_preimages(observed, first, second, weight)
                numerator = (255 - alpha)*first + alpha*second
                np.testing.assert_array_equal(camera.forward(result), observed)
                actual = camera.blocks(result).sum(axis=1)
                expected = (numerator.reshape(2, 3, 3, 3, 3).sum(axis=(1, 3)).ravel() + 127) // 255
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(np.all(np.abs(255 * result.astype(np.int32) - numerator) < 255))
                np.testing.assert_array_equal(result[:3, :3], first[:3, :3])
                np.testing.assert_array_equal(result[:3, -3:], second[:3, -3:])

    def test_mix_preimages_rejects_different_observations_and_nonbyte_weights(self):
        camera = BlockMeanCamera(2)
        first = np.uint8([[[10, 20, 30]]]).repeat(2, axis=0).repeat(2, axis=1)
        observed = camera.forward(first)
        with self.assertRaisesRegex(ValueError, "reproduce the observation"):
            camera.mix_preimages(observed, first, first + 1, np.uint8([[128]]))
        with self.assertRaisesRegex(ValueError, "uint8 mixture weight"):
            camera.mix_preimages(observed, first, first, np.array([[.5]]))

    def test_mix_sum_interval_regions_keeps_equal_pixels_and_continuous_gain_band(self):
        camera = BlockMeanCamera(2, Fraction(3, 4))
        first = np.full((2, 4, 3), 100, np.uint8)
        observed = camera.forward(first)
        left, right, low, high = next(camera.gain_band_intervals(observed, camera.gain, Fraction(94, 125)))
        second = first.copy()
        second[1, ::2] += 19
        second[1, 1::2] -= 18
        for alpha in (0, 37, 128, 241, 255):
            weights = np.array([[alpha, 255-alpha]], np.uint8)
            mixed = camera.mix_sum_interval_regions(first, ((second, weights),), low, high)
            np.testing.assert_array_equal(mixed[0], first[0])
            ideal = first + (second.astype(float)-first)*weights.repeat(2, axis=1)[..., None]/255.
            self.assertLess(np.max(np.abs(mixed-ideal)), 1.)
            for gain in (left, (left+right)/2):
                np.testing.assert_array_equal(BlockMeanCamera(2, gain).forward(mixed), observed)
            replay = camera.positive_gain_interval(observed, mixed)
            self.assertLessEqual(replay[0], left)
            self.assertGreaterEqual(replay[1], right)
        with self.assertRaisesRegex(ValueError, "within the given sum intervals"):
            camera.mix_sum_interval_regions(first, ((second + 1, np.uint8([[128, 128]])),), low, high)

    def test_mix_preimage_regions_rounds_all_layers_together(self):
        random = np.random.default_rng(3175)
        camera = BlockMeanCamera(3, Fraction(5, 4), -30)
        base = random.integers(0, 256, (6, 6, 3), dtype=np.uint8)
        observed = camera.forward(base)
        eye, mouth = (camera.project(observed, random.integers(0, 256, base.shape, dtype=np.uint8))
                      for _ in range(2))
        eye_mask = np.uint8([[255, 96], [0, 0]])
        mouth_mask = np.uint8([[0, 119], [255, 0]])
        layers = ((eye, eye_mask), (mouth, mouth_mask))
        result = camera.mix_preimage_regions(observed, base, layers)
        np.testing.assert_array_equal(camera.forward(result), observed)
        np.testing.assert_array_equal(result, camera.mix_preimage_regions(observed, base, reversed(layers)))
        np.testing.assert_array_equal(result[:3, :3], eye[:3, :3])
        np.testing.assert_array_equal(result[3:, :3], mouth[3:, :3])
        np.testing.assert_array_equal(result[3:, 3:], base[3:, 3:])
        numerator = 40 * base[:3, 3:].astype(np.int32) + 96 * eye[:3, 3:].astype(np.int32)
        numerator += 119 * mouth[:3, 3:].astype(np.int32)
        patch = result[:3, 3:].astype(np.int32)
        np.testing.assert_array_equal(patch.sum(axis=(0, 1)), (numerator.sum(axis=(0, 1)) + 127) // 255)
        self.assertTrue(np.all(np.abs(255 * patch - numerator) < 255))
        with self.assertRaisesRegex(ValueError, "sum to at most 255"):
            camera.mix_preimage_regions(observed, base, (layers[0], (mouth, np.ones_like(mouth_mask))))

    def test_feather_preimage_regions_changes_only_transition_blocks(self):
        camera = BlockMeanCamera(4, Fraction(5, 4), -10)
        random = np.random.default_rng(4298)
        base = random.integers(0, 256, (8, 24, 3), dtype=np.uint8)
        observed = camera.forward(base)
        eye, mouth = (camera.project(observed, random.integers(0, 256, base.shape, dtype=np.uint8))
                      for _ in range(2))
        eye_weight = np.tile(np.uint8([255, 255, 255, 0, 0, 0]), (2, 1))
        mouth_weight = 255 - eye_weight
        layers = ((eye, eye_weight), (mouth, mouth_weight))
        feathers = camera.feather_preimage_regions(observed, base, layers)
        np.testing.assert_array_equal(camera.forward(feathers), observed)
        np.testing.assert_array_equal(feathers[:, :8], eye[:, :8])
        np.testing.assert_array_equal(feathers[:, 16:], mouth[:, 16:])
        blocks = camera.mix_preimage_regions(observed, base, layers)
        self.assertFalse(np.array_equal(feathers[:, 8:16], blocks[:, 8:16]))
        guarded = camera.feather_preimage_regions(observed, base, layers, guard_shadows=True)
        np.testing.assert_array_equal(camera.forward(guarded), observed)
        np.testing.assert_array_equal(guarded[:, :8], eye[:, :8])
        np.testing.assert_array_equal(guarded[:, 16:], mouth[:, 16:])
        constant = ((mouth, np.full((2, 6), 77, np.uint8)),)
        np.testing.assert_array_equal(camera.feather_preimage_regions(observed, base, constant),
                                      camera.mix_preimage_regions(observed, base, constant))

    def test_feather_preimage_regions_splits_a_grid_jump_into_a_ramp(self):
        camera = BlockMeanCamera(8, Fraction(0), 120)
        base = np.zeros((8, 32, 3), dtype=np.uint8)
        source = np.full_like(base, 240)
        observed = camera.forward(base)
        layers = ((source, np.uint8([[0, 0, 255, 255]])),)
        feathered = camera.feather_preimage_regions(observed, base, layers)
        np.testing.assert_array_equal(camera.forward(feathered), observed)
        np.testing.assert_array_equal(feathered[:, :8], base[:, :8])
        np.testing.assert_array_equal(feathered[:, 24:], source[:, 24:])
        increments = np.diff(feathered[0, :, 0].astype(np.int16))
        self.assertTrue((increments >= 0).all())
        self.assertLessEqual(increments.max(), 30)

    def test_feather_correction_keeps_shadows_when_the_block_can_replay(self):
        camera = BlockMeanCamera(2)
        draft = np.zeros((2, 6, 3), dtype=np.uint8)
        draft[0, 0] = 80
        draft[:, 4:] = 33
        observed = np.uint8([[[10] * 3, [1] * 3, [33] * 3]])
        stable = np.zeros(draft.shape[:2], bool)
        stable[:, 4:] = True
        smooth = np.repeat(np.repeat(observed, 2, axis=0), 2, axis=1)
        guarded = limit_feather_correction(camera, observed, draft, smooth, stable)
        np.testing.assert_array_equal(camera.forward(guarded), observed)
        np.testing.assert_array_equal(guarded[0, 0], np.uint8([41] * 3))
        np.testing.assert_array_equal(guarded[0, 1], np.zeros(3))
        np.testing.assert_array_equal(guarded[1, :2], np.zeros((2, 3)))
        np.testing.assert_array_equal(guarded[:, 2:4].sum(axis=(0, 1)), np.array([2] * 3))
        np.testing.assert_array_equal(guarded[stable], draft[stable])

    def test_feather_correction_limits_changes_to_minimum_radius_plus_slack(self):
        camera = BlockMeanCamera(2)
        draft = np.full((2, 2, 3), 80, dtype=np.uint8)
        observed = np.uint8([[[90] * 3]])
        smooth = np.uint8([[[0] * 3, [120] * 3], [[120] * 3, [120] * 3]])
        guarded = limit_feather_correction(camera, observed, draft, smooth, np.zeros((2, 2), bool))
        np.testing.assert_array_equal(camera.forward(guarded), observed)
        np.testing.assert_array_equal(guarded.sum(axis=(0, 1)), np.array([358] * 3))
        self.assertLessEqual(np.abs(guarded.astype(np.int16) - draft).max(), 12)

    def test_tone_projection_preserves_order_through_brightness_changes(self):
        camera = BlockMeanCamera(4)
        pattern = np.tile([25, 75, 125, 175], (8, 2)).astype(np.uint8)
        photo = np.repeat(pattern[..., None], 3, axis=-1)
        observed = np.full((2, 2, 3), [235, 20, 100], np.uint8)
        replay = camera.project_tone(observed, photo)
        np.testing.assert_array_equal(camera.forward(replay), observed)
        for column in (0, 4):
            self.assertTrue(np.all(np.diff(replay[:, column:column+4].astype(np.int16), axis=1) > 0))
        self.assertGreater(np.max(camera.project_smooth(observed, photo)[..., 0]), np.max(replay[..., 0]))

    def test_tone_projection_handles_endpoints_and_rejects_infeasible_gain(self):
        camera = BlockMeanCamera(3)
        source = np.full((3, 6, 3), 120, np.uint8)
        observed = np.array([[[0, 255, 30], [255, 0, 200]]], np.uint8)
        replay = camera.project_tone(observed, source)
        np.testing.assert_array_equal(camera.forward(replay), observed)
        np.testing.assert_array_equal(camera.project_tone(observed, replay), replay)
        with self.assertRaisesRegex(ValueError, 'no RGB8 preimage'):
            BlockMeanCamera(3, Fraction(3, 4)).project_tone(observed, source)

    def test_reorder_luminance_recovers_known_color_placement_and_exact_replay(self):
        camera = BlockMeanCamera(4, Fraction(3, 2), -20)
        x = np.arange(32).reshape(4, 8, 1)
        reference = (6 * x + np.array([3, 14, 31])).astype(np.uint8)
        # Reverse all four entries in each 2x2 tile while retaining its colors.
        scrambled = reference.reshape(2, 2, 4, 2, 3)[:, ::-1, :, ::-1].reshape(reference.shape)
        observed = camera.forward(reference)
        guide = reference // 2 + 19
        found = camera.reorder_by_luminance(observed, guide, scrambled, subdivisions=2)
        np.testing.assert_array_equal(found, reference)
        np.testing.assert_array_equal(camera.forward(found), observed)
        np.testing.assert_array_equal(camera.reorder_by_luminance(observed, guide, found, subdivisions=2), found)

    def test_reorder_luminance_attains_optimum_over_all_color_permutations(self):
        rng = np.random.default_rng(827)
        camera = BlockMeanCamera(2)
        weight = np.array([1, 2, 1], dtype=np.int64)
        for _ in range(24):
            guide = rng.integers(0, 256, (2, 2, 3), dtype=np.uint8)
            start = rng.integers(0, 256, (2, 2, 3), dtype=np.uint8)
            output = camera.reorder_by_luminance(camera.forward(start), guide, start)
            values = (start @ weight).ravel()
            target = (guide @ weight).ravel()
            best = min(np.square(target - permutation).sum() for permutation in itertools.permutations(values))
            self.assertEqual(np.square(target - (output @ weight).ravel()).sum(), best)
            self.assertEqual(sorted(map(tuple, output.reshape(-1, 3))), sorted(map(tuple, start.reshape(-1, 3))))

    def test_reorder_luminance_validates_preimage_and_subdivisions(self):
        camera = BlockMeanCamera(4)
        sharp = np.zeros((4, 8, 3), dtype=np.uint8)
        observed = camera.forward(sharp)
        with self.assertRaisesRegex(ValueError, "exact RGB8 preimage"):
            camera.reorder_by_luminance(observed + 1, sharp, sharp)
        with self.assertRaisesRegex(ValueError, "exact RGB8 preimage"):
            camera.reorder_by_luminance(observed, sharp[:, :4], sharp)
        for invalid in (0, 3, 1.0, True):
            with self.subTest(subdivisions=invalid):
                with self.assertRaisesRegex(ValueError, "divide the camera block size"):
                    camera.reorder_by_luminance(observed, sharp, sharp, subdivisions=invalid)

    def test_gain_band_keeps_rgb8_preimage_exact_between_its_endpoints(self):
        photo = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3) * 2
        camera = BlockMeanCamera(2, Fraction(5, 4), 17)
        observed = camera.forward(photo)
        first, last = Fraction(11, 10), Fraction(27, 20)
        intervals = list(camera.gain_band_intervals(observed, first, last))
        for left, right, lower, upper in intervals:
            self.assertEqual(left, first)
            self.assertLess(left, right)
            chosen = camera.project_sum_intervals(photo, lower, upper)
            for g in (left, (left + right) / 2, (left + 255 * right) / 256):
                replay = BlockMeanCamera(camera.scale, g, camera.offset)
                np.testing.assert_array_equal(replay.forward(chosen), observed)
            accepted = camera.positive_gain_interval(observed, chosen)
            self.assertLessEqual(accepted[0], left)
            self.assertTrue(accepted[1] is None or accepted[1] >= right)
            first = right
        self.assertEqual(first, last)

    def test_gain_band_count_matches_exhaustive_tiny_cover(self):
        observed = np.array([[[2, 4, 7]]], dtype=np.uint8)
        first, stop = Fraction(3, 5), Fraction(1)
        camera = BlockMeanCamera(1)
        released = list(camera.gain_band_intervals(observed, first, stop))
        ranges = []
        for sums in itertools.product(range(1, 15), repeat=3):
            lows = [Fraction(2*int(y) - 1, 2*s) for y, s in zip(observed.ravel(), sums, strict=True)]
            highs = [Fraction(2*int(y) + 1, 2*s) for y, s in zip(observed.ravel(), sums, strict=True)]
            lo, hi = max(first, *lows), min(stop, *highs)
            if lo < hi:
                ranges.append((lo, hi))
        reachable = {first}
        for step in range(1, len(released)+1):
            reachable = {hi for frontier in reachable for lo, hi in ranges if lo <= frontier < hi}
            if stop in reachable:
                break
        self.assertIn(stop, reachable)
        self.assertEqual(step, len(released))

    def test_gain_band_keeps_protected_pixels_with_distinct_sums_for_the_same_code(self):
        observed = np.full((2, 1, 3), 5, np.uint8)
        photo = np.zeros((4, 2, 3), np.uint8)
        photo[0, 0] = 20
        photo[1, 1] = 8
        photo[3, 1] = 16
        mask = np.array([[True, True], [True, False]] * 2)
        camera = BlockMeanCamera(2)
        first, last = Fraction(4, 5), Fraction(11, 10)
        intervals = list(camera.gain_band_intervals(observed, first, last, anchor=photo, preserve=mask))
        self.assertEqual([(lo, hi) for lo, hi, _, _ in intervals],
                         [(first, Fraction(22, 23)), (Fraction(22, 23), last)])
        for left, right, lower, upper in intervals:
            chosen = camera.project_sum_intervals(photo, lower, upper, preserve=mask)
            np.testing.assert_array_equal(chosen[mask], photo[mask])
            for gain in (left, (left + right) / 2):
                np.testing.assert_array_equal(BlockMeanCamera(2, gain).forward(chosen), observed)
            accepted = camera.positive_gain_interval(observed, chosen)
            self.assertLessEqual(accepted[0], left)
            self.assertGreaterEqual(accepted[1], right)
        with self.assertRaisesRegex(ValueError, "no RGB8 preimage"):
            list(camera.gain_band_intervals(observed, first, Fraction(6, 5), anchor=photo, preserve=mask))
        with self.assertRaisesRegex(ValueError, "both an anchor"):
            list(camera.gain_band_intervals(observed, first, last, preserve=mask))

    def test_gain_band_rejects_impossible_sectors_and_bad_types(self):
        observed = np.full((1, 1, 3), 2, np.uint8)
        camera = BlockMeanCamera(1)
        with self.assertRaisesRegex(ValueError, "no RGB8 preimage"):
            list(camera.gain_band_intervals(observed, Fraction(4, 3), Fraction(3, 2)))
        with self.assertRaisesRegex(ValueError, "positive band"):
            list(camera.gain_band_intervals(observed, 0.8, Fraction(1)))
        saturated = np.full((1, 1, 3), 255, np.uint8)
        only = list(camera.gain_band_intervals(saturated, 2, 3))
        self.assertEqual(len(only), 1)
        np.testing.assert_array_equal(only[0][3], saturated)

    def test_all_sums_and_output_codes_against_fraction_oracle(self):
        sums = np.arange(4 * 255 + 1, dtype=np.int64)
        # Each row realizes the corresponding 2x2 block sum exactly.
        rows = np.clip(sums[:, None] - 255 * np.arange(4), 0, 255).astype(np.uint8)
        codes = np.arange(256, dtype=np.uint8).reshape(-1, 1, 1).repeat(3, axis=2)
        for gain, offset in [(1, 0), (Fraction(5, 3), -25), (Fraction(-7, 2), 282),
                             (0, 148), (0, -100), (700, 3), (Fraction(10**60 + 1, 10**60), -(10**80))]:
            with self.subTest(gain=gain, offset=offset):
                camera = BlockMeanCamera(2, gain, offset)
                sharp = camera.image(rows.repeat(3, axis=0), (len(sums), 1, 3))
                truth = np.array([min(255, max(0, math.floor(Fraction(gain) * int(s) / 4
                                                                  + offset + Fraction(1, 2))))
                                  for s in sums])
                np.testing.assert_array_equal(camera.forward(sharp)[:, 0, 0], truth)
                lower, upper = camera.bounds(codes)
                self.assertEqual(lower.dtype, np.int64)
                np.testing.assert_array_equal((lower[:, 0, :1] <= sums) & (sums <= upper[:, 0, :1]),
                                              np.arange(256)[:, None] == truth)

    def test_invisible_rational_differences_at_rounding_boundary(self):
        below = BlockMeanCamera(1, Fraction(10**85 - 1, 2 * 10**85))
        above = BlockMeanCamera(1, Fraction(10**85 + 1, 2 * 10**85))
        sharp = np.ones((1, 1, 3), dtype=np.uint8)
        self.assertTrue((below.forward(sharp) == 0).all())
        self.assertTrue((above.forward(sharp) == 1).all())

    def test_positive_gain_interval_rounding_clipping_and_zero_sum(self):
        photo = np.ones((1, 1, 3), dtype=np.uint8)
        camera = BlockMeanCamera(1)
        self.assertEqual(camera.positive_gain_interval(photo, photo), (Fraction(1, 2), Fraction(3, 2)))
        self.assertEqual(camera.positive_gain_interval(0*photo, photo), (Fraction(0), Fraction(1, 2)))
        self.assertEqual(camera.positive_gain_interval(255*photo, photo), (Fraction(509, 2), None))
        self.assertIsNone(camera.positive_gain_interval(photo, 0*photo))
        shifted = BlockMeanCamera(1, offset=12)
        self.assertEqual(shifted.positive_gain_interval(12*photo, 0*photo), (Fraction(0), None))
        self.assertIsNone(shifted.positive_gain_interval(11*photo, photo))

    def test_gain_interval_matches_forward_including_exact_endpoints(self):
        rng = np.random.default_rng(788)
        denominator = 10**30
        photo = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
        photo[:2, :2] = 0
        for offset in (-52, 0, 43, 225, 310):
            for included in (Fraction(1, 19), Fraction(4, 7), Fraction(7, 2), Fraction(19)):
                with self.subTest(offset=offset, gain=included):
                    camera = BlockMeanCamera(2, included, offset)
                    observation = camera.forward(photo)
                    limit = camera.positive_gain_interval(observation, photo)
                    self.assertIsNotNone(limit)
                    low, high = limit
                    edge = Fraction(1, denominator)
                    tried = [included, edge, low-edge, low, low+edge, 3*included]
                    if high is not None:
                        tried.extend([high-edge, high, high+edge])
                    for gain in (g for g in tried if g > 0):
                        expected = gain >= low and (high is None or gain < high)
                        self.assertEqual(expected, BlockMeanCamera(2, gain, offset).contains(observation, photo))

    def test_minimum_gain_cover_keeps_half_open_intervals_distinct(self):
        intervals = [(0, 2), (1, 4), (2, 3), (3, 5), (4, None), (7, None)]
        gains = minimum_gain_cover(intervals)
        self.assertEqual(len(gains), 4)
        self.assertTrue(all(any(g>0 and g>=lo and (hi is None or g<hi) for g in gains)
                            for lo,hi in intervals))
        self.assertEqual(minimum_gain_cover([(0, None), (4, None)]), [Fraction(5)])
        self.assertEqual(minimum_gain_cover([]), [])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            minimum_gain_cover([(1, 1)])

    def test_layout_membership_and_idempotence(self):
        rng = np.random.default_rng(431)
        camera = BlockMeanCamera(3, Fraction(3, 2), -18)
        raw = rng.integers(0, 256, (6, 12, 3), dtype=np.uint8)
        obs = camera.forward(raw)
        blocks = camera.blocks(raw)
        np.testing.assert_array_equal(blocks[3], raw[:3, 3:6, 0].ravel())
        np.testing.assert_array_equal(camera.image(blocks, obs.shape), raw)
        alternative = camera.image(blocks[:, ::-1], obs.shape)
        self.assertTrue(camera.contains(obs, alternative))
        self.assertFalse(np.array_equal(raw, alternative))
        proposal = rng.integers(0, 256, raw.shape, dtype=np.uint8)
        projected = camera.project(obs, proposal)
        self.assertTrue(camera.contains(obs, projected))
        np.testing.assert_array_equal(camera.project(obs, projected), projected)
        np.testing.assert_array_equal(camera.project(obs, raw), raw)

    def test_least_squares_against_all_feasible_integer_blocks(self):
        # For the tested low observation codes the upper sum is <= 5, so every
        # feasible pixel value is <= 5; enumeration covers the full RGB8 preimage.
        all_rows = np.array(list(itertools.product(range(6), repeat=4)), dtype=np.int64)
        sums = all_rows.sum(axis=1)
        proposals = np.array(list(itertools.product(range(3), repeat=4)), dtype=np.uint8)
        shape = (len(proposals), 1, 3)
        for gain, codes in [(4, range(6)), (1, range(2))]:
            camera = BlockMeanCamera(2, gain)
            sharp = camera.image(np.repeat(proposals, 3, axis=0), shape)
            for code in codes:
                with self.subTest(gain=gain, code=code):
                    obs = np.full(shape, code, np.uint8)
                    result = camera.blocks(camera.project(obs, sharp))[::3]
                    feasible = all_rows[(2 * gain * sums + 4) // 8 == code]
                    squared = (feasible[None] - proposals[:, None].astype(np.int64)) ** 2
                    optimum = squared.sum(axis=2).min(axis=1)
                    np.testing.assert_array_equal(((result.astype(np.int64) - proposals)**2).sum(axis=1), optimum)
                    self.assertTrue(camera.contains(obs, camera.project(obs, sharp)))

    def test_saturation_balancing_and_integer_limited_camera(self):
        camera = BlockMeanCamera(2, Fraction(4), -765)
        # A required sum of 1017 from [0,255,253,251] saturates the last
        # three before the remaining deficit can be assigned to the first.
        proposal = np.tile(np.array([[0, 255, 253, 251]], dtype=np.uint8), (3, 1))
        target = np.full((1, 1, 3), 252, dtype=np.uint8)
        result = camera.blocks(camera.project(target, camera.image(proposal, target.shape)))
        np.testing.assert_array_equal(result, np.tile([252, 255, 255, 255], (3, 1)))
        camera = BlockMeanCamera(1, Fraction(2))
        impossible = np.ones((1, 1, 3), dtype=np.uint8)
        lower, upper = camera.bounds(impossible)
        self.assertTrue(np.all(lower > upper))
        self.assertFalse(camera.contains(impossible, impossible))
        with self.assertRaisesRegex(ValueError, "no RGB8 preimage"):
            camera.project(impossible, impossible)

    def test_protected_projection_minimizes_changes_only_to_unprotected_pixels(self):
        camera = BlockMeanCamera(2, 4)
        source = np.array([[[1, 2, 3], [5, 0, 1]], [[2, 5, 0], [0, 1, 5]]], np.uint8)
        observation = np.array([[[4, 3, 5]]], np.uint8)
        mask = np.array([[True, False], [False, False]])
        result = camera.project(observation, source, preserve=mask)
        np.testing.assert_array_equal(source[mask], result[mask])
        self.assertTrue(camera.contains(observation, result))
        options = np.array(list(itertools.product(range(6), repeat=3)), dtype=np.int64)
        for channel in range(3):
            valid = options[options.sum(axis=1) + source[0, 0, channel] == observation[0, 0, channel]]
            previous = source[~mask, channel].astype(np.int64)
            expected = np.square(valid - previous).sum(axis=1).min()
            self.assertEqual(np.square(result[~mask, channel] - previous).sum(), expected)
        with self.assertRaisesRegex(ValueError, "protected pixels"):
            camera.project(observation, source, preserve=np.ones(mask.shape, bool))
        with self.assertRaisesRegex(ValueError, "boolean image"):
            camera.project(observation, source, preserve=mask.astype(np.uint8))

    def test_smooth_projection_keeps_features_locked_and_replays(self):
        camera = BlockMeanCamera(4, Fraction(4, 3))
        rng = np.random.default_rng(47)
        photo = rng.integers(40, 150, (8, 12, 3), dtype=np.uint8)
        locked = np.zeros(photo.shape[:2], bool)
        locked[2:6, 3:9] = True
        attainable = photo.copy()
        attainable[~locked] += 40
        observation = camera.forward(attainable)
        projected = camera.project_smooth(observation, photo, preserve=locked)
        np.testing.assert_array_equal(projected[locked], photo[locked])
        np.testing.assert_array_equal(camera.forward(projected), observation)

    def test_smooth_projection_rejects_impossible_locked_pixels(self):
        camera = BlockMeanCamera(2)
        original = np.zeros((2, 2, 3), np.uint8)
        observed = np.full((1, 1, 3), 255, np.uint8)
        with self.assertRaisesRegex(ValueError, "protected pixels"):
            camera.project_smooth(observed, original, preserve=np.ones((2, 2), bool))

    def test_gradient_projection_smooths_the_correction_and_still_replays(self):
        camera = BlockMeanCamera(4, Fraction(5, 4))
        y, x = np.mgrid[:8, :12]
        proposal = (50+2*x+3*y)[..., None].repeat(3, axis=2).astype(np.uint8)
        initial = (proposal+np.where((x+y) % 2 == 0, 45, 5)[..., None]).astype(np.uint8)
        observation = camera.forward(initial)
        roughness = lambda d:sum(np.square(np.diff(d,axis=k)).mean() for k in (0,1))
        for smooth_repair in (False, True):
            final = camera.project_gradient(observation, proposal, initial=initial,
                                            smooth_repair=smooth_repair)
            np.testing.assert_array_equal(camera.forward(final), observation)
            before, after = (im.astype(float)-proposal for im in (initial, final))
            self.assertLess(roughness(after), .15*roughness(before))

    def test_gradient_projection_keeps_an_already_feasible_proposal(self):
        camera = BlockMeanCamera(2)
        proposal = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        np.testing.assert_array_equal(camera.project_gradient(camera.forward(proposal), proposal), proposal)
        with self.assertRaisesRegex(ValueError, "Initial image"):
            camera.project_gradient(camera.forward(proposal), proposal, initial=np.zeros_like(proposal))
        with self.assertRaisesRegex(ValueError, "float32 safe range"):
            camera.project_gradient(camera.forward(proposal), proposal, smoothness=1.e100)

    def test_gradient_projection_keeps_seed_pixels_for_a_continuous_gain_interval(self):
        camera = BlockMeanCamera(4, Fraction(3, 4))
        photo = np.broadcast_to(np.arange(124, 132, dtype=np.uint8)[None,:,None], (8, 8, 3)).copy()
        observation = camera.forward(photo)
        locked = np.zeros((8, 8), dtype=bool)
        locked[3:5, 3:5] = True
        left, right, lower, upper = next(camera.gain_band_intervals(
            observation, camera.gain, Fraction(4, 5), anchor=photo, preserve=locked))
        seed = camera.project_smooth_sum_intervals(photo, lower, upper, preserve=locked)
        proposed = np.clip(photo.astype(np.int16)-15, 0, 255).astype(np.uint8)
        result = camera.project_gradient_sum_intervals(proposed, lower, upper, initial=seed, preserve=locked)
        np.testing.assert_array_equal(result[locked], seed[locked])
        for gain in (left, (left+right)/2):
            np.testing.assert_array_equal(BlockMeanCamera(4, gain).forward(result), observation)
        valid = camera.positive_gain_interval(observation, result)
        self.assertLessEqual(valid[0], left)
        self.assertGreaterEqual(valid[1], right)

    def test_protected_projection_with_multiple_blocks_and_negative_gain(self):
        rng = np.random.default_rng(99)
        camera = BlockMeanCamera(3, Fraction(-4, 3), 250)
        raw = rng.integers(0, 256, (6, 12, 3), dtype=np.uint8)
        fixed = rng.random(raw.shape[:2]) < .6
        proposal = rng.integers(0, 256, raw.shape, dtype=np.uint8)
        proposal[fixed] = raw[fixed]
        observation = camera.forward(raw)
        result = camera.project(observation, proposal, preserve=fixed)
        np.testing.assert_array_equal(raw[fixed], result[fixed])
        self.assertTrue(camera.contains(observation, result))

    def test_matching_sums_preserves_simultaneous_exposures_and_locked_pixels(self):
        rng = np.random.default_rng(602)
        anchor = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
        preserve = rng.random(anchor.shape[:2]) < .4
        proposal = rng.integers(0, 256, anchor.shape, dtype=np.uint8)
        proposal[preserve] = anchor[preserve]
        camera = BlockMeanCamera(2, Fraction(1, 64))
        result = camera.project_matching_sums(proposal, anchor, preserve=preserve)
        np.testing.assert_array_equal(result[preserve], proposal[preserve])
        np.testing.assert_array_equal(camera.blocks(result).sum(axis=1), camera.blocks(anchor).sum(axis=1))
        for gain, offset in ((Fraction(1, 64), 0), (Fraction(4, 3), 21), (Fraction(-2, 5), 80)):
            with self.subTest(gain=gain, offset=offset):
                sensor = BlockMeanCamera(2, gain, offset)
                np.testing.assert_array_equal(sensor.forward(result), sensor.forward(anchor))

    def test_matching_sums_uses_least_squared_integer_change(self):
        camera = BlockMeanCamera(2, Fraction(1, 64))
        proposal = np.array([[[4, 1, 0], [5, 2, 3]], [[1, 6, 3], [2, 1, 2]]], np.uint8)
        anchor = np.array([[[4, 1, 0], [2, 1, 2]], [[2, 1, 2], [2, 2, 2]]], np.uint8)
        preserve = np.array([[True, False], [False, False]])
        out = camera.project_matching_sums(proposal, anchor, preserve=preserve)
        options = np.array(list(itertools.product(range(7), repeat=3)), dtype=np.int64)
        for channel in range(3):
            target = anchor[~preserve, channel].sum()
            feasible = options[options.sum(axis=1) == target]
            costs = np.square(feasible-proposal[~preserve, channel]).sum(axis=1)
            self.assertEqual(np.square(out[~preserve, channel].astype(np.int64)-proposal[~preserve, channel]).sum(),
                             costs.min())
        with self.assertRaisesRegex(ValueError, "protected pixels"):
            camera.project_matching_sums(proposal, anchor, preserve=np.ones((2, 2), dtype=bool))

    def test_protected_low_gain_interval_retains_exact_rounding_boundaries(self):
        camera = BlockMeanCamera(2)
        photo = np.full((2, 2, 3), 1, np.uint8)
        locked = np.array([[True, True], [True, False]])
        observation = np.full((1, 1, 3), 1, np.uint8)
        low, high = camera.protected_low_gain_interval(observation, photo, locked)
        self.assertEqual((low, high), (Fraction(1, 129), Fraction(2)))
        for gain, possible in [(low-Fraction(1, 100000), False), (low, True), (Fraction(1), True),
                               (high-Fraction(1, 100000), True), (high, False)]:
            with self.subTest(gain=gain):
                replay = BlockMeanCamera(2, gain)
                if possible:
                    output = replay.project(observation, photo, preserve=locked)
                    self.assertTrue(replay.contains(observation, output))
                    np.testing.assert_array_equal(output[locked], photo[locked])
                else:
                    with self.assertRaisesRegex(ValueError, "protected pixels"):
                        replay.project(observation, photo, preserve=locked)

    def test_smooth_projection_feathers_color_changes_while_preserving_replay(self):
        camera = BlockMeanCamera(4)
        photo = np.full((8, 8, 3), 80, np.uint8)
        observation = np.full((2, 2, 3), 138, np.uint8)
        locked = np.zeros((8, 8), dtype=bool)
        locked[3:5, 3:5] = True
        expected = camera.project_smooth(observation, photo, preserve=locked)
        result = camera.project_smooth(observation, photo, preserve=locked, feather=3.)
        self.assertFalse(np.array_equal(result, expected))
        np.testing.assert_array_equal(result[locked], photo[locked])
        np.testing.assert_array_equal(camera.forward(result), observation)
        with self.assertRaisesRegex(ValueError, "positive feather radius"):
            camera.project_smooth(observation, photo, preserve=locked, feather=0.)
        with self.assertRaisesRegex(ValueError, "preserve mask"):
            camera.project_smooth(observation, photo, feather=3.)

    def test_protected_low_gain_interval_matches_integer_sum_oracle(self):
        photo = np.array([[[0, 11, 250], [80, 201, 7]], [[116, 143, 91], [19, 28, 39]]], np.uint8)
        for offset in (-21, 0, 20, 254, 300):
            camera = BlockMeanCamera(2, offset=offset)
            for locked in (np.ones((2, 2), bool), np.zeros((2, 2), bool), np.eye(2, dtype=bool)):
                minimum = photo[locked].sum(axis=0, dtype=np.int64)
                maximum = minimum+255*np.count_nonzero(~locked)
                sums = np.arange(1021)
                editable = (sums[:, None] >= minimum) & (sums[:, None] <= maximum)
                known = camera.forward(photo)
                observations = [known, np.zeros_like(known), np.full_like(known, 255),
                                np.clip(known.astype(np.int16)+np.array([0,1,-1]),0,255).astype(np.uint8)]
                for observation in observations:
                    limit = camera.protected_low_gain_interval(observation, photo, locked)
                    gains = {Fraction(1, 17), Fraction(1), Fraction(7, 3), Fraction(3999, 1000)}
                    if limit:
                        low, high = limit
                        gains.update((low, high, (low+high)/2, low-Fraction(1, 10**9), high-Fraction(1, 10**9)))
                    for gain in sorted(g for g in gains if 0 < g < 4):
                        with self.subTest(offset=offset, mask=locked.tolist(), levels=observation.tolist(), gain=gain):
                            codes = np.clip((2*gain.numerator*sums + (2*offset+1)*4*gain.denominator)
                                            // (8*gain.denominator),0,255)
                            possible = bool(np.all(np.any(editable & (codes[:, None] == observation.ravel()),axis=0)))
                            self.assertEqual(possible, limit is not None and limit[0] <= gain < limit[1])

    def test_invalid_dimensions_types_and_overflow(self):
        for args in [(0,), (True,), (10**15,), (1, .7), (1, 1, .5)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                BlockMeanCamera(*args)
        cam = BlockMeanCamera(2)
        for bad in [np.zeros((2, 3), dtype=np.uint8), np.zeros((3, 3, 3), dtype=np.uint8),
                    np.zeros((2, 2, 3), dtype=float)]:
            with self.assertRaises(ValueError):
                cam.forward(bad)
        obs = np.zeros((1, 1, 3), dtype=np.uint8)
        self.assertFalse(cam.contains(obs, obs))
        with self.assertRaises(ValueError):
            cam.project(obs, obs)
        with self.assertRaises(ValueError):
            cam.image(np.full((3, 4), 300), obs.shape)


if __name__ == "__main__":
    unittest.main()

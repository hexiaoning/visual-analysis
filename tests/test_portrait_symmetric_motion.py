import unittest
from unittest.mock import patch

import numpy as np
import portrait_symmetric_motion as motion


class SymmetricMotion(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 128, np.uint8)
        self.phases = [np.full_like(self.raw, i) for i in (240, 166, 85, 10)]

    def test_exact_mean_even_at_saturation(self):
        self.raw[0] = (0, 1, 255)
        for a, b in motion.opposing_views(self.raw, self.phases):
            np.testing.assert_array_equal(a.astype(int)+b, 2*self.raw.astype(int))
            self.assertEqual(a.dtype, np.uint8)
            self.assertGreater(a[200, 200, 0], b[200, 200, 0])

    def test_reverse_swaps_directions(self):
        normal = motion.opposing_views(self.raw, self.phases)
        reverse = motion.opposing_views(self.raw, self.phases[::-1])
        for (a, b), (c, d) in zip(normal, reverse, strict=True):
            np.testing.assert_array_equal(a, d)
            np.testing.assert_array_equal(b, c)

    def test_duplicate_and_multiview_fallback(self):
        for selected in ([], [self.raw], self.phases):
            self.assertIs(motion.propose(self.raw, [self.raw]*4, selected), selected)

    def test_bidirectional_gate(self):
        with patch.object(motion, 'different', side_effect=[True, False, True, True]):
            pair = motion.propose(self.raw, self.phases, [self.raw])
        self.assertEqual(len(pair), 2)
        np.testing.assert_array_equal(pair[0], list(motion.opposing_views(self.raw, self.phases))[1][0])

    def test_invalid_phase_inputs(self):
        for bad in (self.phases[:3], [self.raw]*3+[self.raw[:50]]):
            with self.assertRaises(ValueError):
                list(motion.opposing_views(self.raw, bad))

    def test_curved_replay_saturated_channels_and_reversal(self):
        self.raw[::2] = (0, 254, 255)
        a, b, c = motion.curved_exposure(self.raw, self.phases)
        np.testing.assert_array_equal(a.astype(int)+2*b.astype(int)+c, 4*self.raw.astype(int))
        self.assertFalse(np.array_equal(b, self.raw))
        for actual, expected in zip(motion.curved_exposure(self.raw, self.phases[::-1]),
                                    (c, b, a), strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_curved_rejects_one_sided_difference_and_preserves_sets(self):
        self.assertIs(motion.propose_curved(self.raw, self.phases, self.phases), self.phases)
        with patch.object(motion, 'different', side_effect=[True, False, True, True]):
            got = motion.propose_curved(self.raw, self.phases, [self.raw])
        np.testing.assert_array_equal(got, next(motion.opposing_views(self.raw, self.phases)))

    def test_curved_validation_and_identical_input(self):
        with self.assertRaises(ValueError):
            motion.curved_exposure(self.raw, self.phases[:-1])
        single = [self.raw]
        self.assertIs(motion.propose_curved(self.raw, [self.raw]*4, single), single)

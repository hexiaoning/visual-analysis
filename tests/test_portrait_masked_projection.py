from unittest import TestCase

import numpy as np

from portrait_masked_projection import propose


class MaskedProjectionTest(TestCase):
    def test_neighbor_compensation_preserves_a_moved_contour(self):
        shutter = np.array([[0.8, 0.2, 0.0], [0.2, 0.6, 0.2], [0.0, 0.2, 0.8]], dtype=np.float32)
        guess = np.repeat(np.array([100, 104, 118], np.uint8).reshape(1, 3, 1), 3, axis=2)
        source = guess.copy()
        source[0, 1] = 138

        def forward(image):
            return (shutter @ image[0])[None, ...]

        def adjoint(image):
            return (shutter.T @ image[0])[None, ...]

        observed = np.uint8(np.rint(forward(source.astype(np.float32))))
        mobility = np.array([0.0, 1.0, 0.0], dtype=np.float32).reshape(1, 3, 1)
        peak, rms = 2 / 255, 1.4 / 255
        proposal = propose(guess, observed, mobility, forward, adjoint, 1.0, peak=peak, rms=rms)
        self.assertIsNotNone(proposal)
        np.testing.assert_array_equal(proposal[:, (0, 2)], guess[:, (0, 2)])
        self.assertGreater(int(proposal[0, 1, 0]), 130)
        residual = forward(np.float32(proposal) / 255) - np.float32(observed) / 255
        self.assertLessEqual(float(np.abs(residual).max()), peak)
        self.assertLessEqual(float(np.sqrt(np.mean(residual ** 2))), rms)

    def test_pinned_pixels_cannot_be_replaced_to_fake_replay(self):
        guess = np.full((3, 3, 3), 22, np.uint8)
        observed = np.full((3, 3, 3), 101, np.uint8)
        unchanged = lambda x: x
        self.assertIsNone(propose(guess, observed, 0.0, unchanged, unchanged, 1.0, peak=.02, rms=.01, steps=8))
        proposal = propose(observed, observed, 0.0, unchanged, unchanged, 1.0, peak=.02, rms=.01, steps=0)
        np.testing.assert_array_equal(proposal, observed)

    def test_partial_contour_bounds_survive_rgb8_encoding(self):
        guess = np.array([[[170, 60, 130]]], np.uint8)
        observed = np.array([[[130, 100, 130]]], np.uint8)
        lo = np.array([[[131, 0, 0]]], np.uint8)
        hi = np.array([[[255, 99, 255]]], np.uint8)

        def identity(value):
            return value

        proposal = propose(guess, observed, 1.0, identity, identity, 1.0,
                           peak=2 / 255, rms=1.25 / 255, limits=(lo, hi))
        self.assertIsNotNone(proposal)
        self.assertTrue(np.all((proposal >= lo) & (proposal <= hi)))
        self.assertIsNone(propose(guess, observed, 1.0, identity, identity, 1.0,
                                  peak=.8 / 255, rms=.7 / 255, limits=(lo, hi)))

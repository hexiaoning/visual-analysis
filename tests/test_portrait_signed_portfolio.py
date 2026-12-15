import itertools
import unittest

import cv2
import numpy as np

from portrait_signed_portfolio import signed_stream


class SignedPortfolioTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(37)
        self.center = rng.integers(40, 210, (12, 12, 3), dtype=np.uint8)
        self.basis = rng.integers(-3, 4, (5, *self.center.shape), dtype=np.int8)
        self.mask = rng.random((12, 12))

    def stream(self, accept=lambda photo: True, samples=32):
        return list(signed_stream(self.center, self.basis, {"eyes": self.mask}, accept, samples))

    def test_ternary_support_matches_exhaustive(self):
        rows = self.stream(samples=0)
        self.assertEqual(rows[0][0], "unchanged")
        offsets = (cv2.Sobel(self.center, cv2.CV_16S, 1, 0),
                   cv2.Sobel(self.center, cv2.CV_16S, 0, 1),
                   8 * (self.center.astype(int) - cv2.GaussianBlur(self.center, (0, 0), 1.)))
        all_coeffs = np.array(list(itertools.product((-1, 0, 1), repeat=5)))
        selected = np.stack([r[1] for r in rows])
        for stencil in offsets:
            weights = np.rint(self.mask[..., None] * stencil).astype(np.int64)
            objective = (weights * self.basis).sum(axis=(1, 2, 3))
            for sign in (-1, 1):
                self.assertEqual((sign * selected @ objective).max(),
                                 (sign * all_coeffs @ objective).max())

    def test_replay_filter_and_repeatable_prefix(self):
        def check(pic):
            if np.abs(pic.astype(int) - self.center).max() <= 13:
                return "verified"
            return None
        rows = self.stream(check, 17)
        self.assertGreater(len(rows), 1)
        codes = [r[2].tobytes() for r in rows]
        self.assertEqual(len(codes), len(set(codes)))
        self.assertEqual(codes, [r[2].tobytes() for r in self.stream(check, 64)][:len(rows)])
        for _, coeff, pic, proof in rows:
            np.testing.assert_array_equal(pic, self.center + np.tensordot(coeff, self.basis, 1))
            self.assertEqual(check(pic), "verified")
            self.assertEqual(proof, "verified")

    def test_codes_never_wrap_and_duplicate_photos_are_not_rechecked(self):
        self.center.fill(0)
        self.basis.fill(0)
        self.basis[0, 0, 0, 0] = 127
        seen = []
        def check(pic):
            seen.append(pic.tobytes())
            return True
        rows = self.stream(check, 128)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual({int(pic[0, 0, 0]) for _, _, pic, _ in rows}, {0, 127, 254})

    def test_invalid_inputs_and_failed_center(self):
        with self.assertRaises(ValueError):
            self.stream(lambda pic: None)
        with self.assertRaises(ValueError):
            self.stream(samples=-1)
        self.mask[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.stream()

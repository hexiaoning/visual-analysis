import unittest

import numpy as np

import portrait_token_contrast as tokens


class TokenContrastTests(unittest.TestCase):
    def setUp(self):
        self.p = np.tile([.45, .27, .24, .04], (1, 256, 1))

    def test_no_disagreement_does_not_invent_variants(self):
        a, b, c = tokens.modes(self.p, self.p.copy())
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)

    def test_agreement_and_contrast_take_opposite_directions(self):
        q = np.tile([.25, .68, .03, .04], (1, 256, 1))
        q[:, ::2] = self.p[:, ::2]
        a, b, c = tokens.modes(self.p, q)
        for ids, odd in zip((a, b, c), (0, 1, 2)):
            self.assertEqual(ids.shape, (1, 256))
            self.assertTrue((ids[:, ::2] == 0).all())
            self.assertTrue((ids[:, 1::2] == odd).all())

    def test_low_support_tokens_are_excluded_even_for_extreme_ratios(self):
        for q in ([0., 0., 0., 1.], [1., 0., 0., 0.]):
            for ids in tokens.modes(self.p, np.tile(q, (1, 256, 1))):
                self.assertTrue((ids < 3).all())

    def test_reject_malformed_scores(self):
        for q in (self.p[:, 1:], self.p[..., :-1], self.p*2, self.p*np.nan, -self.p):
            with self.assertRaises(ValueError):
                list(tokens.modes(self.p, q))

    def test_render_only_uses_preview_features_and_observed_block_means(self):
        raw = np.random.default_rng(104).integers(48, 208, (32, 32, 3), dtype=np.uint8)
        preview = np.repeat(np.repeat(raw, 16, 0), 16, 1)
        center = preview.copy()
        calls = []

        def encode(pic):
            calls.append(pic)
            return self.p, pic

        def decode(ids, features):
            self.assertIs(features[0], preview)
            return preview + 7

        result = list(tokens.render(raw, preview, center, encode, decode))
        self.assertEqual(len(result), 3)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1], center)
        for pic, cost in result:
            self.assertEqual(cost, 7.)
            means = pic.reshape(32, 16, 32, 16, 3).mean((1, 3))
            np.testing.assert_array_equal(np.floor(means+.5), raw)

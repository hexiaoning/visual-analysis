import unittest

import cv2
import numpy as np

from portrait_expression_atlas_1136 import Atlas, refine
from portrait_feature_fidelity_1051 import camera_for
from portrait_registration_audit_1136 import local_errors, shift_to_reference


class AtlasTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1136)
        self.patches = rng.integers(0, 255, (9, 320, 320), dtype='uint8')
        self.obs = rng.integers(60, 188, (32, 32, 3), dtype='uint8')
        self.prior = cv2.resize(self.obs, (512, 512), interpolation=cv2.INTER_CUBIC)

    def test_replay(self):
        atlas = Atlas(self.patches)
        for n in (32, 64):
            obs = cv2.resize(self.obs, (n, n))
            bank, modes = atlas.generate(obs, self.prior)
            np.testing.assert_array_equal(modes, atlas.modes(obs))
            for col in modes.T:
                self.assertEqual(len(set(col)), 3)
            updated = refine(obs, bank, lambda x: x)
            for x in [*bank, *updated]:
                np.testing.assert_array_equal(camera_for(obs).forward(x), obs)

    def test_registration(self):
        shifted = np.roll(self.prior, (-3, 4), axis=(0, 1))
        aligned, shift = shift_to_reference(shifted, self.prior)
        self.assertEqual(shift, (-4, 3))
        self.assertEqual(max(local_errors(aligned, self.prior)), 0.)
        flat = np.zeros_like(aligned)
        self.assertEqual(shift_to_reference(flat, flat)[1], (0, 0))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Atlas(self.patches[:3])
        with self.assertRaises(ValueError):
            Atlas(self.patches).modes(self.obs[:20])
        with self.assertRaises(ValueError):
            refine(self.obs, np.zeros((4, 512, 512, 3), 'uint8'), lambda x: x)
        with self.assertRaises(ValueError):
            shift_to_reference(self.obs, self.prior)

    def test_rank(self):
        from portrait_expression_atlas_1136 import ranked
        def row(v):
            return dict(clear=True, detector=.6, eye=v, train=v)
        report = dict(rows=[row(.99), row(.986), row(.90)], links=[], ids=[0])
        self.assertEqual(ranked(report, 64, [1., 2., 4.]), [1])
        self.assertEqual(ranked(report, 32, [1., 2., 4.]), [0])
        report['rows'][1]['clear'] = False
        self.assertEqual(ranked(report, 64, [1., 2., 4.]), [0])

    def test_ratings(self):
        from portrait_ratings_1136 import summarize
        mapping = [dict(row=i, selected=[1], order=[4, 3, 2, 1, 0]) for i in range(24)]
        review = dict(version=1136, answers=[[3, 4], [-1], [0]]+[[]]*21)
        self.assertEqual(summarize(mapping, review)['totals'],
                         dict(rated=3, none=1, distractor=1, anchor=1, selected=1, pool=1))
        review['answers'][0] = [-1, 3]
        with self.assertRaises(ValueError):
            summarize(mapping, review)
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_conditional_features as features
import portrait_shared_appearance as shared


class ConditionalFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7021)
        cls.base = cv2.resize(rng.integers(40, 210, (48, 48, 3), dtype=np.uint8),
                              (512, 512), interpolation=cv2.INTER_CUBIC)
        cls.prior = cv2.GaussianBlur(cls.base, (0, 0), 2.5)

    def test_unsupported_mouth_prevents_lower_face_transfer(self):
        prior = self.base.copy()
        prior[320:440] = 255 - prior[320:440]
        names = [key for key, _ in features.regions(self.base, prior)]
        self.assertEqual(names, ['eyes'])

    def test_no_changes_outside_region(self):
        options = list(features.options(self.base, self.prior))
        self.assertEqual(len(options), 12)
        for key, amount, pic in options:
            self.assertIn(amount, (.15, .45, .75))
            self.assertEqual(pic.dtype, np.uint8)
            np.testing.assert_array_equal(pic[:96], self.base[:96])
            if key == 'eyes':
                np.testing.assert_array_equal(pic[305:], self.base[305:])

    def test_generated_only_does_not_create_a_filtered_parent(self):
        rows = [(0, self.prior, {})]
        self.assertIs(features.expand(self.base, rows), rows)
        self.assertEqual(features.expand(self.base, []), [])

    def test_no_duplicate_paths(self):
        rows = [(-1, self.base, {}), (0, self.base, {}), (0, self.base, {})]
        with self.assertRaises(ValueError):
            features.expand(self.base, rows)

    def test_identical_proposal_produces_no_extra_candidate(self):
        rows = [(-1, self.base, {}), (2, self.base, {})]
        self.assertIs(features.expand(self.base, rows), rows)

    def test_choose_best_nonconflicting_group_with_anchor(self):
        data = {-1: dict(min=.5, correlation=.5), 1: dict(min=.6, correlation=.6),
                2: dict(min=.65, correlation=.65), 5: dict(min=.8, correlation=.9)}
        signs = {k:k for k in data}
        with patch.object(features, 'separated', side_effect=lambda a,b: (a,b) != (1,5)):
            self.assertEqual(features._best_group(data, signs), (-1, 2, 5))
        with patch.object(features, 'separated', side_effect=lambda a,b: a != -1):
            self.assertEqual(features._best_group(data, signs), (-1,))

    def test_report_marks_local_regions(self):
        stats = dict(region='eyes', local=dict(left=1., right=1., nose=1., mouth=1.), mean=1.)
        with patch.object(shared, 'propose', return_value=[]), patch.object(
                features, 'expand', return_value=[(4, self.base, stats)]) as expand:
            report = shared.compose(self.base, [self.prior], localized=True)
            expand.assert_called_once()
        self.assertEqual(report['rows'][0]['region'], 'eyes')
        self.assertEqual(report['rows'][0]['route'], [4])

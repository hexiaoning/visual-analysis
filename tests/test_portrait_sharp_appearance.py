import unittest
from unittest.mock import patch

import numpy as np

import portrait_full_candidates as cli
import portrait_sharp_appearance as sharp


class SharpAppearance(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 120, np.uint8)
        self.metric = dict(mean=.97, min=.88, correlation=.93, mid=.69,
                           detail=4., pre_detail=3., noise=1.)

    def test_weak_region_noise_or_low_detail_veto(self):
        self.assertTrue(sharp.acceptable(self.metric))
        for key, value in [('noise', 2.), ('min', .74), ('mean', .89), ('pre_detail', .9),
                           ('pre_detail', 8.), ('mid', .5), ('correlation', .89)]:
            with self.subTest(key=key):
                self.assertFalse(sharp.acceptable(dict(self.metric, **{key: value})))

    def test_flat_prior_does_not_create_texture(self):
        actual = sharp.transfer(self.raw, self.raw+40, 9.)
        np.testing.assert_array_equal(actual, self.raw)

    def test_bad_input_rejected_before_generation(self):
        with self.assertRaises(ValueError):
            sharp.proposals(self.raw[:90], None, None)

    def test_do_not_force_candidate(self):
        with patch.object(sharp.anchor, 'measurements', return_value={80: dict(self.metric, min=.7)}):
            self.assertEqual(sharp.select(self.raw, {80: self.raw}, None), [])

    def test_duplicate_measured_against_original_only_once(self):
        pics = {81: self.raw+2, 80: self.raw+2}
        metrics = dict.fromkeys(pics, self.metric)
        with patch.object(sharp.anchor, 'measurements', return_value=metrics) as measure:
            rows = sharp.select(self.raw, pics, None)
            measure.assert_called_once_with(self.raw, pics)
        self.assertEqual([i for i, _, _ in rows], [80])
        self.assertNotIn('distinction', rows[0][2])

    def test_prefer_stable_change_and_check_both_orders(self):
        pics = {i: self.raw+i for i in (80, 81, 82)}
        with patch.object(sharp.anchor, 'measurements', return_value=dict.fromkeys(pics, self.metric)), \
                patch.object(sharp, '_visible_subset', side_effect=lambda rows: rows), \
                patch.object(sharp.opening, 'measure', return_value={}) as measure, \
                patch.object(sharp.opening, 'change', side_effect=['mouth', None, 'eye']), \
                patch.object(sharp, 'different', side_effect=[True, False, True, True, True, True]):
            rows = sharp.select(self.raw, pics, None)
        self.assertEqual(measure.call_count, 3)
        self.assertEqual([(i, m['distinction']) for i, _, m in rows], [(81, 'eye'), (82, 'eye')])
        self.assertNotIn('distinction', self.metric)

    def test_separate_from_other_modes(self):
        for option in ('grid_views', 'motion_only', 'motion_model'):
            with self.assertRaises(ValueError):
                cli.predict(self.raw, None, None, sharp_portraits=True, **{option: True})

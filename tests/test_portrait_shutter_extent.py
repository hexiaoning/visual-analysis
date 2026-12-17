import unittest
from unittest.mock import patch

import numpy as np

import portrait_shutter_extent as extent
import portrait_shutter_path as shutter


class ShutterExtentTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((512, 512, 3), 120, np.uint8)
        self.views = [np.full_like(self.image, x) for x in (90, 110, 130, 150)]
        self.rows = [(2, self.image, {})]

    def test_does_not_invent_first_hypothesis(self):
        self.assertEqual(extent.supplement(self.image, self.views, []), [])

    def test_near_duplicates_do_not_reach_assessment(self):
        with patch.object(extent.detail, 'assess') as assess:
            rows = extent.supplement(self.image, self.views, self.rows)
            assess.assert_not_called()
            self.assertEqual(rows, self.rows)

    def test_exposure_center_and_existing_appearances_survive(self):
        with patch.object(extent.detail, 'different', return_value=True), \
                patch.object(extent.detail, 'recover', side_effect=lambda x, y: x), \
                patch.object(extent.detail, 'assess', side_effect=lambda *args: {}):
            rows = extent.supplement(self.image, self.views, self.rows)
        self.assertEqual([i for i, _, _ in rows], [2, 60, 63])
        self.assertIs(rows[0], self.rows[0])
        self.assertEqual(len(self.rows), 1)
        for i, pic, record in rows[1:]:
            self.assertEqual(record['spread_factor'], .78)
            np.testing.assert_array_equal(record['exposure'], self.image)
            self.assertFalse(np.array_equal(pic, self.views[i-60]))

    def test_try_wider_extent_only_for_unfilled_endpoints(self):
        def accept(raw, seq, end, pic, original):
            return {} if end == 0 and pic[0, 0, 0] < 90 else None
        with patch.object(extent.detail, 'different', return_value=True), \
                patch.object(extent.detail, 'recover', side_effect=lambda x, y: x), \
                patch.object(extent.detail, 'assess', side_effect=accept):
            rows = extent.supplement(self.image, self.views, self.rows)
        self.assertEqual([i for i, _, _ in rows], [2, 60])
        self.assertEqual(rows[-1][2]['spread_factor'], 1.35)

    def test_mutually_distinct_and_limit(self):
        with patch.object(extent.detail, 'different', side_effect=lambda a, b: a is self.image), \
                patch.object(extent.detail, 'assess', side_effect=lambda *args: {}):
            self.assertEqual(extent.supplement(self.image, self.views, self.rows), self.rows)
        with patch.object(extent.detail, 'different', return_value=True), \
                patch.object(extent.detail, 'assess', side_effect=lambda *args: {}):
            rows = extent.supplement(self.image, self.views, self.rows*3)
            self.assertEqual(len(rows), 4)

    def test_opt_in_only(self):
        with patch('portrait_exposure_states.runner', return_value=(None, ['CPU'])), \
                patch.object(shutter, 'proposals', return_value=self.views), \
                patch.object(shutter, 'select', return_value=self.rows), \
                patch.object(extent, 'supplement', return_value=self.rows) as extra:
            shutter.predict(self.image, 'm')
            extra.assert_not_called()
            shutter.predict(self.image, 'm', explore_shutter=True)
            extra.assert_called_once_with(self.image, self.views, self.rows)

import unittest
from unittest.mock import patch

import numpy as np

import portrait_grid_views as grid


class GridViews(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((512, 512))
        self.base = np.repeat((96+x//8)[..., None], 3, axis=2).astype(np.uint8)
        self.pic = self.base.copy()
        self.pic[:, ::4] += 50
        self.pic[:, 2::4] -= 50
        self.old = [(20, self.base, dict(pre_detail=3.))]
        self.metrics = dict(mean=.96, min=.91, mid=.88, pre_detail=3., noise=1., correlation=.94)

    def test_suppresses_grid_preserving_tone(self):
        before = self.pic.copy()
        out = grid.filter_grid(self.pic)
        np.testing.assert_array_equal(before, self.pic)
        self.assertLess(np.abs(out.astype(float)-self.base).mean(), 4.)
        self.assertLess(abs(out.mean()-self.base.mean()), .3)

    def test_preserves_smooth_input(self):
        np.testing.assert_array_equal(grid.filter_grid(self.base), self.base)

    def test_glare(self):
        self.base[205:229, 166:190] = 255
        out = grid.prepare(self.base)
        self.assertLess(int(out[216, 176, 0])-int(out[216, 150, 0]), 30)

    def test_skips_unneeded_decodes(self):
        for img, rows in ((self.base, self.old), (self.pic, []), (self.pic, self.old*4)):
            self.assertIs(grid.supplement(img, None, None, rows), rows)

    def attempt(self, different=True, **updates):
        with patch.object(grid, 'proposal', return_value=self.base), \
                patch('portrait_full_anchor.measurements', return_value={29: dict(self.metrics, **updates)}) as measure, \
                patch('portrait_shutter_detail.different', return_value=different):
            rows = grid.supplement(self.pic, None, None, self.old)
            self.assertIs(measure.call_args.args[0], self.pic)
            return rows

    def test_append_preserves_previous(self):
        rows = self.attempt()
        self.assertEqual([r[0] for r in rows], [20, 29])
        self.assertIs(rows[0], self.old[0])
        self.assertEqual(len(self.old), 1)
        self.assertIs(grid.supplement(self.pic, None, None, rows), rows)

    def test_no_duplicates(self):
        self.assertIs(self.attempt(False), self.old)

    def test_rejects_inconsistent_or_soft(self):
        for degraded in [dict(mid=.77), dict(correlation=.8), dict(min=.71), dict(noise=2.), dict(pre_detail=2.2)]:
            with self.subTest(degraded=degraded):
                self.assertIs(self.attempt(**degraded), self.old)

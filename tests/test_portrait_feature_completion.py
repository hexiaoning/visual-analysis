import unittest
from unittest.mock import patch

import numpy as np

import portrait_appearance_screen as screen
import portrait_feature_completion as completion
import portrait_motion_candidates as entry


class CompletionTests(unittest.TestCase):
    def test_missing_cells(self):
        gap = np.ones((3, 2, 2))-np.eye(2)
        rows = completion.recipes(gap)
        self.assertEqual(len(set(rows)), 6)
        self.assertTrue(all(len(set(r)) == 2 for r in rows))
        self.assertEqual(completion.recipes(gap, 2), rows[:2])
        self.assertEqual(completion.recipes(gap*0), [])
        gap[1] = 0
        self.assertEqual(len(completion.recipes(gap)), 2)

    def test_reject_bad_tables(self):
        for g in [np.zeros((3, 4, 5)), np.ones((3, 2, 2)),
                  np.full((3, 2, 2), np.nan), np.zeros((3, 10, 10))]:
            with self.assertRaises(ValueError):
                completion.recipes(g)

    def test_seams_and_order(self):
        imgs = [np.full((512, 512, 3), x, np.uint8) for x in (30, 90, 200)]
        mixed = completion.assemble(imgs, (2, 1, 0))
        self.assertTrue((mixed[:257] == 200).all())
        self.assertTrue((mixed[286:318] == 90).all())
        self.assertTrue((mixed[347:] == 30).all())
        self.assertTrue((np.diff(mixed.astype(int), axis=0) <= 0).all())
        np.testing.assert_array_equal(imgs[2], np.full_like(mixed, 200))

    def test_replays_and_rejected_parent(self):
        for side in [16, 32]:
            x = np.full((side, side, 3), 125, np.uint8)
            pics = [np.full((512, 512, 3), 125, np.uint8)]
            for scale in [8, 20]:
                p = pics[0].copy()
                p.reshape(64, 8, 512, 3)[:, :4] += scale
                p.reshape(64, 8, 512, 3)[:, 4:] -= scale
                pics.append(p)
            rows = list(completion.proposals(x, pics, [3., 2., 8.]))
            self.assertTrue(rows)
            for image, error, parents in rows:
                self.assertNotIn(2, parents)
                self.assertLessEqual(error**2, 18.)
                k = 512//side
                avg = image.reshape(side, k, side, k, 3).mean(axis=(1, 3))
                np.testing.assert_array_equal(np.floor(avg+.5), x)
            self.assertFalse(list(completion.proposals(x, pics, [1., 2., 8.])))
            with self.assertRaises(ValueError):
                list(completion.proposals(x+1, pics, [1., 1., 1.]))

    def test_fixed_screen_members(self):
        raw = np.full((512, 512, 3), 110, np.uint8)
        metric = dict(mean=.9, correlation=.95)
        first = (1, raw, metric)
        with patch.object(screen.style, 'screen_input', return_value=raw[::16, ::16]), \
                patch.object(screen.shared, '_guidance', return_value=(raw, None)), \
                patch.object(screen.shared, 'supported', return_value=True), \
                patch.object(screen.shared, 'measure', return_value=metric), \
                patch.object(screen.light, 'register', return_value=raw), \
                patch.object(screen.light, 'present', return_value=raw), \
                patch.object(screen.adapter, 'guard', return_value=raw), \
                patch.object(screen.atlas, 'select', side_effect=[[first], []]) as choose, \
                patch.object(completion, 'proposals', return_value=[(raw, .8, (0, 1, 0))]):
            selected = screen.select(raw, [raw]*2, [1., 1.], object(), complete_features=True)
            self.assertEqual(selected, [first])
            _, fixed, options, _, limit, _ = choose.call_args.args
            self.assertEqual((fixed, list(options), limit), ((1,), [10], 3))

    def test_requires_anatomy(self):
        with self.assertRaises(ValueError):
            screen.predict(None, None, None, None, None, complete_features=True)
        with self.assertRaises(ValueError):
            entry.predict(None, None, None, None, complete_features=True)
        with self.assertRaises(ValueError):
            entry.predict(None, None, None, None, mode='anatomy', complete_features=True,
                          replace_center=True)

import unittest
from unittest.mock import patch
import numpy as np
import portrait_part_assignment_1025 as m


class SetPrediction(unittest.TestCase):
    def test_permutation(self):
        x = np.random.default_rng(5).normal(size=(4, 512, 512)).astype('f')
        np.testing.assert_array_equal(m.align_slots(x, x[[3, 0, 2, 1]]), x)
        with self.assertRaises(ValueError):
            m.align_slots(x, x[:3])

    def test_identical_observation(self):
        def model(items):
            return [np.zeros((1, 4, *items[0].shape[2:]), 'f')]
        x = np.full((512, 512, 3), 112, 'uint8')
        pics = m.render(x, x, [model, model])
        self.assertEqual(len(pics), 4)
        for p in pics:
            np.testing.assert_array_equal(x, p)
        with self.assertRaises(ValueError):
            m.render(x[:400], x, [model, model])

    def test_replay_guard(self):
        r = dict(eligible=[0, 1, 2], edge=[1., 1.2, 1.8],
                 eye=[.92, .91, .86], train=[.93, .92, .94])
        with patch.object(m, 'distinct_views', return_value=lambda a, b: False), \
                patch.object(m, 'prune', side_effect=lambda p, ids: ids):
            self.assertEqual(m.sharp_first(None, [], r)['ids'], [1])
            self.assertFalse(m.sharp_first(None, [], dict(r, eligible=[]))['ids'])
            with self.assertRaises(ValueError):
                m.sharp_first(None, [], dict(r, edge=[np.nan]*3))

    def test_repeated_pattern_keeps_previous_gallery(self):
        prior = np.full((512, 512, 3), 120, 'uint8')
        other = prior+10
        corrupted = prior.copy()
        corrupted[::2] = 40
        self.assertGreater(m.unsupported_texture(prior, corrupted), 1.)
        self.assertEqual(m.unsupported_texture(prior, prior), 0.)
        with patch.object(m, 'render', return_value=[corrupted]*4):
            bank, r = m.single_image(prior, lambda x: [prior, other], None, None)
            self.assertEqual(r['ids'], [0, 1])
            self.assertIs(bank[1], other)
        self.assertFalse(m.refine_set(prior, [], None, None)[1]['ids'])
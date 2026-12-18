import itertools
import unittest
from unittest.mock import patch

import numpy as np

import portrait_screen_gallery as gallery


def record(n):
    return {'edges': (~np.eye(n, dtype=bool)).tolist(),
            'diagnostics': [dict(eligible=True) for _ in range(n)]}


class ReplayTests(unittest.TestCase):
    def test_skip_best_if_it_blocks_three_options(self):
        pick = gallery.largest(4, lambda i, j: i != 0)
        self.assertEqual(pick, (1, 2, 3))
        self.assertEqual(gallery.largest(0, lambda i, j: False), ())
        self.assertEqual(gallery.largest(5, lambda i, j: False), (0,))
        self.assertEqual(gallery.largest(6, lambda i, j: True), (0, 1, 2))

    def test_exhaustive_order(self):
        edges = list(itertools.combinations(range(5), 2))
        for bits in range(1024):
            compatible = {edge for bit, edge in enumerate(edges) if bits >> bit & 1}
            expected = min((s for n in range(1, 4) for s in itertools.combinations(range(5), n)
                            if set(itertools.combinations(s, 2)) <= compatible),
                           key=lambda s: (-len(s), s))
            self.assertEqual(gallery.largest(5, lambda i, j: (i, j) in compatible), expected)

    def test_recheck_eligibility_rank_and_direction(self):
        def replay(obs, anchor, i):
            for name, passed, quality in [('bad', False, 2.), ('weak', True, .5),
                                          ('first', True, .82+i*.01), ('later', True, .8)]:
                yield name, i, -i, dict(mean=quality, correlation=1.), 1., passed, {}
        info = record(5)
        info['diagnostics'][4]['eligible'] = False
        info['edges'][3][1] = info['edges'][1][3] = False
        # Only 0, 1, 2 can be shown together. A unidirectional difference
        # (3 to 2 but not 2 to 3) must not pass.
        with patch.object(gallery.rolloff, 'screen', side_effect=replay), \
             patch.object(gallery, 'band', side_effect=lambda p, _: p), \
             patch.object(gallery, 'distance', return_value={}), \
             patch.object(gallery.opening, 'measure', side_effect=lambda i, _: np.array([i])), \
             patch.object(gallery.opening, 'change', return_value='eyes'), \
             patch.object(gallery, 'different', side_effect=lambda i, j: (i, j) != (2, 3)):
            chosen, log = gallery.choose(None, None, range(5), info, None, .72)
            self.assertEqual([q for q, _, _ in chosen], [2, 1, 0])
            self.assertTrue(all(y == -q and row['mode'] == 'first' for q, y, row in chosen))
            self.assertEqual(len(log['rows']), 16)
            self.assertEqual(log['ranked'], [3, 2, 1, 0])
            rejected, _ = gallery.choose(None, None, range(5), info, None, .99)
            self.assertFalse(rejected)

    def test_invalid_pairs(self):
        with self.assertRaises(ValueError):
            gallery.largest(162, None)
        g = record(3)
        g['edges'][0][1] = False
        with self.assertRaises(ValueError):
            gallery.choose(None, None, range(3), g, None, .8)

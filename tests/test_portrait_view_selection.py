import unittest
from unittest.mock import patch

import numpy as np

import portrait_motion_candidates as entry
import portrait_view_selection as paired


class PairedViewTests(unittest.TestCase):
    def test_originals_keep_their_places_if_correction_merges_features(self):
        ids = paired.paired_indices([1.]*17, lambda i, j: i <= 8 and j <= 8)
        self.assertEqual(ids, tuple(range(9)))

    def test_one_per_pair_prefers_protection_after_coverage(self):
        ids = paired.paired_indices([1.]*17, lambda i, j: True)
        self.assertEqual(ids, (0, *range(9, 17)))

        def different(i, j):
            return 9 not in (i, j) or not {2, 10}.intersection((i, j))

        ids = paired.paired_indices([1.]*17, different)
        self.assertEqual(ids, (0, 1, *range(10, 17)))

    def test_error_gate_and_invalid_pool(self):
        e = [1.]*17
        e[9] = e[10] = e[2] = 1.5
        self.assertEqual(paired.paired_indices(e, lambda i, j: True), (0, 1, *range(11, 17)))
        for bad in [e[:-1], [np.nan]*17, [-1.]*17]:
            with self.assertRaises(ValueError):
                paired.paired_indices(bad, lambda i, j: True)

    def test_binocular_route_preserves_flat_center(self):
        raw = np.full((32, 32, 3), 101, np.uint8)
        center = np.full((512, 512, 3), 101, np.uint8)
        functions = (lambda img: (img,), lambda args: args[0], ['CPU'])

        def head(x):
            return np.zeros((1, 4, 16, 32, 32), np.float32)

        with (patch.object(entry.style, 'split_runner', return_value=functions),
              patch.object(entry.generator, '_prepare', return_value=(None, center))):
            rows, _ = entry.predict(raw, head, None, None, cpu=True, mode='binocular')
            self.assertEqual([j for j, _, _ in rows], [0])
            with self.assertRaises(ValueError):
                entry.predict(raw, head, None, None, mode='binocular', replace_center=True)

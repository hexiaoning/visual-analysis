import unittest
from unittest.mock import patch

import numpy as np

from portrait_consensus_983 import candidates, combine


class ConsensusTest(unittest.TestCase):
    def setUp(self):
        self.source = np.full((512, 512, 3), 100, 'uint8')
        self.views = np.stack([self.source]*4)

    def test_no_drift(self):
        np.testing.assert_array_equal(combine(self.source, self.views, False), self.views)

    def test_opposed_patterns_preserved_when_distinct(self):
        self.views[::2, ::2] += 60
        self.views[1::2, ::2] -= 60
        multi = combine(self.source, self.views, True)
        single = combine(self.source, self.views, False)
        self.assertGreater(multi.std(), 2.*single.std())
        np.testing.assert_array_equal(multi[0], multi[2])

    def test_permutation(self):
        self.views[0, ::2] += 24
        self.views[1, :, ::3] += 32
        self.views[2, ::4] -= 20
        order = [2, 0, 3, 1]
        a = combine(self.source, self.views, True)
        b = combine(self.source, self.views[order], True)
        np.testing.assert_allclose(a[order], b, atol=1)

    def test_wrong_count(self):
        with self.assertRaises(ValueError):
            combine(self.source, self.views[:3], False)

    @patch("portrait_consensus_983.decode_views")
    @patch("portrait_consensus_983.assemble")
    def test_selected_only(self, assemble, decode):
        decode.return_value = self.source, self.views
        self.views[2] += 40
        assemble.return_value = np.stack([self.source, *self.views]), {"ids": [3, 1]}
        selected, _ = candidates(self.source, None, None)
        np.testing.assert_array_equal(selected, self.views[[2, 0]])
        self.assertTrue(assemble.call_args.kwargs["adaptive"])

    def test_keep_eye_and_mouth_contrast(self):
        from portrait_consensus_983 import retained_contrast
        self.assertTrue(retained_contrast([10]*4, [9, 9, 7, 9]))
        for j in (0, 1, 3):
            trial = [10]*4
            trial[j] = 8
            self.assertFalse(retained_contrast([10]*4, trial))

    @patch('portrait_consensus_983.assess')
    def test_backoff_when_set_collapses(self, assess):
        from portrait_consensus_983 import guarded
        bank = np.stack([self.source]*5)
        meta = dict(ids=[1, 2], eligible=[1, 2], contrast=[[0]*4]*5)
        assess.side_effect = [(bank, dict(ids=[1])), (bank, dict(ids=[1, 2]))]
        _, result = guarded(bank, bank, meta, None)
        self.assertEqual(result['strength'], .5)
        self.assertEqual(result['ids'], [1, 2])

    def test_unmodified_fallback(self):
        from portrait_consensus_983 import guarded
        bank = np.stack([self.source]*5)
        meta = dict(ids=[1], eligible=[1], contrast=[[100]*4]*5)
        selected, result = guarded(bank, bank, meta, None)
        self.assertEqual(result['strength'], 0.)
        self.assertIs(selected, bank)
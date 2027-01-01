import unittest
import numpy as np

from portrait_review_965 import bundle, crossfit, summarize


class ReviewTests(unittest.TestCase):
    def setUp(self):
        groups = [('one', list('abcd'), list('xy'), [(0, 1), (2, 3)], 0)]
        controls = [('positive', 'r', ['r', 's']), ('negative', 'q', ['u', 'v'])]
        self.public, self.key = bundle(groups, controls, 965)

    def answers(self, chosen):
        result = []
        for row, label in zip(self.key['items'], self.key['labels']):
            if 'control' in label:
                ids = [row['reference']] if label['control'] == 'positive' else []
            else:
                ids = [label['ids'][k] for k in chosen[label['ref']]]
            result.append(dict(**row, state='match' if ids else 'none', selected=ids))
        return result

    def test_exclusive_coverage(self):
        rows = self.answers([[0], [1], [0, 1], [1]])
        stats = summarize(self.key, rows)
        self.assertEqual(stats['full'], 1)
        self.assertEqual(stats['primary'], 2)
        self.assertEqual(stats['dual'], 1)
        self.assertEqual(stats['controls'], {'positive': [1, 1], 'negative': [1, 1]})
        self.assertEqual(stats['references'], 4)

    def test_none(self):
        self.assertEqual(summarize(self.key, self.answers([[]]*4))['hits'], 0)

    def test_invalid(self):
        for change in [dict(state='pending'), dict(selected=['bad']), dict(reference='other')]:
            rows = self.answers([[]]*4)
            rows[0].update(change)
            with self.assertRaises(ValueError):
                summarize(self.key, rows)

    def test_no_leak(self):
        rng = np.random.default_rng(965)
        features = rng.normal(size=(6, 3, 4))
        hits = rng.random((6, 3, 4)) > .5
        a = crossfit(list('aabbcc'), features, hits)
        hits[:2] = ~hits[:2]
        b = crossfit(list('aabbcc'), features, hits)
        np.testing.assert_array_equal(a[:2], b[:2])

    def test_blinding(self):
        for item in self.public['items']:
            self.assertEqual(set(item), {'input', 'choices', 'reference'})
        self.assertNotIn('labels', self.public)
import unittest
import numpy as np
from portrait_appearance_trials_1144 import translation, localized, trials, summarize


class TrialTests(unittest.TestCase):
    def test_shift_and_rejection(self):
        a = np.random.default_rng(1144).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        b = np.roll(a, (2, -4), axis=(0, 1))
        self.assertEqual(translation(b, a), (-4, 2))
        self.assertFalse(localized(b, a, .1)['accepted'])
        self.assertEqual(translation(a*0, a*0), (0, 0))
        with self.assertRaises(ValueError):
            translation(b, a[:300])

    def test_blind_two_reference_coverage(self):
        items, labels = trials([(['a','b'], ['c','d'])],
                               [('e',['g','f'],'g'), ('e',['a','b'],None)], 7)
        answers = []
        for item, label in zip(items, labels):
            hit = label['expected'] if 'expected' in label else 'cd'[label['ref']]
            answers.append(dict(token=item['token'], selected=[hit] if hit else [],
                                state='match' if hit else 'none'))
        report = summarize(items, labels, answers)
        self.assertEqual(report['controls'], 2)
        self.assertEqual(report['exclusive'], 1)
        for ans, label in zip(answers, labels):
            if 'group' in label:
                ans['selected'] = ['c']
        report = summarize(items, labels, answers)
        self.assertEqual(report['both'], 1)
        self.assertEqual(report['exclusive'], 0)
        with self.assertRaises(ValueError):
            summarize(items, labels, answers[::-1])
        with self.assertRaises(ValueError):
            summarize(items, labels, answers[:-1])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            trials([(['a','b'], ['a','c'])], [], 4)
        with self.assertRaises(ValueError):
            trials([(['a','b'], ['c','c'])], [], 4)
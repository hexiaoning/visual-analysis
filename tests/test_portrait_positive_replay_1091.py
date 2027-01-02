import unittest
import numpy as np
from portrait_positive_replay_1091 import benefit, evidence


class PairEvidence(unittest.TestCase):
    def test_competing_single(self):
        y = np.ones(12)*10
        z = np.arange(-6, 6)
        preds = np.stack([y+z, y-z, y])
        local, global_gain = benefit(y, preds, 0, 1)
        self.assertGreater(local, 0)
        self.assertAlmostEqual(global_gain, 0.)
        self.assertEqual((local, global_gain), benefit(y, preds, 1, 0))
        with self.assertRaises(ValueError):
            benefit(y, preds, 0, 0)

    def test_duplicates_and_no_information(self):
        img = np.full((512, 512, 3), 128, 'uint8')
        y, pred = evidence(img, [img, img])
        self.assertEqual(y.size, 44*80)
        self.assertEqual(benefit(y, pred, 0, 1), (0., 0.))
        pred[0, 0] = np.nan
        with self.assertRaises(ValueError):
            benefit(y, pred, 0, 1)

    def test_local_duplicate(self):
        from portrait_positive_replay_1091 import pair_support
        img = np.random.default_rng(91).integers(0, 256, (512, 512, 3), dtype='uint8')
        result = pair_support(img, [img, img], 0, 1)
        self.assertFalse(result['supported'])
        self.assertAlmostEqual(result['edge'], 0.)
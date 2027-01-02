import unittest
from unittest.mock import patch

import numpy as np

import portrait_transfer_test_1079 as trial


class TransferTest(unittest.TestCase):
    def test_subset_excludes_better_outside_hypotheses(self):
        rows = [dict(clear=True, detector=.8, eye=x, train=.9) for x in (.8, .7, 1.)]
        screening = dict(rows=rows, links=[[0, 2], [1, 2]])
        self.assertEqual(trial.subset(screening, [0, 1]), [0])
        self.assertEqual(trial.subset(screening, range(3)), [0, 2])
        rows[0]["clear"] = False
        self.assertEqual(trial.subset(screening, [0, 1]), [1])
        with self.assertRaises(ValueError):
            trial.subset(screening, [3])

    def test_order(self):
        raw = np.zeros((512, 512, 3), dtype='uint8')
        a = np.stack([raw+i for i in range(8)])
        with (patch.object(trial, 'motion', return_value=(a, None)),
              patch.object(trial, 'project', return_value=(a, None)),
              patch.object(trial, 'render', side_effect=lambda x, p, m, f, conserve: p+int(f*100)),
              patch.object(trial, 'continuous', side_effect=lambda p, v: np.stack([p, p+10]))):
            _, result = trial.hypotheses(raw, np.eye(2, 3), None, lambda key, x: x)
        self.assertEqual(result[:, 0, 0, 0].tolist(),
                         [77, 52, 2, 81, 56, 6, 3, 13, 4, 14, 6, 16, 7, 17])
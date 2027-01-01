import unittest
from unittest.mock import patch

import portrait_eye_evidence_1028 as gate


class TestEvidence(unittest.TestCase):
    def test_symmetric(self):
        self.assertTrue(gate.supports_blink([[5, 6, 30], [4, 5, 40]]))

    def test_unstable(self):
        self.assertFalse(gate.supports_blink([[4, 4, 0], [5, 6.5, 0]]))
        self.assertFalse(gate.supports_blink([[4, 7, 0], [3, 4, 0]]))
        self.assertFalse(gate.supports_blink(None))

    def test_invalid(self):
        for v in ([[1, 2]], [[1, 2, float('nan')]]*2, [[-1, 2, 0]]*2):
            with self.assertRaises(ValueError):
                gate.supports_blink(v)

    @patch.object(gate, 'choose')
    def test_filter_first(self, choose):
        gate.select('raw', [0, 1, 2, 3], None, 'net')
        choose.assert_called_once_with('raw', [0, 1], 'net')
        gate.select('raw', [0, 1, 2, 3], [[2, 4, 0]]*2, 'net')
        choose.assert_called_with('raw', [0, 1, 2, 3], 'net')

    @patch.object(gate, 'choose')
    def test_uncertain_competes_on_eye_replay(self, choose):
        choose.side_effect = [dict(ids=[2], eye=[.9, .89, .9]), dict(ids=[1]),
                              dict(ids=[2], eye=[.9, .89, .91])]
        args = ('raw', [0, 1, 2], [[6, 6, 0]]*2, 'net')
        self.assertEqual(gate.select(*args)['ids'], [1])
        self.assertEqual(gate.select(*args)['ids'], [2])
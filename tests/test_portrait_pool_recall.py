import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_appearance_screen as screen
import portrait_motion_candidates as entry
import portrait_pool_recall as recall


class PoolRecallTests(unittest.TestCase):
    def test_pair_exchange_crosses_a_conflict(self):
        table = np.ones((14, 4))
        table[:, 2:] = 0.
        def different(i, j):
            return i//2 == j//2
        chosen = recall.exchange(table, np.zeros(4), [0, 1], different)
        self.assertEqual(chosen, (2, 3))

    def test_ties_keep_input_order_and_no_incompatible_upgrade(self):
        table = np.ones((13, 3))
        self.assertEqual(recall.exchange(table, np.zeros(3), [1, 0], lambda *_: True), (1, 0))
        table[:, 2] = 0.
        self.assertEqual(recall.exchange(table, np.zeros(3), [0, 1], lambda i, j: j != 2), (0, 1))

    def test_exchange_guards(self):
        table = np.zeros((12, 2))
        for bad, cost, initial in [(table, [0, -1], [1]), (table, [0, 1], []),
                                   (table, [1, 2], [0, 0]), (table, [1, 2], [0, 2]),
                                   (table[:2], [0, 1], [0]), (table+np.nan, [0, 0], [0])]:
            with self.assertRaises(ValueError):
                recall.exchange(bad, cost, initial, lambda *_: True)
        with self.assertRaisesRegex(ValueError, 'conflict'):
            recall.exchange(table, [0, 0], [0, 1], lambda *_: False)

    def test_flat_and_reflected_evidence(self):
        for n in (16, 32):
            raw = np.full((n, n, 3), 77, np.uint8)
            raw[:, :4] += 22
            calls = []
            def head(x):
                calls.append(x.copy())
                return np.zeros((1, 4, 16, 32, 32), np.float32)
            same = cv2.resize(raw, (512, 512), interpolation=cv2.INTER_NEAREST)
            before = same.copy()
            table, cost = recall.costs(raw, head, [same, same])
            self.assertEqual(table.shape, (12, 2))
            self.assertTrue(np.isfinite(table).all())
            np.testing.assert_allclose(table, 0., atol=1e-6)
            np.testing.assert_array_equal(cost, [0., 0.])
            self.assertEqual(len(calls), 2)
            np.testing.assert_array_equal(calls[0][..., ::-1], calls[1])
            np.testing.assert_array_equal(same, before)

    def test_no_excess_cost_or_failed_projection_can_enter(self):
        raw = np.full((32, 32, 3), 100, np.uint8)
        p = np.full((512, 512, 3), 100, np.uint8)
        with patch.object(recall, 'costs', return_value=(np.zeros((11, 1)), np.zeros(1))) as cost:
            self.assertEqual(recall.select(raw, None, [p, p], [1., 1.5], [0], None), (0,))
            self.assertEqual(len(cost.call_args.args[2]), 1)
        with self.assertRaises(ValueError):
            recall.select(raw, None, [p+1], [1.], [0], None)
        with self.assertRaises(ValueError):
            recall.select(raw, None, [p, p], [1., 2.], [1], None)

    def test_screen_floor_and_preview_veto(self):
        face = np.full((512, 512, 3), 140, np.uint8)
        ok = dict(mean=.9, correlation=.8, min=.7)
        rows = [(20, face, ok), (33, face+20, ok), (4, face+60, dict(ok, mean=.89)),
                (7, face+30, dict(ok, correlation=.79)), (12, face+1, ok)]
        pool = {j: (j, p, s) for j, p, s in rows}
        with patch.object(recall, 'costs', return_value=(np.zeros((13, 3)), np.array([0., 4., 0.]))) as cost, \
                patch.object(screen.atlas, 'difference_test', return_value=lambda *_: True):
            result = screen._recall(None, None, pool, rows[:2], None)
            self.assertEqual(len(cost.call_args.args[2]), 3)
            self.assertEqual([r[0] for r in result], [20, 33])

    def test_mode_dependencies(self):
        with self.assertRaisesRegex(ValueError, 'layered'):
            entry.predict(None, None, None, None, recall=True)
        with self.assertRaisesRegex(ValueError, 'layered'):
            screen.predict(None, None, None, None, None, recall=True)
        with self.assertRaisesRegex(ValueError, 'layered'):
            screen.select(None, [], [], None, recall_head=object())

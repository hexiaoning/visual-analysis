import unittest
from unittest.mock import patch
import numpy as np
import portrait_joint_selection_1194 as joint


class Arbitration(unittest.TestCase):
    def setUp(self):
        self.support = np.ones((512, 512), np.float32)
        self.filters = dict(rows=[{} for _ in range(14)], links=[])

    def pick(self, *ids, source=False):
        return joint.choose(dict(source=source, ids=ids), self.filters, self.support)

    def test_source_and_complete_path(self):
        self.assertEqual(self.pick(source=True), [26])
        self.assertEqual(self.pick(5, 4), [4, 5])

    def test_missing_region(self):
        self.support[:] = 0
        self.assertEqual(self.pick(4, 5), [])
        self.assertEqual(self.pick(source=True), [])

    @patch.object(joint, "select_visible", return_value=[0, 13])
    def test_no_cross_bank_pair(self, select):
        self.assertEqual(self.pick(1, 2), [12, 25])
        self.assertEqual(self.pick(), [12, 25])
        select.return_value = []
        self.assertEqual(self.pick(3), [3])
        self.assertEqual(self.pick(), [])

    def test_bad_metadata(self):
        for ids in ((-1,), (12,), (1, 1)):
            with self.assertRaises(ValueError):
                self.pick(*ids)
        with self.assertRaises(ValueError):
            self.pick(1, source=True)
        self.filters["rows"].pop()
        with self.assertRaises(ValueError):
            self.pick()

    def test_duplicate_extension(self):
        pool = np.zeros((26, 512, 512, 3), np.uint8)
        self.assertEqual(joint.extend(pool[0], pool, [1], [1, 12]), [1])
        self.assertEqual(joint.extend(pool[0], pool, [26], [26, 12]), [26])
        with self.assertRaises(ValueError):
            joint.extend(pool[0], pool, [1], [26])
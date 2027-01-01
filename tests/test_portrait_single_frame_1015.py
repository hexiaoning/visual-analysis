import unittest
from unittest.mock import patch

import numpy as np

from portrait_single_frame_1015 import infer_crop, wflw, jpeg96


class SingleFrameTests(unittest.TestCase):
    def test_landmarks(self):
        img = np.zeros((512, 512, 3), 'uint8')
        pts = wflw(img, lambda _: np.zeros((1, 98, 2), 'f'))
        np.testing.assert_allclose(pts, np.tile([256., 306.], (98, 1)), atol=5.e-5)
        with self.assertRaises(ValueError):
            wflw(img, lambda _: np.full((1, 98, 2), np.nan, 'f'))

    @patch('portrait_single_frame_1015.boundary')
    @patch('portrait_single_frame_1015.finish')
    def test_direction_and_parity(self, finish, boundary):
        x = np.zeros((512, 512, 3), 'uint8')
        x[:, 30:100] = (255, 100, 0)
        z = np.roll(x, 128, axis=1)
        boundary.return_value = (np.stack([z]),)
        finish.side_effect = lambda raw, bank, *args: bank
        for parity in [False, True]:
            bank = infer_crop(x, None, lambda blob: blob, None, None, None, parity=parity)
            np.testing.assert_array_equal(bank[0], jpeg96(x) if parity else x)
            np.testing.assert_array_equal(bank[1], jpeg96(z) if parity else z)
            self.assertGreater(bank[2][250, 60, 0], 240)
            self.assertGreater(bank[3][250, 188, 0], 240)
            self.assertEqual(bank[3][250, 323, 0], 0)

    @patch('portrait_single_frame_1015.refine')
    @patch('portrait_single_frame_1015.candidates')
    @patch('portrait_single_frame_1015.boundary')
    def test_no_forced_selection(self, boundary, candidates, refine):
        img = np.zeros((512, 512, 3), 'uint8')
        boundary.return_value = (np.stack([img]),)
        candidates.return_value = ({'ids': [1]}, [])
        refine.return_value = (np.stack([img]*4), dict(groups=[dict(ids=[])], slots=[1, 3], screen=False))
        bank, result = infer_crop(img, None, lambda x: x, lambda _: np.zeros((1, 98, 2), 'f'), None, None)
        self.assertEqual(result['ids'], [])
        self.assertEqual(len(bank), 2)
        with self.assertRaises(ValueError):
            infer_crop(img[:77], None, None, None, None, None)
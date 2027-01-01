import unittest
from unittest.mock import patch

import numpy as np
import portrait_native_bands_1022 as m


def neutral(inputs):
    return [np.zeros((1, 3, *inputs[0].shape[2:]), 'f')]


class NativeBands(unittest.TestCase):
    def test_source_geometry_and_boundary(self):
        raw = np.full((512, 512, 3), 80, 'uint8')
        raw[225:235, 165:215] = 25
        prior = np.full_like(raw, 126)
        pics = m.reconstruct(raw, prior, [neutral, neutral])
        self.assertEqual(len(pics), 3)
        for pic in pics:
            self.assertEqual(pic.dtype, np.uint8)
            np.testing.assert_array_equal(pic[:60], prior[:60])
            self.assertGreater(int(pic[218, 190, 0])-int(pic[230, 190, 0]), 48)

    def test_bad_pixels(self):
        a = np.zeros((512, 512, 3))
        with self.assertRaises(ValueError):
            m.reconstruct(a, a, None)

    def test_single_screen(self):
        a = np.full((512, 512, 3), 123, 'uint8')
        with patch('portrait_single_frame_1015.infer_crop', return_value=([a], dict(ids=[0]))), \
                patch.object(m, 'screen_route', return_value=(a, 0., True)):
            pics, r = m.infer_crop(a, *([None]*6))
            self.assertEqual(r['ids'], [0])
            self.assertIs(pics[0], a)

    def test_prior_selection(self):
        with patch('portrait_single_frame_1015.infer_crop') as prior:
            for ids in ([], [1, 0]):
                prior.return_value = ([0, 1], dict(ids=ids))
                pics, r = m.infer_crop(*([None]*7))
                self.assertEqual(pics, ids)
                self.assertEqual(r['ids'], list(range(len(ids))))
            prior.return_value = ([0], dict(ids=[0, 0]))
            with self.assertRaises(ValueError):
                m.infer_crop(*([None]*7))

    def test_endpoint_pair_needs_both_checks(self):
        with patch.object(m, 'distinct_views', return_value=lambda a, b: (a, b) == (1, 3)), \
                patch.object(m, 'prune', return_value=[1, 3]) as check:
            self.assertEqual(m.choose(None, [], [True]*4, [2]), [1, 3])
            self.assertEqual(m.choose(None, [], [True]*3+[False], [2]), [2])
            check.return_value = [1]
            self.assertEqual(m.choose(None, [], [True]*4, [2]), [2])
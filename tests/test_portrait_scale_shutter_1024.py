import unittest
import numpy as np

from portrait_scale_shutter_1024 import channels, merge, reconstruct, restore_parts, refine


class ScaleShutter(unittest.TestCase):
    def test_inputs(self):
        for n in (448, 512):
            z = channels(np.full((n, n, 3), 115, 'uint8'))
            self.assertEqual(z.shape, (2, n, n))
            self.assertFalse(z[1, 8:-8, 8:-8].any())
        with self.assertRaises(ValueError):
            channels(np.zeros((512, 512), 'uint8'))

    def test_common_order(self):
        z = np.random.default_rng(1024).normal(size=(3, 512, 512)).astype('f')
        np.testing.assert_array_equal(merge(z[::-1], z), z)
        with self.assertRaises(ValueError):
            merge(z[1:], z)

    def test_flat_native(self):
        def model(a):
            return [np.zeros((1, 3, *a[0].shape[-2:]), 'f')]
        raw, pics = reconstruct(np.full((448, 448, 3), 110, 'uint8'),
                                np.float32([[1, 0, 32], [0, 1, 32]]), [model, model])
        for pic in pics:
            np.testing.assert_array_equal(pic, raw)

    def test_part_blend(self):
        a = np.random.default_rng(7).integers(0, 256, (512, 512, 3), dtype='uint8')
        np.testing.assert_array_equal(restore_parts(a, a), a)
        np.testing.assert_array_equal(restore_parts(np.zeros_like(a), a), a)
        with self.assertRaises(ValueError):
            refine(a, [a], a)

    def test_cross_selection_needs_detection_and_difference(self):
        from unittest.mock import patch
        import portrait_scale_shutter_1024 as m
        pics = [None]*3
        with patch.object(m, 'refine', return_value=(pics, dict(ids=[1]))), \
                patch.object(m, 'distinct_views', return_value=lambda i,j: True), \
                patch.object(m, 'prune', side_effect=lambda images, ids: ids):
            for score, expected in ((.3, [1]), (.5, [1, 4])):
                bank, info = m.cross_select(None, pics, None, dict(ids=[1]), lambda p: score)
                self.assertEqual(info['ids'], expected)
                self.assertEqual(len(bank), 6)
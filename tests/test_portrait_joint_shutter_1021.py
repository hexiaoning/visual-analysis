import unittest
from unittest.mock import patch
import numpy as np

from portrait_joint_shutter_1021 import fuse, predict, render, generate


class JointExposure(unittest.TestCase):
    def test_reversed_scale(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(3, 256, 256)).astype('f')
        y = x.repeat(2, axis=1).repeat(2, axis=2)
        np.testing.assert_allclose(fuse(y, x), fuse(y, x[::-1]))
        with self.assertRaises(ValueError):
            fuse(x, y)

    def test_neutral(self):
        def model(items):
            return [np.zeros((1, 3, *items[0].shape[2:]), 'f')]
        x = np.full((512, 512, 3), 78, 'uint8')
        for output in render(x, x, [model, model]):
            np.testing.assert_array_equal(output, x)
        with self.assertRaises(ValueError):
            predict(x, model)

    def test_screen(self):
        img = np.zeros((512, 512, 3), 'uint8')
        with patch('portrait_joint_shutter_1021.screen_route', return_value=(img, 0., True)):
            pics, info = generate(img, img, None, None)
            self.assertEqual(info['ids'], [0])
            self.assertEqual(len(pics), 1)

    def test_center(self):
        import portrait_joint_shutter_1021 as mod
        with patch.object(mod, 'distinct_views', return_value=lambda a, b: False), patch.object(
                mod, 'prune', side_effect=lambda a, b: b):
            for flag, index in ((True, 2), (False, 0)):
                r = mod.prefer_center(None, [0]*4, dict(eligible=[True, True, flag, True]))
                self.assertEqual(r['ids'], [index])

    def test_entry(self):
        from portrait_joint_shutter_1021 import infer_crop
        with patch('portrait_single_frame_1015.infer_crop') as prior:
            for ids in ([], [1, 0]):
                prior.return_value = ([0, 1], dict(ids=ids))
                pics, r = infer_crop(*([None]*7))
                self.assertEqual(pics, ids)
                self.assertEqual(r['ids'], list(range(len(ids))))
            prior.return_value = ([0], dict(ids=[-1]))
            with self.assertRaises(ValueError):
                infer_crop(*([None]*7))

    def test_constant_edges(self):
        from portrait_joint_shutter_1021 import restore_edges
        a = np.full((512, 512, 3), 85, 'uint8')
        np.testing.assert_array_equal(restore_edges(a, a), a)

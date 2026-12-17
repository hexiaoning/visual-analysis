import io
import unittest
from unittest.mock import patch

import numpy as np

import portrait_appearance_controls as controls
import portrait_motion_candidates as entry
import portrait_semantic_fit as fit


def landmarks():
    points = np.full((98, 2), [256., 281.])
    for start, x, pupil, brow in ((60, 192, 96, 33), (68, 320, 97, 42)):
        points[start:start+8] = x, 240.
        points[pupil] = x, 240.
        points[brow:brow+9] = x, 211.
    points[76], points[82] = [201., 366.], [311., 366.]
    points[79], points[85] = [256., 353.], [256., 383.]
    points[90], points[94] = [256., 362.], [256., 370.]
    return points


class AppearanceTests(unittest.TestCase):
    def test_proxies_are_signed_and_local(self):
        points = landmarks()
        pic = np.full((512, 512, 3), 100, np.uint8)
        np.testing.assert_allclose(controls.attributes(pic, points), 0., atol=.001)
        points[96:98, 0] += 4.
        for x in (192, 320):
            pic[205:218, x-24:x+25] -= 50
        pic[331:347:2, 210:302] -= 70
        pic[362:371, 220:292] += 50
        result = controls.predictors(pic, points)
        self.assertEqual(result.shape, (21,))
        self.assertEqual(result[0], 4.)
        self.assertTrue((result[1:4] > 10.).all())
        shifted = np.roll(pic, 15, axis=1)
        np.testing.assert_allclose(controls.attributes(shifted, points+[15, 0]), result[:4], atol=.001)

    def test_regression_separates_attributes_and_pose(self):
        x = np.random.default_rng(1).normal(size=(192, 21))
        x[:, 0] += x[:, 13]*.7
        weights = controls.weights(x)
        self.assertEqual(weights.shape, (4, 192))
        np.testing.assert_allclose(weights.sum(1), 0., atol=1.e-6)
        response = weights@x
        self.assertGreater(response.diagonal().min(), .6)
        self.assertLess(abs(response[0, 13]), .18)
        self.assertLess(response[1, 4], -.15)
        self.assertGreater(response[3, 8], .4)
        for bad in [x[:20], x[:, 1:], x*np.nan]:
            with self.assertRaises(ValueError):
                controls.weights(bad)

    def test_fit_uses_custom_descriptors_and_fine_layer(self):
        rng = np.random.default_rng(47)
        x = rng.normal(size=(40, 21))
        with patch.object(fit.geometry, 'locate', return_value=None):
            out, names, rows = fit.train(lambda i: i, list(range(40)), None,
                                         lambda i: [np.full((1, 1), i)]*11,
                                         count=40, describe=lambda i, p: x[i],
                                         regress=controls.weights)
        self.assertEqual(len(names), 40)
        self.assertEqual(len(out), 11)
        np.testing.assert_array_equal(rows, x)
        np.testing.assert_allclose(out[-1][:, 0], controls.weights(x)@np.arange(40), atol=1.e-5)

    def test_appearance_excludes_forehead_and_extreme_periphery(self):
        a = controls.regions(512)[:, 0]
        self.assertGreater(a[0, 240, 192], .99)
        self.assertGreater(a[1, 210, 320], .99)
        self.assertGreater(a[2, 340, 256], .99)
        self.assertGreater(a[3, 370, 256], .99)
        self.assertLess(a[:, :95].max(), .01)
        self.assertLess(a[:, :, :40].max(), .02)

    def test_steering_keeps_coarse_styles_and_last_two_resolutions(self):
        tensors = [np.ones((4, 16, 1), np.float32)]+[np.ones((4, 1, 8, 8), np.float32)]*10
        base = [np.zeros_like(p[:1]) for p in tensors]+[object()]*4
        local = list(controls.localize(tensors))
        a, b = [controls.steer(base, local, controls.SIGNS[i]) for i in [0, 4]]
        for u, v in zip(a[:11], b[:11]):
            np.testing.assert_array_equal(u, -v)
        self.assertTrue(np.all(a[0][:, :5] == 0.))
        self.assertGreater(np.linalg.norm(a[10]), 0.)
        self.assertEqual(a[11:], tuple(base[11:]))

    def test_separate_model_formats(self):
        for prefix, size in [('a', 11), ('d', 9)]:
            data = io.BytesIO()
            np.savez(data, **{f'{prefix}{i}': np.zeros((4, 1)) for i in range(size)})
            data.seek(0)
            with self.assertRaises(ValueError):
                controls.load(data)

    def test_exact_replay_and_boundary(self):
        pic = np.full((512, 512, 3), 120, np.uint8)
        raw = pic[:32, :32]
        with (patch.object(controls, 'localize', return_value=()),
              patch.object(controls, 'steer', return_value=()),
              patch.object(controls, 'SIGNS', [(1,)*4])):
            (out, err), = controls.render(raw, pic, [], [], lambda _: pic+15)
            self.assertGreater(err, 0.)
            self.assertTrue(entry.joint.BlockMeanCamera(16).contains(raw, out))
            np.testing.assert_array_equal(out[0], pic[0])
            with self.assertRaises(ValueError):
                list(controls.render(raw, pic+1, [], [], None))

    def test_prediction_uses_appearance_renderer(self):
        pic = np.full((512, 512, 3), 120, np.uint8)
        with (patch.object(entry.style, 'split_runner', return_value=(None, None, ['CPU'])),
              patch.object(entry.generator, '_prepare', return_value=(None, pic+1)),
              patch.object(controls, 'render', return_value=[(pic, 1.)]) as render):
            result, _ = entry.predict(pic[:16, :16], None, None, None, cpu=True, mode='appearance')
            self.assertEqual([i for i, _, _ in result], [0])
            render.assert_called_once()

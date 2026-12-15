import unittest

import numpy as np

from fit_portrait_local import fit_local, proposals, training_samples
from portrait_local_axes import (axes_to_weights, axis_field, fit_axes, mix_signed_pairs,
                                 orientation_features, orientation_target)


class AxisTests(unittest.TestCase):
    def test_unsigned_targets(self):
        flow = np.ones((24, 12, 2))
        t = orientation_target(flow)
        np.testing.assert_array_equal(t, orientation_target(-flow))
        np.testing.assert_allclose(t[..., 0], 0.)
        self.assertGreater(t[..., 1].min(), .9)
        flow[..., 1] = 0.
        u = orientation_target(flow)
        np.testing.assert_allclose(u[..., 1], 0.)
        self.assertGreater(u[..., 0].min(), .9)

    def test_orientation_weights_and_signed_pair_mixing(self):
        horizontal = np.zeros((2, 2, 2))
        horizontal[..., 0] = 1.
        for i in range(4):
            w = axes_to_weights(horizontal, (5, 7), i*np.pi/4)
            self.assertTrue(np.all(np.argmax(w, axis=2) == i))
            np.testing.assert_allclose(w.sum(axis=2), 1.)
        w = axes_to_weights(horizontal*0, (5, 7))
        np.testing.assert_allclose(w, .25)
        pairs = np.ones((8, 2, 5, 7, 3))
        pairs[:, 0] *= 120.
        pairs[:, 1] *= np.arange(8)[:, None, None, None]
        outputs = dict(mix_signed_pairs(pairs, horizontal))
        self.assertEqual(len(outputs), 16)
        for index in range(4):
            for half in (0, 1):
                name = f'axis/{index}/{half}/'
                a, b = outputs[name+'-1'], outputs[name+'1']
                np.testing.assert_allclose((a+b)*.5, 120.)
                np.testing.assert_allclose((b-a)*.5, index+4*half, atol=.003)

    def test_training_and_serial_inference(self):
        rng = np.random.default_rng(371)
        photos = rng.integers(0, 256, (3, 24, 24, 3), dtype=np.uint8)
        kernel = np.ones((3, 3))
        samples = list(training_samples(photos[:2], [kernel], pixels=16))
        model = fit_local(samples, steps=2)
        obs = photos[2]
        axes = axis_field(orientation_features(obs, kernel), model[1])
        self.assertEqual(axes.shape, (2, 2, 2))
        images = dict(proposals(obs, kernel, bytes(32), model, obs, obs))
        self.assertEqual(len(images), 40)
        for image in images.values():
            self.assertEqual(image.shape, obs.shape)
            self.assertTrue(np.isfinite(image).all())

    def test_invalid_training_and_shapes(self):
        with self.assertRaises(ValueError):
            fit_axes([])
        with self.assertRaises(ValueError):
            fit_axes([(np.zeros((3, 4, 5)), np.zeros((4, 3, 2)))])
        with self.assertRaises(ValueError):
            orientation_target(np.zeros((13, 12, 2)))
        with self.assertRaises(ValueError):
            list(mix_signed_pairs(np.zeros((3, 2, 4, 4, 3)), np.zeros((2, 2, 2))))
        with self.assertRaises(ValueError):
            axes_to_weights(np.zeros((2, 2, 3)), (12, 12))

import unittest

import numpy as np

from portrait_observed_contrast_940 import (choose, choose_replay, choose_texture, innovation,
                                 layers, replay_costs,
                                 matched_texture, proposals)


class InnovationTest(unittest.TestCase):
    def test_linear(self):
        x = np.random.default_rng(9).normal(size=(80, 80)).astype('f')
        delta, gain = innovation(x, 2*x, 15)
        np.testing.assert_allclose(delta, 0., atol=1.e-5)
        np.testing.assert_allclose(gain, .5*x, atol=1.e-5)

    def test_blank(self):
        x = np.full((512, 512, 3), (24, 120, 90), np.uint8)
        images = list(proposals(x, x))
        self.assertEqual(len(images), 5)
        for a in images+[matched_texture(x, x, .62)]:
            np.testing.assert_array_equal(a, x)

    def test_measured_clarity(self):
        fit = np.ones(15)
        sharp = np.ones(15)
        self.assertEqual(choose(fit, sharp, lambda *_: True), [])
        sharp[4:7] = 1.3
        self.assertEqual(choose(fit, sharp, lambda *_: True), [4, 5])
        self.assertEqual(choose(fit, sharp, lambda *_: False), [4])
        fit[5] = .7
        self.assertEqual(choose(fit, sharp, lambda *_: True), [4])

    def test_texture(self):
        fit = np.array([.72, .75, .82, .81, .8, .7, 1.])
        sharp = np.array([2., 1.1, 1.1, 1., 1.1, 1.1, 1.])
        self.assertEqual(choose_texture(fit, sharp, lambda *_: True), [2, 1])
        self.assertEqual(choose_texture(fit, sharp, lambda *_: False), [2])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            layers(np.zeros((512, 512), np.uint8))
        with self.assertRaises(ValueError):
            matched_texture(None, None, np.nan)
        with self.assertRaises(ValueError):
            choose(np.ones(15), np.full(15, -1.), None)

    def test_replay_blocks_lighting_shift(self):
        photos = np.full((21, 512, 512, 3), 115, np.uint8)
        photos[0] += 40
        c = replay_costs(photos)
        np.testing.assert_allclose(c[0], 40., atol=.01)
        np.testing.assert_allclose(c[1:], 0., atol=.01)
        s = np.ones(21)
        s[:5] = 1.3
        self.assertEqual(choose_replay(np.ones(21), s, c, lambda *_: True), [1, 2])
        self.assertEqual(choose_replay(np.ones(21), s, c, lambda *_: False), [1])

    def test_require_reblur(self):
        sharp = np.ones(21)
        sharp[:3] = 1.4
        costs = np.full((20, 5), 3.)
        costs[2, 2] = 2.
        fit = np.ones(21)
        self.assertEqual(choose_replay(fit, sharp, costs, lambda *_: True,
                                       require_blur=True), [2])
        costs[2] = 0.
        self.assertEqual(choose_replay(fit, sharp, costs, lambda *_: True,
                                       require_blur=True), [])

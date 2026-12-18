import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_aperture_guides as guide


def landmarks():
    p = np.zeros((98, 2), 'f')
    for i, x in enumerate([192., 320.]):
        start = 60+8*i
        p[start:start+8] = np.float32([[-24, 0], [-14, -6], [0, -8], [14, -6],
                                       [24, 0], [14, 5], [0, 7], [-14, 5]])+[x, 240]
        p[96+i] = [x, 240]
    p[76] = [196, 363]
    p[82] = [316, 363]
    p[89:92] = [256, 361]
    p[93:96] = [256, 371]
    return p


class TestApertureGuides(unittest.TestCase):
    def test_occlusion(self):
        y, x = np.mgrid[-20:21, -35:36].astype('f')
        narrow = guide._eye(x, y, 25., 4., (0., 0.))
        wide = guide._eye(x, y, 25., 22., (0., 0.))
        self.assertLess(wide[20, 35], -1.)
        self.assertGreater(wide[20, 51], .3)
        self.assertLess(narrow[20, 51], 0.)
        self.assertTrue(np.all(wide[:, :5] == 0))

    def test_local_outputs_and_replay(self):
        anchor = np.full((512, 512, 3), 128, np.uint8)
        source = anchor.copy()
        camera = guide.BlockMeanCamera(16)
        raw = camera.forward(anchor)
        with patch.object(guide.shape, 'locate', return_value=landmarks()):
            parts = list(guide.decode_parts(anchor, lambda p: p, None))
            views = list(guide.alternatives(raw, anchor, lambda p: p, None))
            unchanged = list(guide.decode_parts(anchor, lambda p: source, None))
        self.assertEqual(len(views), 4)
        self.assertEqual(len({v.tobytes() for _, v, _ in views}), 4)
        np.testing.assert_array_equal(source, anchor)
        for _, p in unchanged:
            np.testing.assert_array_equal(p, anchor)
        for _, p, _ in views:
            np.testing.assert_array_equal(raw, camera.forward(p))
        for _, pic in parts:
            np.testing.assert_array_equal(pic[:162], anchor[:162])
        np.testing.assert_array_equal(parts[0][1][200:276], parts[2][1][200:276])
        np.testing.assert_array_equal(parts[0][1][336:395], parts[3][1][336:395])

    def test_both_sides_of_intermediate(self):
        costs = [0., 2., 2.]
        different = {(1, 2): 'mouth'}
        self.assertEqual(guide.choose([1.]*3, costs, different), (0,))
        self.assertEqual(guide.choose([1.]*3, costs, different, recall=True), (1, 2))
        self.assertEqual(guide.choose([1., .5, 1.], costs, different, recall=True), (0,))
        self.assertEqual(guide.choose([1.]*3, [0., 5., 2.], different, recall=True), (0,))

    def test_clique_not_connected_component(self):
        edges = {(0, 1): 'eyes', (1, 2): 'mouth', (2, 3): 'eyes', (1, 3): 'eyes'}
        self.assertEqual(guide.choose([1.]*4, [0., 2., 2., 2.], edges, recall=True), (1, 2, 3))
        self.assertEqual(guide.choose([1.]*4, [0., 2., 2., 2.], edges), (0, 1))
        del edges[1, 3]
        self.assertEqual(guide.choose([1.]*4, [0., 2., 2., 2.], edges, recall=True), (0, 1))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            guide.choose([1., 1.], [0., np.nan], {})
        with self.assertRaises(ValueError):
            guide.choose([], [], {})
        with self.assertRaises(ValueError):
            guide.predict(np.zeros((33, 32, 3), np.uint8), None, None, None)
        with self.assertRaises(ValueError):
            list(guide.alternatives(np.zeros((32, 32, 3), np.uint8),
                                    np.ones((512, 512, 3), np.uint8), None, None))

    def test_preserve_panel_even_if_middle_is_excluded(self):
        anchor = np.full((512, 512, 3), 128, np.uint8)
        raw = guide.BlockMeanCamera(16).forward(anchor)
        second = anchor.copy()
        second[::2] -= 20
        second[1::2] += 20
        original = [(0, anchor, 2.), (2, second, 3.)]
        with patch.object(guide.shape, 'locate', return_value=landmarks()), \
                patch.object(guide, 'distinct_sets', return_value=([], [1.]*5, {(1, 2): 'eyes'})):
            main, extra = guide.expand(raw, original, lambda x: x, None)
        self.assertIs(main[0][1], anchor)
        self.assertIs(main[1][1], second)
        self.assertEqual([tag for tag, _, _ in extra], [(1, 1), (-1, -1)])
        with self.assertRaises(ValueError):
            guide.expand(raw, original[1:], None, None)

import unittest
import cv2
import numpy as np

import portrait_appearance_separation as method
from portrait_preimage import BlockMeanCamera


class SeparationTest(unittest.TestCase):
    def test_consensus_not_first(self):
        distance = np.abs(np.subtract.outer([0., 2., 3.], [0., 2., 3.]))
        edges = np.zeros((3, 3), bool)
        self.assertEqual(method.representatives([True]*3, distance, edges), [1])
        self.assertEqual(method.representatives([True, False, True], distance, edges), [0])
        edges[0, 2] = edges[2, 0] = True
        self.assertEqual(set(method.representatives([True]*3, distance, edges)), {0, 2})

    def test_graph_validation(self):
        distance = np.zeros((3, 3))
        edges = np.zeros((3, 3), bool)
        for bad in (np.eye(3), distance+np.nan, np.triu(distance+1., 1)):
            with self.assertRaises(ValueError):
                method.representatives([True]*3, bad, edges)
        with self.assertRaises(ValueError):
            method.representatives([False]*3, distance, edges)

    def test_reversible_translation(self):
        rng = np.random.default_rng(421)
        gray = cv2.GaussianBlur(rng.integers(0, 255, (140, 140), np.uint8), (5, 5), 1.)
        field = method._motion(gray, np.roll(gray, 2, 1))
        self.assertGreater(np.median(field[40:-40, 40:-40, 0]), 1.)
        self.assertLess(np.max(np.linalg.norm(field, axis=2)), 4.81)
        self.assertFalse(field[0].any())

    def test_projection(self):
        rng = np.random.default_rng(705)
        anchor = cv2.GaussianBlur(rng.integers(0, 256, (512, 512, 3), np.uint8), (5, 5), 1.)
        camera = BlockMeanCamera(16)
        raw = camera.forward(anchor)
        q = camera.project_smooth(raw, np.roll(anchor, 2, 1))
        parents = [anchor, q, anchor, q, q]
        extra = list(method.variants(raw, parents))
        self.assertEqual(len(extra), 4)
        for pic in extra:
            self.assertTrue(camera.contains(raw, pic))
            np.testing.assert_array_equal(pic[:128], anchor[:128] if pic is extra[0] or pic is extra[1] else q[:128])
        np.testing.assert_array_equal(extra[-1], q)
        with self.assertRaises(ValueError):
            list(method.variants(raw+1, parents))

    def test_unprojected_screen_pair(self):
        p = np.zeros((512, 512, 3), np.uint8)
        self.assertFalse(np.shares_memory(p, method.extrapolate(p, p)))
        with self.assertRaises(ValueError):
            method.extrapolate(p, p[:256])

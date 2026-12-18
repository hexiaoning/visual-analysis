import unittest
from unittest.mock import patch

import numpy as np

import portrait_regional_grid as controls


def landmarks():
    pts = np.zeros((98, 2), dtype=float)
    pts[60:68] = [192, 230]
    pts[68:76] = [320, 230]
    pts[76:88] = [256, 350]
    pts[76], pts[82] = [208, 350], [304, 350]
    pts[79], pts[85] = [256, 339], [256, 361]
    pts[51:60] = [256, 288]
    pts[55, 0], pts[59, 0] = 224, 288
    pts[33:42], pts[42:51] = [192, 196], [320, 196]
    return pts


class RegionTests(unittest.TestCase):
    def test_all_codes(self):
        states = np.arange(54, dtype=float).reshape(9, 6)
        codes, estimate = controls.grid(states)
        self.assertEqual(len(set(map(tuple, codes))), 729)
        for (i, j, k), row in zip(codes, estimate):
            np.testing.assert_array_equal(row, np.r_[states[i, :2], states[j, 2], states[k, 3:]])
        with self.assertRaises(ValueError):
            controls.grid(np.ones((0, 6)))

    def test_compose(self):
        seams, support = controls.support(landmarks())
        for y in seams:
            self.assertEqual(y % 16, 0)
            self.assertFalse(support[:, y-4:y+4].any())
        self.assertTrue(np.all((support > 0).sum(0) <= 1))
        raw = np.full((32, 32, 3), 128, 'u1')
        pattern = (np.indices((512, 512))[1] % 2 * 2 - 1)[:, :, None]
        pics = [(128 + i*pattern + np.zeros(3)).astype('u1') for i in range(3)]
        for code in controls.product(range(3), repeat=3):
            image = controls.compose(pics, seams, code)
            np.testing.assert_array_equal(image.reshape(32, 16, 32, 16, 3).mean((1, 3)), raw)
            self.assertEqual(image[seams[0], 1, 0], 128+code[1])
        with self.assertRaises(ValueError):
            controls.compose(pics, (257, 320), (0, 1, 2))

    def test_projection_and_replay(self):
        guide = np.full((512, 512, 3), 128, 'u1')
        raw = guide[:32, :32].copy()
        with patch.object(controls, 'locate', return_value=landmarks()), patch.object(
                controls, 'steer', return_value=1), patch.object(
                controls, 'controls', return_value=[np.zeros(8)]):
            seams, rows = controls.sources(raw, guide, lambda x: 0,
                                          lambda f: guide+30*f, None, None)
        self.assertEqual(len(rows), 2)
        for seam in seams:
            np.testing.assert_array_equal(rows[1][0][seam-4:seam+4], guide[seam-4:seam+4])
        total = rows[1][0].reshape(32, 16, 32, 16, 3).sum((1, 3))
        np.testing.assert_array_equal((total+128)//256, raw)
        with patch.object(controls, 'locate', return_value=np.zeros((98, 2))):
            _, result = controls.sources(raw, guide, lambda p: p, lambda p: p, None, None)
            self.assertEqual(len(result), 1)

    def test_shape_and_texture_must_coincide(self):
        base = (np.zeros(6), np.zeros((4, 10)))
        state, bands = np.zeros(6), np.zeros((4, 10))
        state[2] = 2.
        bands[-1] += .1
        self.assertFalse(controls.distinct(base, (state, bands)))
        bands[2] += .1
        self.assertTrue(controls.distinct(base, (state, bands)))

    def test_planning_and_training(self):
        rng = np.random.default_rng(115)
        w = controls.regression(rng.normal(size=(64, 12)))
        np.testing.assert_allclose(w.sum(1), 0., atol=1.e-6)
        self.assertEqual(w.shape, (8, 64))
        states = rng.normal(size=(45, 6))
        allowed = np.ones(45, bool)
        allowed[1:6] = False
        with patch('portrait_joint_views.support', return_value=states):
            ids = controls.rank(states, {}, allowed, 40)
            self.assertEqual(ids[0], 0)
            self.assertTrue(all(allowed[ids]))
            self.assertEqual(len(ids), len(set(ids)))

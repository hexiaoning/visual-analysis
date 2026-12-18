import unittest
import unittest.mock
import numpy as np
import cv2

import portrait_aperture_guides as guide
import portrait_brow_coverage as model
from test_portrait_aperture_guides import landmarks


class TestBrowCoverage(unittest.TestCase):
    def test_calibration_invariant_to_order_and_units(self):
        rng = np.random.default_rng(39)
        x = rng.normal(size=(34, 6))
        drift = rng.normal(size=(34, 6))*.12+.22
        y = x+drift
        calibration = model.fit(x, y)
        other = model.fit(x[::-1], y[::-1])
        for key in calibration:
            np.testing.assert_allclose(calibration[key], other[key], atol=1.e-10)
        state = np.array([15., 36., 42., 120., 0., 5.])
        requested = list(model.plans(state, calibration))
        self.assertEqual(len(requested), 5)
        self.assertTrue(all(np.isfinite(z).all() and z[4] == 0 for z in requested))
        self.assertFalse(np.allclose(requested[1], requested[4]))
        with self.assertRaises(ValueError):
            model.fit(x[:10], y[:10])
        with self.assertRaises(ValueError):
            list(model.plans(state, dict(calibration, scale=np.zeros(6))))

    def test_distinct_set_and_gates(self):
        x = np.zeros((6, 6))
        x[1, 1] = 1.2
        x[2, 1] = -1.2
        x[3, 2] = 2.
        x[4, 4] = 2.
        x[5] = x[1]
        ids = model.representatives(x, [0., 1., 1., 4., 1., 2.], [1., 1., 1., 1., .5, 1.])
        self.assertEqual(ids, (0, 1, 2))
        self.assertEqual(model.representatives(np.zeros((3, 6)), [0.]*3, [1.]*3), (0,))
        with self.assertRaises(ValueError):
            model.representatives(x, [0.]*6, [1., np.nan]+[1.]*4)

    def test_bridge(self):
        p = landmarks()
        p[54] = [256, 290]
        img = np.full((512, 512, 3), 180, np.uint8)
        self.assertFalse(guide.bridge_edge(img, p))
        cv2.line(img, (250, 240), (260, 240), (0, 0, 0), 3)
        self.assertFalse(guide.bridge_edge(img, p))
        cv2.line(img, (217, 231), (296, 249), (0, 0, 0), 3)
        self.assertTrue(guide.bridge_edge(img, p))
        with unittest.mock.patch.object(guide.shape, 'locate', return_value=p):
            views = list(guide.decode_parts(img, lambda x: x, None, protect_bridge=True))
        self.assertEqual([name for name, _ in views], [(0, 1), (0, -1)])
        for _, view in views:
            np.testing.assert_array_equal(view[:291], img[:291])
            self.assertFalse(np.array_equal(view, img))

    def test_exact_replay(self):
        p = landmarks()
        p[33:42] = [190, 210]
        p[42:51] = [322, 210]
        p[54:60] = [256, 292]
        img = np.full((512, 512, 3), 180, np.uint8)
        cv2.line(img, (170, 206), (214, 206), (25, 15, 12), 7)
        raw = model.BlockMeanCamera(16).forward(img)
        x = np.zeros((24, 6))
        calibration = model.fit(x, x+.28)
        with unittest.mock.patch.object(model.geometry, 'locate', return_value=p):
            results = list(model.pool(raw, img, None, calibration))
        self.assertEqual(len(results), 6)
        self.assertFalse(np.array_equal(results[1][1], img))
        for _, q, _, _ in results:
            blocks = q.reshape(32, 16, 32, 16, 3)
            np.testing.assert_array_equal((blocks.sum((1, 3))+128)//256, raw)

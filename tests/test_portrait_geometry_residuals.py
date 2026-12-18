import unittest
from unittest.mock import patch

import numpy as np
import portrait_geometry_residuals as geometry
from portrait_shape_atlas import SCALES
from portrait_preimage import BlockMeanCamera


class ResidualGeometryTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1407)
        self.x = rng.normal(0, 2, (48, 5, 6))+[14, 30, 65, 100, 12, 8]
        self.y = self.x.mean(1)+rng.normal(0, 2, (48, 6))
        self.model = geometry.calibrate(self.x, self.y)

    def test_leave_one_out(self):
        model = self.model
        data = geometry._features(self.x/SCALES)
        z = np.column_stack([np.ones(len(data)), (data-model['mean'])/model['scale']])
        target = (self.y-self.x.mean(1))/SCALES
        for idx in [0, 17, 38]:
            mask = np.arange(len(data)) != idx
            x = z[mask]
            penalty = np.diag([0.]+[1.4*len(data)]*12)
            beta = np.linalg.solve(x.T@x + penalty, x.T@target[mask])
            np.testing.assert_allclose(model['errors'][idx], target[idx]-z[idx]@beta, atol=1.e-10)

    def test_permutation_invariance(self):
        center, cloud = geometry.distribution(self.x[2], self.model)
        self.assertEqual(cloud.shape, (48, 6))
        other, shifted = geometry.distribution(self.x[2, [0, 3, 1, 4, 2]], self.model)
        np.testing.assert_allclose(other, center)
        np.testing.assert_allclose(cloud, shifted)
        np.testing.assert_allclose(cloud-center, self.model['errors'])

    def test_avoids_covered_and_repeated_goals(self):
        cloud = np.repeat(np.array([0., 0., 1., 5.])[:, None], 6, axis=1)
        actual = [cloud[0]]
        first = geometry._request(cloud, actual, [])
        np.testing.assert_equal(first, cloud[3])
        np.testing.assert_equal(geometry._request(cloud, actual, [first]), cloud[2])

    def test_requires_valid_pairs(self):
        for x in (self.x[:12], self.x[:, 1:], self.x*np.nan):
            with self.assertRaises(ValueError):
                geometry.calibrate(x, self.y[:len(x)])
        with self.assertRaises(ValueError):
            geometry.distribution(self.x[1, :3], self.model)
        with self.assertRaises(ValueError):
            list(geometry.variants(np.zeros((32, 32, 3), 'u1'), [], self.model, None))

    def test_actual_warp_replays_and_keeps_border(self):
        points = np.tile([256., 300.], (98, 1))
        points[33:42], points[42:51] = [192, 210], [320, 210]
        for start, x in ((60, 192), (68, 320)):
            points[start:start+8, 0] = x
            points[start:start+8, 1] = [240, 232, 232, 232, 240, 248, 248, 248]
        points[55, 0], points[59, 0] = 223, 289
        points[76], points[82] = [201, 365], [311, 365]
        points[89:92, 1], points[93:96, 1] = 366, 378
        cam = BlockMeanCamera(16)
        pic = np.random.default_rng(42).integers(0, 256, (512, 512, 3), dtype='u1')
        raw = cam.forward(pic)
        with patch.object(geometry.stats, 'locate', return_value=points):
            items = list(geometry.variants(raw, [pic]*5, self.model, None, count=2))
        self.assertEqual(len(items), 2)
        for result, info in items:
            self.assertTrue(cam.contains(raw, result))
            np.testing.assert_equal(pic[:128], result[:128])
            self.assertFalse(np.array_equal(pic, result))
            self.assertIn(info['attempts'], (1, 2))
        with self.assertRaises(ValueError):
            list(geometry.variants(255-raw, [pic]*5, self.model, None))

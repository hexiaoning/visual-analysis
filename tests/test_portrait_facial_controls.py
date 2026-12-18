import unittest
from unittest.mock import patch

import numpy as np

import portrait_facial_controls as controls


def landmarks():
    pts = np.zeros((98, 2), dtype=float)
    pts[60:68] = [192, 230]
    pts[68:76] = [320, 230]
    pts[76:88] = [256, 350]
    pts[76], pts[82] = [208, 350], [304, 350]
    pts[79], pts[85] = [256, 339], [256, 361]
    return pts


class ExpressionTests(unittest.TestCase):
    def test_regression_ignores_units_and_offset(self):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(180, 12))
        w = controls.regression(data)
        self.assertEqual(w.shape, (4, len(data)))
        np.testing.assert_allclose(w.sum(1), 0., atol=1.e-6)
        np.testing.assert_allclose(w, controls.regression(4*data+11), atol=1.e-6)
        self.assertListEqual(np.argmax(w @ data, axis=1).tolist(), [0, 6, 4, 8])
        with self.assertRaises(ValueError):
            controls.regression(data[:14])
        with self.assertRaises(ValueError):
            controls.regression(data*0)

    def test_preserve_fine_layers_and_input(self):
        features = [np.zeros((1, 16, 4), 'f') for _ in range(15)]
        basis = [np.ones((4, 16, 4), 'f') for _ in range(9)]
        edited = controls.steer(features, basis, (1., 0., 0., 0.))
        self.assertFalse(edited[0][:, :2].any())
        self.assertTrue(edited[8].all())
        self.assertFalse(any(f.any() for f in features))
        for i in range(9, 15):
            self.assertIs(edited[i], features[i])
        with self.assertRaises(ValueError):
            controls.steer(features, basis, [np.nan]*4)

    def test_exact_cross(self):
        eyes, mouth, seam = controls.masks(landmarks())
        self.assertFalse(eyes[seam-4:].any())
        self.assertFalse(mouth[:seam+4].any())
        self.assertGreater(eyes[230, 192], .95)
        self.assertGreater(mouth[350, 256], .95)
        data = np.indices((512, 512))[1] % 2 * 2 - 1
        a = np.broadcast_to((128+30*data)[:, :, None], (512, 512, 3)).astype('u1')
        b = 256.-a.astype(float)
        e = np.ones((32, 32, 3), 'f')
        parents = [(a, e), (b.astype('u1'), e*4)]
        mixed = list(controls.combine(parents, seam))
        self.assertEqual(len(mixed), 4)
        for (i, j), image, cost in mixed:
            avg = image.reshape(32, 16, 32, 16, 3).mean((1, 3))
            self.assertTrue(np.all(avg == 128.))
            self.assertAlmostEqual(cost**2, (seam*(1+3*i)+(512-seam)*(1+3*j))/512)
        with self.assertRaises(ValueError):
            list(controls.combine(parents, seam+1))

    def test_duplicates_and_false_differences(self):
        source = np.full((512, 512, 3), 128, 'u1')
        variants = [(0, source, 1.), (1, source.copy(), 1.)]
        changes = landmarks()
        changes[60:63, 1] += 16
        with patch.object(controls, 'locate', side_effect=[landmarks(), changes]):
            ids, info = controls.select(variants, None)
        self.assertEqual(ids, [0])
        self.assertEqual(info['min_change'], [])
        with self.assertRaises(ValueError):
            controls.select(variants, None, 0)

    def test_balanced_grid(self):
        labels = [(i, j) for i in range(3) for j in range(3)]
        dist = np.ones((9, 9)) - np.eye(9)
        visible = dist.copy()
        visible[0, 4] = visible[4, 0] = 0.
        ids = controls.balanced(labels, range(9), visible, dist, np.ones(9), 3)
        self.assertEqual(len(ids), 3)
        self.assertFalse(0 in ids and 4 in ids)
        self.assertTrue(all(len({labels[i][c] for i in ids}) == 3 for c in (0, 1)))
        alone = controls.balanced(labels, [2, 6], 0*visible, dist, np.ones(9), 3)
        self.assertEqual(len(alone), 1)
        self.assertIn(alone[0], [2, 6])
        with self.assertRaises(ValueError):
            controls.balanced(labels, [], visible, dist, np.ones(9), 3)

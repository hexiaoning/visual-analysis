import unittest

import numpy as np

from portrait_patch_972 import preference, select, features, render, compile_network


class PatchTests(unittest.TestCase):
    def test_flat(self):
        q = np.full((512, 512, 3), 170, np.uint8)
        np.testing.assert_allclose(features(q), 0., atol=1.e-5)

    def test_bounds(self):
        q = np.zeros((512, 512, 3), np.uint8)
        q[:, :, 2] = 255
        values = np.zeros((5, 512, 512), 'f')
        values[0] = 100.
        values[1] = -100.
        output = render(q, values)
        self.assertEqual(output[0, 40, 40].tolist(), [32, 32, 255])
        self.assertEqual(output[1, 40, 40].tolist(), [0, 0, 223])
        np.testing.assert_array_equal(output[2], q)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            features(np.zeros((4, 4, 3), np.uint8))
        with self.assertRaises(ValueError):
            render(None, np.full((5, 512, 512), np.nan))

    def test_network(self):
        p = {}
        for j in range(5):
            k = 16 if j < 4 else 5
            p[f'{2*j}.weight'] = np.zeros((k, 16 if j else 1, 3, 3), 'f')
            p[f'{2*j}.bias'] = np.arange(k, dtype='f')
        net = compile_network(p, size=48)
        out = net([np.ones((1, 1, 48, 48), 'f')])[0]
        self.assertEqual(out.shape, (1, 5, 48, 48))
        np.testing.assert_array_equal(out[0, :, 2, 2], np.arange(5))

    def test_rank(self):
        h = np.zeros((2, 5, 4), bool)
        h[0, 1] = True
        h[:, 0, :2] = True
        order = preference(h)
        self.assertEqual(order, [2, 1, 3, 4, 5])
        row = dict(fit=[1.]*6, edge=[1.]*6)
        self.assertEqual(select(row, order, lambda i, j: False), [2])
        row['fit'][2] = .5
        self.assertEqual(select(row, order, lambda i, j: False), [1])
        with self.assertRaises(ValueError):
            select(row, [1, 1, 3, 4, 5], None)
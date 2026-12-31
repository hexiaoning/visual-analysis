import unittest

import numpy as np

from portrait_branches import alternatives, branch_loss, measured_features


class BranchTests(unittest.TestCase):
    def test_block_not_individual_pixel(self):
        p = np.tile(np.repeat([0., 1., 2.], 4), (2, 1))
        y = np.array([[0.]*4, [1.]*4])
        self.assertEqual(branch_loss(p, y, 1, 0.)[0], 0.)
        loss, grad, _ = branch_loss(p, y, 2, 0.)
        self.assertEqual(loss, .5)
        self.assertFalse(grad[:, 8:].any())
        self.assertTrue(grad[0, 4] == -grad[1, 0] > 0.)

    def test_derivative_and_permutation(self):
        rng = np.random.default_rng(3)
        p = rng.normal(size=(6, 12))
        y = rng.normal(size=(6, 4))
        loss, grad, _ = branch_loss(p, y, 3)
        for idx in np.ndindex(p.shape):
            step = np.zeros_like(p)
            step[idx] = 1.e-5
            d = branch_loss(p+step, y, 3)[0]-branch_loss(p-step, y, 3)[0]
            self.assertAlmostEqual(grad[idx], d/2.e-5, places=7)
        self.assertAlmostEqual(branch_loss(np.roll(p, 4, 1), y, 3)[0], loss)

    def test_spatial_and_time_order(self):
        w = [np.zeros(s, 'f') for s in [(174, 1), 1, (1, 1), 1, (1, 12)]]
        w.append(np.arange(12, dtype='f'))
        x = np.zeros((192, 192), 'f')
        t = np.broadcast_to(np.arange(4, dtype='f')[:, None, None], (4, 192, 192))
        z = alternatives(x, t, w)
        np.testing.assert_array_equal(z[:, :, 50, 120], np.arange(12).reshape(3, 4)*3+np.arange(4))

    def test_invalid_blocks(self):
        for block in (0, -1, 3, True):
            with self.assertRaises(ValueError):
                branch_loss(np.zeros((4, 12)), np.zeros((4, 4)), block)

    def test_padding_does_not_change_score(self):
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        copy = image.copy()
        copy[:226] = 0
        mask = np.ones((512, 512), np.float32)
        mask[:226] = 0.
        a, b = measured_features([image, copy], mask)
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(float(a@b), 1., places=5)
        mask[:280] = 0.
        with self.assertRaises(ValueError):
            measured_features([image], mask)

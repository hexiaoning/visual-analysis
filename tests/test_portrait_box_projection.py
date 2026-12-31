import unittest

import numpy as np

from portrait_box_projection import block_mean, project_detail


class ProjectionTests(unittest.TestCase):
    def test_clipped(self):
        rng = np.random.default_rng(11)
        source = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
        y = rng.choice(np.array([0, 255], dtype=np.uint8), size=source.shape)
        source[:16] = 0
        source[-16:] = 255
        for side in (1, 2, 4, 8, 16, 32):
            out = project_detail(source, y, side)
            self.assertEqual(out.dtype, np.uint8)
            err = block_mean(source, side)-block_mean(out, side)
            self.assertLessEqual(np.abs(err).max(), .5001)
            if side <= 16:
                np.testing.assert_array_equal(out[:16], source[:16])

    def test_feasible_details_unchanged(self):
        a = np.full((16, 8, 3), 125, dtype=np.uint8)
        b = a.copy()
        b[::2] += 30
        b[1::2] -= 30
        np.testing.assert_array_equal(project_detail(a, b, 4), b)
        np.testing.assert_array_equal(project_detail(a, b, 1), a)
        np.testing.assert_array_equal(project_detail(b, b, 8), b)

    def test_invalid(self):
        p = np.zeros((24, 16, 3), dtype=np.uint8)
        for other, n in [(p[:-1], 4), (p.astype(float), 4), (p, 0), (p, 5)]:
            with self.assertRaises(ValueError):
                project_detail(p, other, n)

import os
import unittest

import numpy as np

import portrait_exterior_support as ext


class Tests(unittest.TestCase):
    def test_paired_population(self):
        c = np.arange(6.)+2
        rows = np.arange(6.)*np.ones((16, 1))
        z = ext.population(c, rows)
        self.assertEqual(z.shape, (48, 6))
        np.testing.assert_allclose(z[0]-c, rows[0]/ext.SCALES)
        with self.assertRaises(ValueError):
            ext.population(c, rows*np.nan)

    def test_exclusion_and_preservation(self):
        states = np.repeat([[0.], [1.], [2.], [3.], [4.]], 6, axis=1)
        edges = ~np.eye(5, dtype=bool)
        edges[0, 4] = edges[4, 0] = False
        rec = dict(edges=edges, diagnostics=[dict(eligible=i != 3) for i in range(5)])
        idx, loss = ext.select(states, states, rec, [0, 1], 2)
        self.assertEqual(idx, [0, 1, 2])
        self.assertLess(loss[-1], loss[0])
        with self.assertRaises(ValueError):
            ext.select(states, states, rec, [0, 4], 5)
        with self.assertRaises(ValueError):
            ext.select(states, states, rec, [0, 1], 2, limit=-1)

    def test_no_repeated_gain(self):
        x = np.ones((5, 6))
        rec = dict(edges=~np.eye(5, dtype=bool), diagnostics=[dict(eligible=True)]*5)
        self.assertEqual(ext.select(x, x, rec, [1], 2), ([1], [0.]))

    def test_strain_limit(self):
        y, x = np.mgrid[112:432, 112:400]
        base = np.stack((x, y), 2)
        same, gain, norm = ext.limit_strain(base)
        self.assertEqual((gain, norm), (1., 0.))
        np.testing.assert_array_equal(same, base)
        # Pure shear has unit determinant, even with a large distortion.
        grid = base.copy()
        grid[..., 0] += 2*y
        mapped, gain, norm = ext.limit_strain(grid)
        self.assertAlmostEqual(norm, 2.)
        self.assertLess(gain, .115)
        self.assertLessEqual(abs(np.diff(mapped-base, axis=0)).max(), .23)

    def test_all_corners(self):
        y, x = np.mgrid[112:432, 112:400]
        base = np.stack((x, y), 2)
        grid = base.astype(float)
        grid[0, -1] += (2., -3.)
        mapped, gain, norm = ext.limit_strain(grid)
        self.assertAlmostEqual(norm, np.sqrt(26.))
        self.assertGreater(gain, 0)
        change = mapped-base
        matrix = np.column_stack((change[0, -1]-change[0, -2], change[1, -1]-change[0, -1]))
        self.assertLessEqual(np.linalg.norm(matrix, ord=2), .23)

    def test_malformed_path(self):
        with self.assertRaises(ValueError):
            ext.Support('exterior.dll')


@unittest.skipUnless(os.environ.get('PORTRAIT_EXTERIOR_DLL'), 'native support required')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.support = ext.Support(os.environ['PORTRAIT_EXTERIOR_DLL'])

    def test_triangle(self):
        x = np.eye(6)[:3]
        y = np.stack([x[0], x.mean(0), np.zeros(6), 2*x[1]])
        w, bounds = self.support.project(x, y)
        answer = np.array([0., 0., 1./np.sqrt(3), 1.])
        np.testing.assert_allclose(bounds[:, 0], answer, atol=2.e-7)
        np.testing.assert_allclose(bounds[:, 1], answer, atol=2.e-7)
        np.testing.assert_allclose(w[-1], [0., 1., 0.])

    def test_deficient(self):
        x = np.repeat([[1.], [1.], [4.]], 6, 1)
        y = np.repeat([[2.], [5.], [-1.]], 6, 1)
        w, bounds = self.support.project(x, y)
        np.testing.assert_allclose(w@x, np.clip(y, 1., 4.))
        np.testing.assert_allclose(bounds[:, 0], [0., np.sqrt(6), 2*np.sqrt(6)], atol=1.e-8)
        self.assertTrue((bounds[:, 0] <= bounds[:, 1]).all())

    def test_extrapolate(self):
        x = np.ones((2, 6))
        y = np.stack([x[0], 2*x[0]])
        index, target, limits = ext._plan(x, y, [], self.support)
        self.assertEqual(index, 1)
        self.assertTrue((target > y[index]).all() and limits[0] > 0)
        self.assertIsNone(ext._plan(x, y, [index], self.support))

    def test_dual(self):
        rng = np.random.default_rng(730)
        for n in (1, 9, 96):
            x = rng.normal(size=(n, 6))
            y = rng.normal(size=(31, 6))
            w, b = self.support.project(x, y)
            offset = w@x-y
            norms = np.linalg.norm(offset, axis=1)
            np.testing.assert_allclose(norms, b[:, 1], atol=1.e-8)
            for j in np.flatnonzero(b[:, 0] > 1.e-6):
                nearest = np.min((x-y[j])@offset[j]/norms[j])
                self.assertAlmostEqual(nearest, b[j, 0], places=6)
            self.assertTrue((b[:, 0] <= b[:, 1]).all())

    def test_invalid(self):
        for bad in [np.ones((0, 6)), np.ones((97, 6)), np.ones((1, 5)), [[np.nan]*6]]:
            with self.assertRaises(ValueError):
                self.support.project(bad, np.zeros((2, 6)))

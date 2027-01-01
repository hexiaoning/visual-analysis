import unittest
import numpy as np

from portrait_detail_transplant_1036 import derivatives, integrate, proposals


class TestGradientIntegration(unittest.TestCase):
    def test_optimality(self):
        random = np.random.default_rng(3)
        a, b, w = random.random((3, 32, 48), dtype=np.float32)
        y = integrate(a, b, w, 2.)
        dy, dx = derivatives(y-a)
        by, bx = derivatives(b-a)
        dy -= .5*(w[1:]+w[:-1])*by
        dx -= .5*(w[:, 1:]+w[:, :-1])*bx
        residual = (y-a)/4
        residual[1:] += dy
        residual[:-1] -= dy
        residual[:, 1:] += dx
        residual[:, :-1] -= dx
        np.testing.assert_allclose(residual, 0, atol=2e-6)
        self.assertAlmostEqual(y.mean(), a.mean(), places=6)

    def test_empty_support(self):
        a, b = np.random.default_rng(4).normal(size=(2, 8, 10)).astype('f')
        np.testing.assert_array_equal(integrate(a, b, np.zeros_like(a), 1.), a)

    def test_bad_weights(self):
        a = np.ones((8, 8), 'f')
        for w in (a*2, a*np.nan, a[:2]):
            with self.assertRaises(ValueError):
                integrate(a, a, w, 2.)

    def test_same(self):
        p = np.full((512, 512, 3), 78, 'uint8')
        for q in proposals(p, p.copy()):
            np.testing.assert_array_equal(p, q)

    def test_selection(self):
        from portrait_detail_transplant_1036 import decide
        p = np.zeros((4, 4))
        rec = dict(det=[1.]*3, ids=[1], eligible=[1, 2], links=[], eye=[1., .9, .8], train=[1.]*3)
        self.assertEqual(decide([p, p, p], rec)['ids'], [0])
        self.assertEqual(decide([p, p, p+1], rec)['ids'], [2])
        rec['links'] = [[0, 2]]
        self.assertEqual(decide([p, p, p+1], rec)['ids'], [0, 2])

    def test_infer_matching_anchor(self):
        from portrait_detail_transplant_1036 import infer
        a = np.random.default_rng(44).integers(0, 256, (512, 512, 3), 'uint8')
        pics, r = infer(a, lambda x: (x, x), (np.zeros(9), np.ones(9)), lambda p: .99)
        self.assertEqual(r['ids'], [0])
        self.assertEqual(len(r['edge']), len(pics))
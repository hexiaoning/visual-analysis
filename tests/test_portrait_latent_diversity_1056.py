import unittest
import numpy as np

from portrait_latent_diversity_1056 import variations


class LatentTest(unittest.TestCase):
    def test_preserves_late_codes_and_center(self):
        x = np.random.default_rng(8).normal(size=(9,8192)).astype('f')
        views = list(variations(x))
        self.assertEqual(len(views),13)
        np.testing.assert_array_equal(views[0],x[:1])
        for a,b in zip(views[1::2],views[2::2]):
            self.assertGreater(np.linalg.norm(a-b),1)
            np.testing.assert_allclose((a+b)/2,x[:1],atol=1e-6)
            for y in (a,b):
                np.testing.assert_array_equal(y[:,4096:],x[:1,4096:])

    def test_no_spread(self):
        self.assertEqual(len(list(variations(np.ones((5,8192))))),1)

    def test_bad_codes(self):
        for x in (np.zeros((1,8192)),np.zeros((2,512)),np.full((2,8192),np.nan)):
            with self.assertRaises(ValueError):
                list(variations(x))
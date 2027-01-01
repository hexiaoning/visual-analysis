import unittest

import numpy as np

from portrait_drift_981 import correct, choose, candidates


class DriftTests(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 100, dtype='uint8')
        self.x[:, 256:] = 155
        self.q = self.x.copy()
        self.q[::2] += 30

    def test_stationary(self):
        a, b, c, d = correct(self.x, self.q, self.q)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(c, d)

    def test_changes_discounted(self):
        a, b, c, d = correct(self.x, self.q, self.x)
        np.testing.assert_array_equal(a, b)
        err = lambda x: np.linalg.norm(x.astype('f')-self.x)
        self.assertLess(err(d), err(c))

    def test_no_face(self):
        bank = np.stack([self.x]*4)
        self.assertEqual(choose(self.x, bank, lambda p: False)['ids'], [])

    def test_input_chain(self):
        calls = []
        def render(p):
            calls.append(p)
            return self.q
        pics, info = candidates(self.x, render, lambda p: True)
        self.assertIs(calls[0], self.x)
        self.assertIs(calls[1], self.q)
        self.assertEqual(len(calls), 2)
        self.assertEqual(pics.shape, (4, 512, 512, 3))
        self.assertEqual(len(info['fit']), 5)

    def test_reject_mismatched(self):
        with self.assertRaises(ValueError):
            correct(self.x, self.x[:4], self.x)

    def test_repeated_fine_detail(self):
        from portrait_drift_981 import persistent_detail
        np.testing.assert_array_equal(persistent_detail(self.x, self.x, self.x, 2.), self.x)
        with self.assertRaises(ValueError):
            persistent_detail(self.x, self.x, self.q, 0.)
        y = persistent_detail(self.x, self.q, self.q, 1.)
        self.assertGreater(y[:, :64].std(), self.x[:, :64].std())

    def test_no_amplification(self):
        from portrait_drift_981 import attenuation
        np.testing.assert_array_equal(attenuation(self.q, [1., .9]), self.q)
        result = attenuation(self.q, [2., 1.25])
        self.assertLess(result[:, :64].std(), self.q[:, :64].std())
        with self.assertRaises(ValueError):
            attenuation(self.q, [0., 1.])
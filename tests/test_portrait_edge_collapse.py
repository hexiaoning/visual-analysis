import unittest

import numpy as np

from portrait_edge_collapse import choose, proposals, inject_boundaries, select_generated


class EdgeCollapseTest(unittest.TestCase):
    def test_uniform(self):
        x = np.full((512, 512, 3), [98, 114, 202], dtype=np.uint8)
        for p in proposals(x, 3.75):
            np.testing.assert_array_equal(p, x)

    def test_alternatives(self):
        x = np.arange(512, dtype=float)-255.5
        profile = np.rint(127.5+90*np.tanh(x/6)).astype(np.uint8)
        src = np.broadcast_to(profile[None, :, None], (512, 512, 3)).copy()
        main, low, high = proposals(src, 3.75)
        self.assertGreater(int(main[0, 256, 0]), int(src[0, 256, 0]))
        self.assertLess(low[0, 256, 0], main[0, 256, 0])
        self.assertGreater(high[0, 256, 0], main[0, 256, 0])
        np.testing.assert_allclose(low, 255-high[:, ::-1], atol=1)

    def test_gate(self):
        self.assertEqual(choose(np.zeros(14), lambda *_: True), [])
        self.assertEqual(choose(np.ones(14), lambda *_: False), [3])
        self.assertEqual(choose(np.ones(14), lambda *_: True), [3, 0])

    def test_invalid(self):
        x = np.zeros((512, 512, 3), np.uint8)
        for s in (0, 13, np.nan):
            with self.assertRaises(ValueError):
                proposals(x, s)
        with self.assertRaises(ValueError):
            proposals(x[:, :20], 2)

    def test_injection_order_and_no_mutation(self):
        src = np.zeros((512, 512, 3), np.uint8)
        src[:, 256:] = 200
        priors = np.full((6, 512, 512, 3), 100, np.uint8)
        result = inject_boundaries(src, priors)
        self.assertEqual(result.shape, (30, 512, 512, 3))
        np.testing.assert_array_equal(result[:6], priors)
        self.assertGreater(result[-1, 200, 256, 0], 100)
        self.assertLess(result[-1, 200, 255, 0], 100)
        self.assertEqual(int(priors.max()), 100)

    def test_same_generated_base_never_twice(self):
        fit = np.zeros(31)
        fit[[0, 6, 12, 13, 30]] = .80
        sharp = np.ones(31)
        self.assertEqual(select_generated(fit, sharp, lambda *_: True), [0, 13])
        sharp[13] = .6
        self.assertEqual(select_generated(fit, sharp, lambda *_: True), [0])

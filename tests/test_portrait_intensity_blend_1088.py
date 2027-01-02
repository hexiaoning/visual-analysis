import unittest
import numpy as np
from portrait_intensity_blend_1088 import blend


class BlendTests(unittest.TestCase):
    def test_support_and_bands(self):
        x = np.full((512, 512, 3), 100, 'uint8')
        f = np.full((4, 512, 512), 125., 'f')
        mask = np.ones((512, 512), 'f')
        mask[236, 320] = 0.
        f[0, 236, [192, 320]] += 60.
        f[0, 12, 23] += 60.
        pics = blend(x, f, mask)
        self.assertEqual(len(pics), 9)
        np.testing.assert_array_equal(pics[0], x)
        np.testing.assert_array_equal(pics[2], x)
        self.assertTrue((pics[:, 236, 320] == 100).all())
        self.assertTrue((pics[:, 12, 23] == 100).all())
        self.assertEqual(int(pics[1, 236, 192, 0]), 160)
        self.assertEqual(int(pics[5, 236, 192, 0]), 130)
        with self.assertRaises(ValueError):
            blend(x, f[:2], mask)

    def test_selection(self):
        from portrait_intensity_blend_1088 import prefer_blend
        rows = [dict(clear=True, eye=.9, train=.9, detector=.8) for _ in range(9)]
        b = dict(rows=rows, ids=[0], links=[])
        rows[6]["eye"] = .99
        self.assertEqual(prefer_blend(b), [6])
        b["ids"] = [1, 2]
        self.assertEqual(prefer_blend(b), [1, 2])
        b["ids"] = [0]
        for r in rows[5:]:
            r["clear"] = False
        self.assertEqual(prefer_blend(b), [0])
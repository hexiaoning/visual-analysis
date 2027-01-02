import unittest

import numpy as np
from portrait_native_grid_1213 import suppress, low_frequency_branch, select_screen


class NativeGridTest(unittest.TestCase):
    def test_constant(self):
        z = np.full((512, 512, 3), 133, np.uint8)
        np.testing.assert_array_equal(suppress(z), z)
        with self.assertRaises(ValueError):
            suppress(z[:, :200])

    def test_grid(self):
        y, x = np.indices((512, 512))
        value = 123+23*np.cos(2*np.pi*x*.27)+18*np.cos(2*np.pi*y*.29)
        pic = np.repeat(value[..., None], 3, 2).astype('u1')
        result = suppress(pic)
        self.assertLess(result.std(), .2*pic.std())
        self.assertLess(abs(result.mean()-pic.mean()), 1.)

    def test_glare(self):
        y, x = np.indices((512, 512))
        pic = np.full((512, 512, 3), 140, 'u1')
        pic[(x-150)**2+(y-235)**2 < 100] = 248
        pic[(x-252)**2+(y-225)**2 < 100] = 248
        view, mask, _ = low_frequency_branch(pic, np.eye(2, 3))
        self.assertTrue(mask[235, 150])
        self.assertFalse(mask[225, 252])
        self.assertLess(int(view[235, 150].max()), 175)

    def test_preserve_only_passing_proposal(self):
        row = dict(detector=.9, feature=.8, eye=.85, train=.9, raw_eye=.8,
                   raw_other=.85, match=.89, clarity=2., periodicity=0.,
                   inner=[.8]*4, clear=True)
        mask = np.zeros((512, 512), 'u1')
        mask[213:254, 135:170] = 1
        z = np.full((512, 512, 3), 90, 'u1')
        a = z.copy()
        a[225:242, 145:160] = 255
        report = dict(rows=[row, dict(row, clear=False)], links=[])
        self.assertEqual(select_screen(report, [a, z], mask, False)[0], [0])
        report['rows'][1]['clear'] = True
        self.assertEqual(select_screen(report, [a, z], mask, False)[0], [1])

    def test_spatial_limit(self):
        from portrait_native_grid_1213 import limit_glare
        base = np.full((512, 512, 3), 100, 'u1')
        mask = np.zeros((512, 512), 'u1')
        mask[221:248, 140:162] = 1
        out = limit_glare(base, 255-base, mask)
        np.testing.assert_array_equal(out[:, 175:], base[:, 175:])
        self.assertEqual(int(out[230, 150, 0]), 155)
        with self.assertRaises(ValueError):
            limit_glare(base, base, mask*255)
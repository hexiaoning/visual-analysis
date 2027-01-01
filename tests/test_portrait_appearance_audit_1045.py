import unittest

import numpy as np

from portrait_appearance_audit_1045 import generate, audit, ridge


class EdgeTest(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 100, np.uint8)

    def test_flat(self):
        np.testing.assert_array_equal(generate(self.x, self.x), np.stack([self.x]*6))

    def test_edge_sign(self):
        y = self.x[:, :, 0].astype('f')
        y[:, 256:] += 100
        _, _, _, phase = ridge(y, 4.)
        self.assertLess(phase[240, 253], 0)
        self.assertGreater(phase[240, 258], 0)
        np.testing.assert_allclose(phase[:, 253], -phase[:, 258], atol=1.e-4)

    def test_bounds(self):
        x = self.x.copy()
        x[:, 256:] = 250
        result = generate(x, self.x)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[0], self.x)
        self.assertFalse(np.array_equal(result[3], result[4]))
        with self.assertRaises(ValueError):
            generate(x[::2], self.x)

    def test_no_discard_missing(self):
        rows = [{'s': .5, 'fixed': None},
                {'s': .4, 'fixed': {'g': .55, 'detail': True}},
                {'s': .4, 'fixed': {'g': .55, 'detail': False}}]
        self.assertEqual(audit(rows, 'fixed'), dict(total=3, available=2, appearance=3,
                         gradient=2, detail=1, appearance_gradient=2, joint=1))
        with self.assertRaises(ValueError):
            audit([{'s': np.nan, 'fixed': None}], 'fixed')

    def test_common_shift(self):
        from portrait_appearance_audit_1045 import rigid_offset
        from portrait_pose_control_1012 import describe
        rng = np.random.default_rng(52)
        p = rng.integers(0, 256, self.x.shape, dtype=np.uint8)
        a = describe(p, np.ones((512,512),'f'))
        b = tuple(np.roll(x, (2,-2), axis=(0,1)) for x in a)
        self.assertEqual(rigid_offset(b,a), (-2,2))
        self.assertEqual(rigid_offset(a,a), (0,0))
        with self.assertRaises(ValueError):
            rigid_offset(b,a,9)

    def test_fallback(self):
        from portrait_appearance_audit_1045 import fallback
        row = dict(clear=True, detector=.8, eye=.8, train=.8)
        primary = dict(rows=[row]+[dict(row, clear=False)]*4, links=[])
        proposal = dict(rows=[dict(row, eye=.81, train=.803)], ids=[0])
        self.assertEqual(fallback(primary, proposal), ('fusion',[0]))
        proposal['rows'][0]['train'] = .81
        self.assertEqual(fallback(primary, proposal), ('edge',[0]))
        primary['rows'][1] = row
        self.assertEqual(fallback(primary, proposal), ('fusion',[1]))
        with self.assertRaises(ValueError):
            fallback(primary, proposal, margin=-.01)
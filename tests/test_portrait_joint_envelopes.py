import os
import unittest

import numpy as np

import portrait_joint_envelopes as joint


def landmarks():
    p = np.tile([256., 256.], (98, 1))
    p[60:68] = [192., 222.]
    p[68:76] = [320., 222.]
    p[33:42] = [192., 190.]
    p[42:51] = [320., 190.]
    p[55], p[59] = [229., 287.], [283., 287.]
    p[76], p[82] = [205., 359.], [307., 359.]
    p[90], p[94] = [256., 343.], [256., 357.]
    return p


class Coverage(unittest.TestCase):
    def test_calibration(self):
        e = np.ones((12, 6))*joint.SCALES
        x = joint.calibrate(e)
        np.testing.assert_allclose(x[:12], 1.)
        np.testing.assert_allclose(x[12:], .65)
        for bad in [e[:11], e[:, :-1], np.full_like(e, np.inf)]:
            with self.assertRaises(ValueError):
                joint.calibrate(bad)

    def test_safe_controls(self):
        jac = np.eye(6)
        u = joint.bounded(jac, [10., -10.]*3)
        np.testing.assert_array_equal(abs(u), joint.LIMITS)
        self.assertGreater(u[2], 0.)
        self.assertLess(u[3], 0.)

    def test_directions(self):
        goals = np.eye(6)
        np.testing.assert_equal(joint.directions(goals, goals[:5], 1), goals[5:])
        with self.assertRaises(ValueError):
            joint.directions(goals, goals, 7)

    def test_coupled_response(self):
        jac = np.eye(6)
        jac[2, 0] = 1.
        u = joint.solve(jac, np.eye(6)[0])
        self.assertLess(u[2], -.8)
        self.assertLess(np.linalg.norm(jac@u-np.eye(6)[0]), .15)
        np.testing.assert_equal(joint.solve(np.zeros((6, 6)), np.ones(6)), 0.)
        np.testing.assert_equal(joint.solve(jac, 10*np.ones(6)), 1.)
        with self.assertRaises(ValueError):
            joint.solve(jac, [np.nan]*6)

    def test_selection(self):
        x = np.eye(6)
        edges = ~np.eye(6, dtype=bool)
        edges[2, 0] = edges[0, 2] = False
        ids, loss = joint.select(x, x, [True]*5+[False], edges, [0], 2)
        self.assertEqual(ids, [0, 3, 4])
        self.assertTrue(all(np.diff(loss) < 0))
        self.assertEqual(joint.select(x[:1], x, [True]*6, edges, [0], 2)[0], [0])
        for prior in [[0, 2], [1, 1], [3], [-1], []]:
            with self.assertRaises(ValueError):
                joint.select(x, x, [True]*6, edges, prior, 3)


@unittest.skipUnless(os.getenv('PORTRAIT_FLOW_DLL'), 'Compile the native joint flow first')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flow = joint.Flow(os.environ['PORTRAIT_FLOW_DLL'])

    def test_no_change(self):
        grid, area = self.flow.grid(landmarks(), np.zeros(6))
        y, x = np.indices((320, 288))+112
        np.testing.assert_array_equal(grid, np.stack([x, y], axis=-1))
        self.assertEqual(area, 1.)

    def test_orientation_and_borders(self):
        for u in np.random.default_rng(9).choice([-1., 1.], (8, 6)):
            grid, area = self.flow.grid(landmarks(), u)
            dx, dy = np.diff(grid, axis=1), np.diff(grid, axis=0)
            checks = [a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
                      for a in [dx[1:], dx[:-1]] for b in [dy[:, 1:], dy[:, :-1]]]
            self.assertGreater(area, 0.)
            self.assertAlmostEqual(area, min(float(np.min(c)) for c in checks), delta=.0002)
            np.testing.assert_array_equal(grid[0, :, 1], 112.)
            np.testing.assert_array_equal(grid[:, -1, 0], 399.)

    def test_sign_and_invalid(self):
        p = landmarks()
        for i, (x, y, axis, sign) in enumerate([(192, 229, 1, -1), (192, 190, 1, 1),
                                                (283, 287, 0, -1), (307, 359, 0, -1),
                                                (256, 357, 1, -1), (256, 350, 1, -1)]):
            grid, _ = self.flow.grid(p, np.eye(6)[i])
            self.assertGreater((grid[y-112, x-112, axis]-(x, y)[axis])*sign, 1.)
        for u in [[0]*5, [np.nan]*6, [1.01]*6]:
            with self.assertRaises(ValueError):
                self.flow.grid(p, u)
        p[55] = 999
        with self.assertRaises(ValueError):
            self.flow.grid(p, [0]*6)

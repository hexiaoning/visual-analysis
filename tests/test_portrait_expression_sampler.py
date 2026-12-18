import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_expression_sampler as m
from portrait_gaze_evidence import fit, estimate, scenarios


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(714)
        self.x = rng.integers(0, 256, (33, 32, 32, 3), dtype='u1')
        self.y = rng.normal(size=(33, 12))
        self.p = rng.integers(0, 256, (512, 512, 3), dtype='u1')
        self.pts = np.full((98, 2), [256., 260.], dtype='f')
        for start, center, radii, count in [(60, (192, 230), (28, 12), 8),
                                            (68, (320, 230), (28, 12), 8),
                                            (76, (256, 360), (55, 23), 12),
                                            (88, (256, 360), (42, 15), 8)]:
            a = np.arange(count)*2*np.pi/count
            self.pts[start:start+count] = center-np.stack([np.cos(a), np.sin(a)], 1)*radii
        self.pts[96:] = [[192., 230.], [320., 230.]]

    def test_odd_horizontal_even_vertical_and_mouth(self):
        model = fit(self.x[:32], self.y[:32])
        a = estimate(self.x[-1], model)
        b = estimate(self.x[-1, :, ::-1], model)
        np.testing.assert_allclose(a*[-1, 1, 1], b, atol=1.e-8)
        self.assertGreater(abs(a[0]), 1.e-5)

    def test_leave_one_out_actually_removes_reflection(self):
        bank = fit(self.x, self.y)
        smaller = fit(self.x[:-1], self.y[:-1])
        expected = self.y[-1, 6:9]/m.S[6:]-estimate(self.x[-1], smaller)
        np.testing.assert_allclose(bank['errors'][-1], expected, atol=1.e-8)

    def test_bad_training(self):
        with self.assertRaises(ValueError):
            fit(self.x, self.y[:32])
        self.y[4, 7] = np.nan
        with self.assertRaises(ValueError):
            fit(self.x, self.y)

    def test_closed_lips(self):
        self.pts[88:96, 1] = 360.
        np.testing.assert_array_equal(self.p, m._mouth(self.p, self.pts, 40))
        model = fit(self.x, self.y)
        rows = scenarios(self.x[0], np.zeros((13, 9)), np.zeros(6), np.zeros((84, 6)), model)
        self.assertTrue((rows[:84, 8] < 0).all())

    def test_iris_protection(self):
        out = m._eyes(self.p, self.pts, [4., -.5, 0.])
        self.assertTrue(np.any(out != self.p))
        mask = np.zeros(self.p.shape[:2], 'u1')
        for i in (60, 68):
            cv2.fillPoly(mask, [np.rint(self.pts[i:i+8]).astype('i')], 1)
        np.testing.assert_array_equal(self.p[mask == 0], out[mask == 0])
        np.testing.assert_array_equal(m._eyes(self.p, self.pts, [0., 0., 0.]), self.p)

    def test_replay_and_exterior(self):
        raw = m.contour.CAMERA.forward(self.p)
        out = m.render(raw, [self.p], [self.pts], [0, 0, 0], [3., 0., 40.])
        np.testing.assert_array_equal(m.contour.CAMERA.forward(out), raw)
        np.testing.assert_array_equal(out[:128], self.p[:128])
        with self.assertRaises(ValueError):
            m.render(raw, [self.p], [self.pts], [0, 0, 0], [5., 0., 0.])

    def test_only_complete_distinct_eligible_faces(self):
        states = np.arange(5.)[:, None]+np.zeros((1, 9))
        edges = ~np.eye(5, dtype=bool)
        rec = dict(edges=edges, diagnostics=[dict(eligible=i<4) for i in range(5)])
        goals = states[[0, 4]]
        self.assertEqual(set(m.choose(states, goals, rec, 2)), {0, 3})
        edges[0, 3] = edges[3, 0] = False
        self.assertNotEqual(set(m.choose(states, goals, rec, 2)), {0, 3})
        with self.assertRaises(ValueError):
            m.choose(states, goals, rec, 2, preserve=(0, 3))

    def test_finite_observations(self):
        with self.assertRaises(ValueError):
            list(m.variants(None, [self.p]*13, [self.pts]*13,
                            np.full((3, 9), np.nan), [True]*13))

    def test_routes_new_faces(self):
        with patch.object(m.contour.pose.aperture, 'predict', return_value=range(5)), \
             patch.object(m.contour, 'variants', return_value=[(i, {}) for i in range(5, 13)]), \
             patch.object(m.contour.pose.stats, 'locate', return_value=self.pts), \
             patch.object(m, 'search', return_value=(list(range(21)), {'chosen':[2, 16]})):
            got = m.predict(None, None, None, None, None, None, None, None)
        self.assertEqual(got[1], ('expression-4', 16))

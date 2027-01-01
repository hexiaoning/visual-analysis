import unittest

import numpy as np

from portrait_routing_984 import calibrate, choose, describe, route_local, signature, train_local


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.e = np.linspace(1., 1.6, 26)
        self.f = np.linspace(1., .96, 26)
        self.geo = dict(source_to_face=[[1., 0., 0.], [0., 1., 0.]],
                        score=.9, observed_fraction=.8)
        self.q = signature(self.e, self.f, self.geo)
        self.s = np.stack([self.q]*4)
        self.h = np.zeros((4, 25, 4), bool)
        self.h[:, 5] = True

    def test_frozen_model(self):
        model = train_local(self.s, self.h)
        self.h.fill(False)
        self.s.fill(10.)
        self.assertEqual(route_local(self.q, model, self.e[1:], self.f[1:]), [5])
        self.f[6] = .94
        self.assertEqual(route_local(self.q, model, self.e[1:], self.f[1:]), [0])

    def test_protected(self):
        model = train_local(self.s, self.h)
        self.assertEqual(route_local(self.q, model, np.ones(41), np.ones(41), [39, 40]), [39, 40])
        for bad in ([1], [2, 2], [-1, 2], [5, 25]):
            with self.assertRaises(ValueError):
                route_local(self.q, model, self.e[1:], self.f[1:], bad)

    def test_ties(self):
        self.h.fill(True)
        x = describe(self.e, self.f, self.geo)
        w = calibrate(np.stack([x]*4), self.h)
        self.assertEqual(choose(x, w, self.e[1:], self.f[1:]), [0])
        self.assertEqual(route_local(self.q, train_local(self.s, self.h),
                                     self.e[1:], self.f[1:]), [0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            train_local(self.s, self.h.astype(float))
        with self.assertRaises(ValueError):
            signature(self.e[:-1], self.f[:-1], self.geo)
        self.geo['source_to_face'][1][2] = np.nan
        with self.assertRaises(ValueError):
            describe(self.e, self.f, self.geo)
"""Stationary camera routing, quantized replay, and restoration primitives."""
import unittest

import numpy as np

from scripts import portrait_stationary_refine as model


class Identity:
    @staticmethod
    def forward(x):
        return x

    back = forward


class RefinementTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7343)
        self.x = rng.random((12, 16, 3), dtype=np.float32)
        self.features = rng.random((15, 12, 16), dtype=np.float32) - .5

    def test_affine_planes_have_no_curvature_at_image_boundary(self):
        i, j = np.indices((12, 16), dtype=np.float32)
        field = np.stack((i, j, i+j), axis=-1)
        terms = model.reweight(field, .02, .8)
        np.testing.assert_array_equal(model.curvature(field, terms), 0.)

    def test_symmetric_positive_operator(self):
        y = np.flip(self.x, axis=1).copy()
        weights = model.reweight(self.x, .12, .45)
        a = model.curvature(self.x, weights)
        b = model.curvature(y, weights)
        self.assertGreater(float(np.vdot(a, self.x)), 0.)
        self.assertAlmostEqual(float(np.vdot(a, y)), float(np.vdot(b, self.x)), places=4)

    def test_ridge_only_has_closed_form(self):
        source = self.x * .8
        delta = model.refine(Identity, self.x, source, lambda x: x,
                             penalty=0., ridge=.25, fidelity=.75)
        np.testing.assert_allclose(delta, .75*(self.x-source)/1.25, atol=1.e-6)

    def test_curvature_regularization_reduces_jitter(self):
        weights = model.reweight(self.x, .5, 0.)
        delta = model.refine(Identity, self.x, self.x, lambda x: x, power=0., penalty=.01)
        def value(x):
            return np.vdot(x, model.curvature(x, weights))
        self.assertLess(value(self.x+delta), value(self.x))

    def test_bad_optics_fail_closed(self):
        for kw in (dict(ridge=0.), dict(knee=-1.), dict(steps=0), dict(fidelity=np.nan)):
            with self.assertRaises(ValueError):
                model.refine(Identity, self.x, self.x, lambda x: x, **kw)
        with self.assertRaises(ArithmeticError):
            model.refine(Identity, self.x, self.x, lambda x: -x)

    def test_gain_preserves_camera_and_roundtrips_refiner(self):
        features = self.features.copy()
        conditioned = model.condition(features, .65)
        np.testing.assert_array_equal(conditioned[12:], features[12:])
        np.testing.assert_allclose(conditioned[:3]-conditioned[3:6],
                                   .65*(features[:3]-features[3:6]), atol=1.e-7)
        np.testing.assert_allclose(conditioned[6:12], .65*features[6:12])
        result = model.undo(conditioned, features, conditioned[3:6]+.5+.065, .65)
        np.testing.assert_allclose(result, features[3:6]+.5+.1, atol=2.e-7)
        np.testing.assert_array_equal(features, self.features)

    def test_constant_sensor_is_preserved(self):
        features = np.zeros_like(self.features)
        seen = np.full_like(self.x, .5)
        anchor = model.contrast_anchor(features, lambda x: x[3:6]+.5, Identity, seen)
        np.testing.assert_allclose(anchor, seen)

    def test_bad_network_shape_and_invalid_gain(self):
        with self.assertRaises(ValueError):
            model.contrast_anchor(self.features, lambda x: x[:1], Identity, self.x)
        for gain in (0., np.inf, -1.):
            with self.assertRaises(ValueError):
                model.condition(self.features, gain)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        pattern = (np.indices((12, 12)).sum(0) % 2 * 2 - 1).astype(np.float32)
        self.pattern = np.repeat(pattern[..., None], 3, axis=2)
        self.raw = np.uint8(120 + self.pattern*30)
        self.base = .5 + self.pattern*.14
        self.step = self.pattern*.01

    def candidate(self, family, specialist=None, rms=.002):
        return model.Proposal(family, self.base, self.step,
                              lambda image: (rms, .012), specialist or self.fail)

    def test_only_winning_specialist_runs(self):
        calls = []
        def refine():
            calls.append(1)
            return self.base
        inputs = [self.candidate('motion'), self.candidate('motion', refine, .001)]
        result = model.select(self.raw, iter(inputs), self.fail, .2)
        self.assertEqual(calls, [1])
        self.assertEqual(result.camera, 1)
        self.assertEqual(len(result.retained), 1)
        np.testing.assert_array_equal(result.retained[0].pixels, np.rint(self.base*255))

    def test_low_gain_disk_requires_same_view_gap(self):
        def compare(a, b):
            return {f"{side}:{part}": .25 for side in (128, 256, 512)
                    for part in ("eye-left", "eye-right", "nose", "mouth")}
        candidate = self.candidate('disk')
        result = model.select(self.raw, [candidate], compare, .2)
        self.assertEqual(len(result.retained), 2)
        single = model.select(self.raw, [candidate], compare, .3)
        self.assertEqual(len(single.retained), 1)

    def test_failed_secondary_replay_uses_center(self):
        def replay(img):
            return (.002, .01) if np.array_equal(img, np.rint(255*self.base)) else (.002, .019)
        candidate = model.Proposal('motion', self.base, self.step*0., replay,
                                   lambda: self.base+self.step)
        result = model.select(self.raw, [candidate], self.fail, .2)
        self.assertIs(result.retained[0], result.center)

    def test_rejects_unusable_camera_and_flat_output(self):
        bad = self.candidate('motion', rms=.01)
        self.assertIsNone(model.select(self.raw, [bad], self.fail, .2))
        flat = np.full_like(self.base, .5)
        bad = model.Proposal('motion', flat, flat*0., lambda img: (0., 0.), lambda: flat)
        self.assertIsNone(model.select(self.raw, [bad], self.fail, .2))
        with self.assertRaises(ValueError):
            model.select(self.raw, [self.candidate('unknown')], self.fail, .2)


if __name__ == '__main__':
    unittest.main()

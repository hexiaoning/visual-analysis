import unittest
from unittest.mock import patch

import numpy as np

import portrait_tangent as model


class Identity:
    @staticmethod
    def forward(data):
        return data

    back = forward


class TangentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(492)
        self.x, self.z = rng.random((2, 17, 19, 3))*.09
        self.args = dict(noise=.014, power=.78, radius=.48, chroma=1.4)

    def test_transpose(self):
        rng = np.random.default_rng(11)
        gradients = model.gradient(self.x)
        parts = [rng.standard_normal(g.shape) for g in gradients]
        lhs = sum(np.vdot(g, p) for g, p in zip(gradients, parts))
        self.assertAlmostEqual(lhs, np.vdot(self.x, model.transpose(*parts)), places=11)

    def test_symmetric_positive_and_no_checkerboard_nullspace(self):
        system = model.tangent_field(self.x, **self.args)
        self.assertAlmostEqual(np.vdot(self.x, system(self.z)), np.vdot(system(self.x), self.z), places=11)
        self.assertGreater(np.vdot(self.z, system(self.z)), 0.)
        checks = np.indices(self.x.shape[:2]).sum(axis=0) % 2
        stripes = np.repeat(checks[:, :, None], 3, axis=2).astype(float)
        self.assertGreater(np.vdot(stripes, system(stripes)), 0.)
        np.testing.assert_array_equal(system(np.ones_like(self.x)), 0.)

    def test_rotations_and_reflections(self):
        expected = model.tangent_field(self.x, **self.args)(self.z)
        for transform in (np.rot90, np.fliplr, np.flipud):
            observed = model.tangent_field(transform(self.x), **self.args)(transform(self.z))
            np.testing.assert_allclose(observed, transform(expected), atol=1.e-10)

    def test_contour_preserves_normal_contrast(self):
        edge = np.zeros_like(self.x)
        edge[:, 9:] = 1.
        flat = np.zeros_like(edge)
        along = model.tangent_field(edge, **self.args)
        isotropic = model.tangent_field(flat, **self.args)
        self.assertLess(np.vdot(edge, along(edge)), .05*np.vdot(edge, isotropic(edge)))
        ramp = np.indices(edge.shape[:2])[0][:, :, None]*np.ones_like(edge)
        self.assertAlmostEqual(np.vdot(ramp, along(ramp)), np.vdot(ramp, isotropic(ramp)), places=9)

    def test_finite_solver_and_unchanged_inputs(self):
        base = self.x.copy()
        identity = lambda sensor, ridge, strength: lambda data: data
        steps = list(model.refine(Identity(), self.z, base, identity, **self.args,
                                  ridge=.0001, strength=.002, fit=.9, stages=(1, 3)))
        self.assertEqual([s for s, _ in steps], [1, 3])
        self.assertLess(np.linalg.norm(base+steps[-1][1]-self.z), .2*np.linalg.norm(base-self.z))
        np.testing.assert_array_equal(base, self.x)
        self.assertFalse(np.shares_memory(steps[0][1], steps[-1][1]))

    def test_motion_trials_do_not_mutate_calibration(self):
        q = np.array([[.10, 35., .38]]*4)
        trials = list(model.endpoints(q))
        self.assertEqual(len(trials), 5)
        for t in trials:
            p = np.array(t['params'])
            np.testing.assert_allclose(p[:, 0], .10+t['shift'])
            np.testing.assert_array_equal(p[:, 1:], q[:, 1:])
        self.assertTrue((q[:, 0] == .10).all())
        for bad in (q[:2], -q, np.full_like(q, np.nan)):
            with self.assertRaises(ValueError):
                list(model.endpoints(bad))

    def test_replay_is_on_integer_pixels_and_rejects_invalid_proofs(self):
        raw = np.full((5, 7, 3), 120, dtype=np.uint8)
        infer = lambda image: np.ones((4, 3))
        def render(image, params):
            base = image.astype(np.float32)/255.
            return base, base+.012, Identity()
        pre = lambda sensor, ridge, strength: lambda data: data
        def replay(params, image):
            self.assertEqual(image.dtype, np.uint8)
            self.assertFalse(np.array_equal(raw, image))
            d = np.abs(image.astype(float)-raw)/255.
            return float(np.sqrt(np.mean(d*d))), float(np.max(d))
        pool = list(model.candidates(raw, infer, render, pre, replay))
        self.assertTrue(pool)
        self.assertEqual(len(pool), len({row['sha256'] for row, _ in pool}))
        for row, pic in pool:
            self.assertEqual((row['rms'], row['peak']), replay(None, pic))
            self.assertLessEqual(row['rms'], .0055)
        for bad in ((np.nan, .001), (.001, .019), (.006, .01)):
            invalid = lambda params, image: bad
            self.assertEqual(list(model.candidates(raw, infer, render, pre, invalid)), [])

    def test_compact_preference_and_distinctness(self):
        raw = np.zeros((5, 5, 3), dtype=np.uint8)
        def trial(shift, scale, value):
            return dict(params=np.ones((4, 3)), shift=shift, scale=scale, rms=.001, peak=.004), raw+value
        base = trial(0., 1.25, 10)
        longer = trial(.23, 1.16, 20)
        def pick(options, gap):
            def compare(a, b):
                return {(128, 'mouth'): gap}
            with patch.object(model, "candidates", return_value=options) as generate:
                kept, _ = model.representatives(raw, None, None, None, None, compare, .19)
                self.assertTrue(generate.call_args.kwargs['compact'])
            return [note['shift'] for note, _ in kept]
        self.assertEqual(pick([], .22), [])
        self.assertEqual(pick([base, longer], .12), [.23])
        self.assertEqual(pick([base, longer], .22), [.23, 0.])
        self.assertEqual(pick([base, trial(.23, .5568, 10)], .22), [0.])
        self.assertEqual(pick([base, trial(.23, .5568, 20)], .22), [0.])
        self.assertEqual(pick([trial(.23, .5568, 20)], .22), [])


if __name__ == '__main__':
    unittest.main()

import unittest

import numpy as np

from portrait_gap_modes import directional_moments, fit_directions


class DirectionTests(unittest.TestCase):
    def test_two_coherent_axes_and_reversed_labels(self):
        x = np.eye(2).reshape(2, 1, 1, 2)
        y = np.zeros(x.shape[:3])
        rows = []
        for direction in (0, 0, 0, 1, 1):
            rows.append(directional_moments(x, y, x[..., direction]))
            rows.append(directional_moments(x, x[..., direction], y))
        w = fit_directions(rows, 2, ridge=1.e-6)
        np.testing.assert_allclose(np.abs(w).max(axis=1), 1., atol=2.e-6)
        np.testing.assert_allclose(w.T @ w, np.eye(2), atol=3.e-6)
        one = fit_directions(rows, 1)
        self.assertGreater(np.linalg.norm(one), .2)

    def test_moments_match_direct_whole_frame_loss(self):
        rng = np.random.default_rng(149)
        x = rng.normal(size=(9, 12, 3, 4))
        a, b = rng.normal(size=(2, 9, 12, 3))
        w = rng.normal(size=4)
        g, c = directional_moments(x, a, b, stride=2)
        change = (b - a)[::2, ::2]
        proposed = x[::2, ::2] @ w
        direct = min(np.sum((change + sign * proposed)**2) for sign in (-1, 1))
        energy = np.sum(change**2)
        self.assertAlmostEqual((direct-energy) / max(energy, change.size),
                               w @ g @ w - 2 * abs(c @ w))

    def test_flat_and_collinear_signals(self):
        x = np.ones((4, 5, 3, 2))
        a = np.zeros(x.shape[:3])
        row = directional_moments(x, a, a)
        np.testing.assert_array_equal(fit_directions([row], 1), np.zeros((2, 1)))
        other = directional_moments(x, a, a+1)
        self.assertTrue(np.isfinite(fit_directions([row, other], 2)).all())

    def test_invalid_fit(self):
        row = (np.eye(1), np.ones(1))
        for rows, count in (([], 1), ([row], 0), ([row, row], 2), ([(np.zeros((2, 1)), np.ones(1))], 1)):
            with self.assertRaises(ValueError):
                fit_directions(rows, count)
        x = np.ones((4, 5, 3, 2))
        with self.assertRaises(ValueError):
            directional_moments(x, x[..., 0], 1.)
        with self.assertRaises(ValueError):
            directional_moments(x, x[..., 0], x[..., 1], 0)

    def test_proposals_preserve_center_and_calibrated_strength(self):
        from portrait_gap_modes import paired_proposals
        from portrait_ordered_inverse import features

        rng = np.random.default_rng(370)
        raw = rng.integers(0, 256, size=(14, 17, 3), dtype=np.uint8)
        psf = np.ones((3, 3))
        k = features(raw, psf)[1].shape[-1]
        weights = [rng.normal(size=(k, n)) for n in (2, 1, 4)]
        for anchor in [None, raw]:
            generated = dict(paired_proposals(raw, psf, *weights, 6., anchor=anchor))
            self.assertEqual(len(generated), 17 if anchor is None else 16)
            mid = generated['center'] if anchor is None else raw.astype(float)
            scales = [(.25, .5, .75, 1.), (.64,) * 4] if anchor is None else [
                (.08, .16, .32, .64), (.25,) * 4]
            for method, gains in zip(('one', 'modes'), scales):
                for i, gain in enumerate(gains):
                    a, b = [generated[f'{method}/{i}/{s}'] for s in (-1, 1)]
                    np.testing.assert_allclose((a+b)*.5, mid, atol=1.e-10)
                    self.assertAlmostEqual(np.sqrt(np.mean((b-a)**2)), 6 * gain)
        with self.assertRaises(ValueError):
            list(paired_proposals(raw, psf, *weights, -1.))
        with self.assertRaises(ValueError):
            list(paired_proposals(raw, psf, *weights, 1., anchor=raw[:-1]))
        with self.assertRaises(ValueError):
            list(paired_proposals(raw, psf, *weights[::-1], 1.))

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import portrait_appearance_screen as screen
import portrait_feature_modes as modes
import portrait_motion_candidates as runner
from test_portrait_anatomical_grid import points


class FeatureModeTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 128, np.uint8)
        self.center = np.full((512, 512, 3), 128, np.uint8)
        rng = np.random.default_rng(991)
        self.banks = tuple(rng.normal(size=(6, n, 32, 48)).astype(np.float32) for n in (2, 1))

    def test_modal_selection_prioritizes_observation_and_drops_duplicates(self):
        data = np.float32([[0., 2.], [1., 1.], [1., 1.], [0., 1.]])
        picked = modes._spread(data, [3., 2., 1., 3.], 4)
        self.assertEqual(picked, [2, 0, 3])

    def test_guides_are_local_and_repeatable(self):
        x = list(modes.guides(self.raw, self.center, points(), self.banks))
        y = list(modes.guides(self.raw, self.center, points(), self.banks))
        self.assertEqual(len(x), 4)
        for (a, mask), (b, other) in zip(x, y, strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(mask, other)
            self.assertEqual(mask.shape, (512, 512, 1))
            self.assertEqual(float(mask[:120].max()), 0.)
            self.assertGreater(float(mask[240, 192, 0]), .85)
            self.assertGreater(float(mask[367, 256, 0]), .85)
        self.assertFalse(np.array_equal(x[0][0], x[1][0]))

    def test_single_photo_replayed_and_excessive_drift_refused(self):
        with patch.object(modes.geometry, 'locate', return_value=points()):
            for side in (16, 32):
                raw = self.raw[:side, :side]
                rows = list(modes.proposals(raw, self.center, 5., None, lambda x: (x,),
                                            lambda args: args[0], self.banks))
                self.assertEqual(len(rows), 4)
                for img, err, meta in rows:
                    self.assertTrue(modes.joint.BlockMeanCamera(512//side).contains(raw, img))
                    self.assertLessEqual(err*err, 50.)
                    self.assertLessEqual(meta['gain'], 1.)
            refused = modes.proposals(self.raw, self.center, 0., None, lambda x: (x,),
                                      lambda args: self.center+80, self.banks)
            self.assertFalse(list(refused))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            modes.fit([self.raw], [points()])
        with self.assertRaises(ValueError):
            list(modes.proposals(self.raw, self.center+1, 3., None, None, None, self.banks))
        with patch.object(modes.geometry, 'locate', return_value=np.zeros((98, 2))):
            self.assertEqual(list(modes.proposals(self.raw, self.center, 3., None, None, None, self.banks)), [])

    def test_model_rejects_swapped_channels_and_bad_versions(self):
        eyes, mouth = self.banks
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'basis.npz'
            np.savez(f, eyes=eyes, mouth=mouth, version=1)
            np.testing.assert_array_equal(modes.load(f)[0], eyes)
            for left, right, version in ((mouth, eyes, 1), (eyes, mouth, 0), (eyes*np.nan, mouth, 1)):
                np.savez(f, eyes=left, mouth=right, version=version)
                with self.assertRaises(ValueError):
                    modes.load(f)

    def test_pooling_rejects_sparse_modes(self):
        mask = np.ones((2, 2), np.float32)
        samples = np.random.default_rng(314).normal(size=(6, 1, 2, 2)).astype('f')
        with self.assertRaises(ValueError):
            modes._cluster(samples, mask, np.zeros((6, 1)), 5)
        repeated = np.repeat(samples, 12, axis=0)
        result = modes._cluster(repeated, mask, np.zeros((len(repeated), 1)), 6)
        self.assertEqual(len(result), 6)

    def test_suppress_energy_without_copying_anchor_pixels(self):
        # An unrelated high contrast edge on the old eyelid must not be introduced.
        candidate = self.center.copy()
        candidate[210:260:2, 145:230] = 244
        anchor = self.center.copy()
        anchor[229:232, 145:230] = 40
        filtered = screen.adapter.guard(candidate, anchor, keep_contours=True)
        self.assertGreaterEqual(filtered.min(), candidate.min())
        self.assertLessEqual(filtered.max(), candidate.max())
        self.assertLess(filtered[213:222, 170:200].std(), candidate[213:222, 170:200].std())
        np.testing.assert_array_equal(filtered[:90], candidate[:90])
        np.testing.assert_array_equal(screen.adapter.guard(anchor, anchor, keep_contours=True), anchor)

    def test_cli_requires_compatible_base(self):
        for fn, args in [(screen.predict, [None]*5), (runner.predict, [None]*4)]:
            with self.assertRaises(ValueError):
                fn(*args, feature_modes=self.banks)

    def test_crossing_rejects_inconsistent_observations(self):
        with self.assertRaises(ValueError):
            list(modes.expand(self.raw, [self.center], [3.], [(self.center+1, 2., {})]))
        with self.assertRaises(ValueError):
            list(modes.expand(self.raw, [self.center], [3.], [(self.center, 5., {})]))
        self.assertEqual(list(modes.expand(self.raw, [self.center], [3.], [])), [])

    def test_crossed_regions_preserve_replay(self):
        rng = np.random.default_rng(170)
        cam = modes.joint.BlockMeanCamera(16)
        source = [cam.project_smooth(self.raw, rng.integers(32, 220, self.center.shape, dtype=np.uint8))
                  for _ in range(5)]
        rows = list(modes.expand(self.raw, source[:2], [6., 1.], [(p, 1., {}) for p in source[2:]]))
        self.assertTrue(3 < len(rows) <= 7)
        for pic, cost, meta in rows[3:]:
            i, j = meta['upper'], meta['lower']
            self.assertNotEqual(i < 2, j < 2)
            self.assertTrue(cam.contains(self.raw, pic))
            self.assertLessEqual(cost**2, 72.)

    def test_joint_screen_needs_modes(self):
        with self.assertRaises(ValueError):
            screen.predict(None, None, None, None, None, joint_screen=True)
        with self.assertRaises(ValueError):
            screen.select(None, None, None, None, joint_screen=True)

    def test_joint_selection_ignores_numeric_families(self):
        options = {i: (i, None, dict(correlation=q, min=q))
                   for i, q in ((0, .91), (20, .94), (21, .95))}
        with patch.object(screen.atlas, 'difference_test', return_value=lambda i, j: True):
            chosen = screen.atlas.select({}, (), options, None, 2, {}, prefer_families=False)
            self.assertEqual([row[0] for row in chosen], [20, 21])
            default = screen.atlas.select({}, (), options, None, 2, {})
            self.assertEqual([row[0] for row in default], [0, 21])

    def test_preserve_prior_set_and_skip_duplicate(self):
        a, b = self.center.copy(), self.center.copy()
        a[120, 180] = 124
        b[320, 240] = 124
        with (patch.object(runner.style, 'split_runner', return_value=(None, None, ('CPU',))),
              patch.object(runner.generator, '_prepare', return_value=(None, self.center+2)),
              patch('portrait_anatomical_grid.render', return_value=[]),
              patch('portrait_expression_resynthesis.proposals', return_value=[(a, 1., {})]),
              patch.object(modes, 'proposals', return_value=[(a.copy(), 1., {}), (b, 1., {})]),
              patch.object(runner.patterns, 'supplement',
                           side_effect=lambda pics, _: lambda i, j: not np.array_equal(pics[i], pics[j]))):
            rows, _ = runner.predict(self.raw, None, None, None, mode='anatomy', cpu=True,
                                     complete_features=True, resynthesize=True, feature_modes=self.banks)
            self.assertEqual([j for j, _, _ in rows], [0, 1, 3])


if __name__ == '__main__':
    unittest.main()

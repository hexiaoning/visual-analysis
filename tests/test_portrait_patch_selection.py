import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import portrait_appearance_screen as screen
import portrait_motion_candidates as entry
import portrait_patch_selection as selection


class PatchSelectionTests(unittest.TestCase):
    @staticmethod
    def model():
        rng = np.random.default_rng(8)
        x = rng.normal(size=(48, 8, 70))
        g = rng.normal(size=(48, 6))
        return selection.fit(g, g+.5, x, x+.5, 32), x, g

    def test_paired_errors_and_residual_regression(self):
        model, x, g = self.model()
        np.testing.assert_allclose(selection._predict(x, model['texture']), x+.5, atol=1.e-10)
        y = x+.5
        y[34] += .3
        z = g+.5
        z[34] += 1.
        refit = selection.fit(g, z, x, y, 32)
        for k in ('geometry', 'texture'):
            first, second = model[k], refit[k]
            np.testing.assert_array_equal(first['beta'], second['beta'])
            delta = second['errors']-first['errors']
            np.testing.assert_allclose(delta[2], .3 if k == 'texture' else 1.)
            self.assertEqual(np.count_nonzero(np.delete(delta, 2, axis=0)), 0)

    def test_dimensions_and_finite_inputs(self):
        _, x, g = self.model()
        x[0, 1, 2] = np.inf
        with self.assertRaises(ValueError):
            selection.fit(g, g, x, x, 32)
        with self.assertRaises(ValueError):
            selection.fit(g, g, x[:, :4], x, 32)
        self.assertEqual(selection.patches(np.zeros((512, 512, 3), np.uint8)).shape, (8, 70))

    def test_coverage_is_by_a_whole_candidate_and_not_a_mean_face(self):
        a = np.array([[2., 0., 4., 1.], [2., 4., 0., 4.]])
        self.assertEqual(selection.choose(a, (0, 1), range(4), lambda i, j: True), (1, 2))
        self.assertEqual(selection.choose(a, (0, 1), range(4),
                                          lambda i, j: {i, j} != {1, 2}), (2, 3))
        self.assertEqual(selection.choose(a, (0,), range(4), lambda i, j: True), (0,))
        self.assertEqual(selection.choose(a*0, (1, 3), range(4), lambda i, j: True), (1, 3))

    def test_fixed_center_ranks_alternatives_individually(self):
        loss = np.array([[1., 4., 2., 0.], [1., 4., 2., 2.]])
        allowed = lambda i, j: {i, j} != {0, 3}
        self.assertEqual(selection.choose(loss, (0, 1), range(4), allowed, keep_center=True), (0, 2))
        self.assertEqual(selection.choose(loss, (0,), range(4), allowed, keep_center=True), (0,))
        with self.assertRaises(ValueError):
            selection.choose(loss, (1,), range(4), allowed, keep_center=True)

    def test_ineligible_and_invalid(self):
        values = np.ones((4, 17))
        values[:, 16] = 0.
        self.assertEqual(selection.choose(values, (2,), range(16), lambda i, j: True), (2,))
        self.assertEqual(selection.choose(values, (2,), range(17), lambda i, j: True), (16,))
        for initial, ids in [([1], [0]), ([], [1]), ([1], [1, 1]), ([1], range(18)),
                             ([1, 1], [1]), ([1, 3], [1, 3])]:
            with self.assertRaises(ValueError):
                selection.choose(values, initial, ids, lambda i, j: False)

    def test_roundtrip_with_model_binding(self):
        model, _, _ = self.model()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            h, m, f = p/'head', p/'shape', p/'patch.npz'
            h.write_bytes(b'h')
            m.write_bytes(b'm')
            selection.save(f, model, 32, h, m)
            restored = selection.load(f, 32, h, m)
            np.testing.assert_array_equal(model['texture']['offset'], restored['texture']['offset'])
            with self.assertRaises(ValueError):
                selection.load(f, 16, h, m)
            m.write_bytes(b'another')
            with self.assertRaises(ValueError):
                selection.load(f, 32, h, m)

    def test_retain_initial_if_guide_invalid(self):
        img = np.full((512, 512, 3), 125, np.uint8)
        raw = img[::16, ::16]
        with patch.object(selection.joint, 'candidates', return_value=iter([img])), \
                patch.object(selection.shape, 'measure', side_effect=ValueError):
            kept = selection.select(raw, None, [img]*3, [1., 2., 1.], [0, 2], None, None, None)
        self.assertEqual(kept, (0, 2))
        with self.assertRaises(ValueError):
            selection.select(raw, None, [img, img], [1., 2.], [1], None, None, None)
        with self.assertRaises(ValueError):
            selection.select(raw+1, None, [img], [1.], [0], None, None, None)

    def test_screen_retains_public_indices_across_the_numbering_gap(self):
        pic = np.full((512, 512, 3), 125, np.uint8)
        metric = dict(mean=.95, correlation=.91)
        with patch.object(screen.style, 'screen_input', return_value=pic[::16, ::16]), \
                patch.object(screen.shared, '_guidance', return_value=(pic, None)), \
                patch.object(screen.shared, 'supported', return_value=True), \
                patch.object(screen.shared, 'measure', return_value=metric), \
                patch.object(screen.light, 'register', return_value=pic), \
                patch.object(screen.light, 'present', return_value=pic), \
                patch.object(screen.adapter, 'guard', return_value=pic), \
                patch.object(screen.atlas, 'select', side_effect=[[(0, pic, metric)], []]), \
                patch('portrait_feature_completion.proposals', return_value=[(pic, 1., (0, 1, 1))]), \
                patch.object(selection, 'select', return_value=(2,)) as choose:
            result = screen.select(pic, [pic]*2, [1., 1.], object(), complete_features=True,
                                   patch_selection=(None, None))
            self.assertEqual(choose.call_args.kwargs['eligible'], [0, 1, 2])
            self.assertEqual([k for k, _, _ in result], [10])

    def test_requires_completed_pool(self):
        with self.assertRaises(ValueError):
            entry.predict(None, None, None, None, patch_model={})
        with self.assertRaises(ValueError):
            screen.select(None, [], [], None, patch_selection=())

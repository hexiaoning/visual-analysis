import unittest
from unittest.mock import patch

import numpy as np

import portrait_appearance_screen as screen
import portrait_expression_resynthesis as expr
import portrait_motion_candidates as runner
from test_portrait_anatomical_grid import points


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 128, np.uint8)
        self.center = np.full((512, 512, 3), 128, np.uint8)

    def test_guide_moves_brows_not_eye_center(self):
        self.center[206:212, 167:217] = 255
        self.center[236:244, 182:202] = 0
        views = list(expr.guides(self.center, points()))
        self.assertEqual(len(views), 4)
        self.assertGreater(views[0][0][190, 192, 0], 190)
        self.assertLess(views[0][0][240, 192, 0], 25)
        for image, mask, step in views:
            self.assertGreater(step, 0)
            self.assertEqual(image.shape, self.center.shape)
            self.assertEqual(mask.shape, (512, 512, 1))
            self.assertEqual(mask[0, 0, 0], 0.)

    def test_closed_lips_not_stretched(self):
        p = points()
        p[89:96, 1] = 367.
        self.center[364:370, 252:260] = 0
        lips = [a[356:376, 254:258] for a, _, _ in expr.guides(self.center, p)]
        self.assertEqual(len(lips), 4)
        for other in lips[1:]:
            # Mouth corners move subpixel amounts near the midline.
            np.testing.assert_array_equal(other < 76, lips[0] < 76)
            np.testing.assert_allclose(other, lips[0], atol=3., rtol=0.)

    def render(self, cost, decoder):
        with patch.object(expr.geometry, 'locate', return_value=points()):
            return list(expr.proposals(self.raw, self.center, cost, None, lambda x: (x,), decoder))

    def test_replay_after_blend_and_identity_sampling(self):
        calls = []

        def decode(args):
            guide, grid = args
            np.testing.assert_array_equal(grid, expr.generator.grid((), (0., 0., 0.)))
            calls.append(guide)
            return guide+20

        rows = self.render(4., decode)
        self.assertEqual(len(calls), 4)
        self.assertTrue(4 <= len(rows) <= 8)
        for image, error, meta in rows:
            self.assertTrue(expr.joint.BlockMeanCamera(16).contains(self.raw, image))
            self.assertLessEqual(error**2, 32.)
            self.assertTrue('regions' in meta or 'gain' in meta)

    def test_refuse_cost_before_reprojection(self):
        self.assertEqual(self.render(0., lambda args: args[0]+40), [])
        with self.assertRaises(ValueError):
            self.render(3., lambda args: self.raw)
        with self.assertRaises(ValueError):
            self.render(np.nan, None)

    def test_refuse_implausible_geometry(self):
        with patch.object(expr.geometry, 'locate', return_value=np.zeros((98, 2))):
            self.assertEqual(list(expr.proposals(self.raw, self.center, 2., None, None, None)), [])

    def test_require_anatomical_completion(self):
        for proc, params in [(runner.predict, [None]*4), (screen.predict, [None]*5)]:
            with self.assertRaises(ValueError):
                proc(*params, resynthesize=True)
            with self.assertRaises(ValueError):
                proc(*params, resynthesize=True, complete_features=True, patch_model=object())

    def test_proposals_extend_the_anchor(self):
        extra = self.center.copy()
        extra[240, 192] = 0
        with (patch.object(runner.style, 'split_runner', return_value=(None, None, ('CPU',))),
              patch.object(runner.generator, '_prepare', return_value=(None, self.center+3)),
              patch('portrait_anatomical_grid.render', return_value=[]),
              patch.object(expr, 'proposals', return_value=[(extra, 2., {})]) as generate,
              patch.object(runner.patterns, 'supplement', return_value=lambda i, j: True)):
            rows, _ = runner.predict(self.raw, None, None, None, mode='anatomy', cpu=True,
                                     complete_features=True, resynthesize=True)
            self.assertEqual([j for j, _, _ in rows], [0, 1])
            generate.assert_called_once()


if __name__ == '__main__':
    unittest.main()

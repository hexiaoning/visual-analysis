import unittest

import numpy as np

from portrait_style_step import portrait_style_step_loss, predict_portrait_style_step


class PortraitStyleStepTests(unittest.TestCase):
    def test_recovers_an_interpolated_or_extrapolated_geometry_step(self):
        for target in (.4, 1.7, 5.):
            estimated = predict_portrait_style_step([0.], [1.], [target], [40.], [40.], [40.], maximum=2.)
            self.assertAlmostEqual(estimated, min(target, 2.), places=7)

    def test_saturation_has_only_one_visible_bound(self):
        for values in ([280., -40.], [255., 0.]):
            self.assertEqual(portrait_style_step_loss([.1], [.1], values, [255., 0.]), 0.)
        estimate = predict_portrait_style_step([0.], [0.], [0.], [200.], [230.], [255.], maximum=2.)
        self.assertAlmostEqual(estimate, (254.5 - 200.) / 30., places=7)

    def test_static_response_reuses_existing_step(self):
        unchanged = np.zeros((6, 2))
        self.assertEqual(predict_portrait_style_step(unchanged, unchanged, unchanged, [2.], [2.], [1.], maximum=1.), 1.)

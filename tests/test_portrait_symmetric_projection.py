import unittest

import numpy as np

from portrait_symmetric_projection import SensorPairBand, solve_symmetric_source


class PairedSensorProjectionTests(unittest.TestCase):
    def test_joint_rms_projection_hits_both_balls(self):
        band = SensorPairBand(np.array([.6, 0.]), 2., 1. / np.sqrt(2.))
        np.testing.assert_allclose(band.project(np.array([.08, 2.])), [0., .8], atol=1.e-6)
        np.testing.assert_allclose(band.project(np.array([4., 0.])), [.4, 0.], atol=1.e-6)

    def test_peak_headroom_is_shared_by_both_source_signs(self):
        band = SensorPairBand(np.array([.9, 0.]), 1., .98)
        output = band.project(np.array([.8, .5]))
        np.testing.assert_allclose(output, [.1, .5], atol=1.e-6)
        for sign in (-1, 1):
            self.assertLessEqual(float(np.abs(band.residual + sign * output).max()), 1.)

    def test_solver_keeps_an_invisible_difference_and_limits_visible_bias(self):
        def forward(frame):
            return np.asarray([frame.mean()], np.float32)

        def adjoint(sensor):
            return np.repeat(sensor / 2., 2)

        band = SensorPairBand(np.array([.04]), .1, .09)
        output = solve_symmetric_source(np.array([.8, -.2]), 1., forward, adjoint, .5, band,
                                        steps=140)
        np.testing.assert_allclose(output, [.55, -.45], atol=1.e-5)
        self.assertAlmostEqual(float(forward(output)[0]), .05, places=5)


if __name__ == "__main__":
    unittest.main()

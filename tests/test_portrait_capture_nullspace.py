import unittest

import numpy as np

from portrait_capture_nullspace import suppress_capture_response


class CaptureNullspaceTests(unittest.TestCase):
    def test_identity_camera_matches_the_regularized_solution(self):
        source = np.array([.6, -.3], np.float32)
        mobility = np.array([1., .2], np.float32)
        identity = lambda x: x
        retained = suppress_capture_response(source, mobility, identity, identity, damping=.1,
                                             diagonal=mobility)
        np.testing.assert_allclose(retained, source * .1 / (.1 + mobility), atol=1.e-6)

    def test_weighted_projection_moves_the_compensation_to_mobile_pixels(self):
        def forward(values):
            return np.asarray([values.mean()], np.float32)

        def adjoint(values):
            return np.repeat(values / 2., 2)

        edit = np.array([.8, -.2], np.float32)
        retained = suppress_capture_response(edit, [.0, 2.], forward, adjoint, damping=.01,
                                             diagonal=np.array([.5]))
        self.assertAlmostEqual(float(retained[0]), .8, places=6)
        self.assertLess(abs(float(forward(retained)[0])), .006)

    def test_unobserved_direction_is_retained(self):
        edit = np.array([1., -1.], np.float32)
        zero = lambda x: np.zeros(1, np.float32)
        retained = suppress_capture_response(edit, 1., zero, zero, damping=.01)
        np.testing.assert_array_equal(retained, edit)


if __name__ == "__main__":
    unittest.main()

from fractions import Fraction
import unittest

import numpy as np

from portrait_exposure_rank import exposure_features, rank_exposure_cameras


class PortraitExposureRankTests(unittest.TestCase):
    def test_physically_infeasible_camera_is_skipped_despite_higher_rank(self):
        observed = np.full((16, 16, 3), 255, np.uint8)
        features = exposure_features(observed)
        result = rank_exposure_cameras(observed, 32, ("3/4", "1", "5/4"), [8., 2., 3.],
                                       np.zeros((len(features), 3)), limit=3)
        self.assertEqual([i.gain for i in result], [Fraction(5, 4), Fraction(1)])

    def test_limit_and_invalid_calibrations(self):
        observed = np.full((32, 32, 3), 10, np.uint8)
        coeff = np.zeros((len(exposure_features(observed)), 2))
        result = rank_exposure_cameras(observed, 16, ("1", "2"), [0., 0.], coeff, limit=1)
        self.assertEqual([i.gain for i in result], [Fraction(1)])
        with self.assertRaises(ValueError):
            rank_exposure_cameras(observed, 16, ("1", "1"), [0., 0.], coeff, limit=2)

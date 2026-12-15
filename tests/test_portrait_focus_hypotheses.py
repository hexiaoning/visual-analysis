import unittest
import numpy as np

from portrait_focus_hypotheses import focus_hypotheses


class FocusTests(unittest.TestCase):
    def setUp(self):
        self.profiles = np.array([[[5., angle, width]] * 4
                                  for width in (.36, .49) for angle in (179., 1.)])

    def test_independent_widths_and_angular_period(self):
        rows = list(focus_hypotheses(self.profiles))
        self.assertEqual(len(rows), 16 * 9)
        self.assertEqual(len({tuple(x[:, 2]) for x in rows}), 16)
        for i in range(0, len(rows), 9):
            np.testing.assert_allclose(rows[i][:, 1], 0., atol=1.e-10)
            offsets = np.stack([p - rows[i] for p in rows[i+1:i+9]])
            self.assertEqual(np.count_nonzero(offsets), 8)
            np.testing.assert_array_equal(offsets[:, :, 1].sum(axis=0), 0.)
            np.testing.assert_array_equal(np.abs(offsets[:, :, 1]).sum(axis=0), 10.)

    def test_no_aliases_and_ambiguous_angles(self):
        gen = focus_hypotheses(self.profiles)
        first = next(gen)
        first.fill(-1.)
        self.assertTrue(np.all(next(gen)[:, 0] == 5.))
        with self.assertRaises(ValueError):
            list(focus_hypotheses(self.profiles[:2]))
        self.profiles[1, :, 1] = 89.
        with self.assertRaises(ValueError):
            list(focus_hypotheses(self.profiles))

    def test_rejects_unknown_focus_width_or_invalid_step(self):
        with self.assertRaises(ValueError):
            list(focus_hypotheses(self.profiles, step=90.))
        self.profiles[0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            list(focus_hypotheses(self.profiles))

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import portrait_recurrent_grid as grid
import portrait_regional_variants as regions
import portrait_screen_amplitude as amplitude
import portrait_screen_sets as viewer


class ScreenSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11413)
        cls.image = cv2.resize(rng.integers(65, 180, (68, 68, 3), dtype=np.uint8),
                               (512, 512), interpolation=cv2.INTER_CUBIC)
        cls.flat = np.full_like(cls.image, 140)

    def test_uniform_is_unchanged(self):
        fixed, power = grid.repeated_grid(self.flat)
        np.testing.assert_array_equal(fixed, self.flat)
        self.assertEqual(power, 0.)

    def test_repeating_grid_is_reduced(self):
        y, x = np.indices((512, 512))
        carrier = 20*np.cos(2*np.pi*x/4.)*np.cos(2*np.pi*y/8.)
        test = np.uint8(np.rint(self.image + carrier[..., None]))
        result, power = grid.repeated_grid(test)
        before = np.mean((test.astype(float)-self.image)**2)
        after = np.mean((result.astype(float)-self.image)**2)
        self.assertGreater(power, 0)
        self.assertLess(after, .1*before)

    def test_inputs_are_validated(self):
        with self.assertRaises(ValueError):
            grid.repeated_grid(self.image[:32])
        for sequence in ([], [self.flat]*5, [self.image[:32]]):
            with self.assertRaises(ValueError):
                regions.assemble(self.image, sequence)

    def test_mask_partition_and_eyes(self):
        masks = regions._weights()
        self.assertTrue(np.all(masks >= 0))
        self.assertLessEqual(float(masks.sum(0).max()), 1.000001)
        for i, x, y in [(0, 193, 240), (0, 319, 240), (1, 256, 306), (2, 256, 378)]:
            self.assertGreater(masks[i, y, x], .99)

    def test_zero_view_variation_has_no_seam(self):
        base, patches = regions._patches({0: self.image, 1: self.image}, 0)
        result = base + sum(patches[i, i % 2] for i in range(3))
        np.testing.assert_array_equal(result, self.image)

    def test_two_similar_views_collapse(self):
        kept, log = regions.assemble(self.image, [self.image]*2)
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(log['suppressed']), 7)

    def test_outlier_screen_is_not_an_owner(self):
        views = [self.image, self.image, self.flat]
        with patch.object(regions, "register", side_effect=lambda _, y: y):
            _, log = regions.assemble(self.image, views)
        self.assertNotEqual(log['owner'], 2)
        self.assertTrue(all(2 not in x['route'] for x in log['trials']))

    def test_uninformative_input_can_abstain(self):
        kept, _ = regions.assemble(self.flat, [self.flat])
        self.assertFalse(kept)

    def test_one_gap_is_not_enough(self):
        self.assertFalse(regions._distinct(dict(left=.21, right=0., nose=0., mouth=0.)))
        self.assertFalse(regions._distinct(dict(left=.1, right=.1, nose=.1, mouth=.1)))
        self.assertTrue(regions._distinct(dict(left=.19, right=.14, nose=.1, mouth=.1)))

    def test_fitted_identity(self):
        fitted = amplitude.fit([(x, x, x) for x in (self.image, self.flat)])
        adjusted, gain = amplitude.correct(self.image, self.image, fitted)
        self.assertAlmostEqual(gain, 1.)
        np.testing.assert_array_equal(adjusted, self.image)

    def test_calibration_never_uses_an_unbounded_gain(self):
        with self.assertRaises(ValueError):
            amplitude.fit([])
        with self.assertRaises(ValueError):
            amplitude.correct(self.image, self.flat, np.full(25, np.nan))
        for intercept, expected in [(-100., .52), (100., 1.65)]:
            out, g = amplitude.correct(self.image, self.image, np.r_[intercept, np.zeros(24)])
            self.assertAlmostEqual(g, expected)
            self.assertEqual(out.dtype, np.uint8)

    def test_flat_guidance(self):
        result = amplitude.blend(self.flat, self.image)
        np.testing.assert_array_equal(result, self.flat)

    def test_local_report_no_overwrite(self):
        rec = viewer.compose(self.flat, [self.flat])
        self.assertFalse(rec["rows"])
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"sample.html"
            viewer.report([rec], file)
            page = file.read_text(encoding='utf8')
            self.assertNotIn("__STUDIES__", page)
            self.assertNotIn("https://", page)
            self.assertIn(rec["raw"], page)
            with self.assertRaises(FileExistsError):
                viewer.report([rec], file)

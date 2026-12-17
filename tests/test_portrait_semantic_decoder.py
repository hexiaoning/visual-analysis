import io
import unittest
from unittest.mock import patch

import numpy as np

import portrait_semantic_fit as fit
import portrait_semantic_decoder as decoder
import portrait_motion_candidates as entry


class SemanticTests(unittest.TestCase):
    def test_coefficients_remove_offset_and_adjust_for_confounders(self):
        rng = np.random.default_rng(72)
        x = rng.standard_normal((128, 17))
        x[:, 0] += .8*x[:, 7]
        w = fit.weights(x)
        self.assertEqual(w.shape, (4, 128))
        np.testing.assert_allclose(w.sum(axis=1), 0, atol=1.e-6)
        np.testing.assert_allclose(fit.weights(x+25.), w, atol=1.e-6)
        response = w@x
        for k, region in enumerate([0, 2, 4, 5]):
            self.assertGreater(response[k, region], .55)
            self.assertLess(abs(response[k, 7]), .2)
        self.assertGreater(response[3, 3], .25)
        for bad in (x[:30], x[:, :10], x*np.nan):
            with self.assertRaises(ValueError):
                fit.weights(bad)

    def test_streaming_fit_excludes_rejected_examples(self):
        records = np.random.default_rng(88).normal(size=(36, 17))
        def measure(pic, _):
            if pic == 0:
                raise ValueError()
            return records[pic-1]
        with (patch.object(fit.geometry, 'locate', return_value=None),
              patch.object(fit, 'predictors', side_effect=measure)):
            out, used, rows = fit.train(int, list(range(38)), None, lambda i: [np.float32([[i]])], 36)
        self.assertEqual(used, list(range(1, 37)))
        np.testing.assert_allclose(out[0][:, 0], fit.weights(rows)@used, atol=1.e-5)
        with self.assertRaises(ValueError):
            fit.train(None, [1]*40, None, None)

    def test_balanced_and_local_edits(self):
        s = np.asarray(decoder.SIGNS)
        np.testing.assert_array_equal(s.sum(0), 0)
        np.testing.assert_array_equal(s.T@s, 8*np.eye(4))
        regions = decoder._regions(64)[:, 0]
        self.assertGreater(regions[0, 29, 24], .95)
        self.assertGreater(regions[0, 29, 40], .95)
        self.assertLess(regions[0, 45, 32], .01)
        self.assertGreater(regions[1, 37, 32], .95)
        self.assertGreater(regions[2, 45, 32], .95)

    def test_steering_keeps_fine_features_and_inverts(self):
        directions = [np.ones((4, 16, 2), np.float32)]+[np.ones((4, 3, 8, 8), np.float32)]*8
        local = tuple(decoder.localize(directions))
        base = [np.zeros_like(d[:1]) for d in directions]+[object()]
        left, right = [decoder.steer(base, local, decoder.SIGNS[j]) for j in (0, 4)]
        for a, b in zip(left[:9], right[:9]):
            np.testing.assert_array_equal(a, -b)
        self.assertIs(left[-1], base[-1])
        self.assertTrue(np.all(left[0][:, :4] == 0))
        self.assertTrue(np.all(left[0][:, 11:] == 0))
        self.assertGreater(np.linalg.norm(left[0]), 0.)

    def test_decoder_projection_and_invalid_inputs(self):
        center = np.full((512, 512, 3), 120, np.uint8)
        raw = center[:16, :16]
        with (patch.object(decoder, 'localize', return_value=()),
              patch.object(decoder, 'steer', return_value=()),
              patch.object(decoder, 'SIGNS', [(1,)*4])):
            (pic, error), = decoder.render(raw, center, None, None, lambda _: center+15)
            self.assertGreater(error, 0.)
            self.assertTrue(entry.joint.BlockMeanCamera(32).contains(raw, pic))
            with self.assertRaises(ValueError):
                list(decoder.render(raw, center+1, None, None, None))
        stream = io.BytesIO()
        np.savez(stream, **{f'd{i}':np.zeros((4, 1), np.float32) for i in range(9)})
        stream.seek(0)
        with self.assertRaises(ValueError):
            decoder.load(stream)

    def test_endpoints_survive_a_near_duplicate_center(self):
        rows = [('left', 1.1), ('right', 1.1), ('invalid', 2.)]
        with patch.object(entry.patterns, 'supplement', return_value=lambda a, b: a > 0 and b > 0):
            result = entry._endpoints('center', 1., iter(rows))
            self.assertEqual([j for j, _, _ in result], [1, 2])
            self.assertEqual(entry._endpoints('center', 1., rows[:1])[0][0], 0)
            with self.assertRaises(ValueError):
                entry._endpoints('center', np.nan, rows)

    def test_semantic_replace_option_checks_every_pair(self):
        base = np.full((512, 512, 3), 120, np.uint8)
        raw = base[:16, :16]
        with (patch.object(entry.style, 'split_runner', return_value=(None, None, ['CPU'])),
              patch.object(entry.generator, '_prepare', return_value=(None, base+2)),
              patch.object(decoder, 'render', return_value=[(base, 1.), (base, 1.)]),
              patch.object(entry.patterns, 'supplement', return_value=lambda i, j: i > 0 and j > 0)):
            result, _ = entry.predict(raw, None, None, None, mode='semantic', replace_center=True, cpu=True)
            self.assertEqual([i for i, _, _ in result], [1, 2])
            result, _ = entry.predict(raw, None, None, None, mode='semantic', cpu=True)
            self.assertEqual([i for i, _, _ in result], [0])

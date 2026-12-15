import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_sampling_layers as layers


class SamplingLayersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(14379)
        cls.raw = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        cls.flat = np.full_like(cls.raw, 80)

    def test_integer_projection_including_clipped_channels(self):
        delta = np.linspace(-384., 384., 512*512).reshape(512, 512)
        left, right = layers._pair(self.raw, delta)
        self.assertEqual(left.dtype, np.uint8)
        np.testing.assert_array_equal(left.astype(int)+right, 2*self.raw.astype(int))
        np.testing.assert_array_equal(cv2.addWeighted(left, .5, right, .5, 0.), self.raw)

    def test_grid_sampling_matches_cv_affine(self):
        transform = (.3021, -.0134, 11.2, 5.8)
        a, b, x, y = transform
        matrix = layers._grid([a*512, b*512, x, y])
        height, width = 180, 180
        data = self.raw[:height, :width, 0].astype(np.float32)
        xy = np.float64([[a, b, x], [-b, a, y]])
        expected = cv2.warpAffine(data, xy, (512, 512),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        off_x = int(np.floor((np.rint(b*511*1024+x*1024)+16)//32/32))
        off_y = int(np.floor((np.rint(y*1024)+16)//32/32))
        # Compute the source extent from the affine bounds with one extra tap.
        cols = int(np.floor((np.rint(a*511*1024)+np.rint(x*1024)+16)//32/32))-off_x+2
        rows = matrix.shape[1]//cols
        actual = matrix@data[off_y:off_y+rows, off_x:off_x+cols].ravel()
        np.testing.assert_allclose(actual.reshape(512, 512), expected, atol=4.e-5)

    def test_single_constant_does_not_trigger_a_solver(self):
        with patch.object(layers, '_solve', side_effect=AssertionError):
            pair, info = layers.separate(self.flat)
        self.assertEqual(pair, ())
        self.assertEqual(info['reason'], 'no-independent-grids')

    def test_rejects_bad_fit_and_indistinct_pairs(self):
        grids = [[110., 4., .2, .4], [166., -5., .6, .7]]
        for loss, reason in [(.3, 'poor-fit'), (np.nan, 'poor-fit'), (0., 'indistinct')]:
            with patch.object(layers, '_peaks', return_value=(grids, False)), \
                    patch.object(layers, '_solve', return_value=(np.zeros((512, 512)), loss)):
                self.assertEqual(layers.separate(self.flat)[1]['reason'], reason)

    def test_requires_one_unmodified_byte_crop(self):
        for image in [self.raw[:256], self.raw[:, :, 0], self.raw.astype('f'), None]:
            with self.assertRaises(ValueError):
                layers.separate(image)

    def test_cli_abstention_is_explicit_and_no_overwrites(self):
        with tempfile.TemporaryDirectory() as name:
            source, output = Path(name)/'image.png', Path(name)/'result'
            source.write_bytes(cv2.imencode('.png', self.flat)[1].tobytes())
            layers.run(source, output)
            status = json.loads((output/'result.json').read_text(encoding='utf8'))
            self.assertEqual(status['input_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(status['candidates'], [])
            self.assertFalse(list(output.glob('*.png')))
            with self.assertRaises(FileExistsError):
                layers.run(source, output)

    def test_independent_resampling_recovers_different_edge_fields(self):
        rng = np.random.default_rng(4320)

        def phantom(side, angle):
            grid = rng.integers(0, 255, (side, side, 3), dtype='u1')
            grid = cv2.GaussianBlur(grid, (0, 0), .95)
            matrix = cv2.getRotationMatrix2D(((side-1)*.5, (side-1)*.5), angle, 512./side)
            matrix[:, 2] += (512-side)*.5
            return cv2.warpAffine(grid, matrix, (512, 512), borderMode=cv2.BORDER_REFLECT_101)

        first = phantom(93, -5.5)
        second = phantom(128, 6.3)
        raw = cv2.addWeighted(first, .5, second, .5, 0.)
        pair, info = layers.separate(raw.copy())
        self.assertEqual(len(pair), 2, info)
        np.testing.assert_array_equal(pair[0].astype(int)+pair[1], raw.astype(int)*2)

        def edge(pic):
            return layers.band(pic, (.65, 2.2)).ravel()

        def worst(order):
            return min(np.corrcoef(edge(pic), edge(ref))[0, 1]
                       for pic, ref in zip(order, [first, second]))

        self.assertGreater(max(worst(pair), worst(pair[::-1])), .80)

    def test_extra_unknowns_do_not_count_as_layer_evidence(self):
        # Both residuals drop slightly when the fit is allowed 44k more free pixels.
        with patch.object(layers, '_single_fit', return_value=(.213, 44000)):
            self.assertFalse(layers._independent(self.flat, [1, 2], .198)[0])
            self.assertTrue(layers._independent(self.flat, [1, 2], .150)[0])
        with patch.object(layers, '_single_fit', side_effect=[(.21, 40000), (.53, 38000)]):
            self.assertFalse(layers._independent(self.flat, [1, 2], .197)[0])

    def test_only_one_grid_can_fall_back_to_its_fundamental(self):
        ax = np.zeros((1024, 1024), np.complex64)
        ay = np.zeros_like(ax)
        candidates = [(140., 3., .4, -.3), (166., 5., .1, .2)]
        self.assertEqual(layers._refine(ax, ay, candidates, True), [])
        a, b = 166*64, 5*64
        ax[b % 1024, a % 1024] = 600.
        ay[a % 1024, (-b) % 1024] = 600.
        self.assertEqual(layers._refine(ax, ay, candidates), [])
        result = layers._refine(ax, ay, candidates, True)
        self.assertEqual(len(result), 2)
        np.testing.assert_array_equal(result[0], candidates[0])

    def test_wrapped_harmonics_ignore_sign_and_phase(self):
        reference = [118.7, 7.8, .2, .4]
        for copy in ([137.3, -7.8, .1, .1], [134.7, 7.8, .9, .8]):
            self.assertTrue(layers._same_harmonic([reference, copy], .25))
        self.assertFalse(layers._same_harmonic([reference, [128., -13., .1, .1]], .5))

    def test_retry_requires_two_refined_peaks(self):
        # A strong pair can consist of two copies of the same wrapped peak.
        # Request an independent fit and forbid the coarse fallback on retry.
        duplicate = [[119., 8., .1, .2], [137., -8., .2, .3]]
        calls = []

        def refine(ax, ay, candidates, allow_coarse=False):
            calls.append((list(candidates), allow_coarse))
            if len(calls) == 1:
                candidates[:] = duplicate
            return []

        yy, xx = np.indices((512, 512), dtype=np.float32)
        signal = np.cos(2*np.pi*xx/4.3)+np.cos(2*np.pi*yy/4.3)
        raw = np.repeat(np.uint8(127.+40.*signal)[..., None], 3, axis=2)
        with patch.object(layers, '_refine', side_effect=refine), \
             patch.object(layers, '_solve', side_effect=AssertionError):
            self.assertFalse(layers.separate(raw)[0])
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[1][1])

    def test_stabilize_only_inflated_difference_on_close_lattices(self):
        near = [[203., 6., 0., .5], [212., 10., .1, .2]]
        far = [[134., 2., 0., .5], [179., -10., .1, .2]]
        y = self.raw.astype('f').mean(2)
        delta = 1.8*(y-y.mean())
        self.assertIs(layers._stabilize(self.raw, far, delta), delta)
        self.assertIs(layers._stabilize(self.raw, near, y), y)
        adjusted = layers._stabilize(self.raw, near, delta)
        self.assertLess(adjusted.std(), delta.std())
        a, b = layers._pair(self.raw, adjusted)
        np.testing.assert_array_equal(a.astype(int)+b, 2*self.raw.astype(int))

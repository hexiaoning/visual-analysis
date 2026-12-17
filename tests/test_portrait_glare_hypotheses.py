import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

import portrait_glare_hypotheses as views


class GlareTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.full((512, 512, 3), 115, np.uint8)
        self.rng = np.random.default_rng(686)

    def test_exposure_estimator_does_not_fit_its_own_tile(self):
        p = self.rng.normal(120, 10, (64, 64)).astype('f')
        a = views.heldout(p, p)
        b = p.copy()
        b[32:36, 24:28] += 80
        c = views.heldout(b, p)
        np.testing.assert_array_equal(a[32:36, 24:28], c[32:36, 24:28])
        self.assertGreater(float(np.max(abs(a-c))), 1.)

    def test_no_support_on_uniform_input(self):
        score, replay = views.score(self.flat, self.flat)
        self.assertFalse(views.plausible(score))
        self.assertEqual(replay.shape, self.flat.shape)
        self.assertEqual(views.predict(self.flat, lambda p: p, None), [])

    def test_red_and_glare_are_independent(self):
        self.assertEqual(list(views.diffuse_guides(self.flat)), [])
        self.assertEqual(list(views.highlights(self.flat)), [])
        red = self.flat.copy()
        red[:, :, 2] = 230
        self.assertEqual(list(views.diffuse_guides(red)), [])
        red[:, :, :2] = 32
        red[:, :, 2] = 124
        self.assertIn('matte', dict(views.diffuse_guides(red)))
        bright = self.flat.copy()
        cv2.circle(bright, (201, 232), 13, (255, 255, 255), -1)
        guides = dict(views.highlights(bright))
        np.testing.assert_array_equal(guides['glare'][:, ::-1], guides['glare_flip'])
        self.assertEqual(list(views.diffuse_guides(bright)), [])

    def test_duplicate_and_missing_landmarks_do_not_fill_slots(self):
        raw = self.rng.integers(0, 256, self.flat.shape, dtype=np.uint8)
        other = 255-raw
        valid = dict(correlation=.98, mean=.94, low=.85, detail=4.)
        with patch.object(views, 'score', return_value=(valid, raw)), \
                patch.object(views.opening, 'measure', return_value=None):
            ids, *_ = views.choose(raw, {'a': raw, 'b': raw, 'c': other}, None)
            self.assertEqual(ids, ['a'])

    def test_second_requires_change_at_both_scales(self):
        raw = self.rng.integers(0, 256, self.flat.shape, dtype=np.uint8)
        second = self.rng.integers(0, 256, self.flat.shape, dtype=np.uint8)
        q = dict(correlation=.98, mean=.94, low=.85, detail=4.)
        a = np.array([[10., 10., 20.], [10., 10., 20.]])
        b = a.copy()
        b[0, 2] -= 9
        for height, count in ((20., 1), (11., 2)):
            b[1, 2] = height
            with patch.object(views, 'score', side_effect=lambda *args: (dict(q), raw)), \
                    patch.object(views.opening, 'measure', side_effect=[a, b]):
                ids, *_ = views.choose(raw, {'a': raw, 'b': second}, None)
                self.assertEqual(len(ids), count)

    def test_supported_detail_preserves_input_chroma(self):
        x = np.linspace(0., 4.*np.pi, 512)
        y = np.uint8(115.+32.*np.cos(x[:, None])+32.*np.sin(x[None, :]))
        observed = cv2.merge((y-10, y, y+25))
        generated = cv2.merge((y, y, y))
        out = views.decorate(observed, generated).astype(np.int16)
        np.testing.assert_array_equal(out[:, :, 2]-out[:, :, 0], np.full(y.shape, 35))

    def test_reject_invalid_input_and_existing_directory(self):
        with self.assertRaises(ValueError):
            views.predict(self.flat[:100], None, None)
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                views.run_file(None, Path(folder), None, None)

    def test_shadow_guide_is_finite_on_clipped_channels(self):
        p = np.zeros_like(self.flat)
        p[:, 256:, 2] = 165
        before = p.copy()
        with np.errstate(divide='raise', invalid='raise'):
            guide = views.shadow_guide(p)
            result = views.shadow_render(p, self.flat)
        np.testing.assert_array_equal(p, before)
        self.assertEqual(guide.dtype, np.uint8)
        self.assertEqual(result.shape, p.shape)
        self.assertGreater(int(guide[270, 350, 1]), int(guide[270, 150, 1]))
        np.testing.assert_array_equal(guide[:, :, 0], guide[:, :, 2])

    def test_shadow_must_pass_replay_and_difference(self):
        p = self.flat
        valid = dict(correlation=.96, mean=.92, low=.84, detail=3.)
        with patch.object(views, 'score', return_value=(dict(valid, low=.7), p)), \
                patch.object(views, 'distinct') as compare:
            self.assertIsNone(views.supplement(p, p, p, None))
            compare.assert_not_called()
        with patch.object(views, 'score', return_value=(dict(valid), p)), \
                patch.object(views, 'distinct', side_effect=[None, 'mouth']):
            self.assertIsNone(views.supplement(p, p, p, None))
            name, _, score, _ = views.supplement(p, p, p, None)
            self.assertEqual((name, score['difference']), ('shadow', 'mouth'))

    def test_only_supplement_a_single_dark_result(self):
        dim = self.flat.copy()
        dim[:, :, :2] = 25
        dim[:, :, 2] = 130
        for p, keys, expected in ((self.flat, ['mirror'], 0), (dim, [], 0),
                                  (dim, ['red', 'soft'], 0), (dim, ['matte'], 1)):
            pics = dict.fromkeys(keys, p)
            scores = {n: {} for n in keys}
            with patch.object(views, 'degrid', return_value=p), \
                    patch.object(views, 'choose', return_value=(keys, pics, scores, pics)), \
                    patch.object(views, 'supplement', return_value=('shadow', p, {}, p)) as add:
                results = views.predict(p, lambda image: image, None)
            self.assertEqual(add.call_count, expected)
            self.assertEqual([t[0] for t in results], keys+['shadow']*expected)

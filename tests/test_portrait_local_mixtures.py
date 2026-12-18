import unittest
from unittest.mock import patch

import numpy as np

import portrait_local_mixtures as mix


class LocalMixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(71)
        cls.bank = (rng.integers(72, 181, (80, 128, 128), 'u1'), rng.normal(size=(80, 12)))
        cls.view = rng.integers(51, 191, (512, 512, 3), 'u1')
        cls.camera = mix.BlockMeanCamera(16)
        cls.raw = cls.camera.forward(cls.view)
        cls.params = [(4, .4)]*3

    def test_no_single_photo_explanation(self):
        scores = np.zeros((4, 72))
        scores[0, 5] = 999
        score = mix._weights(np.ones(72), scores, 4)
        np.testing.assert_allclose(score.sum(1), 1.)
        self.assertTrue(((score**2).sum(1) <= .25+1e-10).all())
        self.assertTrue((score >= 0.).all())
        self.assertLess(score.max(), .51)
        with self.assertRaises(ValueError):
            mix._weights(np.ones(72), scores, 0)
        with self.assertRaises(ValueError):
            mix._weights(np.ones(72), scores*np.nan, 4)

    def test_no_block_dc(self):
        r = np.random.default_rng(44).normal(size=(4, 32, 24))
        zero = mix._null(r)
        np.testing.assert_allclose(zero.reshape(4, 8, 4, 6, 4).sum((2, 4)), 0., atol=1e-9)
        np.testing.assert_allclose(mix._null(zero), zero, atol=1e-9)

    def test_guide_integrity(self):
        faces = self.bank[0].copy()
        labels = self.bank[1].copy()
        trials = list(mix.guides(self.raw, self.view, self.bank, self.params))
        self.assertEqual(len({p.tobytes() for p in trials}), 8)
        for trial in trials:
            self.assertTrue(self.camera.contains(self.raw, trial))
            np.testing.assert_array_equal(trial[:128], self.view[:128])
        np.testing.assert_array_equal(self.bank[0], faces)
        np.testing.assert_array_equal(self.bank[1], labels)
        with self.assertRaises(ValueError):
            list(mix.guides(255-self.raw, self.view, self.bank, self.params))
        with self.assertRaises(ValueError):
            list(mix.guides(self.raw, self.view, self.bank, [(4, 0.)]*3))

    def test_decoder_replay(self):
        def decoder(pic):
            return np.roll(pic, 1, axis=0)
        with patch('portrait_detail_branches.restore', return_value=self.view):
            trials = list(mix.variants(self.raw, self.view, self.bank, None, decoder, self.params))
        self.assertEqual(len(trials), 8)
        for pic in trials:
            self.assertTrue(self.camera.contains(self.raw, pic))

    def test_selection_requires_same_observation(self):
        with self.assertRaises(ValueError):
            mix.select([self.view]*12+[255-self.view], None)
        with self.assertRaises(ValueError):
            mix.select([self.view]*5, None)
        edges = ~np.eye(13, dtype=bool)
        edges[4:, 4:] = False
        graph = dict(diagnostics=[dict(eligible=i != 4) for i in range(13)],
                     core=[0, 1, 3], distances=(~np.eye(13, dtype=bool)).astype(float).tolist(),
                     edges=edges.tolist())
        with patch.object(mix.separation, 'choose', return_value=graph):
            g = mix.select([self.view]*13, None)
        self.assertTrue(set(g['old']).issubset(g['ids']))
        self.assertEqual(len(g['equal']), 3)
        self.assertNotIn(4, g['expanded'])
        self.assertEqual(len(g['expanded']), 5)

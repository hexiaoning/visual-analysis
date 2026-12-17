import unittest
from unittest.mock import patch

import numpy as np

import portrait_texture_consensus as texture


class TextureConsensusTests(unittest.TestCase):
    def test_singleton_and_duplicate_views_do_not_create_extra_modes(self):
        for count in (1, 2):
            self.assertEqual(texture.groups(np.eye(count), np.zeros(count)), [])
        out = texture.groups(np.ones((6, 16)), np.zeros(6))
        self.assertEqual(len(out), 1)
        self.assertEqual(len(set(out[0])), 3)

    def test_groups_contain_distinct_samples_and_coherent_neighbours(self):
        features = np.repeat(np.eye(4), 3, axis=0)
        costs = np.tile([.08, .02, .13], 4)
        result = texture.groups(features, costs)
        self.assertEqual(len(result), 4)
        self.assertEqual(len({a//3 for a, b, c in result}), 4)
        for group in result:
            self.assertEqual(len(set(group)), 3)
            self.assertEqual(len({j//3 for j in group}), 1)

    def test_contradictory_detail_is_discounted(self):
        plane = np.full((32, 32), 22., np.float32)
        with patch.object(texture.motion, 'correspond', return_value=np.zeros((32, 32, 2), np.float32)):
            np.testing.assert_allclose(texture.consensus(plane, [plane, plane]), plane, atol=1.e-4)
            bad = texture.consensus(plane, [plane, plane*6])
            self.assertLess(np.max(abs(bad-plane)), 3.)
            self.assertGreater(float(texture.consensus(-plane, [plane, plane]).mean()), 0.)

    def test_no_bank_support_reproduces_center(self):
        class Empty:
            def modes(self, *_):
                return []
        raw = np.full((16, 16, 3), [77, 68, 59], np.uint8)
        center = raw.repeat(32, 0).repeat(32, 1)
        for pic, err in texture.render(raw, center, Empty()):
            self.assertEqual(err, 0.)
            np.testing.assert_array_equal(pic, center)

    def test_exact_replay_of_changed_texture_and_no_boundary_leak(self):
        rng = np.random.default_rng(22)
        raw = np.full((32, 32, 3), [102, 123, 144], np.uint8)
        center = raw.repeat(16, 0).repeat(16, 1)

        def modes(observation, box, *_):
            a, b, l, r = box
            return [(0.1, rng.uniform(-35, 35, (b-a, r-l)).astype(np.float32)) for _ in range(4)]
        with patch.object(texture, '_modes', side_effect=modes):
            views = list(texture.render(raw, center, None))
        self.assertEqual(len({p.tobytes() for p, _ in views}), 4)
        for p, _ in views:
            np.testing.assert_array_equal(p[:64], center[:64])
            coarse = p.reshape(32, 16, 32, 16, 3).mean((1, 3))
            np.testing.assert_array_equal(np.floor(coarse+.5), raw)

    def test_invalid_registration_scores_and_shapes_are_rejected(self):
        a = np.ones((32, 32), np.float32)
        with self.assertRaises(ValueError):
            texture.consensus(a, [a, a[:5]])
        with self.assertRaises(ValueError):
            texture.groups(a, np.full(32, np.nan))
        with self.assertRaises(ValueError):
            list(texture.render(np.zeros((16, 16, 3), np.uint8), np.ones((512, 512, 3), np.uint8), None))

    def test_polish_fixes_style_and_preserves_background(self):
        import portrait_texture_polish as polish
        raw = np.full((32, 32, 3), 120, np.uint8)
        center = np.full((512, 512, 3), 120, np.uint8)
        draft = center.copy()
        draft[200, 200] = 125

        def encode(pic):
            return (np.full((1, 16, 512), int(pic is draft), np.float32), pic)

        def decode(features):
            style, spatial = features
            self.assertTrue((style[:, :7] == 0.).all())
            self.assertTrue((style[:, 7:] == 1.).all())
            self.assertIs(spatial, draft)
            return center+12

        out, cost = next(polish.refine(raw, center, [draft], encode, decode))
        self.assertGreater(cost, 0.)
        np.testing.assert_array_equal(out[:48], center[:48])
        self.assertTrue(texture.joint.BlockMeanCamera(16).contains(raw, out))

    def test_missing_evidence_skips_decoder_and_duplicates(self):
        import portrait_motion_candidates as api

        class Empty:
            def modes(self, *_):
                return []

        raw = np.full((16, 16, 3), 112, np.uint8)
        center = np.full((512, 512, 3), 112, np.uint8)

        def fail(_):
            raise AssertionError("Unexpected decoding")

        for mode in ('refined', 'texture', 'expanded'):
            result = api._generate(raw, center, 1., Empty(), fail, fail, mode, False)
            self.assertEqual([j for j, _, _ in result], [0])

    def test_invalid_generation_mode_fails(self):
        import portrait_motion_candidates as api
        with self.assertRaises(ValueError):
            api._generate(None, None, 1., None, None, None, 'invalid', False)

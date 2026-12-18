import unittest

import numpy as np

import portrait_lid_modes as modes
from test_portrait_layered_features import face, landmarks
from portrait_preimage import BlockMeanCamera


class MotionTests(unittest.TestCase):
    def test_no_motion_at_crop_edge_or_folds(self):
        fields = list(modes.fields(face(), landmarks()))
        self.assertEqual(len(fields), 8)
        for d in fields:
            self.assertTrue(np.isfinite(d).all())
            self.assertFalse(d[[0, -1]].any())
            self.assertFalse(d[:, [0, -1]].any())
            self.assertGreater(np.linalg.norm(d), 1.)
            bound = sum(float(np.linalg.norm(np.diff(d, axis=i), axis=2).max())**2
                        for i in (0, 1))
            self.assertLess(bound, .83**2)
        for a, b in zip(fields[::2], fields[1::2]):
            np.testing.assert_allclose(a, -b, atol=1.e-5)

    def test_all_replay_without_modifying_input(self):
        camera = BlockMeanCamera(16)
        pic = face()
        raw = camera.forward(pic)
        candidates = list(modes.alternatives(raw, pic, landmarks()))
        self.assertEqual(len(candidates), 8)
        for p in candidates:
            np.testing.assert_array_equal(camera.forward(p), raw)
            np.testing.assert_array_equal(p[:112], pic[:112])
        np.testing.assert_array_equal(pic, face())
        with self.assertRaises(ValueError):
            list(modes.alternatives(255-raw, pic, landmarks()))

    def test_guidance_does_not_keep_a_duplicate(self):
        info = dict(ids=[3, 4], diagnostics=[dict(eligible=True, strength=.93) for _ in range(7)],
                    edges=np.zeros((7, 7), bool))
        info['edges'][5, 4] = True
        self.assertEqual(modes.prioritize(info, 128), [5, 4])
        self.assertEqual(modes.prioritize(info, 64), [3, 4])
        info['diagnostics'][5]['strength'] = .82
        self.assertEqual(modes.prioritize(info, 128), [3, 4])
        info['diagnostics'][5].update(strength=1., eligible=False)
        self.assertEqual(modes.prioritize(info, 128), [3, 4])

    def test_reject_bad_geometry_and_missing_group(self):
        p = landmarks()
        p[54, 0] = np.nan
        with self.assertRaises(ValueError):
            list(modes.fields(face(), p))
        with self.assertRaises(ValueError):
            modes.extend([], [], [])

import unittest

import numpy as np

import portrait_phase_correction as method
from portrait_preimage import BlockMeanCamera


class PhaseTest(unittest.TestCase):
    def setUp(self):
        self.pic = np.random.default_rng(701).integers(0, 256, (512, 512, 3), np.uint8)
        self.raw = BlockMeanCamera(16).forward(self.pic)
        self.f = np.zeros((1, 12, 40, 36), np.float32)

    def test_format(self):
        x = method.inputs(np.full_like(self.pic, 64), np.full_like(self.pic, 160))
        self.assertEqual(x.shape, (1, 2, 320, 288))
        self.assertTrue(np.all(x[0, 0] == -2) and np.all(x[0, 1] == 1))

    def test_replay_and_locality(self):
        self.f[0, 3, :, :] = .4
        self.f[0, 7, :, :] = -.8
        self.f[0, 11, :, :] = 1.
        base, neutral, *moved = method.correct(self.raw, self.pic, self.f)
        for p in (base, neutral):
            self.assertTrue(np.array_equal(self.pic, p))
        for p in moved:
            self.assertTrue(BlockMeanCamera(16).contains(self.raw, p))
            self.assertFalse(np.array_equal(self.pic, p))
            outer = np.ones((512, 512), bool)
            outer[128:416, 128:384] = False
            self.assertTrue(np.array_equal(self.pic[outer], p[outer]))

    def test_no_halo_from_protected_blocks(self):
        anchor = np.full_like(self.pic, 100)
        anchor[::4, :, 2] += 1
        raw = BlockMeanCamera(16).forward(anchor)
        draft = anchor.copy()
        draft[240:260, 200:225] += 20
        q = method.project_face(raw, anchor, draft)
        self.assertTrue(BlockMeanCamera(16).contains(raw, q))
        self.assertTrue(np.array_equal(anchor[:128], q[:128]))
        self.assertTrue(np.array_equal(anchor[:, :128], q[:, :128]))

    def test_contrast_replay(self):
        same = method.compensate(self.raw, self.pic, self.pic)
        self.assertTrue(np.array_equal(same, self.pic))
        moved = self.pic.copy()
        moved[128:384, 128:384] = np.flip(moved[128:384, 128:384].reshape(
            16, 16, 16, 16, 3), 1).reshape(256, 256, 3)
        out = method.compensate(self.raw, self.pic, moved)
        self.assertTrue(BlockMeanCamera(16).contains(self.raw, out))
        self.assertTrue(np.array_equal(out[:128], self.pic[:128]))
        with self.assertRaises(ValueError):
            method.compensate(self.raw ^ 1, self.pic, moved)

    def test_illegal_fields(self):
        for f in (self.f[:, :9], self.f.astype(float), self.f+1.01, self.f+np.nan):
            with self.assertRaises(ValueError):
                method.correct(self.raw, self.pic, f)

    def test_mismatched_observation(self):
        with self.assertRaises(ValueError):
            method.correct(self.raw ^ 1, self.pic, self.f)
        with self.assertRaises(ValueError):
            method.predict(self.pic, None, None, None)

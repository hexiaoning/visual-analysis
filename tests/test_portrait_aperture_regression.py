import unittest
import cv2
import numpy as np

import portrait_aperture_regression as model
import portrait_local_eigenmodes as local
from portrait_preimage import BlockMeanCamera


class ApertureTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(703)
        self.faces = rng.integers(0, 256, (56, 128, 128), np.uint8)
        self.labels = rng.normal(size=(56, 12))
        self.raw = rng.integers(75, 180, (32, 32, 3), dtype=np.uint8)

    def test_return_mirrored_provenance(self):
        self.raw[:] = cv2.cvtColor(cv2.resize(self.faces[3, :, ::-1], (32, 32),
                                             interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        region = local.REGIONS[0]
        args = self.faces, local._luma(self.raw), region, 24
        *data, ids, flip = local._neighbors(*args, provenance=True)
        self.assertTrue(flip[0])
        self.assertEqual(ids[0], 3)
        for a, b in zip(data, local._neighbors(*args)):
            self.assertTrue(np.array_equal(a, b))

    def test_signed_response(self):
        u = np.arange(32, dtype=float)-15.5
        labels = np.zeros((32, 12))
        labels[:, 0] = u
        pattern = np.tile([1., -1.], (20, 10))
        patches = np.float32(125.+u[:, None, None]*pattern)
        signals, _ = model._directions(patches, np.zeros((5, 5)), np.array(32.), labels, 0)
        self.assertGreater(float((signals[1]*pattern).mean()), 0.)
        labels[:, 0] *= -1
        rev, _ = model._directions(patches, np.zeros((5, 5)), np.array(32.), labels, 0)
        np.testing.assert_allclose(signals[1], -rev[1])

    def test_null_labels_and_registration(self):
        _, a, b = model.innovations(self.raw, (self.faces, self.labels*0))[0]
        self.assertFalse(np.any(a) or np.any(b))
        anchor = cv2.resize(self.raw, (512, 512), interpolation=cv2.INTER_NEAREST)
        views = list(model.guides(self.raw, anchor, (self.faces, self.labels)))
        self.assertEqual(len(set(p.tobytes() for p in views)), 4)
        for q in views:
            self.assertTrue(BlockMeanCamera(16).contains(self.raw, q))
            self.assertTrue(np.array_equal(q[:128], anchor[:128]))

    def test_validation(self):
        for labels in (self.labels+np.nan, self.labels[:, :11], self.labels[1:]):
            with self.assertRaises(ValueError):
                model.innovations(self.raw, (self.faces, labels))

import unittest
import numpy as np
from portrait_preimage import BlockMeanCamera
import portrait_joint_exposure as model


class JointExposureTest(unittest.TestCase):
    def test_orientation_and_joint_covariance(self):
        z = np.eye(12)*np.sqrt(12)
        dirs = model._commands(z)
        self.assertEqual(len(dirs), 4)
        np.testing.assert_allclose(dirs.mean(0), 0., atol=1.e-12)
        self.assertTrue((np.abs(dirs[:, [0, 2, 4]]) > 1.).all())
        self.assertFalse(dirs[:, 9:].any())
        z[:, 2] = z[:, 0]
        coupled = model._commands(z)
        self.assertFalse(np.array_equal(dirs, coupled))

    def test_exposure(self):
        x = np.full((512, 512, 3), 40, np.uint8)
        self.assertGreater(int(model.expose(x).min()), 40)
        x.fill(193)
        np.testing.assert_array_equal(model.expose(x), x)

    def test_camera_and_validation(self):
        rng = np.random.default_rng(705)
        camera = BlockMeanCamera(16)
        a = rng.integers(40, 160, (512, 512, 3), dtype=np.uint8)
        raw = camera.forward(a)
        f = rng.integers(0, 255, (72, 128, 128), dtype=np.uint8)
        labels = rng.normal(size=(72, 12))
        with self.assertRaises(ValueError):
            model.variations(raw, (f, labels+np.nan))
        with self.assertRaises(ValueError):
            model.variations(raw, (f[:60], labels[:60]))
        with self.assertRaises(ValueError):
            list(model.guides(raw+1, a, (f, labels)))
        planes = list(model.guides(raw, a, (f, labels)))
        self.assertEqual(len({p.tobytes() for p in planes}), 4)
        for p in planes:
            self.assertTrue(camera.contains(raw, p))
            out = model.project_face(raw, a, model.expose(p))
            self.assertTrue(camera.contains(raw, out))
            np.testing.assert_array_equal(a[:128], out[:128])

    def test_exact_cardinality(self):
        from portrait_appearance_separation import representatives
        edges = np.zeros((13, 13), bool)
        edges[3, 12] = edges[12, 3] = True
        dist = np.ones((13, 13))-np.eye(13)
        self.assertEqual(set(representatives([True]*13, dist, edges, 2, exact=True)), {3, 12})
        with self.assertRaises(ValueError):
            representatives([True]*13, dist, edges, 3, exact=True)

import unittest

import numpy as np

import portrait_joint_catalog as joint
import portrait_catalog_audit as audit
from portrait_texture_alignment import descriptors, aligned_error


class JointCatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(711)
        cls.anchor = rng.integers(16, 232, (512, 512, 3), dtype='u1')
        cls.raw = joint.CAMERA.forward(cls.anchor)
        cls.tiles = []
        for i, region in enumerate(joint.STRIPS):
            x = cls.anchor[region]
            variants = [x.copy()]
            for k in range(1+i):
                p = x.copy()
                # Permute inside 16px blocks, including positions next to joins.
                for j in range(4, len(p), 16):
                    p[j:j+8, 5:-5] = np.roll(p[j:j+8, 5:-5], k+1, axis=0)
                variants.append(p)
            cls.tiles.append(variants)
        cls.cat = joint.Catalog(cls.raw, cls.anchor, cls.tiles)

    def test_all_addresses_replay(self):
        self.assertEqual(len(self.cat), 24)
        values = set()
        for index, p in self.cat:
            self.assertTrue(joint.CAMERA.contains(self.raw, p))
            values.add(p.tobytes())
        self.assertEqual(len(values), 24)

    def test_exhaustive_reference(self):
        target = np.roll(self.anchor, 2, axis=1)
        ref = descriptors(target)
        calc = audit.TextureSearch(self.cat)
        scores = calc.errors(target)
        exact = np.zeros(self.cat.shape)
        for addr, pic in self.cat:
            exact[addr] = aligned_error(ref, descriptors(pic))
        np.testing.assert_allclose(scores, exact, atol=1.e-6, rtol=0)
        self.assertEqual(scores.argmin(), exact.argmin())
        same = (1, 2, 3)
        self.assertLess(calc.errors(self.cat.render(same))[same], 1.e-6)

    def test_no_shared_output(self):
        self.cat.render((0, 0, 0))[:] = 0
        np.testing.assert_array_equal(self.cat.render((0, 0, 0)), self.anchor)

    def test_bad_codes(self):
        for addr in ((True, 0, 0), (0, 1), (-1, 0, 0), (2, 0, 0), (0., 0, 0)):
            with self.assertRaises(ValueError):
                self.cat.render(addr)

    def test_seam_and_observation(self):
        for row in (0, 10):
            tiles = [np.array(x) for x in self.tiles]
            tiles[1][1, row, 5:15] = 0
            with self.assertRaises(ValueError):
                joint.Catalog(self.raw, self.anchor, tiles)

    def test_shortlist(self):
        s = joint.shortlist(self.cat)
        self.assertEqual(s, joint.shortlist(self.cat))
        self.assertEqual(len(set(s)), 8)
        self.assertNotIn((0, 0, 0), s)
        self.assertEqual(joint.shortlist(self.cat, 0), [])

    def test_projected_rim(self):
        draft = np.roll(self.anchor, 3, axis=0)
        block = joint._fit(self.raw, self.anchor, draft)
        tiles = [[self.anchor[region], block[region[0].start-128:region[0].stop-128]]
                 for region in joint.STRIPS]
        catalog = joint.Catalog(self.raw, self.anchor, tiles)
        self.assertTrue(all(joint.CAMERA.contains(self.raw, p) for _, p in catalog))

    def test_joint_proxy(self):
        states = np.arange(30.).reshape(5, 6)
        z = audit.proxy_geometry(states, (45,)*3, np.ones(6))
        err = audit.estimate_error(z, states[1])
        self.assertEqual(err[9, 9, 9], 0.)
        self.assertGreater(err[9, 0, 9], 0.)
        with self.assertRaises(ValueError):
            audit.proxy_geometry(states, (45, 44, 45), np.ones(6))

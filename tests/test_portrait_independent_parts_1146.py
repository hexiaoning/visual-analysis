from itertools import product
import unittest
import numpy as np

from portrait_independent_parts_1146 import PortraitFamily, coefficients, maximum
from portrait_pose_control_1012 import describe, compare
from portrait_preimage import BlockMeanCamera


class PartTests(unittest.TestCase):
    def setUp(self):
        self.bank = np.random.default_rng(1146).integers(0, 256, (2, 512, 512, 3), 'uint8')

    def test_replay_over_whole_small_family(self):
        for side in (8, 16):
            cam = BlockMeanCamera(side)
            obs = cam.forward(self.bank[0])
            family = PortraitFamily(self.bank, obs, shifts=(0,))
            self.assertEqual(family.size, 16)
            for address in product(range(2), repeat=4):
                self.assertTrue(cam.contains(obs, family.decode(address)))

    def test_full_band_vs_separable(self):
        mask = np.ones((512, 512), 'f')
        target = describe(self.bank[1], mask)
        for split in (False, True):
            family = PortraitFamily(self.bank, shifts=(0,), subdivide=split)
            c, t = coefficients(family, self.bank[1:])
            best, limit = maximum(c[0], [q[:, 0] for q in t])
            brute = []
            for address in product(range(2), repeat=len(t)):
                n, d = c[0]+sum(row[j, 0] for row, j in zip(t, address))
                brute.append(n/d)
            self.assertAlmostEqual(limit, max(brute), places=9)
            for choice in (best, [j%2 for j in range(len(t))]):
                n, d = c[0]+sum(row[j, 0] for row, j in zip(t, choice))
                measured = compare(describe(family.decode(choice), mask), target)
                self.assertAlmostEqual(n/d, measured['score'][0], delta=.0001)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            PortraitFamily(self.bank, shifts=(0, 24))
        fam = PortraitFamily(self.bank, shifts=(0,))
        for address in ([0], [0, 1, -1, 0], [0, 0, 0, 2]):
            with self.assertRaises(ValueError):
                fam.decode(address)
        with self.assertRaises(ValueError):
            maximum(np.array([0., 0.]), [np.ones((2, 2))])
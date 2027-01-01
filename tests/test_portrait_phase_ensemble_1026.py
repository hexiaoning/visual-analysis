import unittest
from unittest.mock import patch
import numpy as np

import portrait_phase_ensemble_1026 as m


class Consensus(unittest.TestCase):
    def test_family_count(self):
        x = np.full((512, 512, 3), 80, 'uint8')
        bank = dict(scale=x, native=x, gan=x, slot1=x, slot2=x)
        self.assertEqual(len(m.representatives(bank)), 4)
        with self.assertRaises(ValueError):
            m.representatives(dict(scale=x))

    def test_no_contrast(self):
        x = np.full((512, 512, 3), 80, 'uint8')
        bank = dict(native=x, scale=x, gan=x)
        for y in m.synthesize(x, bank):
            np.testing.assert_array_equal(x, y)
        with self.assertRaises(ValueError):
            m.synthesize(x[:300], bank)

    def test_only_one_input(self):
        x = np.full((512, 512, 3), 80, 'uint8')
        seen = []
        def generator(frame):
            seen.append(frame is x)
            return x
        sources = dict(native=generator, scale=generator, gan=generator)
        with patch.object(m, 'fit', return_value={'eye': .94, 'train': .97}), \
                patch.object(m, 'distinct_views', return_value=lambda i, j: False):
            _, rec = m.infer(x, sources, lambda p: .6)
            self.assertEqual(seen, [True]*3)
            self.assertEqual(len(rec['ids']), 1)
            _, rec = m.infer(x, sources, lambda p: .2)
            self.assertFalse(rec['ids'])

    def test_preserve_boundary(self):
        x = np.random.default_rng(12).integers(0, 256, (512, 512, 3), dtype='uint8')
        bank = dict(native=x, scale=x, gan=x[::-1].copy())
        for y in m.synthesize(x, bank):
            np.testing.assert_array_equal(y[:108], bank['gan'][:108])

    def test_eye_blur_veto(self):
        strength = np.array([2., 1., 3., 4.])
        self.assertFalse(m.detail_guard(strength, np.full(4, 2.)))
        self.assertTrue(m.detail_guard(strength, strength))
        self.assertTrue(m.detail_guard(np.zeros(4), np.zeros(4)))

    def test_supplement_retains_selected_order_and_vetoes_copies(self):
        a = np.full((512, 512, 3), 110, 'uint8')
        r = dict(ids=[1], edge=[1.]*4, eye=[.8]*4)
        with patch.object(m, 'fit', return_value={'eye': .94, 'train': .97}), \
                patch.object(m, 'edge_strength', return_value=1.), \
                patch.object(m, 'distinct_views', return_value=lambda x, y: False):
            pics, meta = m.extend(a, dict(slot0=a, gan=a), [a]*4, r, lambda p: .6)
            self.assertEqual(len(pics), 5)
            self.assertEqual(meta['ids'], [1])
            self.assertEqual(meta['extra'], ['slot0'])
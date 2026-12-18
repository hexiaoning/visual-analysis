import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_collision_audit as audit
from test_portrait_layered_features import landmarks


class CollisionTests(unittest.TestCase):
    def test_five_images_exactly_replay_one_observation(self):
        rng = np.random.default_rng(29)
        source = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        original = source.copy()
        for n in (16, 32, 64, 128):
            camera = audit.BlockMeanCamera(512//n)
            raw = camera.forward(source)
            result = audit.references(source, raw, landmarks())
            self.assertEqual(len({img.tobytes() for img in result.values()}), 5)
            for img in result.values():
                block = 512//n
                sums = img.astype(np.int32).reshape(n, block, n, block, 3).sum((1, 3))
                np.testing.assert_array_equal((sums+block**2//2)//block**2, raw)
            np.testing.assert_array_equal(source, original)
            with self.assertRaises(ValueError):
                audit.references(source, 255-raw, landmarks())

    def test_rejects_invalid_observation_before_projection(self):
        source = np.zeros((512, 512, 3), np.uint8)
        for raw in (source[:64, :32], source[:64, :64, 0], source[:64, :64].astype(float)):
            with self.assertRaisesRegex(ValueError, 'BGR8'):
                audit.references(source, raw, landmarks())

    def test_degenerate_source_cannot_create_five_references(self):
        p = np.zeros((512, 512, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, 'Collapsed'):
            audit.references(p, p[:32, :32], landmarks())

    def test_complete_group_and_candidate_id_mapping(self):
        a = np.zeros((512, 512, 3), np.uint8)
        b = a.copy()
        cv2.rectangle(b, (180, 216), (220, 248), (220,)*3, -1)
        first, second = landmarks(), landmarks()
        second[89:92, 1] -= 10.
        positions = [audit.shape.measurements(x) for x in (first, second)]
        with patch.object(audit.shape, 'locate', side_effect=[first, second]):
            result = audit.evaluate({'a': a, 'b': b}, [a, b], positions, None,
                                    {'one': [1], 'both': [1, 0]})
        one, both = result['groups']['one'], result['groups']['both']
        self.assertEqual(one['hits'], 1)
        self.assertFalse(one['covered'])
        self.assertTrue(both['covered'])
        self.assertEqual(both['candidate_ids'], [0, 1])

    def test_no_out_of_range_candidate(self):
        a = np.zeros((512, 512, 3), np.uint8)
        with patch.object(audit.shape, 'locate', return_value=landmarks()), \
                patch.object(audit.texture, 'compare', return_value=(np.ones((2, 1)), np.ones(2))):
            with self.assertRaisesRegex(ValueError, 'group'):
                audit.evaluate({'a': a, 'b': a}, [a], [np.zeros(6)], None, {'bad': [-1]})

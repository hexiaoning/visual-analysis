import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import portrait_conditional_rerank as rank
import portrait_motion_candidates as entry
import portrait_rerank_train as train
import portrait_semantic_decoder as decoder


class RerankTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.x = rng.uniform(4., 18., (64, 6))
        self.y = self.x+np.arange(1., 7.)
        self.model = rank.fit(self.x, self.y, 48)

    def test_reserve_preserves_correlated_errors_without_refitting(self):
        y = self.y.copy()
        y[48:, :2] += 2.
        model = rank.fit(self.x, y, 48)
        np.testing.assert_array_equal(model['beta'], self.model['beta'])
        np.testing.assert_allclose(model['errors'][:, :2]-self.model['errors'][:, :2], 2.)
        z = rank.samples(self.x[0], model)
        self.assertEqual(z.shape, (16, 6))
        self.assertTrue(np.all(z >= self.model['limits'][0]))
        self.assertTrue(np.all(z <= self.model['limits'][1]))

    def test_bad_calibration_and_leaks(self):
        with self.assertRaises(ValueError):
            rank.fit(self.x, self.y, 50)
        with self.assertRaises(ValueError):
            rank.samples(self.x[0], dict(self.model, scale=np.zeros(6)))
        with self.assertRaises(ValueError):
            rank.samples(np.full(6, np.nan), self.model)
        names = [str(j) for j in range(64)]
        for records in [dict(train=names, test=['1']), dict(train=names+['1'])]:
            with self.assertRaises(ValueError):
                train.build(None, records, None, None, 32, 48, 16)

    def test_mismatched_models_or_side(self):
        here = Path(__file__)
        data = io.BytesIO()
        sha = rank.fingerprint(here)
        np.savez(data, **self.model, side=16, landmarks=sha, head=sha)
        data.seek(0)
        result = rank.load(data, 16, here, here)
        np.testing.assert_array_equal(result['errors'], self.model['errors'])
        for side, file in [(32, here), (16, Path(entry.__file__))]:
            data.seek(0)
            with self.assertRaises(ValueError):
                rank.load(data, side, file, here)

    def test_joint_coverage_and_near_duplicates(self):
        table = np.array([[2, 0, 4], [2, 4, 0]])
        self.assertEqual(rank.choose(table, lambda i, j: i*j > 0, [0, 1, 2]), (1, 2))
        self.assertEqual(rank.choose(table, lambda i, j: False, [0, 1, 2]), (0,))
        self.assertEqual(rank.choose([[2, 1, 0]], lambda i, j: False, [0, 1]), (1,))
        self.assertEqual(rank.choose([[0, 0]], lambda i, j: False, [0, 1]), (0,))
        with self.assertRaises(ValueError):
            rank.choose([[0, np.nan]], None, [0])

    def test_rerank_checks_replay_before_geometry_and_filters_cost(self):
        pic = np.full((512, 512, 3), 128, np.uint8)
        raw = pic[:16, :16]
        with self.assertRaises(ValueError):
            rank.select(raw, None, [pic+1], [1.], None, self.model)
        with (patch.object(rank.joint, 'candidates', return_value=iter([pic[:128, :128]])),
              patch.object(rank, 'measure', side_effect=[self.x[0], self.y[28], self.y[0]]) as check):
            ids = rank.select(raw, None, [pic]*3, [1., 1., 1.42], None, self.model)
            self.assertEqual(ids, (1,))
            self.assertEqual(check.call_count, 3)

    def test_invalid_preview_geometry_fallback(self):
        pic = np.full((512, 512, 3), 128, np.uint8)
        with (patch.object(rank.joint, 'candidates', return_value=iter([pic[:128, :128]])),
              patch.object(rank, 'measure', side_effect=ValueError)):
            ids = rank.select(pic[:32, :32], None, [pic]*2, [1., 1.], None, self.model)
            self.assertEqual(ids, (0,))

    def test_cli_rejects_missing_inputs(self):
        with (patch('sys.argv', ['entry', 'a', 'b', '--joint-heads', 'x', '--gfpgan', 'g',
                                 '--calibration', 'm']),
              patch('sys.stderr', new=io.StringIO()),
              patch.object(Path, 'read_bytes', return_value=b'input'),
              patch.object(entry.cv2, 'imdecode', return_value=np.zeros((32, 32, 3), np.uint8))):
            with self.assertRaises(SystemExit):
                entry.main()

    def test_prediction_honors_selected_index(self):
        pic = np.full((512, 512, 3), 128, np.uint8)
        with (patch.object(entry.style, 'split_runner', return_value=(None, None, ['CPU'])),
              patch.object(entry.generator, '_prepare', return_value=(None, pic+2)),
              patch.object(decoder, 'render', return_value=[(pic, 1.)]),
              patch.object(rank, 'select', return_value=(1,))):
            rows, _ = entry.predict(pic[:16, :16], None, None, None, mode='semantic',
                                    replace_center=True, cpu=True, calibration=(None, self.model))
            self.assertEqual([j for j, _, _ in rows], [1])

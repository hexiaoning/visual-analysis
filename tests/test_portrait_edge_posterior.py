import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_edge_posterior as edge
import portrait_innovation as inn
from portrait_preimage import BlockMeanCamera


def head(_):
    return np.zeros((1, 4, 16, 32, 32), np.float32)


def fields():
    return np.zeros((1, 5, 16, 32, 32), np.float32)


class SyntheticEdge(edge.EdgeModel):
    def __init__(self):
        self.seen = []

    def __call__(self, x):
        self.seen.append(x.copy())
        v = fields()
        for j in range(5):
            v[0, j, j] = 1.
        return v


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.pic = np.full((128, 128, 3), 100, np.uint8)

    def test_zero_dc(self):
        got = list(edge.directions(self.pic, lambda _: fields()+2.))
        self.assertEqual(len(got), 9)
        self.assertFalse(np.any(got))

    def test_channel_order(self):
        f = fields()
        f[0, 0, 11, 7, 13] = 1
        v = next(edge.directions(self.pic, lambda _: f))
        self.assertEqual(v[30, 55], 18*15/16)
        self.assertEqual(np.count_nonzero(v), 16)
        self.assertEqual(v.sum(), 0)

    def test_coherent_directions(self):
        model = SyntheticEdge()
        self.pic[:, :, 0] = 150
        mean, *branches = edge.directions(self.pic, model)
        np.testing.assert_array_equal(model.seen[0][0, 0], cv2.cvtColor(self.pic, cv2.COLOR_BGR2GRAY))
        for j, scale in enumerate((1, 1, 3, 3)):
            left, right = branches[2*j:2*j+2]
            np.testing.assert_array_equal(left+right, 2*mean)
            expected = 18*scale*15/16
            for y, x in ((60, 48), (60, 80), (76, 64), (92, 64)):
                self.assertEqual((right-mean)[y+(j+1)//4, x+(j+1)%4], expected)

    def test_invalid_predictions(self):
        for bad in (fields()[0], fields().astype('d'), fields()+np.nan, fields()+33, fields()+np.inf):
            with self.assertRaises(ValueError):
                next(edge.directions(self.pic, lambda _: bad))

    def test_bad_guide(self):
        for x in (self.pic.astype('f'), self.pic[:64], self.pic[:, :, 0]):
            with self.assertRaises(ValueError):
                next(edge.directions(x, SyntheticEdge()))

    def test_dispatch(self):
        with patch.object(edge, 'EdgeModel') as loader:
            self.assertIs(inn.load('local.ONNX'), loader.return_value)
            loader.assert_called_once_with('local.ONNX')

    def test_single_observation(self):
        for side in (16, 32):
            raw = np.random.default_rng(65).integers(0, 256, (side, side, 3), dtype=np.uint8)
            old = raw.copy()
            model = SyntheticEdge()
            result = list(inn.guides(raw, head, model))
            self.assertEqual(len(model.seen), 1)
            self.assertEqual(model.seen[0].shape, (1, 1, 128, 128))
            self.assertEqual(len(set(pic.tobytes() for pic in result)), 9)
            np.testing.assert_array_equal(raw, old)
            for pic in result:
                self.assertTrue(BlockMeanCamera(128//side).contains(raw, pic))

    def test_failed_projection(self):
        raw = self.pic[:32, :32].copy()
        with patch.object(BlockMeanCamera, 'contains', return_value=False):
            with self.assertRaises(ArithmeticError):
                next(edge.guides(raw, head, SyntheticEdge()))


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest('Training dependency unavailable')
        import portrait_edge_train as training
        cls.torch = torch
        cls.training = training

    def test_archive_without_cache(self):
        import portrait_innovation_train as pairs
        names = [str(i) for i in range(128)]
        with self.assertRaises(ValueError):
            pairs.train(None, dict(train=names[:127]), head, None, edge=True)
        with self.assertRaises(ValueError):
            pairs.train(None, dict(train=names, test=['42']), head, None, edge=True)
        low = np.full((128, 128), 11, np.uint8)
        high = np.full_like(low, 18)
        with patch.object(pairs, 'ZipFile') as archive, patch.object(cv2, 'imdecode'), \
                patch.object(pairs, 'paired', return_value=(low, high)), \
                patch.object(self.training, 'train') as fit:
            archive.return_value.__enter__.return_value.read.return_value = b'x'
            pairs.train('data.zip', dict(train=names), head, 'out.onnx', edge=True)
            fit.assert_called_once()
            coarse, truth, output = fit.call_args.args
            self.assertEqual(output, 'out.onnx')
            self.assertEqual(coarse.shape, (128, 128, 128))
            self.assertTrue((coarse == 11).all() and (truth == 18).all())

    def test_likelihood_against_full_covariance(self):
        t = self.torch
        g = t.Generator().manual_seed(17)
        r = t.randn((2, 3, 14), generator=g, dtype=t.float64)
        u = t.randn((2, 3, 4, 14), generator=g, dtype=t.float64, requires_grad=True)
        c = t.eye(14)+u.transpose(-2, -1)@u
        q = t.linalg.solve(c, r.unsqueeze(-1)).squeeze(-1)
        expected = (t.linalg.slogdet(c).logabsdet+(q*r).sum(-1)).mean()/14
        loss = self.training.energy(r, u)
        t.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(t.isfinite(u.grad).all())

    def test_output_and_objective(self):
        t = self.torch
        model = self.training.EdgeModel()
        v = model(t.full((2, 1, 128, 128), 90.))
        self.assertEqual(v.shape, (2, 5, 16, 32, 32))
        self.assertLess(float(v.detach().mean(2).abs().max()), 1.e-5)
        value = self.training.objective(v, t.zeros_like(v[:, 0]))
        self.assertGreaterEqual(value.item(), 0.)
        value.backward()
        self.assertTrue(all(t.isfinite(p.grad).all() for p in model.parameters()))

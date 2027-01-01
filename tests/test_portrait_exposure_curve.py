import unittest

import torch

from portrait_exposure_curve import ExposureCurve, evaluate_path, loss


class CurveTests(unittest.TestCase):
    def test_replay_and_temporal_reversal(self):
        x = torch.rand(2, 1, 48, 48)*255.
        net = ExposureCurve()
        a = net(x)
        self.assertEqual(a.shape, (2, 4, 48, 48))
        y = evaluate_path(x, a, [(-1., 1.)])
        torch.testing.assert_close(y, x)
        target = torch.rand_like(a)*255.
        cost = loss(x, a, target)
        torch.testing.assert_close(cost, loss(x, a, target.flip(1)))
        cost.backward()
        self.assertGreater(float(net.decode[-1].weight.grad.norm()), 0.)
        with self.assertRaises(ValueError):
            loss(x, a, target[:, 1:])

    def test_sensor_bias(self):
        from portrait_shutter_integral import render_biased_shutter
        import numpy as np

        x = torch.full((1, 1, 32, 32), 113.)
        c = torch.randn(1, 4, 32, 32, requires_grad=True)
        intervals = [(i/3., (i+1)/3.) for i in range(-3, 3)]
        y = evaluate_path(x, c, intervals, free_bias=True)
        torch.testing.assert_close(y.mean(1), x[:, 0]+c[:, 0])
        target = torch.randn_like(c)+113.
        z = loss(x, c, target, free_bias=True)
        torch.testing.assert_close(z, loss(x, c, target.flip(1), free_bias=True))
        z.backward()
        self.assertTrue((c.grad.abs().sum((0, 2, 3)) > 0).all())

        image = np.full((32, 32, 3), 113, np.uint8)
        maps = c.detach().numpy()[0]
        clips, _, shift = render_biased_shutter(image, maps, 6)
        np.testing.assert_allclose(clips[..., 0], y.detach().numpy()[0], atol=1.51)
        image[0] = [0, 100, 255]
        maps[0, 1:3] = np.array([[-900], [900]])
        clips, _, shift = render_biased_shutter(image, maps, 6)
        np.testing.assert_array_equal(shift[:3, 0], [0, -113, 142])
        np.testing.assert_array_equal(clips.astype(int).sum(0)-6*shift[..., None],
                                      6*image.astype(int))
        maps[0, 0] = np.nan
        with self.assertRaises(ValueError):
            render_biased_shutter(image, maps)

import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_conditional_flow as flow
import portrait_screen_generator as screen


def idle(features):
    return np.zeros_like(features[:, :15])


def model(velocity=idle):
    return velocity, {'16': [15.]*15, '32': [12.]*15}


class FlowTests(unittest.TestCase):
    def test_null_space_and_antithetic_pairs(self):
        for side in (16, 32):
            raw = np.full((side, side, 3), 150, np.uint8)
            a = flow.integrate(raw, model(), pairs=2, steps=3)
            self.assertEqual(a.shape, (4, side*4, side*4))
            self.assertGreater(a.std(), 1.)
            np.testing.assert_allclose(a[:2], -a[2:], atol=1.e-5)
            means = a.reshape(4, side, 4, side, 4).mean((2, 4))
            np.testing.assert_allclose(means, 0., atol=1.e-5)
            np.testing.assert_array_equal(a, flow.integrate(raw, model(), pairs=2, steps=3))

    def test_condition_and_time_dependence(self):
        raw = np.full((16, 16, 3), 127, np.uint8)
        raw[10:, 10:] = 200
        times = []

        def velocity(features):
            times.append(float(features[0, 20, 0, 0]))
            self.assertEqual(features.shape, (2, 23, 16, 16))
            self.assertEqual(features[0, 15, 0, 0], 0.)
            self.assertGreater(features[0, 15, 11, 11], 1.)
            self.assertAlmostEqual(float(features[0, 16, 0, 0]), 0.)
            self.assertEqual(features[0, 19, 0, 0], -1.)
            return np.repeat(features[:, 15:16], 15, axis=1)

        a = flow.integrate(raw, model(velocity), pairs=1, steps=2)
        self.assertEqual(times, [-1., 0., 0.])
        self.assertGreater(a.mean(axis=0).std(), .1)
        np.testing.assert_allclose(a[:, :36, :36].mean(axis=0), 0., atol=1.e-5)

    def test_previews_replay_every_integer_channel(self):
        for side in (16, 32):
            raw = np.random.default_rng(123).integers(256, size=(side, side, 3), dtype=np.uint8)
            raw[0, 0] = (0, 255, 0)
            k = 128//side
            previews = list(flow.drafts(raw, model(), pairs=2, steps=3))
            self.assertEqual(len(previews), 4)
            for pic in previews:
                total = pic.reshape(side, k, side, k, 3).astype(int).sum((1, 3))
                np.testing.assert_array_equal((total+k*k//2)//(k*k), raw)

    def test_choose_preserves_a_rare_shape(self):
        data = np.array([1., 2., 2., 1., 1., 1., 2., 1., 20.])
        cost = np.abs(data[:, None]-data[None])
        selected = flow.choose(cost, 2)
        self.assertIn(8, selected)
        self.assertEqual(len(set(selected)), 2)
        self.assertEqual(len(set(flow.choose(np.zeros((5, 5)), 4))), 4)

    def test_invalid_model_and_controls(self):
        raw = np.empty((16, 16, 3), np.uint8)
        for opts in ({'pairs': 0}, {'steps': 1}, {'steps': 65}):
            with self.assertRaises(ValueError):
                flow.integrate(raw, model(), **opts)
        for broken in ((idle, {'16': [0.]*15}), model(lambda x: idle(x)+np.inf), model(lambda x: x)):
            with self.assertRaises(ValueError):
                flow.integrate(raw, broken)
        for cost, k in [(np.eye(4), 5), (np.full((2, 2), np.nan), 1), (np.zeros((3, 2)), 2)]:
            with self.assertRaises(ValueError):
                flow.choose(cost, k)

    def test_high_resolution_replay(self):
        raw = np.full((32, 32, 3), 128, np.uint8)
        restore = Mock(side_effect=lambda pic: cv2.convertScaleAbs(pic, alpha=.98))
        images, errors, indices = flow.render(raw, model(), restore, count=2)
        self.assertEqual(restore.call_count, 2)
        self.assertEqual(len(set(indices)), 2)
        self.assertTrue(all(0. < v < 5. for v in errors))
        for image in images:
            self.assertTrue(flow.joint.BlockMeanCamera(16).contains(raw, image))

    def test_flow_does_not_silently_override_residual_mode(self):
        with self.assertRaises(ValueError):
            screen.analyze(None, None, None, None, residuals={}, flow_model=model())

    def test_flow_is_only_applied_to_observation(self):
        crop = np.zeros((512, 512, 3), np.uint8)
        proxy = crop[::16, ::16]
        with (patch.object(screen.light, 'predictions', return_value=[]),
              patch.object(screen.light, 'choose', return_value=[]),
              patch.object(screen.feedback, 'screen_input', return_value=proxy),
              patch.object(screen.ensemble, 'render', return_value=([crop]*6, [1.]*6)),
              patch.object(flow, 'render', return_value=([crop]*4, [2.]*4, range(4))) as synth,
              patch.object(screen, 'augment', return_value=([], [])) as augment,
              patch.object(screen.light, 'format_rows', return_value={})):
            report = screen.analyze(crop, None, None, None, flow_model=model())
            self.assertIs(synth.call_args.args[0], proxy)
            self.assertEqual(len(augment.call_args.args[2]), 10)
            self.assertTrue(report['coverage'])

    def test_velocity_falls_back_once_if_driver_fails(self):
        from portrait_flow_device import Velocity
        cpu = Mock(side_effect=idle)
        gpu = Mock(side_effect=RuntimeError("driver"))
        model = Velocity(cpu, gpu)
        x = np.zeros((16, 23, 32, 32), np.float32)
        model(x)
        model(x)
        self.assertEqual(model.devices, {'CPU'})
        self.assertEqual(cpu.call_count, 2)
        gpu.assert_called_once()

    def test_velocity_reports_real_device_and_bypasses_unsupported_shapes(self):
        from portrait_flow_device import Velocity
        x = np.zeros((16, 23, 32, 32), np.float32)
        gpu = Mock(return_value=[idle(x)+1.])
        gpu.get_property.return_value = ['GPU.0']
        model = Velocity(idle, gpu)
        self.assertTrue((model(x) == 1.).all())
        self.assertEqual(model.devices, {'GPU.0'})
        self.assertFalse(model(x[:2]).any())
        gpu.assert_called_once()
        self.assertEqual(model.devices, {'CPU', 'GPU.0'})

    def test_compression_changes_features_only_inside_consistent_blocks(self):
        from portrait_flow_contours import compress
        for side in (16, 32):
            x = np.full((side, side, 3), 120, np.uint8)
            base = np.full((128, 128, 3), 120, np.uint8)
            drafts = list(flow.drafts(x, model(), pairs=3, steps=2))
            images = list(compress(x, base, drafts))
            self.assertEqual(len(images), 4)
            self.assertEqual(len({p.tobytes() for p in images}), 4)
            for p in images:
                self.assertTrue(flow.joint.BlockMeanCamera(128//side).contains(x, p))
                self.assertTrue((p[:48] == 120).all())
                self.assertTrue((p[:, :24] == 120).all())
            with self.assertRaises(ValueError):
                list(compress(x, base, [base, base, base+1]))

    def test_compression_cannot_invent_variation_from_constant_samples(self):
        from portrait_flow_contours import compress
        x = np.full((32, 32, 3), 128, np.uint8)
        base = np.full((128, 128, 3), 128, np.uint8)
        self.assertTrue(all(np.array_equal(p, base) for p in compress(x, base, [base]*4)))

    def test_reversible_motion_preserves_intensity_and_never_imports_color(self):
        from portrait_flow_transfer import transfer
        for side in (16, 32):
            camera = flow.joint.BlockMeanCamera(512//side)
            x = np.full((side, side, 3), 124, np.uint8)
            rng = np.random.default_rng(5)
            a = rng.integers(50, 205, (512, 512), np.uint8)
            anchor = camera.project_smooth(x, cv2.cvtColor(a, cv2.COLOR_GRAY2BGR))
            proposal = np.roll(anchor, 3, axis=1)
            proposal[..., 0] //= 2
            proposal = camera.project_smooth(x, proposal)
            out = transfer(x, anchor, proposal)
            self.assertTrue(camera.contains(x, out))
            np.testing.assert_array_equal(out[..., 0], out[..., 2])
            np.testing.assert_array_equal(out[:128], anchor[:128])
            self.assertFalse(np.array_equal(out, anchor))
            with self.assertRaises(ValueError):
                transfer(x+1, anchor, proposal)

    def test_transfer_requires_flow_and_inherits_preprojection_errors(self):
        with self.assertRaises(ValueError):
            screen.analyze(None, None, None, None, transfer_flow=True)
        crop = np.zeros((512, 512, 3), np.uint8)
        proxy = crop[::16, ::16]
        with (patch.object(screen.light, 'predictions', return_value=[]),
              patch.object(screen.light, 'choose', return_value=[]),
              patch.object(screen.feedback, 'screen_input', return_value=proxy),
              patch.object(screen.ensemble, 'render', return_value=([crop]*6, [1.]*6)),
              patch.object(flow, 'render', return_value=([crop]*4, [4.]*4, range(4))),
              patch('portrait_flow_transfer.transfer', return_value=crop+1) as transfer,
              patch.object(screen, 'augment', return_value=([], [])) as augment,
              patch.object(screen.light, 'format_rows', return_value={})):
            screen.analyze(crop, None, None, None, flow_model=model(), transfer_flow=True)
            self.assertEqual(transfer.call_count, 4)
            self.assertTrue((augment.call_args.args[2][-1] == 1).all())
            self.assertEqual(augment.call_args.args[3], [1.]*6+[4.]*4)

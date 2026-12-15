from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_residual_modes as modes
import portrait_residual_training as training
import portrait_screen_generator as screen


class ResidualModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = np.random.default_rng(814).integers(30, 210, (52, 2, 128, 128), np.uint8)
        cls.model = modes.fit(cls.pairs)
        cls.pic = cv2.GaussianBlur(np.repeat(cls.pairs[0, 0, :, :, None], 3, axis=2), (0, 0), 1.5)
        cls.head = staticmethod(lambda _: np.zeros((1, 4, 16, 32, 32), np.float32))

    def test_reproducible_statistics_not_training_images(self):
        again = modes.fit(self.pairs)
        self.assertEqual(len(again), 2*len(modes.ZONES))
        for k, v in again.items():
            np.testing.assert_allclose(v, self.model[k], rtol=1.e-5, atol=1.e-4)
            self.assertEqual(v.shape[0], modes.CLUSTERS)

    def test_learned_predictions_stay_on_the_same_observation(self):
        for side in (32, 16):
            cam = joint.BlockMeanCamera(128//side)
            obs = cam.forward(self.pic)
            drafts = list(modes.drafts(obs, self.pic, self.model))
            self.assertEqual(len({v.tobytes() for v in drafts}), 4)
            for draft in drafts:
                self.assertTrue(cam.contains(obs, draft))
                outside = np.ones(draft.shape[:2], bool)
                outside[48:104, 24:104] = False
                np.testing.assert_array_equal(draft[outside], self.pic[outside])
            altered = self.pic.copy()
            altered[:16] = 0
            with self.assertRaises(ValueError):
                list(modes.drafts(obs, altered, self.model))
            for strength in (0., 4., np.nan):
                with self.assertRaises(ValueError):
                    list(modes.drafts(obs, self.pic, self.model, strength))

    def test_flat_residuals_cannot_invent_movement(self):
        zero = {k: np.zeros_like(v) for k, v in self.model.items()}
        raw = joint.BlockMeanCamera(4).forward(self.pic)
        for pic in modes.drafts(raw, self.pic, zero):
            np.testing.assert_array_equal(pic, self.pic)

    def test_export_checks_head_and_camera(self):
        with tempfile.TemporaryDirectory() as root:
            head = Path(root)/'head'
            head.write_bytes(b'a')
            dest = Path(root)/'out.npz'
            training.export(dest, self.model, 32, head)
            data = training.load_checked(dest, 32, head)
            for k in data:
                np.testing.assert_array_equal(data[k], self.model[k])
            with self.assertRaises(FileExistsError):
                training.export(dest, self.model, 32, head)
            with self.assertRaises(ValueError):
                training.load_checked(dest, 16, head)
            head.write_bytes(b'b')
            with self.assertRaises(ValueError):
                training.load_checked(dest, 32, head)
            broken = Path(root)/'bad.npz'
            np.savez(broken, **dict(data, factors0=np.full_like(data['factors0'], np.nan)))
            with self.assertRaises(ValueError):
                modes.load(broken)

    def test_disjoint_training_split(self):
        for files in ([], ['a', 'a'], ['a', 'b']):
            with self.assertRaises(ValueError):
                training.train('missing.zip', dict(train=files, test=['b']), 16, self.head)
        clear = cv2.resize(self.pic, (512, 512), interpolation=cv2.INTER_NEAREST)
        for side in (16, 32):
            sample = training.example(clear, side, self.head)
            obs = joint.BlockMeanCamera(512//side).forward(clear)
            preview = next(joint.candidates(obs, self.head))
            np.testing.assert_array_equal(sample[0], preview[:, :, 0])
            np.testing.assert_array_equal(sample[1], self.pic[:, :, 0])

    def test_render_measures_error_before_projection(self):
        raw = joint.BlockMeanCamera(4).forward(self.pic)
        constant = np.full((512, 512, 3), 132, np.uint8)
        pics, errors = modes.render(raw, self.head, self.model, lambda _: constant)
        self.assertTrue(all(e > 0 for e in errors))
        for pic in pics:
            self.assertTrue(joint.BlockMeanCamera(16).contains(raw, pic))

    def test_new_images_cannot_evict_old_or_evade_agreement(self):
        def different(a, b):
            return {a, b} not in ({1, 6}, {7, 9})
        with patch.object(screen.motion, 'signatures', return_value=different):
            costs = [1.]*6+[1., 1., 1.5, 1.1]
            self.assertEqual(modes.extend([None]*10, costs, (0, 1)), (0, 1, 7))
            for fixed in ((), (1,), (0, 0), (0, 6)):
                with self.assertRaises(ValueError):
                    modes.extend([None]*10, costs, fixed)

    def test_screen_final_checks_preserve_old_exploration_and_reject_unsupported(self):
        pic = cv2.resize(self.pic, (512, 512))
        with patch.object(screen.shared, 'supported', side_effect=[True]*8+[False]), \
                patch.object(screen.shared, 'separated', return_value=False), \
                patch.object(screen.motion, 'signatures', return_value=lambda i, j: {i, j} != {8, 9}):
            result, more = screen.augment(pic, [(-1, pic, {})], [pic]*10,
                                          [1.]*8+[2., 1.], None, coverage=True)
        self.assertEqual([key for key, _, _ in result], [-1])
        self.assertEqual([key for key, _, _ in more], [3, 4, 5, 6, 7, 8, 10])

    def test_optional_model_uses_one_decoder_for_both_routes(self):
        with patch.object(screen.light, 'predictions', return_value=[]), \
                patch.object(screen.light, 'choose', return_value=[]), \
                patch.object(screen.feedback, 'screen_input', return_value='raw'), \
                patch.object(screen.ensemble, 'render', return_value=([0]*6, [1.]*6)), \
                patch.object(modes, 'render', return_value=([0]*4, [1.]*4)) as render, \
                patch.object(screen, 'augment', return_value=([], [])) as augment, \
                patch.object(screen.light, 'format_rows', return_value={}) as fmt:
            result = screen.analyze(None, self.head, Mock(), Mock(), residuals=self.model)
            self.assertTrue(result['coverage'])
            self.assertIs(render.call_args.args[2], self.model)
            self.assertEqual(len(augment.call_args.args[2]), 10)
            self.assertEqual(fmt.call_args.args[2], 10)

    def test_changes_must_coincide_in_two_regions_at_both_scales(self):
        test = screen.patterns.distinct
        self.assertFalse(test(np.array([[.6, .01, .7], [.7, .5, .01]])))
        self.assertTrue(test(np.array([[.35, .24, .5], [.1, .01, .09]])))

    def test_local_template_search_ignores_jitter_and_brightness(self):
        a = cv2.resize(self.pic, (512, 512), interpolation=cv2.INTER_CUBIC)
        b = np.roll(a+10, (6, -7), axis=(0, 1))
        compare = screen.patterns.supplement([a, b], lambda i, j: False)
        self.assertFalse(compare(0, 1))
        c = a.copy()
        c[190:305, 120:390] = cv2.flip(c[190:305, 120:390], 1)
        compare = screen.patterns.supplement([a, c], lambda i, j: False)
        self.assertTrue(compare(0, 1))

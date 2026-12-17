import unittest
from unittest.mock import patch

import numpy as np

import portrait_motion_families as family
import portrait_paired_motion as paired


class MotionFamilyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(372)
        self.raw = self.rng.integers(50, 200, (32, 32, 3), dtype=np.uint8)
        self.center = self.raw.repeat(16, 0).repeat(16, 1)

    def test_covariance_recovered_for_rank_two_displacements(self):
        x, y = self.rng.normal(size=(2, 5, 4, 2))
        fields = np.stack([x, y, -x, -y])
        a, b, c = family.axes(fields, np.zeros(4), np.ones((5, 4)))
        np.testing.assert_allclose(a, 0., atol=1.e-6)
        z = fields.reshape(4, -1)
        u = np.stack([b.ravel(), c.ravel()])
        np.testing.assert_allclose(u.T@u, z.T@z/4., atol=2.e-6)

    def test_unobserved_area_is_not_moved(self):
        mask = np.ones((5, 4))
        mask[:, :2] = 0.
        fields = self.rng.normal(size=(5, 5, 4, 2))
        out = family.axes(fields, np.arange(5), mask)
        self.assertTrue((out[:, :, :2, :] == 0.).all())

    def test_identical_texture_gives_small_field(self):
        pic = self.rng.normal(0., 30., size=(64, 96)).astype(np.float32)
        flow = family.correspond(pic, pic)
        self.assertLess(float(np.mean(np.abs(flow))), .05)

    def test_identity_when_bank_has_no_matching_regions(self):
        class Empty:
            def modes(self, *_):
                return []
        for module in (family, paired):
            for pic, cost in module.render(self.raw, self.center, Empty()):
                np.testing.assert_array_equal(pic, self.center)
                self.assertEqual(cost, 0.)

    def test_paired_motion_preserves_reflection_and_limits_stretch(self):
        v = self.rng.normal(0., 600., (80, 128, 2)).astype(np.float32)
        sign = np.float32([-1., 1.])
        v += v[:, ::-1]*sign
        limited = paired.regularize(v)
        np.testing.assert_allclose(limited, limited[:, ::-1]*sign, atol=1.e-5)
        a = np.diff(limited, axis=0)[:, :-1]
        b = np.diff(limited, axis=1)[:-1]
        self.assertLessEqual(float(np.sqrt((a*a+b*b).sum(axis=2)).max()), .32001)

    def test_bad_inputs_do_not_return_a_face(self):
        with self.assertRaises(ValueError):
            paired.regularize(np.full((32, 32, 2), np.nan))
        for module in (family, paired):
            with self.assertRaises(ValueError):
                list(module.render(self.raw, 255-self.center, None))
        with self.assertRaises(ValueError):
            family.axes(np.zeros((0, 4, 4, 2)), np.zeros(0), np.ones((4, 4)))

    def test_deformed_candidates_match_input_and_keep_outside_unchanged(self):
        y, x = np.indices((128, 256), dtype=np.float32)
        basis = np.stack([x*0, np.sin(y/23.)*3.], -1)
        field = np.stack([basis*0, basis, basis[..., ::-1]])
        with patch.object(family, 'directions', return_value=[(family.detail.REGIONS[0], field)]):
            for module in (family, paired):
                records = list(module.render(self.raw, self.center, None))
                self.assertEqual(len(records), 4)
                self.assertGreater(len({p.tobytes() for p, _ in records}), 1)
                for pic, cost in records:
                    avg = pic.reshape(32, 16, 32, 16, 3).mean((1, 3))
                    np.testing.assert_array_equal(np.floor(avg+.5), self.raw)
                    np.testing.assert_array_equal(pic[:64], self.center[:64])
                    self.assertGreater(cost, 0.)

    def test_replay_gate_and_single_result_when_duplicates(self):
        import portrait_motion_candidates as api

        different = self.center.copy()
        different[0, 0, 0] += 1
        with patch.object(paired, "render", return_value=[(different, 4.)]), \
             patch.object(api.patterns, "supplement", return_value=lambda i, j: True):
            self.assertEqual(len(api.propose(self.raw, self.center, 2., None)), 1)
            self.assertEqual(len(api.propose(self.raw, self.center, 3., None)), 2)
        with patch.object(paired, "render", return_value=[(self.center, 0.)]):
            self.assertEqual(len(api.propose(self.raw, self.center, 0., None)), 1)

    def test_model_fallback_only_on_runtime_failure(self):
        import portrait_motion_candidates as api

        cpu = (None, None, [['CPU'], ['CPU']])
        with patch.object(api.style, "split_runner", side_effect=[RuntimeError(), cpu]) as run, \
             patch.object(api.generator, "_prepare", return_value=(None, self.center)), \
             patch.object(paired, "render", return_value=[]):
            result, devices = api.predict(self.raw, None, None, None)
            self.assertEqual([c.args[1] for c in run.call_args_list], ["GPU", "CPU"])
            self.assertEqual(devices, cpu[2])
            self.assertEqual(len(result), 1)
            np.testing.assert_array_equal(result[0][1], self.center)

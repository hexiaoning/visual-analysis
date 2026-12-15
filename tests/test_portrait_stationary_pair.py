"""Single-input, common-camera portrait proposal tests."""
from hashlib import sha256
import unittest

import numpy as np

from scripts import portrait_stationary_pair as pair


def distances(value):
    return {f"{size}:{region}": value
            for size in (128, 256, 512)
            for region in ("eye-left", "eye-right", "nose", "mouth")}


def replay(image):
    return .0055, .018


class StationaryPairTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((16, 16, 3), 128, dtype=np.uint8)
        sign = (np.indices((16, 16)).sum(0) % 2 * 2 - 1).astype(np.float32)
        self.step = np.repeat(sign[:, :, None], 3, axis=2) * .04
        self.base = .5 + self.step * 2
        self.guess = (self.base, self.step, replay)

    def run_pair(self, cameras=None, compare=None):
        return pair.choose(self.raw, cameras if cameras is not None else [self.guess],
                           compare or (lambda a, b: distances(.21)), .2)

    def test_quantized_pixels_are_the_certified_outputs(self):
        seen = []

        def observe(image):
            self.assertEqual(image.dtype, np.uint8)
            seen.append(image.copy())
            return replay(image)

        result = self.run_pair([(self.base, self.step, observe)])
        self.assertEqual([item.scale for item in result.retained], [2.25, -.25])
        self.assertEqual(len(seen), 3)
        for image, item in zip(seen, (result.center, *result.retained)):
            np.testing.assert_array_equal(item.pixels, image)
            self.assertEqual(item.digest, sha256(image.tobytes()).hexdigest())
            self.assertGreater(item.detail, pair.detail(self.raw))

    def test_minimum_rms_and_stable_ties_bind_one_camera(self):
        calls = []

        def camera(k, rms):
            def check(image):
                calls.append(k)
                return rms, .01
            return self.base, self.step, check

        result = self.run_pair([camera(0, .003), camera(1, .002), camera(2, .002)])
        self.assertEqual(result.camera, 1)
        self.assertEqual(calls, [0, 1, 2, 1, 1])

    def test_invalid_replay_or_no_solution(self):
        self.assertIsNone(self.run_pair([]))
        for bad in ((-.1, .01), (.002, -.01), (.0055001, .01), (.002, .018001),
                    (np.nan, .01), (.002, np.inf)):
            with self.subTest(errors=bad):
                self.assertIsNone(self.run_pair([(self.base, self.step, lambda image: bad)]))

    def test_rejected_endpoint_keeps_center(self):
        results = iter([(.001, .003), (.006, .008), (.001, .003)])
        result = self.run_pair([(self.base, self.step, lambda image: next(results))], self.fail)
        self.assertIs(result.retained[0], result.center)
        self.assertEqual(len(result.retained), 1)

    def test_no_duplicate_or_flat_alternative(self):
        for base, step in ((self.base, np.zeros_like(self.step)),
                           (.6 + .25 * self.step, self.step)):
            result = self.run_pair([(base, step, replay)], lambda *_: self.fail("unexpected pair"))
            self.assertEqual(len(result.retained), 1)
        self.assertIsNone(self.run_pair([(self.raw / 255., np.zeros_like(self.step), self.fail)]))

    def test_same_feature_at_same_scale_must_pass_both_directions(self):
        for second in ("128:eye-right", "256:eye-left", "512:nose", "512:mouth"):
            scores = iter([{**distances(.15), "128:eye-left": .3},
                           {**distances(.15), second: .3}])
            result = self.run_pair(compare=lambda a, b: next(scores))
            self.assertEqual(len(result.retained), 1)
        result = self.run_pair(compare=lambda a, b: {**distances(.15), "512:mouth": .3})
        self.assertEqual(len(result.retained), 2)

    def test_threshold_is_strict_and_whole_face_does_not_qualify(self):
        result = self.run_pair(compare=lambda a, b: {**distances(.2), "128:whole": 1.})
        self.assertEqual(len(result.retained), 1)

    def test_unresolved_or_invalid_view_cannot_justify_two(self):
        for value in (None, np.inf, np.nan, -.5):
            scores = iter([distances(.4), {**distances(.4), "512:nose": value}])
            result = self.run_pair(compare=lambda a, b: next(scores))
            self.assertEqual(len(result.retained), 1)
            self.assertFalse(result.gaps)

    def test_reject_bad_inputs(self):
        for raw, gate in ((self.raw.astype(float), .2), (self.raw[:, :, 0], .2),
                          (self.raw[:7], .2), (self.raw, np.nan), (self.raw, 0.)):
            with self.assertRaises(ValueError):
                pair.choose(raw, [], self.fail, gate)
        for step in (self.step[:5], self.step * np.nan):
            with self.assertRaises(ValueError):
                self.run_pair([(self.base, step, replay)])


if __name__ == "__main__":
    unittest.main()

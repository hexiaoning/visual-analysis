from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_sensor_proxy import sensor_clipping_features, sensor_proxy_means
from restore_portrait_set import save_set


class PortraitSensorProxyTests(unittest.TestCase):
    def test_fractions_change_clipped_codes_and_preserve_every_forward_reading(self):
        camera = BlockMeanCamera(4, Fraction(3, 2), -12)
        observation = np.array([[[255, 0, 155], [125, 255, 0]]], dtype=np.uint8)
        low = sensor_proxy_means(camera, observation, 0.)
        high = sensor_proxy_means(camera, observation, 1.)
        limits = (observation == 0) | (observation == 255)
        self.assertTrue(np.all(high[limits] > low[limits]))
        np.testing.assert_array_equal(high[~limits], low[~limits])
        for means in (low, high):
            draft = np.repeat(np.repeat(means, 4, axis=0), 4, axis=1).astype(np.uint8)
            totals = np.rint(means * 16).astype(np.int64)
            exact = camera.project_sum_intervals(draft, totals, totals)
            np.testing.assert_array_equal(camera.forward(exact), observation)

    def test_invalid_intervals_and_fractions_are_rejected(self):
        obs = np.zeros((1, 1, 3), np.uint8)
        with self.assertRaises(ValueError):
            sensor_proxy_means(BlockMeanCamera(2, offset=20), obs)
        with self.assertRaises(ValueError):
            sensor_proxy_means(BlockMeanCamera(2), obs, [0., .5, 1.])

    def test_aligned_restoration_publishes_guided_outputs_and_exact_replays(self):
        camera = BlockMeanCamera(32, Fraction(3, 2))
        image = np.full((16, 16, 3), 95, np.uint8)
        image[3:6, 5:9, 1] = 255
        features = sensor_clipping_features(image, camera.gain).shape[-1]
        with TemporaryDirectory() as work:
            folder = Path(work)
            input_file, config = folder / "observation.png", folder / "proxy.npz"
            self.assertTrue(cv2.imwrite(str(input_file), image))
            np.savez(config, centers=np.full((2, 3), .25), coefs=np.zeros((2, 3, features)))
            with (patch("restore_portrait_set.restoration_runner", return_value=lambda crop: crop.copy()) as runner,
                  patch("restore_portrait_set.shape_branches", return_value=()),
                  patch("explore_portrait_preimage.eye_mouth_proposals", return_value=())):
                result = save_set(input_file, folder / "result", folder, aligned=True,
                                  sensor_camera=camera, sensor_proxy=config)
            self.assertTrue(all(call.kwargs["prefer_gpu"] for call in runner.call_args_list))
            variants = {b for e in result["candidates"] for b in e["branches"]}
            self.assertIn("gfpgan-sensor-proxy", variants)
            self.assertIn("pcflow-sensor-proxy", variants)
            replay_dir = folder / "result" / "sensor-preimage"
            report_path = replay_dir / "set.json"
            self.assertTrue(report_path.is_file())
            proofs = list(replay_dir.glob("*-sensor-proxy.png"))
            self.assertTrue(proofs)
            for proof in proofs:
                pixels = cv2.imread(str(proof), cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(camera.forward(pixels), image)

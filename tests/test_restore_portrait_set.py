import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import restore_portrait_set as portrait
from explore_portrait_preimage import load_set, read_raster
from portrait_exposure_rank import exposure_features
from portrait_preimage import BlockMeanCamera
from portrait_restoration_frames import RESTORATION_FRAMES, frame_restoration_input, unframe_restoration


class RestorePortraitSetTest(unittest.TestCase):
    def test_restoration_frames_return_visible_content_to_its_observed_position(self):
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        image[240:260, 244:268] = (220, 30, 100)
        shifted, matrix = frame_restoration_input(image, RESTORATION_FRAMES["shifted"])
        np.testing.assert_array_equal(shifted[228:248, 260:284], image[240:260, 244:268])
        restored = unframe_restoration(shifted, matrix, image)
        np.testing.assert_array_equal(restored, image)

    def test_restoration_frames_fall_back_in_regions_cropped_out_of_a_tight_frame(self):
        original = np.full((512, 512, 3), 90, dtype=np.uint8)
        framed, matrix = frame_restoration_input(original, RESTORATION_FRAMES["tight"])
        network_output = np.full_like(framed, 210)
        result = unframe_restoration(network_output, matrix, original)
        np.testing.assert_array_equal(result[:16, :16], original[:16, :16])
        np.testing.assert_array_equal(result[180:332, 180:332], network_output[180:332, 180:332])
        self.assertTrue(np.any((result > 90) & (result < 210)))
        with self.assertRaisesRegex(ValueError, "invertible"):
            unframe_restoration(network_output, np.zeros((2, 3)), original)

    def test_exposure_conditioned_proposals_keep_their_camera(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            photo = root / "observed.png"
            pixels = np.full((16, 16, 3), 134, np.uint8)
            pixels[1, 1] = 255
            cv2.imencode(".png", pixels)[1].tofile(str(photo))
            gain_model = root / "exposure.npz"
            np.savez(gain_model, side=16, gains=["3/4", "1", "3/2"], offset=[3., 2., 1.],
                     slopes=np.zeros((len(exposure_features(pixels)), 3)))
            proxy = root / "proxy.npz"
            np.savez(proxy, centers=np.zeros((2, 3)), coefs=np.zeros((1,)))
            seen = []

            def generate(crop, _, *, exposure_crops):
                seen.extend(exposure_crops)
                yield "common", crop
                for name in portrait.MODELS:
                    yield name, crop
                for tag, conditioned in exposure_crops.items():
                    yield "gfpgan-sensor-" + tag, conditioned
                    yield "pcflow-sensor-" + tag, 255 - conditioned

            out = root / "complete"
            with (patch.object(portrait, "generate", generate),
                  patch("portrait_sensor_proxy.learned_clipping_fractions", return_value=.5),
                  patch("explore_portrait_preimage.eye_mouth_proposals", return_value=())):
                report = portrait.save_set(photo, out, root, aligned=True, sensor_camera=BlockMeanCamera(32),
                                           sensor_proxy=proxy, sensor_gain_model=gain_model, sensor_mix=True,
                                           sensor_split_mix=True, sensor_feather_mix=True, sensor_guarded_mix=True)

            index = out / report["sensor_preimage"]
            items = json.loads(index.read_bytes())["exposures"]
            self.assertEqual([r["gain"] for r in items], ["1", "3/2"])
            self.assertEqual(seen, ["gain-01", "gain-02"])
            self.assertEqual(report["sensor_region_mixes"], 12)
            self.assertEqual(report["sensor_split_mixes"], 12)
            self.assertEqual(report["sensor_feather_mixes"], 12)
            self.assertEqual(report["sensor_guarded_mixes"], 12)
            mixtures = {f"{primary}-{auxiliary}-mix-{region}"
                        for primary, auxiliary in (("gfpgan", "pcflow"), ("pcflow", "gfpgan"))
                        for region in ("eyes", "lower", "hair")}
            mixtures.update(f"{name}-split-{index}" for name in portrait.MODELS for index in range(1, 4))
            mixtures.update(f"{name}-feather-{index}" for name in portrait.MODELS for index in range(1, 4))
            mixtures.update(f"{name}-guarded-{index}" for name in portrait.MODELS for index in range(1, 4))
            for tag, item in zip(seen, items, strict=True):
                path = index.parent / item["file"]
                camera, observed = load_set(path)
                rows = json.loads(path.read_bytes())["candidates"]
                self.assertEqual({branch for row in rows for branch in row["branches"]},
                                 {"common", "gfpgan", "pcflow", "gfpgan-sensor-" + tag,
                                  "pcflow-sensor-" + tag} | mixtures)
                for row in rows:
                    result = read_raster(path.parent / row["file"])
                    np.testing.assert_array_equal(camera.forward(result), observed)

    def test_continuous_flow_path_sampling_bound(self):
        for peak in (0., 1., 3.2, 7.9, 12.):
            with self.subTest(peak=peak):
                field = np.float32([[[0., peak]]])
                samples = sorted([0., *(t for _, t in portrait.shape_parameters(field))])
                self.assertEqual((samples[0], samples[-1]), (-.65, .65))
                self.assertLessEqual(peak * np.max(np.diff(samples)) / 2, 1.)

    def test_exposure_preserves_original_and_skips_flat_inputs(self):
        dark = np.repeat(np.arange(128, dtype=np.uint8), 4)
        dark = np.broadcast_to(dark[None, :, None], (512, 512, 3)).copy()
        saved = dark.copy()
        bright = portrait.exposure_hypothesis(dark)
        self.assertGreater(np.mean(bright), np.mean(dark))
        np.testing.assert_array_equal(dark, saved)
        self.assertIsNone(portrait.exposure_hypothesis(np.zeros_like(dark)))
        self.assertIsNone(portrait.exposure_hypothesis(np.full_like(dark, 230)))

    def test_geometry_directions_and_identical_inputs(self):
        image = np.zeros((512, 512, 3), np.uint8)
        cv2.circle(image, (220, 240), 20, (255, 255, 255), -1)
        other = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, 0]]), (512, 512))
        images = dict(portrait.shape_branches(image, other))
        def center(pixels):
            moments = cv2.moments(pixels[:, :, 0])
            return moments["m10"] / moments["m00"]
        self.assertGreater(center(images["towards"]), center(image) + 1)
        self.assertLess(center(images["away"]), center(image) - 1)
        for _, result in portrait.shape_branches(image, image):
            np.testing.assert_array_equal(result, image)

    def test_delivery_preserves_all_distinct_proposals_and_failed_runs_are_atomic(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            photo = root / "portrait.png"
            first = np.full((512, 512, 3), 72, np.uint8)
            second = 255 - first
            cv2.imencode(".png", first)[1].tofile(str(photo))

            def generate(crop, _):
                np.testing.assert_array_equal(crop, first)
                yield "one", first
                yield "duplicate", first.copy()
                yield "two", second

            with patch.object(portrait, "generate", generate):
                out = root / "complete"
                result = portrait.save_set(photo, out, root, aligned=True)
                self.assertEqual(result["open_world_coverage"], "unverified")
                self.assertEqual(json.loads((out / "manifest.json").read_text()), result)
                rows = result["candidates"]
                self.assertEqual([r["branches"] for r in rows], [["one", "duplicate"], ["two"]])
                for row in rows:
                    self.assertEqual(hashlib.sha256((out / row["file"]).read_bytes()).hexdigest(),
                                     row["sha256"])
                with self.assertRaises(ValueError):
                    portrait.save_set(photo, out, root, aligned=True)

            def interrupted(crop, _):
                yield "one", crop
                raise RuntimeError("model failed")

            with patch.object(portrait, "generate", interrupted):
                with self.assertRaisesRegex(RuntimeError, "model failed"):
                    portrait.save_set(photo, root / "incomplete", root, aligned=True)
            self.assertEqual({p.name for p in root.iterdir()}, {"portrait.png", "complete"})

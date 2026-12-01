from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_portrait_coverage import evaluate


class PortraitCoverageTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.group = {"observation": "native.jpg", "references": {"r": "r.png", "s": "s.png"},
                      "candidates": {"a": "a.png", "b": "b.png"}}
        self.data = {"groups": {"test": self.group}}
        for name in ["native.jpg", "r.png", "s.png", "a.png", "b.png"]:
            (self.root / name).write_bytes(name.encode())

    def test_partial_judgments_and_confirmed_miss(self):
        sheet = evaluate(self.data, self.root, make_sheet=True)
        reviews = sheet["groups"]["test"]["reviews"]
        reviews["r"] = {"a": "same"}
        reviews["s"] = {"a": "different"}
        result = evaluate(sheet, self.root)["groups"]["test"]
        self.assertEqual((result["covered"], result["unreviewed"], result["missed"]), (["r"], ["s"], []))
        self.assertEqual(result["jpeg_replay"], "unchecked")
        self.assertEqual(result["all_known_references"], "unreviewed")
        reviews["s"]["b"] = "different"
        result = evaluate(sheet, self.root)["groups"]["test"]
        self.assertEqual((result["all_known_references"], result["missed"]), ("missed", ["s"]))
        reviews["s"]["b"] = "same"
        self.assertEqual(evaluate(sheet, self.root)["group_counts"]["covered"], 1)
        (self.root / "b.png").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "files or IDs changed"):
            evaluate(sheet, self.root)

    def test_invalid_or_unbound_reviews(self):
        for matrix in [{"r": {"c": "same"}}, {"t": {"a": "same"}},
                       {"r": {"a": "maybe"}}, {"r": {"a": "same"}}]:
            with self.subTest(matrix=matrix):
                self.group["reviews"] = matrix
                with self.assertRaises(ValueError):
                    evaluate(self.data, self.root)

    def test_receipt_is_not_a_replay(self):
        self.group["receipt"] = {"same_jpeg_bytes": True}
        self.assertEqual(evaluate(self.data, self.root)["groups"]["test"]["jpeg_replay"], "unchecked")
        with self.assertRaisesRegex(ValueError, "recipe is required"):
            evaluate(self.data, self.root, require_replay=True)

    def test_exact_replay_from_distinct_originals(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("motion JPEG replay requires numpy and OpenCV")
        kernel = np.ones((1, 1), np.float32)
        np.save(self.root / "psf.npy", kernel)
        # A black input has zero response before sensor offset and noise.
        rng = np.random.default_rng(7)
        rng.integers(11, 25)
        rng.uniform(.15, np.pi - .15)
        side = rng.integers(58, 93)
        rng.uniform(.34, .63)
        offset = rng.uniform(.003, .045)
        rng.uniform(.78, 1.14, 3)
        sensor = offset + rng.normal(0, .004, (side, side, 3))
        pixels = np.clip(sensor * 255 + .5, 0, 255).astype(np.uint8)
        ok, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 65])
        self.assertTrue(ok)
        (self.root / "native.jpg").write_bytes(jpeg.tobytes())
        sharp = np.zeros((512, 512, 3), np.uint16)
        def write_ref(name, image):
            ok, data = cv2.imencode(".png", image)
            self.assertTrue(ok)
            (self.root / name).write_bytes(data.tobytes())
        write_ref("r.png", sharp)
        sharp[0, 0, 0] = 1
        write_ref("s.png", sharp)
        self.group["replay"] = {"kind": "motion-jpeg65-v1", "seed": 7, "kernel": "psf.npy"}
        report = evaluate(self.data, self.root, require_replay=True)["groups"]["test"]
        self.assertEqual(report["jpeg_replay"], "verified_from_all_references")
        self.assertEqual(report["all_known_references"], "unreviewed")
        write_ref("s.png", np.full_like(sharp, 65535))
        with self.assertRaisesRegex(ValueError, "s: replay from the clear reference differs"):
            evaluate(self.data, self.root)

    def test_block_replay_checks_candidates_and_binds_the_recipe(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("Block replay requires numpy and OpenCV")

        def write(name, pixels):
            ok, data = cv2.imencode(".png", pixels)
            self.assertTrue(ok)
            (self.root / name).write_bytes(data.tobytes())

        self.group["observation"] = "native.png"
        self.group["replay"] = {"kind": "block-mean-rgb8-v1", "scale": 2}
        base = np.full((2, 2, 3), 100, dtype=np.uint8)
        altered = base.copy()
        altered[0, 0, 0], altered[1, 1, 0] = 45, 155
        for name, pixels in (("r.png", base), ("s.png", altered), ("a.png", altered), ("b.png", base)):
            write(name, pixels)
        write("native.png", base[:1, :1])
        report = evaluate(self.data, self.root, require_replay=True)["groups"]["test"]
        self.assertEqual(report["block_replay"], "verified_from_all_references_and_candidates")
        self.assertEqual(report["all_known_references"], "unreviewed")
        sheet = evaluate(self.data, self.root, make_sheet=True)
        sheet["groups"]["test"]["replay"] = {"kind": "block-mean-rgb8-v1", "scale": 4}
        with self.assertRaisesRegex(ValueError, "files or IDs changed"):
            evaluate(sheet, self.root, require_replay=True)
        write("a.png", np.full_like(base, 101))
        with self.assertRaisesRegex(ValueError, "candidate a: block replay differs"):
            evaluate(self.data, self.root, require_replay=True)

    def test_low_gain_block_replay_and_binding(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("Block replay requires numpy and OpenCV")

        def write(name, value):
            self.assertTrue(cv2.imwrite(str(self.root / name), value))

        self.group["observation"] = "native.png"
        recipe = {"kind": "block-mean-rgb8-v1", "scale": 2,
                  "gain_numerator": 1, "gain_denominator": 64, "offset": 1}
        self.group["replay"] = recipe
        write("native.png", np.array([[[1, 2, 5]]], np.uint8))
        for name, levels in (("r.png", (5, 40, 231)), ("s.png", (31, 89, 255)),
                             ("a.png", (15, 64, 248)), ("b.png", (30, 93, 254))):
            write(name, np.full((2, 2, 3), levels, np.uint8))
        sheet = evaluate(self.data, self.root, require_replay=True, make_sheet=True)
        result = evaluate(sheet, self.root, require_replay=True)["groups"]["test"]
        self.assertEqual(result["block_replay"], "verified_from_all_references_and_candidates")
        self.assertEqual(result["all_known_references"], "unreviewed")
        sheet["groups"]["test"]["replay"] = {**recipe, "gain_denominator": 65}
        with self.assertRaisesRegex(ValueError, "files or IDs changed"):
            evaluate(sheet, self.root, require_replay=True)
        for name, value in (("gain_numerator", True), ("gain_denominator", 0), ("offset", 257)):
            with self.subTest(name=name):
                self.group["replay"] = {**recipe, name: value}
                with self.assertRaisesRegex(ValueError, f"Invalid block replay {name}"):
                    evaluate(self.data, self.root, require_replay=True)
        self.group["replay"] = recipe
        write("b.png", np.zeros((2, 2, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, "candidate b: block replay differs"):
            evaluate(self.data, self.root, require_replay=True)

    def test_block_replay_binds_different_exposures_for_the_same_observation(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("Block replay requires numpy and OpenCV")

        self.group["observation"] = "native.png"
        for name, level in (("native.png", 20), ("r.png", 40), ("s.png", 80), ("a.png", 100), ("b.png", 20)):
            side = 1 if name == "native.png" else 2
            self.assertTrue(cv2.imwrite(str(self.root / name), np.full((side, side, 3), level, np.uint8)))
        recipe = {"kind": "block-mean-rgb8-v1", "scale": 2, "gain_denominator": 2,
                  "exposures": {"references": {"s": {"gain_denominator": 4}},
                                "candidates": {"a": {"gain_numerator": 19, "gain_denominator": 100, "offset": 1},
                                               "b": {"gain_denominator": 1}}}}
        self.group["replay"] = recipe
        sheet = evaluate(self.data, self.root, require_replay=True, make_sheet=True)
        report = evaluate(sheet, self.root, require_replay=True)["groups"]["test"]
        self.assertEqual(report["block_replay"], "verified_from_all_references_and_candidates")
        sheet["groups"]["test"]["replay"] = {**recipe, "exposures": {}}
        with self.assertRaisesRegex(ValueError, "files or IDs changed"):
            evaluate(sheet, self.root, require_replay=True)
        self.group["replay"] = {**recipe, "exposures": {**recipe["exposures"], "candidates": {"unknown": {"offset": 4}}}}
        with self.assertRaisesRegex(ValueError, "unknown candidate ID"):
            evaluate(self.data, self.root, require_replay=True)
        self.group["replay"] = {**recipe, "exposures": {"references": {"s": {"scale": 4}}}}
        with self.assertRaisesRegex(ValueError, "invalid block replay exposure"):
            evaluate(self.data, self.root, require_replay=True)


if __name__ == "__main__":
    unittest.main()

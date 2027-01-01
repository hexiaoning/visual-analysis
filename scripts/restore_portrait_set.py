"""Generate clear face hypotheses from one photograph with the offline ONNX models.

  python scripts/restore_portrait_set.py photo.jpg output --models path/to/models

Requires numpy, OpenCV and onnxruntime. Use --aligned for an already FFHQ-aligned
square crop. Outputs are 512-pixel face crops. The manifest lists every distinct
generated image, including hypotheses with poor low-frequency agreement.
"""

import argparse
import hashlib
import io
import json
import math
import tempfile
from pathlib import Path
from fractions import Fraction
from functools import partial

import cv2
import numpy as np
import onnxruntime as ort

from portrait_supported_crop import supported_crop


ANCHORS = np.float32([[192.98, 239.95], [318.90, 240.19], [256.63, 314.02],
                      [201.26, 371.41], [313.09, 371.15]])
MODELS = {"gfpgan": "gfpgan-v1.4-fp32.onnx", "pcflow": "pcflow-bfr-fp32.onnx"}


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def session_run(net, tensor):
    return net.run(None, {net.get_inputs()[0].name: tensor})


def align(image, models):
    # Retry detection only. Always sample the original photograph.
    for retry in (False, True):
        view = cv2.GaussianBlur(image, (0, 0), 1.5) if retry else image
        found = _alignment(view, models)
        if found is not None:
            matrix, score = found
            crop, support = supported_crop(image, matrix)
            return crop, {"score": score, "source_to_face": matrix.tolist(),
                          "detection_retry": retry,
                          "observed_fraction": float(np.mean(support == 1))}
    raise ValueError("No face could be aligned. For a pre-aligned square portrait use --aligned.")


def _alignment(image, models):
    height, width = image.shape[:2]
    scale = 640 / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[:size[1], :size[0]] = cv2.resize(image, size)
    blob = cv2.dnn.blobFromImage(canvas, 1 / 128, mean=(127.5,) * 3, swapRB=True)
    outputs = session_run(session(models / "scrfd_10g_bnkps.onnx"), blob)
    if len(outputs) != 9:
        raise ValueError("Expected three SCRFD score, box and landmark levels.")
    detections = []
    for level, stride in enumerate((8, 16, 32)):
        scores = outputs[level].reshape(-1)
        points = outputs[6 + level].reshape(-1, 5, 2)
        for index in np.flatnonzero(scores >= .32):
            grid = 640 // stride
            xy = np.float32([(index // 2) % grid, (index // 2) // grid])
            observed = (xy + points[index]) * stride / scale
            if np.linalg.norm(observed[0] - observed[1]) < 3:
                continue
            detections.append((float(scores[index]), observed))
    for score, observed in sorted(detections, key=lambda row: row[0], reverse=True):
        matrix, _ = cv2.estimateAffinePartial2D(observed, ANCHORS, method=cv2.LMEDS)
        if matrix is None or not np.isfinite(matrix).all():
            continue
        fitted = cv2.transform(observed[None], matrix)[0]
        if np.linalg.norm(fitted - ANCHORS, axis=1).max() <= 512 * .14:
            return matrix, score
    return None


def restore(net, crop):
    blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
    return restored_pixels(session_run(net, blob)[0])


def restored_pixels(predicted):
    if predicted.shape != (1, 3, 512, 512) or not np.isfinite(predicted).all():
        raise ValueError("Restorer returned invalid face pixels.")
    return np.clip(np.rint((predicted[0, ::-1].transpose(1, 2, 0) + 1) * 127.5),
                   0, 255).astype(np.uint8)


def restoration_runner(path, prefer_gpu):
    if prefer_gpu:
        try:
            import openvino
            core = openvino.Core()
            compiled = core.compile_model(str(path), "GPU", {
                "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})
            request = compiled.create_infer_request()
        except (ImportError, RuntimeError):
            request = None
    else:
        request = None
    cpu = None

    def process(crop):
        nonlocal request, cpu
        if request is not None:
            blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
            try:
                return restored_pixels(request.infer([blob])[compiled.output(0)])
            except RuntimeError:
                request = None
        if cpu is None:
            cpu = session(path)
        return restore(cpu, crop)

    return process


def flow(first, second):
    def structure(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (0, 0), 1.8)

    return cv2.calcOpticalFlowFarneback(structure(first), structure(second),
                                        None, .5, 4, 39, 4, 7, 1.5, 0)


def correspondence_field(first, second):
    # At coordinates of the first image, pull detail from first towards or
    # away from the correspondence in the second. Downweight inconsistent
    # correspondences and keep the background and weakly supported edges fixed.
    forward, backward = flow(first, second), flow(second, first)
    y, x = np.indices(first.shape[:2], dtype=np.float32)
    grid = np.stack([x, y], axis=-1)
    reverse_at_match = cv2.remap(backward, grid + forward, None, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    error = np.linalg.norm(forward + reverse_at_match, axis=2)
    radius = ((x - 256) / 190) ** 2 + ((y - 296) / 191) ** 2
    support = np.exp(-.5 * (error / 2.5) ** 2) * np.clip((1.15 - radius) / .35, 0, 1)
    smooth = cv2.GaussianBlur(forward * support[:, :, None], (0, 0), 4)
    magnitude = np.linalg.norm(smooth, axis=2, keepdims=True)
    smooth *= np.minimum(1, 12 / np.maximum(magnitude, 1e-6))
    return grid, smooth


def shape_parameters(field, radius=1.):
    # The displacement maps are affine in t. With the unwarped image at t=0,
    # a half-step times the peak flow bounds the distance to the nearest map.
    peak = float(np.max(np.linalg.norm(field, axis=2)))
    intervals = max(1, math.ceil(.65 * peak / (2 * radius)))
    for tag, end in (("towards", -.65), ("away", .65)):
        yield tag, end
        for index in range(1, intervals):
            yield f"{tag}-{index}-of-{intervals}", end * index / intervals


def shape_branches(first, second):
    grid, field = correspondence_field(first, second)
    for tag, amount in shape_parameters(field):
        yield tag, cv2.remap(first, grid + amount * field, None, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)


def exposure_hypothesis(crop):
    # A dark capture can arise from a brighter original followed by attenuation.
    # Retain the native exposure alongside this alternative, including dark skin.
    luma = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    black = min(12., float(np.percentile(luma, 1)))
    white = float(np.percentile(luma[108:445, 100:412], 95))
    if white >= 160 or white - black < 10:
        return None
    gain = min(3., (210. - black) / (white - black))
    return np.clip(np.rint((crop.astype(np.float32) - black) * gain + black),
                   0, 255).astype(np.uint8)


def generate(crop, models, *, sensor_crop=None, exposure_crops=None):
    priors = {}
    bright = exposure_hypothesis(crop)
    for name, filename in MODELS.items():
        render = restoration_runner(models / filename, prefer_gpu=sensor_crop is not None or bool(exposure_crops))
        priors[name] = render(crop)
        yield name, priors[name]
        yield name + "-mirror", cv2.flip(render(cv2.flip(crop, 1)), 1)
        if bright is not None:
            yield name + "-exposure", render(bright)
        if sensor_crop is not None:
            yield name + "-sensor-proxy", render(sensor_crop)
        for tag, conditioned in (exposure_crops or {}).items():
            yield f"{name}-sensor-{tag}", render(conditioned)
        del render
    for name, other in (("gfpgan", "pcflow"), ("pcflow", "gfpgan")):
        for direction, pixels in shape_branches(priors[name], priors[other]):
            yield name + "-" + direction, pixels


def sensor_upscale(image):
    resized = cv2.resize(image.astype(np.float32), (512, 512), interpolation=cv2.INTER_CUBIC)
    return np.clip(np.rint(resized), 0, 255).astype(np.uint8)


def sensor_mixture_weights(side):
    pos = (np.arange(side, dtype=np.float64) + .5) * 512 / side - .5
    y, x = np.meshgrid(pos, pos, indexing="ij")
    regions = {"eyes": (256, 242, 151, 65), "lower": (256, 367, 148, 97),
               "hair": (256, 147, 192, 124)}
    for name, (cx, cy, rx, ry) in regions.items():
        distance = np.sqrt(((x - cx) / rx)**2 + ((y - cy) / ry)**2)
        ramp = np.clip((1.15 - distance) / .55, 0, 1)
        yield name, np.rint(255 * ramp * ramp * (3 - 2 * ramp)).astype(np.uint8)


def add_sensor_mixtures(sensor, guided_suffix, *, single, split, feather, guarded):
    from explore_portrait_preimage import read_raster

    recorded = {branch: sensor.folder / entry["file"] for entry in sensor.report["candidates"]
                for branch in entry["branches"]}
    native = {name: read_raster(recorded[name]) for name in MODELS}
    guided = {name: read_raster(recorded[name + guided_suffix]) for name in MODELS}
    weights = dict(sensor_mixture_weights(len(sensor.observation)))
    eye = weights["eyes"]
    lower = np.minimum(weights["lower"], 255 - eye)
    dual_modes = []
    if split:
        dual_modes.append(("split", sensor.camera.mix_preimage_regions))
    if feather:
        dual_modes.append(("feather", sensor.camera.feather_preimage_regions))
    if guarded:
        dual_modes.append(("guarded", partial(sensor.camera.feather_preimage_regions, guard_shadows=True)))
    for primary, auxiliary in (("gfpgan", "pcflow"), ("pcflow", "gfpgan")):
        base = guided[primary]
        if single:
            for region, mask in weights.items():
                result = sensor.camera.mix_preimages(sensor.observation, base, native[auxiliary], mask)
                sensor.add_exact(f"{primary}-{auxiliary}-mix-{region}", result)
        if dual_modes:
            sources = (native[auxiliary], guided[auxiliary], native[primary])
            for index, (upper, mouth) in enumerate(zip(sources, sources[1:] + sources[:1], strict=True), 1):
                layers = ((upper, eye), (mouth, lower))
                for mode, blend in dual_modes:
                    result = blend(sensor.observation, base, layers)
                    sensor.add_exact(f"{primary}-{mode}-{index}", result)


def save_set(photo, out, models, aligned=False, sparse_assets=None, sensor_camera=None, *,
             sensor_proxy=None, sensor_gain_model=None, sensor_exposures=3, sensor_mix=False,
             sensor_split_mix=False, sensor_feather_mix=False, sensor_guarded_mix=False):
    if out.exists():
        raise ValueError(f"Choose a new output directory: {out}")
    raw = photo.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {photo}")
    sensor_crop = None
    proxy_digest = None
    rank_digest = None
    cameras = {}
    exposure_crops = {}
    has_mixtures = sensor_mix or sensor_split_mix or sensor_feather_mix or sensor_guarded_mix
    if has_mixtures and sensor_proxy is None:
        raise ValueError("Sensor mixtures need a calibrated sensor proxy.")
    if sensor_gain_model is not None and (sensor_proxy is None or sensor_camera is None or sensor_camera.offset != 0):
        raise ValueError("Exposure ranking needs a calibrated sensor proxy and a zero-offset camera scale.")
    if sensor_proxy is not None:
        if (not aligned or sensor_camera is None or image.shape[:2] not in ((16, 16), (32, 32))
                or image.shape[0] * sensor_camera.scale != 512 or sensor_camera.gain <= 0):
            raise ValueError("The calibrated sensor proxy needs a positive camera and an aligned 16 or 32 pixel input.")
        from portrait_sensor_proxy import learned_clipping_fractions, sensor_proxy_means
        parameters = sensor_proxy.read_bytes()
        proxy_digest = hashlib.sha256(parameters).hexdigest()
        with np.load(io.BytesIO(parameters), allow_pickle=False) as model:
            centers, coefs = model["centers"], model["coefs"]

        def conditioned_crop(camera):
            fractions = learned_clipping_fractions(image, camera.gain, centers, coefs)
            return sensor_upscale(sensor_proxy_means(camera, image, fractions))

        if sensor_gain_model is None:
            sensor_crop = conditioned_crop(sensor_camera)
        else:
            from portrait_exposure_rank import rank_exposure_cameras
            parameters = sensor_gain_model.read_bytes()
            rank_digest = hashlib.sha256(parameters).hexdigest()
            with np.load(io.BytesIO(parameters), allow_pickle=False) as model:
                if model["side"].item() != len(image):
                    raise ValueError("Exposure model input size does not match the observation.")
                ranked = rank_exposure_cameras(image, sensor_camera.scale, model["gains"],
                                               model["offset"], model["slopes"], limit=sensor_exposures)
            cameras = {f"gain-{rank:02d}": camera for rank, camera in enumerate(ranked, 1)}
            exposure_crops = {tag: conditioned_crop(camera) for tag, camera in cameras.items()}
    if aligned:
        if image.shape[0] != image.shape[1]:
            raise ValueError("--aligned requires a square FFHQ-aligned face crop.")
        crop = sensor_upscale(image) if proxy_digest else cv2.resize(image, (512, 512))
        alignment = {"provided_aligned": True}
    else:
        crop, alignment = align(image, models)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"input_sha256": hashlib.sha256(raw).hexdigest(), "alignment": alignment,
              "geometry_search": {"scope": "two fitted optical-flow paths before resampling",
                                  "parameter_interval": [-.65, .65],
                                  "nearest_map_displacement_bound_px": 1.},
              "candidates": [], "open_world_coverage": "unverified"}
    if proxy_digest is not None:
        report["sensor_proxy_sha256"] = proxy_digest
    if rank_digest is not None:
        report["sensor_gain_model_sha256"] = rank_digest
    coarse = cv2.resize(crop, (16, 16), interpolation=cv2.INTER_AREA).astype(float)
    seen = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "set"
        stage.mkdir()
        sensors = {}
        routes = {}
        if sensor_camera is not None:
            from explore_portrait_preimage import CameraPreviews
            folder = stage / "sensor-preimage"
            if cameras:
                folder.mkdir()
                sensors = {tag: CameraPreviews(folder / tag, camera, image, alignment, smooth=True)
                           for tag, camera in cameras.items()}
                routes = {f"{name}-sensor-{tag}": tag for name in MODELS for tag in cameras}
            else:
                sensors[""] = CameraPreviews(folder, sensor_camera, image, alignment, smooth=sensor_crop is not None)

        def branches():
            if exposure_crops:
                yield from generate(crop, models, exposure_crops=exposure_crops)
            elif sensor_crop is not None:
                yield from generate(crop, models, sensor_crop=sensor_crop)
            else:
                yield from generate(crop, models)
            if sparse_assets is not None:
                # Release the ONNX sessions before loading the optional weights.
                import torch
                from portrait_sparse_prior import SparsePortraitPrior
                torch.set_num_threads(3)
                yield from SparsePortraitPrior(*sparse_assets).generate(crop).items()

        for branch, pixels in branches():
            previews = (sensors[routes[branch]],) if branch in routes else sensors.values()
            for sensor in previews:
                sensor.add(branch, pixels)
            key = hashlib.sha256(pixels.tobytes()).hexdigest()
            if key in seen:
                seen[key]["branches"].append(branch)
                continue
            small = cv2.resize(pixels, (16, 16), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".png", pixels)
            if not ok:
                raise ValueError(f"Could not encode {branch}.")
            path = stage / (branch + ".png")
            encoded.tofile(str(path))
            row = {"file": path.name, "branches": [branch],
                   "sha256": hashlib.sha256(encoded).hexdigest(),
                   "coarse_rgb_rmse_255": float(np.sqrt(np.mean((small - coarse) ** 2)))}
            report["candidates"].append(row)
            seen[key] = row
        for tag, sensor in sensors.items():
            if has_mixtures:
                suffix = f"-sensor-{tag}" if tag else "-sensor-proxy"
                add_sensor_mixtures(sensor, suffix, single=sensor_mix, split=sensor_split_mix,
                                    feather=sensor_feather_mix, guarded=sensor_guarded_mix)
            sensor.finish()
        if sensor_mix:
            report["sensor_region_mixes"] = 6 * len(sensors)
        if sensor_split_mix:
            report["sensor_split_mixes"] = 6 * len(sensors)
        if sensor_feather_mix:
            report["sensor_feather_mixes"] = 6 * len(sensors)
        if sensor_guarded_mix:
            report["sensor_guarded_mixes"] = 6 * len(sensors)
        if cameras:
            index = [{"gain": str(sensor.camera.gain), "file": f"{tag}/set.json",
                      "count": len(sensor.seen)} for tag, sensor in sensors.items()]
            (folder / "index.json").write_text(json.dumps({"exposures": index}, indent=2), encoding="utf-8")
            report["sensor_preimage"] = "sensor-preimage/index.json"
        elif sensors:
            report["sensor_preimage"] = "sensor-preimage/set.json"
        if sensors:
            report["sensor_preview_count"] = sum(len(sensor.seen) for sensor in sensors.values())
        (stage / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", type=Path, required=True,
                        help="Directory containing the offline SCRFD, PCFlow and GFPGAN ONNX models.")
    parser.add_argument("--aligned", action="store_true", help="Input is already an aligned square face.")
    parser.add_argument("--sensor-scale", type=int, help="Also explore an integer block-average camera at this upscale factor.")
    parser.add_argument("--sensor-gain", type=Fraction, help="Rational exposure gain of the block-average camera (default 1).")
    parser.add_argument("--sensor-offset", type=int, help="Integer channel offset of this camera (default 0).")
    parser.add_argument("--sensor-proxy", type=Path, help="Matching offline clipping-regression NPZ for an aligned sensor input.")
    parser.add_argument("--sensor-gain-model", type=Path, help="Offline exposure ranker NPZ for the observation size.")
    parser.add_argument("--sensor-exposures", type=int, help="Maximum feasible ranked exposures to try (default 3).")
    parser.add_argument("--sensor-mix", action="store_true",
                        help="Generate exact regional mixtures of the two restorers in each sensor preview set.")
    parser.add_argument("--sensor-split-mix", action="store_true",
                        help="Mix eyes and lower face from different sources in each exact sensor preview set.")
    parser.add_argument("--sensor-feather-mix", action="store_true",
                        help="Add exact dual-region mixtures with interpolated weights across sensor blocks.")
    parser.add_argument("--sensor-guarded-mix", action="store_true",
                        help="Add exact feathered mixtures with bounded corrections and protected shadows.")
    parser.add_argument("--sparse-prior", type=Path, nargs=3,
                        metavar=("SWINIR_DIR", "DICFACE_DIR", "DICFACE_WEIGHTS"),
                        help="Include DiffBIR SwinIR plus full and sparse DicFace detail codes.")
    args = parser.parse_args()
    camera = None
    if args.sensor_scale is not None:
        from portrait_preimage import BlockMeanCamera
        camera = BlockMeanCamera(args.sensor_scale, args.sensor_gain if args.sensor_gain is not None else 1,
                                 args.sensor_offset or 0)
    elif args.sensor_gain is not None or args.sensor_offset is not None:
        parser.error("Exposure parameters require --sensor-scale.")
    if args.sensor_proxy is not None and not (args.aligned and camera is not None):
        parser.error("--sensor-proxy requires --aligned and --sensor-scale.")
    if args.sensor_gain_model is not None and (args.sensor_proxy is None or args.sensor_gain is not None
                                                or args.sensor_offset not in (None, 0)):
        parser.error("--sensor-gain-model requires --sensor-proxy and a ranked, zero-offset exposure.")
    if args.sensor_exposures is not None and (args.sensor_gain_model is None or args.sensor_exposures < 1):
        parser.error("--sensor-exposures requires --sensor-gain-model and a positive count.")
    if any((args.sensor_mix, args.sensor_split_mix, args.sensor_feather_mix, args.sensor_guarded_mix)) and args.sensor_proxy is None:
        parser.error("Sensor mixtures require --sensor-proxy.")
    report = save_set(args.photo, args.out, args.models, args.aligned, args.sparse_prior, camera,
                      sensor_proxy=args.sensor_proxy, sensor_gain_model=args.sensor_gain_model,
                      sensor_exposures=3 if args.sensor_exposures is None else args.sensor_exposures,
                      sensor_mix=args.sensor_mix, sensor_split_mix=args.sensor_split_mix,
                      sensor_feather_mix=args.sensor_feather_mix, sensor_guarded_mix=args.sensor_guarded_mix)
    print(f"{len(report['candidates'])} distinct portraits saved to {args.out}")
    if camera is not None:
        print(f"{report['sensor_preview_count']} camera-consistent previews; set description at "
              f"{args.out / report['sensor_preimage']}")

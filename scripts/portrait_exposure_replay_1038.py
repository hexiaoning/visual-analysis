"""Exposure diagnostics for one observation and one jointly predicted sequence.

The projected frames are a separate ablation. Never rank by projected replay
error: it is small by construction even for a badly hallucinated trajectory.
"""
from pathlib import Path
import argparse
import json

import numpy as np


def _linear(image):
    if image.dtype != np.uint8 or image.shape[-1] != 3:
        raise ValueError("expected RGB8")
    return (image.astype(np.float32) / 255) ** 2.2


def _rgb(values):
    return np.rint(255 * np.clip(values, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def replay(frames):
    if frames.ndim != 4 or min(frames.shape) < 1:
        raise ValueError("expected a nonempty sequence")
    return _rgb(_linear(frames).mean(axis=0))


def project(frames, observed):
    """Euclidean projection in linear light onto bounded equal-exposure frames.

    For each pixel/channel, a common additive shift followed by clipping
    solves the equality-constrained box problem. The mean is monotone in
    the shift. Black and white observations force every sample to that end.
    """
    if frames.ndim != 4 or len(frames) < 2 or frames.shape[1:] != observed.shape:
        raise ValueError("expected matching frames and observation")
    x, target = _linear(frames), _linear(observed)
    lo = -np.ones_like(target)
    hi = np.ones_like(target)
    for _ in range(27):
        mid = (lo + hi) * .5
        low = np.clip(x + mid, 0, 1).mean(axis=0) < target
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    corrected = _rgb(x + (lo + hi) * .5)
    for end in (0, 255):
        corrected[:, observed == end] = end
    return corrected


def low_band(frames, observed, sigma=12., strength=.5):
    """Only share broad colour corrections across the estimated trajectory."""
    import cv2
    if frames.ndim != 4 or frames.shape[1:] != observed.shape or len(frames) < 2:
        raise ValueError("expected matching frames and observation")
    if not np.isfinite(sigma) or sigma <= 0 or not 0 <= strength <= 1:
        raise ValueError("invalid correction")
    shift = observed.astype(np.float32) - replay(frames)
    correction = cv2.GaussianBlur(shift, (0, 0), sigma) * strength
    return np.rint(np.clip(frames + correction, 0, 255)).astype(np.uint8)


def error(a, b):
    return float(np.abs(a.astype(np.float32) - b).mean())


def evaluate(image, directory, output):
    from PIL import Image
    frames = np.stack([np.asarray(Image.open(directory / f"{i:02}.png").convert("RGB"))
                       for i in range(16)])
    with Image.open(image) as original:
        if original.width != original.height or frames.shape[1] != frames.shape[2]:
            raise ValueError("expected square crops")
        observed = np.array(original.convert("RGB").resize(frames.shape[1:3]))
    corrected = project(frames, observed)
    output.mkdir(parents=True, exist_ok=False)
    metrics = {"correction_mae": error(frames, corrected)}
    for name, data in [("raw", frames), ("projected", corrected)]:
        simulated = replay(data)
        Image.fromarray(simulated).save(output / f"{name}-replay.png")
        metrics[name + "_mae"] = error(simulated, observed)
        if name == "projected":
            for i, frame in enumerate(data):
                Image.fromarray(frame).save(output / f"{i:02}.png")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(evaluate(args.image, args.directory, args.output))
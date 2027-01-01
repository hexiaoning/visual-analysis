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


def choose(values, links):
    """Highest cardinality mutually distinct set, breaking ties by evidence.

    None excludes a frame. No special status for a first frame or a prior.
    """
    if not 1 <= len(values) <= 16:
        raise ValueError("expected up to 16 estimates")
    if any(v is not None and not np.isfinite(v) for v in values):
        raise ValueError("non-finite evidence")
    neighbors = [set() for _ in values]
    for i, j in links:
        if not 0 <= i < j < len(values):
            raise ValueError("expected ordered pairs")
        neighbors[i].add(j)
    best = ()

    def search(picked, remaining):
        nonlocal best
        if len(picked) + len(remaining) < len(best):
            return
        if (len(picked), sum(values[i] for i in picked)) > (len(best), sum(values[i] for i in best)):
            best = picked
        for pos, idx in enumerate(remaining):
            search(picked + (idx,), [j for j in remaining[pos+1:] if j in neighbors[idx]])

    search((), [i for i, val in enumerate(values) if val is not None])
    return list(best)


def screen(observed, frames, calibration, detect, *, shape_cutoff=None, clarity=None):
    """Use the established 512px BGR gates, without privilege for an anchor."""
    from portrait_aligned_novelty_1020 import distinct
    from portrait_echo_1008 import fit
    from portrait_guided_phase import edge_strength
    from portrait_reference_gate_1031 import features, resolved
    from portrait_retain_anchor import distinct_views

    if not 1 <= len(frames) <= 16:
        raise ValueError("expected one to sixteen frames")
    different = distinct_views(frames, observed)
    rows, values, links = [], [], []
    for j, frame in enumerate(frames):
        clear = resolved(features(frame), calibration) if clarity is None else bool(clarity(frame))
        confidence = float(detect(frame))
        result = fit(observed, frame)
        eye, train = float(result['eye']), float(result['train'])
        rows.append(dict(clear=clear, detector=confidence, eye=eye, train=train,
                         edge=float(edge_strength(frame))))
        passed = clear and confidence >= .32 and min(eye, train) >= .55
        values.append(eye + train if passed else None)
        if passed:
            for i in range(j):
                if values[i] is not None and different(i, j) and distinct(frames[i], frame):
                    links.append((i, j))
    if shape_cutoff is not None:
        from portrait_shape_veto_1043 import filter_links
        links = filter_links(frames, links, shape_cutoff)
    return dict(rows=rows, links=links, ids=choose(values, links))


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
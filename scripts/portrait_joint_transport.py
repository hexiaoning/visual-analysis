"""Move two portrait proposals toward a shared layout before blending."""

import cv2
import numpy as np

from portrait_cascade_guide import cascade_regions
from portrait_shape_warp import warp_portrait_landmarks


EYE_POINTS = np.r_[33:51, 60:76, 96:98]
LOWER_POINTS = np.r_[5:28, 51:60, 76:96]
REGION_POINTS = {"eyes": EYE_POINTS, "lower": LOWER_POINTS,
                 "both": np.r_[EYE_POINTS, LOWER_POINTS]}


def transported_sources(anchor, alternate, mask, forward_flow, *, opencl=False):
    """Align two local transitions before compositing.

    Flow maps an anchor position to the corresponding alternate position.
    At a partial weight, resample both sources toward the intermediate layout.
    """
    first, second = np.asarray(anchor), np.asarray(alternate)
    weight = np.asarray(mask, dtype=np.float32)
    flow = np.asarray(forward_flow, dtype=np.float32)
    if (first.ndim != 3 or first.shape[2] != 3 or min(first.shape[:2]) < 2
            or first.dtype != np.uint8 or second.dtype != np.uint8 or second.shape != first.shape
            or weight.shape != first.shape[:2] or flow.shape != (*weight.shape, 2)
            or not np.isfinite(weight).all() or weight.min() < 0. or weight.max() > 1.
            or not np.isfinite(flow).all()):
        raise ValueError("Expected matching BGR8 images, finite xy flow, and unit blend weights")

    alpha = weight[..., None]
    steps = (-alpha * flow, (1. - alpha) * flow)
    rate = max(float((np.abs(np.diff(step, axis=0)).max(axis=(0, 1))
                      + np.abs(np.diff(step, axis=1)).max(axis=(0, 1))).max()) for step in steps)
    scale = min(1., .85 / max(rate, 1.e-9))
    y, x = np.indices(weight.shape, dtype=np.float32)
    coordinates = np.stack((x, y), axis=-1)
    sources = (cv2.UMat(first), cv2.UMat(second)) if opencl else (first, second)
    left, right = (cv2.remap(image, coordinates + step * scale, None, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE) for image, step in zip(sources, steps, strict=True))
    if opencl:
        left, right = left.get(), right.get()
    return left, right, scale


def regional_transport(camera, observation, anchor, alternate, anchor_points, alternate_points, region):
    """Make spatially transported variants using a single matching anchor."""
    a, b = np.asarray(anchor), np.asarray(alternate)
    pa, pb = np.asarray(anchor_points, np.float64), np.asarray(alternate_points, np.float64)
    if (a.ndim != 3 or a.shape[-1] != 3 or min(a.shape[:2]) < 24 or a.shape != b.shape
            or a.dtype != np.uint8 or b.dtype != np.uint8 or region not in REGION_POINTS
            or pa.shape != (98, 2) or pb.shape != pa.shape
            or not np.isfinite(pa).all() or not np.isfinite(pb).all()
            or not camera.contains(observation, a)):
        raise ValueError("Expected matched BGR8 proposals, finite landmarks, and a compatible anchor")
    limits = np.array(a.shape[1::-1]) - 1.
    pa, pb = np.clip(pa, 0., limits), np.clip(pb, 0., limits)
    portion = REGION_POINTS[region]
    weights = cascade_regions(pa, a.shape[:2])[region]
    preserve = weights == 0.

    def render(position, *, texture=.70):
        if not np.isfinite(position) or not -.65 <= position <= 1.65 or not 0. <= texture <= 1.:
            raise ValueError("Expected a bounded geometry position and texture in [0, 1]")
        common = pa.copy()
        common[portion] += position * (pb[portion] - pa[portion])
        common = np.clip(common, 0., limits)
        left, move_a = warp_portrait_landmarks(a, pa, common)
        right, move_b = warp_portrait_landmarks(b, pb, common)
        other = left.astype(np.float32) + texture * (right.astype(np.float32) - left)
        draft = np.rint(a + weights[..., None] * (other - a)).astype(np.uint8)
        return camera.project_smooth(observation, draft, preserve=preserve), (move_a, move_b)

    return render, preserve

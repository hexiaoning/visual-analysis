"""Refine uncertain facial detail while preserving the base style and exterior."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_registered_detail as detail


def support():
    mask = np.zeros((512, 512), np.float32)
    for box in detail.REGIONS:
        t, b, l, r = box
        mask[t:b, l:r] = np.maximum(mask[t:b, l:r], detail._window(box))
    expanded = cv2.dilate(mask, np.ones((19, 19), np.uint8))
    return cv2.GaussianBlur(expanded, (0, 0), 5.)[..., None]


def refine(raw, center, drafts, encode, decode):
    """Keep the anchor's coarse style, use draft-specific spatial conditioning."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if not camera.contains(raw, center):
        raise ValueError("Inconsistent anchor")
    style = encode(center)[0]
    mask = support()
    for pic in drafts:
        if not camera.contains(raw, pic):
            raise ValueError("Inconsistent draft")
        features = encode(pic)
        # The spatial features carry the new contour. Keep the initial layers'
        # style fixed to avoid resampling pose or face proportions.
        codes = features[0].copy()
        codes[:, :7] = style[:, :7]
        generated = decode((codes, *features[1:]))
        if generated.shape != center.shape or generated.dtype != np.uint8:
            raise ValueError("Expected aligned BGR8 generator output")
        candidate = np.uint8(np.rint(mask*generated+(1.-mask)*center))
        error = float(np.mean((np.float32(camera.forward(candidate))-raw)**2)**.5)
        yield camera.project_smooth(raw, candidate), error

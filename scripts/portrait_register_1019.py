"""Estimate local residual motion from a single observation and its own prediction."""
import cv2
import numpy as np


def displace(raw, center):
    """Estimate a backward sampling map, with a forward-backward consistency veto."""
    def normal(pic):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError("Expected aligned 512px BGR8")
        gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
        return cv2.createCLAHE(2., (8, 8)).apply(
            cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA))

    source, target = normal(raw), normal(center)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(source, target, None)
    back = dis.calc(target, source, None)
    y, x = np.indices(source.shape, dtype='f')
    roundtrip = f+cv2.remap(back, np.stack([x, y], -1)+f, None, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    weight = 1./(1.+(roundtrip**2).sum(-1)/4.)
    bounded = 2.*f*np.minimum(1., 12./np.maximum(np.linalg.norm(f, axis=2), .01))[..., None]
    small = cv2.resize(bounded*weight[..., None], (64, 64), interpolation=cv2.INTER_AREA)
    field = cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.indices(raw.shape[:2], dtype='f')
    taper = np.clip(np.minimum.reduce([xx, yy, 511-xx, 511-yy])/48., 0., 1.)
    return field*taper[..., None]


def correct(raw, center):
    from portrait_motion_modes_1017 import deform
    if np.array_equal(raw, center) and raw.shape == (512, 512, 3) and raw.dtype == np.uint8:
        return center.copy()
    return deform(center, displace(raw, center))
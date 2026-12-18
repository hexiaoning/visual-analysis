"""Research path for single-observation, paired-supervised texture hypotheses."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera

LABELS = ('anchor', 'central', 'mode-a', 'mode-b', 'mode-c')
ROI = np.s_[112:432, 112:400]


def _check(pic):
    if not isinstance(pic, np.ndarray) or pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected a 512px BGR8 image")


def inputs(guide, anchor):
    """Input order and normalization are part of the trained model contract."""
    for p in (guide, anchor):
        _check(p)
    pair = np.stack([cv2.cvtColor(p[ROI], cv2.COLOR_BGR2GRAY) for p in (guide, anchor)])
    return (pair[None].astype(np.float32)-128)/32


def _warp(anchor, field):
    # Bilinear upsampling with half-pixel coordinates matches the training grid.
    u, v, gain = [cv2.resize(channel, (288, 320), interpolation=cv2.INTER_LINEAR)
                  for channel in field]
    y, x = np.mgrid[:320, :288].astype(np.float32)
    edge = np.minimum.reduce([x, 287-x, y, 319-y])
    weight = np.minimum(1., edge/24.)
    weight = weight*weight*(3.-2.*weight)
    warped = cv2.remap(anchor[ROI].astype(np.float32), x+5*u*weight, y+5*v*weight,
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    local = gray-cv2.blur(gray, (9, 9))
    pic = anchor.copy()
    pic[ROI] = np.rint(warped+(.25*gain*weight*local)[..., None]).clip(0, 255)
    return pic


def correct(raw, anchor, fields):
    """Return all research proposals, including the unchanged baseline for scoring."""
    _check(anchor)
    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected one 32px BGR8 observation")
    camera = BlockMeanCamera(16)
    if not camera.contains(raw, anchor):
        raise ValueError("Anchor inconsistent with observation")
    if (not isinstance(fields, np.ndarray) or fields.shape != (1, 12, 40, 36)
            or fields.dtype != np.float32 or not np.isfinite(fields).all()
            or np.max(np.abs(fields)) > 1.00001):
        raise ValueError("Invalid motion or contrast field")
    preserve = np.ones(anchor.shape[:2], dtype=bool)
    preserve[ROI] = False
    pictures = [anchor.copy()]
    for field in fields.reshape(4, 3, 40, 36):
        draft = _warp(anchor, field)
        pic = camera.project_smooth(raw, draft, preserve=preserve, feather=5.)
        if not camera.contains(raw, pic):
            raise ArithmeticError("Projection failed")
        pictures.append(pic)
    return pictures


def predict(raw, upsample, decode, regress):
    """No pairing, calibration photo, reference landmarks or subject ID at inference."""
    from portrait_detail_branches import restore

    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected one 32px BGR8 observation")
    guide = restore(raw, upsample)
    anchor = BlockMeanCamera(16).project_smooth(raw, decode(guide))
    return correct(raw, anchor, regress(inputs(guide, anchor)))

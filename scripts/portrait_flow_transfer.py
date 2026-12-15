"""Transfer only locally reversible facial motion from a flow-generated proposal."""
import cv2
import numpy as np

import portrait_joint_heads as joint


def _gray(p):
    return cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_AREA)


def _sample(img, points, interpolation=cv2.INTER_LINEAR):
    return cv2.remap(img, points, None, interpolation, borderMode=cv2.BORDER_REPLICATE)


def transfer(raw, anchor, proposal):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    for image in (anchor, proposal):
        if image.shape != (512, 512, 3) or image.dtype != np.uint8 or not camera.contains(raw, image):
            raise ValueError("Expected two full-resolution interpretations of one observation")
    a, b = _gray(anchor), _gray(proposal)

    def motion(first, second):
        return cv2.calcOpticalFlowFarneback(first, second, None, .5, 3, 15, 4, 7, 1.5, 0)

    backward = motion(b, a)
    coords = np.indices((256, 256), dtype=np.float32)[::-1].transpose(1, 2, 0)
    residual = backward+_sample(motion(a, b), coords+backward)
    x, y = coords.transpose(2, 0, 1)
    weight = np.exp(-.5*np.sum((residual/1.25)**2, axis=2))
    radius = ((x-128.)/74.)**2+((y-146.)/68.)**2
    mask = np.clip((1.14-radius)/.42, 0., 1.)
    # Reject isolated motion. Changes with coherent neighbors can move the
    # existing sharp texture without importing invented strokes or teeth.
    delta = cv2.GaussianBlur(backward*weight[..., None], (0, 0), 2.6)
    delta *= (mask/(cv2.GaussianBlur(weight, (0, 0), 2.6)+.12))[..., None]
    delta = 6.*np.tanh(delta/6.)
    field = cv2.resize(delta, (512, 512), interpolation=cv2.INTER_LINEAR)
    coords = np.indices((512, 512), dtype=np.float32)[::-1].transpose(1, 2, 0)
    warped = _sample(anchor, coords+2.*field, cv2.INTER_CUBIC)
    projected = camera.project_smooth(raw, warped)
    out = anchor.copy()
    out[128:448, 64:448] = projected[128:448, 64:448]
    if not camera.contains(raw, out):
        raise ArithmeticError("Failed exact replay after transfer")
    return out

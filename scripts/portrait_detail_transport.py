"""Transport observed mid-frequency edges along local exposure motion."""
import cv2
import numpy as np
from portrait_motion_inverse import offset, structural_band, translate


def local_motion(before, after):
    """Half of symmetric endpoint flow, after global frame registration."""
    a, b = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (before, after)]

    def flow(x, y):
        return cv2.calcOpticalFlowFarneback(x, y, None, .5, 3, 25, 4, 7, 1.5, 0)

    f, g = flow(a, b), flow(b, a)
    # Damp inconsistent directions around occlusions and flat areas.
    weight = 1./(1.+np.sum((f+g)**2, axis=2)/9.)
    v = cv2.GaussianBlur((f-g)*weight[..., None], (0, 0), 4.)*.25
    v -= np.median(v[150:430:4, 112:400:4], axis=(0, 1))
    return v


def transport(image, velocity, gain):
    if (image.shape != (512, 512, 3) or image.dtype != np.uint8
            or velocity.shape != (512, 512, 2) or not np.isfinite(velocity).all()
            or not np.isfinite(gain)):
        raise ValueError("Expected a finite displacement and aligned BGR frame")
    y, x = np.indices(image.shape[:2], dtype='f')
    delta = velocity.astype('f')*gain
    delta /= np.maximum(1., np.linalg.norm(delta, axis=-1, keepdims=True)/6.)
    return cv2.remap(image, x-delta[..., 0], y-delta[..., 1], cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def candidates(observation, states):
    """Use both temporal pairs, preserving an unmodified registered baseline."""
    if states.shape != (4, 512, 512, 3) or states.dtype != np.uint8:
        raise ValueError("Expected four ordered 512px BGR frames")
    anchor = structural_band(observation)
    sequence = states.astype('f')
    outputs = []
    for factor in (1., 2.):
        q = np.rint(.5*((sequence+sequence[::-1])+factor*(sequence-sequence[::-1])))
        registered = [translate(p, -np.array(offset(anchor, structural_band(p))))
                      for p in q.clip(0, 255).astype('uint8')]
        outputs.extend(registered)
    for lo, hi in [(4, 7), (5, 6)]:
        a, b = outputs[lo], outputs[hi]
        velocity = local_motion(a, b)
        for gain in (1., 2.5):
            for image, scale in ((a, -gain), (b, gain)):
                moved = transport(image, velocity, scale)
                y = cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY).astype('f')
                detail = cv2.GaussianBlur(y, (0, 0), .7)-cv2.GaussianBlur(y, (0, 0), 2.4)
                outputs.append(np.rint(moved+.6*detail[..., None]).clip(0, 255).astype('uint8'))
    return np.stack(outputs)

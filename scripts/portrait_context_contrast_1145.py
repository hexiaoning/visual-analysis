"""Counterfactual local conditioning of a split GFPGAN decoder."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for


def windows(side):
    y, x = (np.indices((side, side), dtype='f')+.5)*(512./side)
    def part(u, v, w, h):
        return np.exp(-.5*(((x-u)/w)**4 + ((y-v)/h)**4))
    return part(256, 234, 119, 43), part(256, 372, 81, 39)


def inputs(obs):
    cam = camera_for(obs)
    raw = cv2.resize(obs, (512, 512), interpolation=cv2.INTER_CUBIC)
    coarse = cv2.GaussianBlur(raw.astype('f'), (0, 0), 1.8*cam.scale)
    def mask(w):
        return np.uint8(np.rint(raw+(coarse-raw)*w[..., None]).clip(0, 255))
    return raw, *(mask(w) for w in windows(512))


def steer(anchor, eyes, mouth, upper, lower):
    """Use each region's response to loss of its own evidence as a local direction."""
    if not np.isfinite([upper, lower]).all() or max(abs(upper), abs(lower)) > 2:
        raise ValueError('invalid modulation')
    if not len(anchor) == 15 or len(eyes) != 11 or len(mouth) != 11:
        raise ValueError('invalid GFPGAN feature count')
    out = list(anchor)
    for j in range(3, 11):
        a, b, c = anchor[j], eyes[j], mouth[j]
        if b.shape != a.shape or c.shape != a.shape or a.shape[-1] != 8 << ((j-1)//2):
            raise ValueError('invalid feature geometry')
        u, v = windows(a.shape[-1])
        correction = (upper*u)*(a-b) + (lower*v)*(a-c)
        out[j] = np.ascontiguousarray(a+correction, dtype=np.float32)
    return tuple(out)


def hypotheses(obs, encode, decode):
    cam = camera_for(obs)
    raw, masked_eyes, masked_mouth = inputs(obs)
    anchor = encode(raw)
    eyes = encode(masked_eyes)[:11]
    mouth = encode(masked_mouth)[:11]
    for u, v in ((0., 0.), (-.75, .85), (.85, -.75), (.85, .85), (-.75, -.75)):
        pic = decode(anchor if not (u or v) else steer(anchor, eyes, mouth, u, v))
        delta = cam.forward(pic).astype('f') - obs
        replay = cam.project_smooth(obs, pic)
        if not cam.contains(obs, replay):
            raise ArithmeticError('inconsistent replay')
        yield replay, float(np.sqrt(np.mean(delta**2)))


def restore_color(raw, candidate):
    """Retain generated luminance and transfer only broad chromatic differences."""
    if (raw.shape != (512, 512, 3) or raw.shape != candidate.shape
            or raw.dtype != np.uint8 or candidate.dtype != np.uint8):
        raise ValueError('expected aligned BGR crops')
    delta = raw.astype('f')-candidate.astype('f')
    delta -= cv2.cvtColor(delta, cv2.COLOR_BGR2GRAY)[..., None]
    color = cv2.GaussianBlur(delta, (0, 0), 13.)
    return np.uint8(np.clip(np.rint(candidate+.72*color), 0, 255))
"""Re-encode expression hypotheses from a single camera-compatible anchor."""
from itertools import islice

import cv2
import numpy as np

import portrait_feature_completion as completion
import portrait_generator_shapes as generator
import portrait_joint_heads as joint
import portrait_shape_statistics as geometry


def _falloff(radius, flat, edge):
    q = np.clip((edge-np.abs(radius))/(edge-flat), 0., 1.)
    return q*q*(3.-2.*q)


def guides(center, points):
    """Map target coordinates back to the anchor, keeping both eyeballs rigid."""
    eyes, u, v, scale = geometry.frame(points)
    _, separation, _, width, opening, _ = geometry.measurements(points)
    if not (15. < separation < 65. and width > 36.):
        return
    u, v = np.float32(u), np.float32(v)
    xy = np.indices((512, 512), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()

    def local(c):
        x, y = (xy-np.float32(c)).transpose(2, 0, 1)/float(scale)
        return x*u[0]+y*u[1], x*v[0]+y*v[1]

    brow = []
    for j in (0, 1):
        origin = points[33+9*j:42+9*j].mean(0)
        a, b = local(origin)
        margin = float(((points[60+8*j:68+8*j]-origin)@v).min()/scale)-2.
        if margin < 6.:
            return
        brow.append((a, b, margin))
    x, y = local((points[90]+points[94])*.5)
    half = max(20., width*.5)
    ends = np.minimum(1., (x/half)**2)
    lips = _falloff(x, half, half+35.)
    h = max(0., opening*.5)
    for lift, gap, smile in ((19., .88, 10.), (12., -.56, -9.),
                             (-8., .62, -8.), (-6., -.48, 11.)):
        shift = np.zeros(x.shape, np.float32)
        for a, b, margin in brow:
            delta = max(lift, -.48*margin)
            # Translate the brow itself. Stretch skin up to a fixed eyelid boundary.
            ramp = np.interp(b, [-66., -delta-3., -delta, margin], [0., 1., 1., 0.])
            shift += np.float32(ramp)*delta*_falloff(a, 24., 57.)
        # Never introduce a cavity between closed lips.
        dh = np.clip(h*gap, -10., 12.) if h >= 3. else 0.
        aperture = np.interp(y, [-55., -h-dh, h+dh, 55.], [0., dh, -dh, 0.]) if dh else 0.
        shift += lips*(np.float32(aperture)*(1.-ends)+smile*ends*_falloff(y, 14., 47.))
        for step in (1., .8, .6, .4, .2):
            offset = shift*(float(scale)*step)
            grad_y, grad_x = np.gradient(offset)
            det = 1.+grad_x*v[0]+grad_y*v[1]
            if det.min() >= .38 and det.max() <= 2.6:
                break
        else:
            continue
        warped = cv2.remap(center, xy+offset[..., None]*v, None, cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.dilate(np.minimum(1., np.abs(offset)), np.ones((21, 21), np.uint8))
        mask = cv2.GaussianBlur(mask, (0, 0), 5.)[..., None]
        # Ask the encoder to infer fine texture again instead of stretching pixels.
        guide = cv2.resize(warped, (128, 128), interpolation=cv2.INTER_AREA)
        yield cv2.resize(guide, (512, 512), interpolation=cv2.INTER_CUBIC), mask, step


def proposals(raw, center, cost, infer, encode, decode):
    """Return at most eight replay-checked alternatives, including regional mixes."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center)
            or not np.isfinite(cost) or cost < 0):
        raise ValueError("Invalid observation, anchor or cost")
    points = geometry.locate(center, infer)
    try:
        geometry.frame(points)
    except ValueError:
        return
    identity = generator.grid((), (0., 0., 0.))
    parents, errors = [center], [cost]
    for idx, (guide, mask, step) in enumerate(guides(center, points)):
        pic = decode((*encode(guide), identity))
        if pic.shape != center.shape or pic.dtype != np.uint8:
            raise ValueError("Invalid reconstructed face")
        delta = mask*(np.float32(pic)-center)
        for gain in (1., .85, .70, .55, .40, .25):
            mixed = np.uint8(np.rint(center+gain*delta))
            err = float(np.mean((np.float32(camera.forward(mixed))-raw)**2)**.5)
            if err**2 <= 2.*cost**2:
                restored = camera.project_smooth(raw, mixed)
                if not camera.contains(raw, restored):
                    raise ArithmeticError("Expression failed replay")
                parents.append(restored)
                errors.append(err)
                yield restored, err, dict(render=idx, step=step, gain=gain)
                break
    mixes = completion.proposals(raw, parents, errors)
    for pic, error, recipe in islice(mixes, 9-len(parents)):
        yield pic, error, dict(regions=recipe)

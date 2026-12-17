"""Decode a single observation at alternate alignments, then fuse consistent detail."""
import cv2
import numpy as np

import portrait_generator_shapes as generator
import portrait_innovation as innovation
import portrait_joint_heads as joint


def _translate(image, dx, dy):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (512, 512),
                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT101)


def _picture(image):
    if not isinstance(image, np.ndarray) or image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected an aligned 512px BGR8 face")
    return image


def phases(raw, predict, model, encode, decode):
    """Change decoder phase, undo it before measuring error, and enforce the same camera."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    reverse = cv2.flip(raw, 1)
    normal = next(innovation.guides(raw, predict, model))
    mirrored = next(innovation.guides(reverse, predict, model))
    plain = next(joint.candidates(reverse, predict))
    grid = generator.grid((), (0., 0., 0.))
    for small, flip, dx, dy in ((plain, True, 0, 0), (mirrored, True, 0, 0),
                                (normal, False, -6, 5), (mirrored, True, -6, -5)):
        guide = cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)
        draft = _picture(decode((*encode(_translate(guide, dx, dy)), grid)))
        draft = _translate(draft, -dx, -dy)
        if flip:
            draft = cv2.flip(draft, 1)
        # Outside the common field of view the decoder never saw the missing
        # strip. Use the original guide there instead of a reflected eye or ear.
        if dx or dy:
            original = cv2.flip(guide, 1) if flip else guide
            for s in (slice(0, -dx), slice(dx, None)):
                draft[s] = original[s]
                draft[:, s] = original[:, s]
        error = float(np.sqrt(np.mean((np.float32(camera.forward(draft))-raw)**2)))
        picture = camera.project_smooth(raw, draft)
        if not camera.contains(raw, picture):
            raise ArithmeticError("Phase failed to reproduce observation")
        yield picture, error


def _smooth(values, sigma):
    return np.stack([cv2.GaussianBlur(q, (0, 0), sigma) for q in values])


def consensus(raw, images):
    """Fuse agreeing frequency bands. Uncertain fine detail comes from one coherent donor."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if len(images) != 6 or not all(camera.contains(raw, _picture(p)) for p in images):
        raise ValueError("Expected six estimates of the same observation")
    values = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in images]).astype(np.float32)
    # One global medoid avoids selecting different eyes from unrelated predictions.
    region = values[:, 174:408:2, 128:384:2]
    center = np.median(region, axis=0)
    donor = int(np.argmin(np.mean(np.abs(region-center), axis=(1, 2))))
    result = np.float32(images[donor])
    for sigma in (1.2, 3., 7.):
        low = _smooth(values, sigma)
        band = values-low
        robust = np.median(band, axis=0)
        # Robust local weights discount inconsistent edges rather than averaging
        # two sets of conflicting iris, eyelid or tooth boundaries.
        error = _smooth((band-robust)**2, 2.*sigma)
        power = _smooth(band**2, 2.*sigma)
        floor = 4.+.35*np.median(power, axis=0)
        weights = floor/(floor+error)
        mix = np.sum(band*weights, axis=0)/np.sum(weights, axis=0)
        mixed_power = cv2.GaussianBlur(mix**2, (0, 0), 2.*sigma)
        nominal = np.median(power, axis=0)
        gain = np.clip(np.sqrt((nominal+4.)/(mixed_power+4.)), .9, 1.45)
        support = np.clip((mixed_power+4.)/(nominal+4.), 0., 1.)
        result += (support*(gain*mix-band[donor]))[..., None]
        values = low
    draft = np.uint8(np.clip(np.rint(result), 0., 255.))
    pic = camera.project_smooth(raw, draft)
    if not camera.contains(raw, pic):
        raise ArithmeticError("Consensus failed to reproduce observation")
    error = float(np.sqrt(np.mean((np.float32(camera.forward(draft))-raw)**2)))
    return pic, donor, error

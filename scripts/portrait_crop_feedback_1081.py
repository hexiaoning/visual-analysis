"""Bounded decoder alignment feedback and reflected native recropping."""
import cv2
import numpy as np

from portrait_supported_crop import supported_crop


def correction(response):
    ident = np.eye(2, 3)
    if response is None:
        return ident
    m = np.asarray(response, dtype=float)
    if (m.shape != (2, 3) or not np.isfinite(m).all()
            or np.linalg.det(m[:, :2]) <= 0):
        raise ValueError("expected a positive finite similarity")
    points = np.array([[128, 180, 1], [384, 180, 1], [128, 420, 1], [384, 420, 1]])
    error = np.linalg.norm(points@(m-ident).T, axis=1).max()
    if error > 40:
        return ident
    return ident+(m-ident)*min(1., 10./max(error, .001))


def realign(pic, matrix, fallback):
    """Taper away invalid samples introduced by an inverse crop."""
    valid = cv2.warpAffine(np.ones(pic.shape[:2], 'f'), matrix, (512, 512))
    q = cv2.warpAffine(pic, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
    if valid.min() == 1:
        return q
    alpha = cv2.distanceTransform((valid >= 1).astype('uint8'), cv2.DIST_L2, 5)
    alpha = np.clip(alpha/12., 0., 1.)[..., None]
    return np.rint(q*alpha+fallback*(1-alpha)).astype('uint8')


def views(frame, affine, prior, response, decode):
    adjust = correction(response)
    shift = realign(prior, adjust, prior)
    # Wider horizontal context with reflection changes decoder conditioning.
    mirror = np.array([[-.90, 0., 255.5*1.90], [0., 1., 0.], [0., 0., 1.]])
    crop = (mirror@np.vstack([adjust, [0., 0., 1.]]))[:2]
    native = crop@np.vstack([affine, [0., 0., 1.]])
    other, _ = supported_crop(frame, native)
    reflected = realign(decode(other), cv2.invertAffineTransform(crop), prior)
    return [prior, shift, reflected]
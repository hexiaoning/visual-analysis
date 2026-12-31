"""Single-exposure portrait perturbations spanning regional gradient responses."""
import cv2
import numpy as np


def basis(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 512-square BGR byte image")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    dy, dx = np.gradient(cv2.GaussianBlur(y, (0, 0), 1.4))
    yy, xx = np.mgrid[:512, :512].astype('f')
    masks = np.stack([np.exp(-.5*(((xx-x)/49)**2+((yy-y0)/34)**2))
                      for x, y0 in ((192, 236), (320, 236), (256, 312), (256, 374))])
    masks /= np.maximum(.65, masks.sum(0))
    return np.stack((masks*dx, masks*dy), 1).reshape(8, 512, 512)


def endpoints(image, signal):
    """Opposite offsets with a common margin in all three color channels."""
    if signal.shape != image.shape[:2] or not np.isfinite(signal).all():
        raise ValueError("Invalid signal")
    headroom = np.minimum(image, 255-image).min(2).astype(np.int16)
    delta = np.clip(np.rint(signal), -headroom, headroom).astype(np.int16)[..., None]
    return (image+delta).astype('uint8'), (image-delta).astype('uint8')


def propose(image):
    fields = basis(image)
    # Each row selects a different combination of regional x/y signs.
    signs = np.ones((1, 1), dtype='f')
    for _ in range(3):
        signs = np.block([[signs, signs], [signs, -signs]])
    modes = np.einsum('ij,jhw->ihw', signs, fields)
    pictures = [image]
    for target in (3., 7.):
        for mode in modes:
            rms = np.sqrt(np.mean(mode[192:418, 128:384]**2))
            pictures.extend(endpoints(image, mode*min(4., target/max(.01, rms))))
    return np.stack(pictures)


def contour_score(image):
    """Gradient concentration across two scales within the face region."""
    patch = image[180:430, 116:396]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype('f')
    def slope(s):
        y, x = np.gradient(cv2.GaussianBlur(gray, (0, 0), s))
        return np.hypot(x, y)[12:-12, 12:-12]
    fine, coarse = slope(1.6), slope(4.)
    return float(np.sqrt(np.mean(fine**2))/(.5+coarse.mean()))


def select(pictures, fit, stability):
    """Single-output alternative, trading some stability for concentrated edges."""
    if not len(pictures) or len(fit) != len(pictures) or len(stability) != len(pictures):
        raise ValueError("Mismatch between candidates and scores")
    score = np.asarray([contour_score(p) for p in pictures])
    quality = np.asarray(fit)*np.asarray(stability)
    if not np.isfinite(quality).all() or np.any(quality < 0):
        raise ValueError("Invalid support")
    return int(np.argmax((score+.01)*np.sqrt(quality)))

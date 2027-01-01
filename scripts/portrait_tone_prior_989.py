"""Controlled illumination and scale probes for uncertain generated portraits."""
import cv2
import numpy as np

from portrait_camera_979 import pixels, blur, ROI
from portrait_guided_prior_989 import field, register


def neutralize(x):
    field(x)
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
    low, high = np.percentile(gray[ROI], [5, 95])
    if high-low < 8:
        return x.copy()
    normalized = np.clip((gray-low)/(high-low), 0., 1.)
    # Avoid expanding dark sensor noise. Retain some color for the decoder.
    tone = 65.+140.*np.sqrt(normalized)
    y = .55*blur(tone, 2.)+.45*gray
    return pixels(y[..., None]+.22*(x.astype('f')-gray[..., None]))


def probes(clean, anchor, predict):
    """Vary framing and tone only; invert all geometry before comparison."""
    out = []
    for src, angle, scale in ((clean, 0., 1.), (anchor, 0., 1.),
                              (clean, -4., .93), (clean, 4., 1.07)):
        transform = cv2.getRotationMatrix2D((256, 280), angle, scale)
        x = cv2.warpAffine(neutralize(src), transform, (512, 512),
                           borderMode=cv2.BORDER_REFLECT_101)
        y = cv2.warpAffine(predict(x), cv2.invertAffineTransform(transform),
                           (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        out.append(register(anchor, y))
    return np.stack(out)
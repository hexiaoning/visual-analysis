"""Full-crop single-photo hypotheses from distinct photometric and pose conditions."""

import cv2
import numpy as np

from portrait_screen_hypotheses import _check, blur
from portrait_shared_appearance import luminance


def proposals(raw, encode, decode):
    """Decode in each coordinate system and undo the transform before comparison."""
    from portrait_generator_shapes import grid

    _check(raw)
    neutral = grid((), (0., 0., 0.))
    y = luminance(raw)
    # Coarse support for the alternate conditions only. Keep the unfiltered
    # exposure as a separate input, including when the grid detector is wrong.
    soft = blur(raw.astype(np.float32), 2.0)
    low = blur(y, 16.)
    band = blur(y, 2.0)-low
    spread = np.sqrt(blur(band*band, 15.)+9.)
    gain = np.clip(17./spread, .82, 2.5)
    enhanced = soft + ((gain-1.)*band+.27*(124.-low))[..., None]
    muted = .65*soft+.35*blur(y, 2.)[..., None]
    conditions = (
        (raw, 0., 1., False),
        (enhanced, 0., 1., True),
        (soft, -6., 1.10, False),
        (muted, 6., .91, True),
    )
    for image, angle, scale, flip in conditions:
        x = np.uint8(np.clip(np.rint(image), 0, 255))
        matrix = cv2.getRotationMatrix2D((255.5, 255.5), angle, scale)

        def rotate(a, invert=False):
            if not angle:
                return a
            flags = cv2.INTER_CUBIC | (cv2.WARP_INVERSE_MAP if invert else 0)
            return cv2.warpAffine(a, matrix, (512, 512), flags=flags, borderMode=cv2.BORDER_REFLECT_101)

        def reflect(a):
            return cv2.flip(a, 1) if flip else a

        result = decode((*encode(reflect(rotate(x))), neutral))
        _check(result)
        yield rotate(reflect(result), True).copy()

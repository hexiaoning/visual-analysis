"""Apply four trained motion/brightness fields to two calibrated centers."""
import cv2
import numpy as np


def apply_fields(centers, fields, valid):
    if fields.shape != (4, 3, 32, 32) or not np.isfinite(fields).all():
        raise ValueError("invalid field set")
    y, x = np.indices((512, 512), dtype='f')
    mask = np.clip((1.3-((x-256)/190)**2-((y-285)/194)**2)*2., 0., 1.)
    mask[valid < .999] = 0.
    out = [centers[0]]
    for center in centers:
        for field in fields:
            v = cv2.resize(field.transpose(1, 2, 0).astype('f'), (512, 512),
                           interpolation=cv2.INTER_CUBIC)*mask[..., None]
            pic = cv2.remap(center, x+8*v[..., 0], y+8*v[..., 1], cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
            out.append(np.rint(pic+12*v[..., 2:]).clip(0, 255).astype('uint8'))
    return np.stack(out)


def comparable(i, j):
    """Different fields, same texture level."""
    return (i < 5) == (j < 5) and i != j
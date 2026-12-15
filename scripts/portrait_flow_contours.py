"""Compress flow uncertainty into coherent local changes around a stable estimate."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_residual_modes as modes


def _contours(samples, region):
    t, b, l, r = region
    h, w = b-t, r-l
    # Estimate covariance after suppressing the finest texture. The directions
    # are spatial patterns, not independently sampled pixels.
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)**.4
    blurred = np.stack([cv2.GaussianBlur(x, (0, 0), .85)[t:b, l:r] for x in samples])
    centered = (blurred-blurred.mean(0))*window
    rows = centered.reshape(len(samples), -1)/np.sqrt(float(len(samples)-1))
    _, vectors = np.linalg.eigh(rows@rows.T)
    modes_xy = vectors[:, -2:][:, ::-1].T@rows
    for row in modes_xy:
        if row[np.argmax(np.abs(row))] < 0.:
            row *= -1.
    return modes_xy.reshape(2, h, w)


def compress(raw, center, samples):
    """Preserve the central estimate except for supported changes in three zones."""
    camera = joint.BlockMeanCamera(128//joint._side(raw))
    if not 3 <= len(samples) <= 64:
        raise ValueError("Expected 3 to 64 drafts")
    for image in (center, *samples):
        if (image.shape != (128, 128, 3) or image.dtype != np.uint8
                or not camera.contains(raw, image)):
            raise ValueError("All drafts must agree with the same observation")
    grays = np.stack([np.float32(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)) for p in samples])
    directions = [_contours(grays, box) for box in modes.ZONES]
    for signs in ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)):
        offset = np.zeros((128, 128), np.float32)
        for i, (main, alternate) in enumerate(directions):
            offset[modes._roi(i)] += signs[i]*main+.55*signs[(i+1) % 3]*alternate
        signal = 48.*np.tanh(offset/48.)
        pic = np.clip(np.rint(center+signal[..., None]), 0., 255.).astype(np.uint8)
        corrected = camera.project_smooth(raw, pic)
        result = center.copy()
        result[48:104, 24:104] = corrected[48:104, 24:104]
        yield result

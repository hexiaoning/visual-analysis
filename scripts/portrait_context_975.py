"""Input-only multiscale face descriptor shared by training and inference."""
import numpy as np


def context(gray):
    if gray.shape != (512, 512) or not np.isfinite(gray).all():
        raise ValueError("Expected one finite aligned crop")
    face = gray[128:448, 96:416].astype('f')
    def grid(q):
        return q.reshape(4, 80, 4, 80).mean((1, 3))

    mean = grid(face)
    parts = [(mean-mean.mean())/48., np.log1p(np.sqrt(np.maximum(grid(face**2)-mean**2, 0.)))-3.]
    for s in (1, 4, 12):
        x, y = [np.roll(face, -s, axis=axis)-face for axis in (1, 0)]
        x[:, -s:] = 0.
        y[-s:] = 0.
        xx, yy = grid(x*x), grid(y*y)
        norm = xx+yy+1.
        parts.extend([.5*np.log(norm)-2., (xx-yy)/norm, 2.*grid(x*y)/norm])
    return np.stack(parts).ravel()
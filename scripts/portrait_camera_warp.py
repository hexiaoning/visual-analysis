"""Quantize bounded bilinear transport to an exact positive camera operator."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def _reflect(values, length):
    period = 2*(length-1)
    folded = values % period
    return np.minimum(folded, period-folded)


@dataclass(frozen=True)
class CameraWarp:
    sites: np.ndarray
    coefficients: np.ndarray
    matrix: csr_matrix
    denominator: int

    def gathered(self, pixels):
        """Compute the same unnormalized integer sample without sparse multiplication."""
        return np.sum(pixels[self.sites]*self.coefficients[..., None], axis=1, dtype=np.int64)


def bilinear_camera_warp(displacement, bins=16):
    field = np.asarray(displacement, dtype=np.float64)
    if (field.ndim != 3 or field.shape[-1] != 2 or min(field.shape[:2]) < 2
            or not np.isfinite(field).all() or np.max(np.abs(field)) > 8
            or not isinstance(bins, Integral) or not 1 <= bins <= 256):
        raise ValueError("Expected a bounded displacement field and positive quantization scale")
    h, w = field.shape[:2]
    grid = np.indices((h, w), dtype=np.int64)[::-1].transpose(1, 2, 0)
    position = bins*grid + np.int64(np.rint(bins*field))
    grid_x, grid_y = (position//bins).reshape(-1, 2).T
    remainder_x, remainder_y = (position % bins).reshape(-1, 2).T
    x0, x1 = _reflect(grid_x, w), _reflect(grid_x+1, w)
    y0, y1 = _reflect(grid_y, h), _reflect(grid_y+1, h)
    sites = np.stack((y0*w+x0, y0*w+x1, y1*w+x0, y1*w+x1), axis=1)
    coefficients = np.stack(((bins-remainder_y)*(bins-remainder_x), (bins-remainder_y)*remainder_x,
                             remainder_y*(bins-remainder_x), remainder_y*remainder_x), axis=1)
    size = h*w
    matrix = coo_matrix((coefficients.ravel(), (np.repeat(np.arange(size), 4), sites.ravel())),
                        shape=(size, size), dtype=np.int64).tocsr()
    matrix.eliminate_zeros()
    return CameraWarp(sites, coefficients, matrix, int(bins)**2)

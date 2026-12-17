"""Sensitivity analysis for the fixed-camera reference benchmark."""
import cv2
import numpy as np


def descriptors(image):
    """Texture samples at zero and each of eight adjacent offsets."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 512px BGR8 image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)/255.
    band = cv2.GaussianBlur(gray, (0, 0), .75)-cv2.GaussianBlur(gray, (0, 0), 3.2)
    regions = ((198, 231), (316, 231), (257, 282), (258, 362))
    return np.stack([np.concatenate([band[y+dy-26:y+dy+27:2, x+dx-38:x+dx+39:2].ravel()
                                     for x, y in regions])
                     for dx in (-1, 0, 1) for dy in (-1, 0, 1)])


def aligned_error(a, b):
    """One common translation across all regions, symmetric in the two images."""
    if a.shape != b.shape or a.ndim != 2 or len(a) != 9 or not a.shape[1]:
        raise ValueError("Expected two sets of nine descriptors")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite descriptors")
    forward = np.mean((a[4]-b)**2, axis=1)
    backward = np.mean((b[4]-a[::-1])**2, axis=1)
    return float(np.sqrt(np.min((forward+backward)*.5)))


def compare(references, pictures):
    """Recalibrate the reference separations with exactly the same metric."""
    if len(references) < 2 or not pictures:
        raise ValueError("Need multiple references and at least one output")
    ref = list(map(descriptors, references))
    other = list(map(descriptors, pictures))
    radii = np.array([min(aligned_error(x, y) for j, y in enumerate(ref) if i != j)*.5
                      for i, x in enumerate(ref)])
    if not np.all(radii > 0.):
        raise ValueError("Indistinguishable references under alignment")
    distances = np.array([[aligned_error(x, y) for y in other] for x in ref])
    return distances, radii

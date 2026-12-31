"""Reference-only check for missing and duplicated edges in aligned portraits."""
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree


def contours(image):
    """Return position and signed unit gradient for each detected edge pixel."""
    if image.dtype != np.uint8 or image.shape != (512, 512, 3):
        raise ValueError("Expected a 512px BGR8 image")
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 1.6)
    mask = cv2.Canny(gray, 12, 28, L2gradient=True)
    gradient = np.stack([cv2.Sobel(gray, cv2.CV_32F, i, 1-i) for i in (1, 0)], axis=2)
    gradient /= np.maximum(1., np.linalg.norm(gradient, axis=2, keepdims=True))
    out = []
    for x, y in ((198, 231), (316, 231), (257, 282), (258, 362)):
        roi = np.s_[y-26:y+27, x-38:x+39]
        indices = np.nonzero(mask[roi])
        out.append((np.column_stack(indices), gradient[roi][indices]))
    return out


def counts(reference, candidate):
    """Matched, expected, predicted counts for one region, with no edge reuse."""
    a, u = reference
    b, v = candidate
    if not len(a) or not len(b):
        return 0, len(a), len(b)
    near = cKDTree(a).sparse_distance_matrix(cKDTree(b), 3., output_type="coo_matrix")
    valid = np.sum(u[near.row]*v[near.col], axis=1) >= np.cos(np.pi/6)
    i, j = near.row[valid], near.col[valid]
    graph = csr_matrix((np.ones(len(i), dtype=np.uint8), (i, j)), shape=near.shape)
    matched = maximum_bipartite_matching(graph, perm_type="column")
    return int(np.count_nonzero(matched >= 0)), len(a), len(b)


def summarize(rows):
    """Micro-average over regions. Undefined ratios are recorded as None."""
    hit, ref, pred = map(int, np.sum(rows, axis=0))
    return dict(matched=hit, expected=ref, predicted=pred,
                precision=hit/pred if pred else None, recall=hit/ref if ref else None,
                f1=2*hit/(ref+pred) if ref+pred else None)
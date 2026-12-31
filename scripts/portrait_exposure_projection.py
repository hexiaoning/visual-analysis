"""Correct the shared exposure error of four independently generated textures."""
import cv2
import numpy as np


def project(raw, predictions, sigma=1.6):
    """Restore shared low frequencies, retaining the inter-frame differences."""
    if (len(predictions) != 4 or not np.isfinite(sigma) or sigma < 0 or sigma > 16
            or any(x.shape != (512, 512, 3) or x.dtype != np.uint8
                   for x in [raw, *predictions])):
        raise ValueError('Expected four aligned BGR8 predictions and a valid scale')
    bank = np.asarray(predictions, dtype='f')
    a, b, c, d = bank
    replay = ((a+d)+2*(b+c))/6.
    error = raw.astype('f')-replay
    if sigma:
        error = cv2.GaussianBlur(error, (0, 0), sigma)
    # Saturated channels cannot absorb the full update. Redistribute the
    # remaining error across unsaturated samples with the same exposure.
    target = replay+error
    for _ in range(3):
        bank = np.clip(bank+error, 0., 255.)
        a, b, c, d = bank
        error = target-((a+d)+2*(b+c))/6.
    return np.rint(bank).astype('uint8')


def centrality(vectors, valid):
    """Rank representatives by their worst supported facial region over time."""
    vectors = np.asarray(vectors, 'f')
    if (vectors.ndim != 3 or vectors.shape[:2] != (5, 4)
            or not np.isfinite(vectors).all() or any(i not in range(5) for i in valid)):
        raise ValueError("Expected five proposals with four feature regions")
    if not valid:
        return np.zeros(5)
    similarities = np.einsum('ird,jrd->ijr', vectors, vectors)
    return np.clip(similarities[:, valid].mean(1).min(1), 0., 1.)


def regions(pictures):
    """Signed gradient crops in the original coordinates, before registration."""
    rows = []
    for p in pictures:
        gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')
        low = cv2.GaussianBlur(gray, (0, 0), 1.6)
        edge = np.stack([cv2.Sobel(low, -1, j, 1-j) for j in (0, 1)], -1)
        windows = []
        for x, y in [(192, 236), (320, 236), (256, 312), (256, 374)]:
            g = edge[y-44:y+44, x-60:x+60].ravel()
            windows.append(g/max(1.e-6, np.linalg.norm(g)))
        rows.append(windows)
    return np.asarray(rows)


def anchored(rank, valid, edges, support=1.):
    """Keep the best representative when expanding to a distinct set."""
    from portrait_distinct_set import select
    if (not np.isfinite(support) or not 0. <= support <= 1.
            or not np.isfinite(rank).all() or any(j not in range(len(rank)) for j in valid)
            or any(a not in valid or b not in valid for a, b in edges)):
        raise ValueError("Invalid support or selection graph")
    if not valid or support < .75:
        return ()
    best = max(valid, key=lambda j: rank[j])
    values = [float(np.clip(v, 0., 1.)) if j in valid else 0. for j, v in enumerate(rank)]
    return select(values, edges, anchor=best)

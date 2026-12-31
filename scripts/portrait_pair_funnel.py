"""Separate missed references from insufficiently discriminative matches."""
import numpy as np
from portrait_detail_gate import joint_hits


def funnel(g, s, concordance, energy, a, b):
    g, s = np.asarray(g), np.asarray(s)
    if (g.shape != s.shape or g.ndim != 3 or g.shape[:2] != (9, 4)
            or not 0 <= a < b < 4 or not np.isfinite(g).all() or not np.isfinite(s).all()):
        raise ValueError("Expected nine views of four ordered references")
    matched = ((g >= .55) & (s >= .4)).all(0)
    joint = joint_hits(matched.T, concordance, energy).T
    ia, ib = [np.flatnonzero(joint[j]) for j in (a, b)]
    u, v = np.meshgrid(ia, ib, indexing="ij")
    u, v = u[u != v], v[u != v]

    def preference(m):
        return ((m[:, a, u] > m[:, a, v]) & (m[:, b, v] > m[:, b, u]))

    pg, ps = preference(g), preference(s)
    good = (pg & ps).all(0)
    return dict(appearance=bool(matched[a].any() and matched[b].any()),
                count=int(bool(ia.size))+int(bool(ib.size)), separate=bool(u.size),
                center=bool((pg[0] & ps[0]).any()),
                gradient=bool(pg.all(0).any()), embedding=bool(ps.all(0).any()),
                accepted=np.column_stack((u[good], v[good])).tolist())


def combine_scales(images):
    """Mix fine residuals and coarse structure after matching unlabeled heads."""
    import cv2
    from itertools import permutations
    if images.shape != (15, 512, 512, 3) or images.dtype != np.uint8:
        raise ValueError("Expected three banks of five BGR byte images")

    def luma(image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')

    def split(image):
        smooth = cv2.GaussianBlur(image, (0, 0), 2.0)
        return smooth, image-smooth

    banks = np.stack([luma(p) for p in images]).reshape(3, 5, 512, 512)
    signal = banks[:, 1:]-banks[:, :1]
    v = signal[:, :, 192:418:2, 128:384:2].reshape(3, 4, -1)
    v = v/np.maximum(1., np.linalg.norm(v, axis=2, keepdims=True))
    matches = []
    for candidate in v[1:]:
        scores = v[0]@candidate.T
        order = max(permutations(range(4)), key=lambda p: scores[np.arange(4), p].sum())
        matches.append([0]+[1+i for i in order])

    merged = []
    for j in range(5):
        a, fine = split(banks[0, j])
        _, native = split(banks[1, matches[0][j]])
        coarse, _ = split(banks[2, matches[1][j]])
        estimate = .6*a+.4*coarse+fine+.32*native
        corrected = images[j]+(estimate-banks[0, j])[..., None]
        merged.append(np.rint(corrected).clip(0, 255).astype(np.uint8))
    return np.stack(merged)

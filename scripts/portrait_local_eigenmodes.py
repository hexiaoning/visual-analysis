"""Single-observation hypotheses from locally conditioned subpixel residuals."""
from itertools import product

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_phase_correction import project_face

LABELS = ('anchor', 'a+', 'a-', 'b+', 'b-')
# Coordinates on the 32 px lattice. Both eyes share one residual direction.
REGIONS = ((7, 25, 8, 17), (10, 22, 14, 21), (9, 23, 19, 27))
SHIFTS = tuple(product((0, -2, 2), repeat=2))


def _luma(raw):
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError('Expected a single 32px BGR8 observation')
    return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')


def _normalize(a):
    delta = a-a.mean((-2, -1), keepdims=True)
    std = np.sqrt((delta*delta).mean((-2, -1), keepdims=True)+36.)
    return delta/std, std


def _neighbors(bank, obs, box, count, *, provenance=False):
    left, right, top, bottom = box
    query, qscale = _normalize(obs[top:bottom, left:right])
    h, w = query.shape
    best = np.full(len(bank), np.inf)
    indices = np.zeros(len(bank), int)
    for i, (flip, (dy, dx)) in enumerate(product((False, True), SHIFTS)):
        data = bank[:, :, ::-1] if flip else bank
        region = data[:, top*4+dy:bottom*4+dy, left*4+dx:right*4+dx]
        reduced = region.reshape(len(bank), h, 4, w, 4).mean((2, 4), dtype=np.float32)
        aligned, scale = _normalize(reduced)
        gap = aligned-query
        score = (gap*gap).mean((1, 2))+.14*np.log(scale[:, 0, 0]/qscale.item())**2
        indices[score < best] = i
        np.minimum(best, score, out=best)
    matches = np.argsort(best, kind='stable')[:count]
    patches = []
    for j in matches:
        flip, shift = divmod(indices[j], len(SHIFTS))
        dy, dx = SHIFTS[shift]
        pic = bank[j, :, ::-1] if flip else bank[j]
        patches.append(pic[top*4+dy:bottom*4+dy, left*4+dx:right*4+dx])
    result = np.stack(patches).astype('f'), query, qscale
    if provenance:
        return *result, matches, indices[matches] >= len(SHIFTS)
    return result


def _residuals(patches, query, scale):
    # Predict the part of the innovation correlated with the coarse evidence
    # by local ridge regression. Factor the remaining covariance in sample space.
    n = len(patches)
    h, w = query.shape
    low = patches.reshape(n, h, 4, w, 4).mean((2, 4))
    features, std = _normalize(low)
    x = (features-query).reshape(n, -1)/np.sqrt(float(h*w))
    smooth = np.stack([cv2.resize(p, (4*w, 4*h), interpolation=cv2.INTER_CUBIC) for p in low])
    r = (patches-smooth)*np.clip(scale/std, .45, 2.2)
    y = r.reshape(n, -1)
    centered = x-x.mean(0)
    kernel = centered@centered.T
    dual = np.linalg.solve(kernel+.45*np.eye(n), y-y.mean(0))
    center = y.mean(0)-x.mean(0)@centered.T@dual
    residual = y-y.mean(0)-kernel@dual
    # Softly window the covariance itself, so its leading modes concern
    # facial detail inside the patch rather than hair at a crop boundary.
    a, b = np.mgrid[:4*h, :4*w]
    edge = np.minimum.reduce([a, b, 4*h-1-a, 4*w-1-b])
    mask = np.sin(.5*np.pi*np.minimum(1., edge/8.))**2
    return center, residual, kernel, mask


def _estimate(patches, query, scale):
    n = len(patches)
    h, w = query.shape
    center, residual, _, mask = _residuals(patches, query, scale)
    weighted = residual*mask.ravel()
    vectors = np.linalg.eigh(weighted@weighted.T)[1][:, -2:][:, ::-1]
    modes = vectors.T@residual/np.sqrt(n-1)
    # Resolve the sign ambiguity deterministically before joining regions.
    for mode in modes:
        if mode[np.argmax(np.abs(mode)*mask.ravel())] < 0:
            mode *= -1
    return np.vstack([center, modes]).reshape(3, 4*h, 4*w)*mask, mask


def innovations(raw, bank, *, count=32):
    obs = _luma(raw)
    if (not isinstance(bank, np.ndarray) or bank.dtype != np.uint8 or bank.ndim != 3
            or bank.shape[1:] != (128, 128) or type(count) is not int or not 8 <= count <= len(bank)):
        raise ValueError('Expected at least eight training views at 128px')
    total = np.zeros((3, 128, 128), np.float32)
    mass = np.zeros((128, 128), np.float32)
    for box in REGIONS:
        l, r, t, b = box
        block = np.s_[4*t:4*b, 4*l:4*r]
        result, weight = _estimate(*_neighbors(bank, obs, box, count))
        total[:, block[0], block[1]] += result
        mass[block] += weight
    divisor = np.maximum(1., mass)
    return total/divisor, mass/divisor


def guides(raw, original, bank):
    """Exchange only the 32-to-128px detail, with no clear patch as an input."""
    camera = BlockMeanCamera(16)
    if not camera.contains(raw, original):
        raise ValueError('Inconsistent guide')
    (mean, a, b), mask = innovations(raw, bank)
    smooth = cv2.resize(_luma(raw), (128, 128), interpolation=cv2.INTER_CUBIC)
    base = cv2.cvtColor(cv2.resize(original, (128, 128), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype('f')
    delta = mean+(smooth-base)*mask
    for offset in (3.4*a, -3.4*a, 3.8*b, -3.8*b):
        high = cv2.resize(np.clip(delta+offset, -65., 65.), (512, 512), interpolation=cv2.INTER_CUBIC)
        draft = np.rint(original+high[..., None]).clip(0, 255).astype(np.uint8)
        yield project_face(raw, original, draft)


def predict(raw, bank, upsample, decode):
    """Build distinct conditioning inputs *before* invoking the nonlinear decoder."""
    return _decode(raw, bank, upsample, decode, guides)


def _decode(raw, bank, upsample, decode, make_guides):
    from portrait_detail_branches import restore

    _luma(raw)
    guide = restore(raw, upsample)
    camera = BlockMeanCamera(16)
    neutral = decode(guide).copy()
    anchor = camera.project_smooth(raw, neutral)
    yield anchor
    for view in make_guides(raw, guide, bank):
        generated = decode(view)
        if generated.dtype != np.uint8 or generated.shape != neutral.shape:
            raise ValueError('Invalid decode')
        change = generated.astype('f')-neutral
        draft = np.rint(anchor+change).clip(0, 255).astype(np.uint8)
        yield project_face(raw, anchor, draft)


def assess(anchor, candidate, *, cell=16):
    """Check sensitivity to sampling phase and extra clipping in each region.

    Values are image statistics relative to the neutral decode, not probabilities.
    """
    for pic in (anchor, candidate):
        if not isinstance(pic, np.ndarray) or pic.dtype != np.uint8 or pic.shape != (512, 512, 3):
            raise ValueError('Bad decode')
    if type(cell) is not int or cell not in (4, 8, 16):
        raise ValueError('Invalid sensor cell')
    obs = BlockMeanCamera(cell).forward(anchor)
    if not BlockMeanCamera(cell).contains(obs, candidate):
        raise ValueError('Different observations')
    return _appearance_statistics(anchor, candidate, cell=cell)


def _appearance_statistics(anchor, candidate, *, cell):
    """Shared image diagnostics after the caller checks its own camera model."""
    first, other = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f') for p in (anchor, candidate)]
    stress = []
    shift = max(1, round(3*cell/16))
    for dy, dx in ((0, shift), (shift, 0), (0, -shift), (-shift, 0)):
        p = (other-first)[128+dy:416+dy, 128+dx:384+dx]
        stress.append(np.mean(p.reshape(288//cell, cell, 256//cell, cell).mean((1, 3))**2))
    extra = []
    for l, r, t, b in REGIONS:
        ref, q = [pic[16*t:16*b, 16*l:16*r] for pic in (first, other)]
        extra.append(float(np.mean((q < 4) | (q > 251))-np.mean((ref < 4) | (ref > 251))))
    return float(np.sqrt(np.mean(stress))), max(extra)


def shortlist(pics, infer):
    """Keep an anchor and require sufficient signal and visible local differences."""
    from portrait_regional_grid import distinct, profile

    if len(pics) != len(LABELS):
        raise ValueError('Expected the neutral and four alternatives')
    signatures = [profile(p, infer) for p in pics]
    rows = _quality(pics, signatures)
    keep = []
    for i, row in enumerate(rows):
        if row['eligible'] and all(distinct(signatures[i], signatures[j]) for j in keep):
            keep.append(i)
    return keep, rows


def _quality(pics, signatures, *, cell=16):
    return _quality_with(pics, signatures, assess, cell=cell)


def _quality_with(pics, signatures, evaluate, *, cell):
    metrics = [evaluate(pics[0], p, cell=cell) for p in pics]
    rows = []
    for i, ((stress, clip), sig) in enumerate(zip(metrics, signatures)):
        strength = float(sig[1].std()/max(1.e-6, signatures[0][1].std()))
        plausible = i == 0 or (stress <= 4.5 and clip <= .02 and .75 <= strength <= 1.30)
        rows.append(dict(stress=stress, clipping=clip, strength=strength, eligible=plausible))
    return rows


def largest_compatible(eligible, compatible):
    """Find a largest mutually distinct set containing the unchanged base."""
    from itertools import combinations

    size = len(LABELS)
    ok = np.asarray(eligible)
    edges = np.asarray(compatible)
    if (ok.shape != (size,) or ok.dtype != bool or not ok[0]
            or edges.shape != (size, size) or edges.dtype != bool
            or not np.array_equal(edges, edges.T) or np.any(edges.diagonal())):
        raise ValueError('Expected a symmetric graph and eligible anchor')
    pool = [i for i in range(1, size) if ok[i] and edges[0, i]]
    for n in range(len(pool), 0, -1):
        for others in combinations(pool, n):
            if all(edges[i, j] for i, j in combinations(others, 2)):
                return [0, *others]
    return [0]


def high_recall(pics, infer):
    """Keep all quality and distinctness requirements, ignore traversal order."""
    from itertools import combinations
    from portrait_regional_grid import distinct, profile

    if len(pics) != len(LABELS):
        raise ValueError('Expected the neutral and four alternatives')
    signatures = [profile(p, infer) for p in pics]
    edges = np.zeros((len(pics), len(pics)), dtype=bool)
    for i, j in combinations(range(len(pics)), 2):
        edges[i, j] = edges[j, i] = distinct(signatures[i], signatures[j])
    rows = _quality(pics, signatures)
    return largest_compatible([r['eligible'] for r in rows], edges), rows
